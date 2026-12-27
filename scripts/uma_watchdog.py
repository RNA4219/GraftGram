#!/usr/bin/env python3
"""Zero-fork mlockall UMA memory/swap + Pipe-EOF canary watchdog for DGX Spark maintenance window."""

from __future__ import annotations

import ctypes
import os
import select
import subprocess
import sys
import time

SWAP_DELTA_LIMIT_KB = 512 * 1024        # +512 MiB abort threshold
MEM_AVAIL_FLOOR_KB = 4 * 1024 * 1024    # 4.0 GiB continuous 10s abort threshold
LOW_MEM_CONSEC_SEC = 10.0


def lock_memory_and_oom_protect() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mlockall.argtypes = [ctypes.c_int]
        libc.mlockall.restype = ctypes.c_int
        if libc.mlockall(3) != 0:  # MCL_CURRENT (1) | MCL_FUTURE (2)
            err3 = ctypes.get_errno()
            rc1 = libc.mlockall(1)  # Fallback to MCL_CURRENT
            sys.stderr.write(f"[WATCHDOG] mlockall(3) errno={err3}; fallback mlockall(1) rc={rc1}\n")
    except Exception as exc:
        sys.stderr.write(f"[WATCHDOG] mlockall warning (continuing): {exc}\n")
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as f:
            f.write("-500\n")
    except OSError:
        pass


def read_meminfo(fd: int) -> tuple[int, int]:
    os.lseek(fd, 0, os.SEEK_SET)
    raw = os.read(fd, 4096).decode("ascii", errors="ignore")
    mem_avail = -1
    swap_total = 0
    swap_free = 0
    for line in raw.splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail = int(line.split()[1])
        elif line.startswith("SwapTotal:"):
            swap_total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1])
    return mem_avail, max(0, swap_total - swap_free)


def trigger_restore(reason: str, restore_script: str, abort_flag_path: str | None) -> int:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    sys.stderr.write(f"[{ts}] [WATCHDOG] RESTORE TRIGGERED: {reason}\n")
    sys.stderr.flush()
    if abort_flag_path:
        try:
            with open(abort_flag_path, "w", encoding="utf-8") as f:
                f.write(reason + "\n")
        except OSError:
            pass
    res = subprocess.run(["bash", restore_script], check=False)
    return res.returncode


def main() -> int:
    canary_r_fd = int(sys.argv[1])
    done_flag_path = sys.argv[2]
    abort_flag_path = sys.argv[3]
    restore_script = sys.argv[4]

    lock_memory_and_oom_protect()
    mem_fd = os.open("/proc/meminfo", os.O_RDONLY)
    _, swap_baseline_kb = read_meminfo(mem_fd)
    sys.stderr.write(
        f"[WATCHDOG] Armed (PID={os.getpid()}): SwapBaseline={swap_baseline_kb} kB, "
        f"SwapDeltaLimit=+{SWAP_DELTA_LIMIT_KB} kB, MemAvailFloor={MEM_AVAIL_FLOOR_KB} kB ({LOW_MEM_CONSEC_SEC}s)\n"
    )
    sys.stderr.flush()

    poller = select.poll()
    poller.register(canary_r_fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    low_mem_since: float | None = None

    while True:
        events = poller.poll(1000)
        now = time.monotonic()

        mem_avail_kb, swap_used_kb = read_meminfo(mem_fd)
        swap_delta_kb = swap_used_kb - swap_baseline_kb

        if swap_delta_kb > SWAP_DELTA_LIMIT_KB:
            return trigger_restore(
                f"Swap delta {swap_delta_kb} kB exceeded 512 MiB ({SWAP_DELTA_LIMIT_KB} kB)",
                restore_script,
                abort_flag_path,
            )

        if 0 <= mem_avail_kb < MEM_AVAIL_FLOOR_KB:
            if low_mem_since is None:
                low_mem_since = now
            elapsed_low = now - low_mem_since
            sys.stderr.write(
                f"[WATCHDOG] WARN: MemAvailable={mem_avail_kb} kB < 4.0 GiB for {elapsed_low:.1f}s\n"
            )
            sys.stderr.flush()
            if elapsed_low >= LOW_MEM_CONSEC_SEC:
                return trigger_restore(
                    f"MemAvailable={mem_avail_kb} kB stayed < 4.0 GiB for {elapsed_low:.1f}s (>=10s)",
                    restore_script,
                    abort_flag_path,
                )
        else:
            low_mem_since = None

        if events or os.path.exists(done_flag_path):
            if os.path.exists(done_flag_path):
                sys.stderr.write("[WATCHDOG] Runner signaled clean completion; verifying restore...\n")
                sys.stderr.flush()
                return trigger_restore(
                    "Runner completed cleanly",
                    restore_script,
                    None,
                )
            return trigger_restore(
                "Runner pipe closed unexpectedly (exception, SIGHUP, or SIGKILL)",
                restore_script,
                abort_flag_path,
            )


if __name__ == "__main__":
    sys.exit(main())
