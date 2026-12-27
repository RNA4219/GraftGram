"""GIL-free ctypes binding to libhy4_ssd_reader.so for Hy4.1 BF16 & DS1214 Q8_0 SSD mmap tables."""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
from typing import TypedDict

import torch


class _CFetchMetrics(ctypes.Structure):
    _fields_ = [
        ("start_ns", ctypes.c_uint64),
        ("end_ns", ctypes.c_uint64),
        ("selected_tokens", ctypes.c_int64),
        ("total_lookups", ctypes.c_int64),
        ("unique_rows", ctypes.c_int64),
        ("cache_hits", ctypes.c_int64),
        ("madvise_pages", ctypes.c_uint64),
        ("proc_read_bytes_delta", ctypes.c_uint64),
    ]

    def to_dict(self) -> FetchMetricsDict:
        return {
            "start_ns": int(self.start_ns),
            "end_ns": int(self.end_ns),
            "elapsed_us": round((int(self.end_ns) - int(self.start_ns)) / 1000.0, 3),
            "selected_tokens": int(self.selected_tokens),
            "total_lookups": int(self.total_lookups),
            "unique_rows": int(self.unique_rows),
            "cache_hits": int(self.cache_hits),
            "madvise_pages": int(self.madvise_pages),
            "proc_read_bytes_delta": int(self.proc_read_bytes_delta),
        }


class FetchMetricsDict(TypedDict):
    start_ns: int
    end_ns: int
    elapsed_us: float
    selected_tokens: int
    total_lookups: int
    unique_rows: int
    cache_hits: int
    madvise_pages: int
    proc_read_bytes_delta: int


HY4_NATIVE_TABLE_SPECS: tuple[tuple[int, str, int, int], ...] = (
    # (0-based layer_idx, safetensors_filename, expected_rows, expected_data_offset)
    (1, "model-00009-of-00028.safetensors", 164_994_380, 152),
    (11, "model-00007-of-00028.safetensors", 164_999_008, 152),
    (21, "model-00004-of-00028.safetensors", 165_004_086, 152),
    (31, "model-00001-of-00028.safetensors", 165_008_942, 152),
)


def ensure_compiled_library(repo_root: pathlib.Path | None = None) -> pathlib.Path:
    root = (repo_root or pathlib.Path(__file__).resolve().parents[2]).resolve()
    csrc = root / "csrc" / "hy4_ssd_reader.cpp"
    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / ("hy4_ssd_reader.dll" if os.name == "nt" else "libhy4_ssd_reader.so")
    if not so_path.exists() or csrc.stat().st_mtime > so_path.stat().st_mtime:
        cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", str(csrc), "-o", str(so_path)]
        subprocess.run(cmd, check=True)
    return so_path


class NativeEngramSSDReader:
    """Thread-safe, GIL-releasing native C++ reader for Hy4.1 BF16 and DS1214 Q8_0 SSD tables."""

    def __init__(self, so_path: str | pathlib.Path | None = None) -> None:
        resolved_so = pathlib.Path(so_path) if so_path else ensure_compiled_library()
        # ctypes.CDLL (unlike PyDLL) releases the CPython GIL across every native call!
        lib = ctypes.CDLL(str(resolved_so))

        lib.hy4_open_bf16_table.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.hy4_open_bf16_table.restype = ctypes.c_int

        lib.hy4_close_bf16_table.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.hy4_close_bf16_table.restype = ctypes.c_int

        lib.hy4_drop_cache_bf16.argtypes = [ctypes.c_int]
        lib.hy4_drop_cache_bf16.restype = ctypes.c_int64

        lib.hy4_fetch_bf16_dedup.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_CFetchMetrics),
        ]
        lib.hy4_fetch_bf16_dedup.restype = ctypes.c_int

        lib.ds_open_q8_table.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.ds_open_q8_table.restype = ctypes.c_int

        lib.ds_open_q8_table_v2.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        lib.ds_open_q8_table_v2.restype = ctypes.c_int

        lib.ds_close_q8_table.argtypes = [ctypes.c_int]
        lib.ds_close_q8_table.restype = ctypes.c_int

        lib.ds_drop_cache_q8.argtypes = []
        lib.ds_drop_cache_q8.restype = ctypes.c_int64

        lib.ds_fetch_q8_dequant.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.POINTER(_CFetchMetrics),
        ]
        lib.ds_fetch_q8_dequant.restype = ctypes.c_int

        lib.ds_fetch_q8_slot_dequant.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.POINTER(_CFetchMetrics),
        ]
        lib.ds_fetch_q8_slot_dequant.restype = ctypes.c_int

        lib.fetch_layer1_dual.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_CFetchMetrics),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.POINTER(_CFetchMetrics),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.fetch_layer1_dual.restype = ctypes.c_int

        self._lib = lib
        self.hy_opened = [False, False, False, False]
        self.ds_opened = False

    def open_hy4_tables(self, model_dir: str | pathlib.Path, *, hot_cache_slots_per_table: int = 0) -> None:
        mdir = pathlib.Path(model_dir)
        for slot_idx, (_, fname, exp_rows, exp_off) in enumerate(HY4_NATIVE_TABLE_SPECS):
            fpath = mdir / fname
            rc = self._lib.hy4_open_bf16_table(
                slot_idx,
                str(fpath).encode("utf-8"),
                int(exp_rows),
                int(exp_off),
                int(hot_cache_slots_per_table),
            )
            if rc != 0:
                raise RuntimeError(f"Failed opening Hy4 table slot={slot_idx} ({fpath}): rc={rc}")
            self.hy_opened[slot_idx] = True

    def close_hy4_tables(self, *, drop_page_cache: bool = True) -> None:
        for slot_idx in range(4):
            self._lib.hy4_close_bf16_table(slot_idx, 1 if drop_page_cache else 0)
            self.hy_opened[slot_idx] = False

    def open_ds_table(
        self,
        gguf_path: str | pathlib.Path,
        *,
        expected_rows: int = 768_022_850,
        data_offset: int = 192,
        head_offsets: list[int] | None = None,
        head_primes: list[int] | None = None,
        hot_cache_slots: int = 0,
    ) -> None:
        ncols = 0
        off_t = None
        prm_t = None
        if head_offsets is not None and head_primes is not None:
            if len(head_offsets) not in (24, 48) or len(head_primes) != len(head_offsets):
                raise ValueError(
                    f"DS1214 head_offsets/head_primes must both have length 24 or 48, got "
                    f"{len(head_offsets)} and {len(head_primes)}"
                )
            ncols = len(head_offsets)
            off_t = torch.tensor(head_offsets, dtype=torch.int64).contiguous()
            prm_t = torch.tensor(head_primes, dtype=torch.int64).contiguous()
        rc = self._lib.ds_open_q8_table_v2(
            str(gguf_path).encode("utf-8"),
            int(expected_rows),
            int(data_offset),
            off_t.data_ptr() if off_t is not None else None,
            prm_t.data_ptr() if prm_t is not None else None,
            int(ncols),
            int(hot_cache_slots),
        )
        if rc != 0:
            raise RuntimeError(f"Failed opening DS1214 Q8_0 table ({gguf_path}): rc={rc}")
        self.ds_opened = True

    def close_ds_table(self, *, drop_page_cache: bool = True) -> None:
        self._lib.ds_close_q8_table(1 if drop_page_cache else 0)
        self.ds_opened = False

    def drop_all_page_caches(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for slot_idx in range(4):
            if self.hy_opened[slot_idx]:
                out[f"hy_slot_{slot_idx}_resident_sampled"] = int(self._lib.hy4_drop_cache_bf16(slot_idx))
        if self.ds_opened:
            out["ds_resident_sampled"] = int(self._lib.ds_drop_cache_q8())
        return out

    def fetch_hy4_slot(
        self,
        slot_idx: int,
        hashes_cpu_i32: torch.Tensor,
        *,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, FetchMetricsDict]:
        """Fetch deduplicated BF16 rows `[U, 96]` and remapped `local_ids [T_sel, H]` (`int32`)."""
        if hashes_cpu_i32.device.type != "cpu" or hashes_cpu_i32.dtype != torch.int32:
            hashes_cpu_i32 = hashes_cpu_i32.to(device="cpu", dtype=torch.int32)
        hashes_c = hashes_cpu_i32.contiguous()
        t_sel, n_heads = hashes_c.shape
        local_ids = torch.empty((t_sel, n_heads), dtype=torch.int32, pin_memory=pin_memory)
        max_u = max(1, t_sel * n_heads)
        unique_buf = torch.empty((max_u, 96), dtype=torch.bfloat16, pin_memory=pin_memory)
        m = _CFetchMetrics()
        u = self._lib.hy4_fetch_bf16_dedup(
            int(slot_idx),
            hashes_c.data_ptr(),
            int(t_sel),
            int(n_heads),
            local_ids.data_ptr(),
            unique_buf.data_ptr(),
            ctypes.byref(m),
        )
        if u < 0:
            raise RuntimeError(f"hy4_fetch_bf16_dedup failed on slot={slot_idx}: rc={u}")
        return unique_buf[:u], local_ids, m.to_dict()

    def fetch_ds_slot_dequant(
        self,
        ds_slot: int,
        row_ids_cpu_i64: torch.Tensor,
        *,
        shuffled: bool = False,
        shuffle_seed: int = 1337,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, FetchMetricsDict]:
        """Fetch & Q8_0-dequantize DS1214 slot (`0=Layer 1`, `1=Layer 14`) rows `[T_sel, 6144]` (`float32`)."""
        if ds_slot not in (0, 1):
            raise ValueError(f"Expected ds_slot in {{0, 1}}, got {ds_slot}")
        if row_ids_cpu_i64.device.type != "cpu" or row_ids_cpu_i64.dtype != torch.int64:
            row_ids_cpu_i64 = row_ids_cpu_i64.to(device="cpu", dtype=torch.int64)
        rids_c = row_ids_cpu_i64.contiguous()
        t_sel, n_cols = rids_c.shape
        if n_cols != 24:
            raise ValueError(f"Expected 24 DS columns, got {n_cols}")
        out_f32 = torch.empty((t_sel, 6144), dtype=torch.float32, pin_memory=pin_memory)
        m = _CFetchMetrics()
        rc = self._lib.ds_fetch_q8_slot_dequant(
            int(ds_slot),
            rids_c.data_ptr(),
            int(t_sel),
            1 if shuffled else 0,
            int(shuffle_seed),
            out_f32.data_ptr(),
            ctypes.byref(m),
        )
        if rc < 0:
            raise RuntimeError(f"ds_fetch_q8_slot_dequant(slot={ds_slot}) failed: rc={rc}")
        return out_f32, m.to_dict()

    def fetch_ds_dequant(
        self,
        row_ids_cpu_i64: torch.Tensor,
        *,
        shuffled: bool = False,
        shuffle_seed: int = 1337,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, FetchMetricsDict]:
        """Fetch & Q8_0-dequantize DS1214 slot-0 (`Layer 1`) rows `[T_sel, 6144]` (`float32`)."""
        return self.fetch_ds_slot_dequant(
            0,
            row_ids_cpu_i64,
            shuffled=shuffled,
            shuffle_seed=shuffle_seed,
            pin_memory=pin_memory,
        )

    def fetch_layer1_dual(
        self,
        *,
        serial: bool,
        hy_l1_hashes_i32: torch.Tensor,
        ds_row_ids_i64: torch.Tensor,
        ds_shuffled: bool = False,
        ds_shuffle_seed: int = 1337,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, FetchMetricsDict, FetchMetricsDict]:
        """Execute Mode C (`serial=False`, true C++ std::thread parallel) or Mode D-1 (`serial=True`)."""
        hy_c = hy_l1_hashes_i32.to(device="cpu", dtype=torch.int32).contiguous()
        ds_c = ds_row_ids_i64.to(device="cpu", dtype=torch.int64).contiguous()
        t_hy, h_hy = hy_c.shape
        t_ds, c_ds = ds_c.shape
        if c_ds != 24:
            raise ValueError(f"Expected 24 DS columns, got {c_ds}")
        hy_local = torch.empty((t_hy, h_hy), dtype=torch.int32, pin_memory=pin_memory)
        hy_uniq = torch.empty((max(1, t_hy * h_hy), 96), dtype=torch.bfloat16, pin_memory=pin_memory)
        ds_out = torch.empty((t_ds, 6144), dtype=torch.float32, pin_memory=pin_memory)
        m_hy = _CFetchMetrics()
        m_ds = _CFetchMetrics()
        rc_hy = ctypes.c_int(0)
        rc_ds = ctypes.c_int(0)
        rc = self._lib.fetch_layer1_dual(
            1 if serial else 0,
            hy_c.data_ptr(),
            int(t_hy),
            int(h_hy),
            hy_local.data_ptr(),
            hy_uniq.data_ptr(),
            ctypes.byref(m_hy),
            ds_c.data_ptr(),
            int(t_ds),
            1 if ds_shuffled else 0,
            int(ds_shuffle_seed),
            ds_out.data_ptr(),
            ctypes.byref(m_ds),
            ctypes.byref(rc_hy),
            ctypes.byref(rc_ds),
        )
        if rc != 0 or rc_hy.value < 0 or rc_ds.value < 0:
            raise RuntimeError(f"fetch_layer1_dual failed: rc={rc} hy={rc_hy.value} ds={rc_ds.value}")
        return hy_uniq[: rc_hy.value], hy_local, ds_out, m_hy.to_dict(), m_ds.to_dict()
