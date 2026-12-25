#!/usr/bin/env bash
# Idempotent fail-safe teardown & single-PID restoration of nemosand.service (:18085) on DGX Spark.
set -euo pipefail

RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
RESTORE_LOCK="${RUNTIME_DIR}/nemosand-restore.lock"
CIDFILE="${RUNTIME_DIR}/hy41-maint.cid"
CONTAINER_NAME="hy41-maint-offload"
SERVICE_NAME="nemosand.service"
HEALTH_URL="http://127.0.0.1:18085/health"
MIN_MEM_AVAIL_KB=$((72 * 1024 * 1024))

OFFLOAD_PATHS=(
    "/home/rna4219/models/RadixArk/Hy4.1-flash-NVFP4"
    "/home/rna4219/llm/deepseek-v41-spark/models/unsloth/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file"
)

log() { printf '[%s] [RESTORE] %s\n' "$(date -Is)" "$*" >&2; }

exec 8>"${RESTORE_LOCK}"
flock -x 8

# Fast-path idempotency short-circuit for concurrent cleanup() + watchdog invocations
if ! docker inspect "${CONTAINER_NAME}" >/dev/null 2>&1 && [[ ! -f "${CIDFILE}" ]]; then
    if ! nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -Eq "vllm|EngineCore"; then
        FAST_STATE="$(systemctl --user show -p ActiveState --value "${SERVICE_NAME}")"
        FAST_PID="$(systemctl --user show -p MainPID --value "${SERVICE_NAME}")"
        if [[ "${FAST_STATE}" == "active" && "${FAST_PID}" -gt 0 ]]; then
            if curl -fsS --max-time 2 -o /dev/null -w '%{http_code}' "${HEALTH_URL}" | grep -q '^200$'; then
                log "FAST-PATH: ${SERVICE_NAME} already active & healthy (MainPID=${FAST_PID}, HTTP 200)."
                exit 0
            fi
        fi
    fi
fi

log "Starting fail-safe teardown and ${SERVICE_NAME} restoration..."

# 1. Force-kill and remove maintenance container by both fixed name and cidfile
TARGETS=("${CONTAINER_NAME}")
if [[ -f "${CIDFILE}" ]]; then
    CID_VAL="$(tr -d '[:space:]' < "${CIDFILE}" || true)"
    [[ -n "${CID_VAL}" ]] && TARGETS+=("${CID_VAL}")
fi

for tgt in "${TARGETS[@]}"; do
    if docker inspect "${tgt}" >/dev/null 2>&1; then
        log "Force-removing container ${tgt}..."
        docker kill --signal=SIGKILL "${tgt}" >/dev/null 2>&1 || true
        docker rm -f -v "${tgt}" >/dev/null 2>&1 || true
    fi
done
rm -f "${CIDFILE}"

# 2. Wait for Docker container disappearance & GPU compute PID release (no pgrep -f self-matching!)
for i in $(seq 1 30); do
    STILL_ALIVE=0
    for tgt in "${TARGETS[@]}"; do
        if docker inspect "${tgt}" >/dev/null 2>&1; then
            STILL_ALIVE=1
        fi
    done
    if nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -Eq "vllm|EngineCore"; then
        STILL_ALIVE=1
    fi
    [[ "${STILL_ALIVE}" -eq 0 ]] && break
    log "Waiting for container shim & kernel exit_mmap() teardown (${i}/30)..."
    sleep 1
done

# 3. Release 312.6 GiB SSD mmap page cache without root via POSIX_FADV_DONTNEED
python3 - "${OFFLOAD_PATHS[@]}" <<'PYEOF' || true
import os, sys
POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
for base in sys.argv[1:]:
    if not os.path.exists(base):
        continue
    if os.path.isfile(base):
        files_to_drop = [base]
    else:
        files_to_drop = [
            os.path.join(r, fn)
            for r, _, fns in os.walk(base)
            for fn in fns
        ]
    for p in files_to_drop:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass
PYEOF

# 4. Wait for GB10 UMA MemAvailable >= 72 GiB before starting nemosand.service (~69 GiB)
for i in $(seq 1 40); do
    MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    ACTIVE_STATE="$(systemctl --user show -p ActiveState --value "${SERVICE_NAME}")"
    if [[ "${ACTIVE_STATE}" == "active" || "${MEM_AVAIL_KB}" -ge "${MIN_MEM_AVAIL_KB}" ]]; then
        log "UMA MemAvailable=${MEM_AVAIL_KB} kB (ActiveState=${ACTIVE_STATE}). Ready."
        break
    fi
    log "Waiting for UMA release: MemAvailable=${MEM_AVAIL_KB} kB < ${MIN_MEM_AVAIL_KB} kB (${i}/40)..."
    sleep 1
done

# 5. Start nemosand.service once if not already active & healthy
ACTIVE_STATE="$(systemctl --user show -p ActiveState --value "${SERVICE_NAME}")"
MAIN_PID="$(systemctl --user show -p MainPID --value "${SERVICE_NAME}")"

NEED_START=1
if [[ "${ACTIVE_STATE}" == "active" && "${MAIN_PID}" -gt 0 ]]; then
    if curl -fsS --max-time 3 -o /dev/null -w '%{http_code}' "${HEALTH_URL}" | grep -q '^200$'; then
        log "${SERVICE_NAME} is already active (MainPID=${MAIN_PID}) and :18085/health is 200 OK."
        NEED_START=0
    fi
fi

if [[ "${NEED_START}" -eq 1 ]]; then
    systemctl --user reset-failed "${SERVICE_NAME}" >/dev/null 2>&1 || true
    ( exec 8>&-; systemctl --user start "${SERVICE_NAME}" )
fi

# 6. Verify single MainPID + HTTP 200 on :18085/health (up to 300s)
DEADLINE=$((SECONDS + 300))
while (( SECONDS < DEADLINE )); do
    ACTIVE_STATE="$(systemctl --user show -p ActiveState --value "${SERVICE_NAME}")"
    MAIN_PID="$(systemctl --user show -p MainPID --value "${SERVICE_NAME}")"

    if [[ "${ACTIVE_STATE}" == "failed" ]]; then
        log "ERROR: ${SERVICE_NAME} entered failed state! Retrying start once..."
        systemctl --user reset-failed "${SERVICE_NAME}" || true
        ( exec 8>&-; systemctl --user start "${SERVICE_NAME}" )
        sleep 3
        continue
    fi

    if [[ "${ACTIVE_STATE}" == "active" && "${MAIN_PID}" -gt 0 ]]; then
        HTTP_CODE="$(curl -sS --max-time 3 -o /dev/null -w '%{http_code}' "${HEALTH_URL}" 2>/dev/null || echo '000')"
        if [[ "${HTTP_CODE}" == "200" ]]; then
            BODY="$(curl -fsS --max-time 3 "${HEALTH_URL}" 2>/dev/null || true)"
            log "SUCCESS: ${SERVICE_NAME} restored & healthy (HTTP 200, MainPID=${MAIN_PID}, body=${BODY})."
            exit 0
        fi
    fi
    sleep 2
done

log "FATAL: Timed out waiting for ${SERVICE_NAME} ${HEALTH_URL} HTTP 200!"
exit 1
