#!/usr/bin/env bash
# Fail-safe DGX Spark maintenance window runner for GraftGram Phase 4.
# Preserves Phase 3 outputs untouched, mounts /ds_data read-only for calibration verification,
# and guarantees automatic restoration of nemosand.service (:18085) on exit or watchdog trigger.
set -euo pipefail

WORK_ROOT="$HOME/llm/hy4-engram-ssd"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
MAINT_LOCK="${RUNTIME_DIR}/gpu18085-maint.lock"
CIDFILE="${RUNTIME_DIR}/hy41-maint.cid"
DONE_FLAG="${RUNTIME_DIR}/hy41-maint.done"
ABORT_FLAG="${RUNTIME_DIR}/hy41-maint.aborted"
RESTORE_SCRIPT="${WORK_ROOT}/scripts/restore_nemosand.sh"
WATCHDOG_SCRIPT="${WORK_ROOT}/scripts/uma_watchdog.py"

CONTAINER_NAME="hy41-maint-offload"
DOCKER_IMAGE="vllm/vllm-openai:nightly"
SERVICE_NAME="nemosand.service"
INNER_CMD="${1:-python3 /work/scripts/phase4_fit_multilayer_adapters.py}"

log() { printf '[%s] [PHASE4-HARNESS] %s\n' "$(date -Is)" "$*" >&2; }

chmod +x "${RESTORE_SCRIPT}" "${WATCHDOG_SCRIPT}"

exec 9>"${MAINT_LOCK}"
if ! flock -n 9; then
    log "Another maintenance job holds ${MAINT_LOCK}. Exiting cleanly."
    exit 1
fi

rm -f "${DONE_FLAG}" "${ABORT_FLAG}"

PIPE_DIR="$(mktemp -d "${RUNTIME_DIR}/hy41-canary.XXXXXX")"
mkfifo "${PIPE_DIR}/canary.fifo"
exec 8<>"${PIPE_DIR}/canary.fifo"
exec 7<"${PIPE_DIR}/canary.fifo"
exec 6>"${PIPE_DIR}/canary.fifo"
exec 8>&-
rm -rf "${PIPE_DIR}"

setsid bash -c '
    exec 6>&- 9>&- </dev/null >>"$5" 2>&1
    exec python3 "$1" 7 "$2" "$3" "$4"
' _ "${WATCHDOG_SCRIPT}" "${DONE_FLAG}" "${ABORT_FLAG}" "${RESTORE_SCRIPT}" "${WORK_ROOT}/logs/uma_watchdog.log" &
WATCHDOG_PID=$!
exec 7>&-

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    log "Entering Phase 4 harness cleanup (rc=${rc})..."
    if [[ ! -f "${ABORT_FLAG}" ]]; then
        touch "${DONE_FLAG}" || true
    fi
    exec 6>&- || true
    ( exec 9>&- </dev/null >>"${WORK_ROOT}/logs/restore_nemosand.log" 2>&1; bash "${RESTORE_SCRIPT}" )
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    if [[ -f "${ABORT_FLAG}" ]]; then
        log "Job was aborted by UMA Watchdog: $(cat "${ABORT_FLAG}")"
        [[ "${rc}" -eq 0 ]] && exit 137
    fi
    exit "${rc}"
}
trap cleanup EXIT INT TERM HUP

docker rm -f -v "${CONTAINER_NAME}" >/dev/null 2>&1 || true
if [[ -f "${CIDFILE}" ]]; then
    OLD_CID="$(tr -d '[:space:]' < "${CIDFILE}" || true)"
    [[ -n "${OLD_CID}" ]] && docker rm -f -v "${OLD_CID}" >/dev/null 2>&1 || true
    rm -f "${CIDFILE}"
fi

log "Stopping ${SERVICE_NAME} for temporary GraftGram Phase 4 window..."
( exec 6>&- 9>&-; systemctl --user stop "${SERVICE_NAME}" )

for i in $(seq 1 60); do
    STATE="$(systemctl --user show -p ActiveState --value "${SERVICE_NAME}")"
    MPID="$(systemctl --user show -p MainPID --value "${SERVICE_NAME}")"
    MEM_AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    if [[ "${STATE}" == "inactive" && "${MPID}" -eq 0 && "${MEM_AVAIL_KB}" -ge $((100 * 1024 * 1024)) ]]; then
        log "${SERVICE_NAME} stopped cleanly; MemAvailable=${MEM_AVAIL_KB} kB (>=100 GiB)."
        break
    fi
    if [[ "${i}" -eq 60 ]]; then
        log "ERROR: ${SERVICE_NAME} did not release UMA to >=100 GiB (MemAvailable=${MEM_AVAIL_KB} kB). Aborting."
        exit 1
    fi
    sleep 1
done

if ! kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    log "FATAL: Watchdog (PID=${WATCHDOG_PID}) is not alive before container start! Aborting."
    exit 1
fi

log "Launching ${CONTAINER_NAME} (${INNER_CMD})..."
(
    exec 6>&- 9>&-
    exec docker run --rm \
        --name "${CONTAINER_NAME}" \
        --cidfile "${CIDFILE}" \
        --gpus all \
        --ipc=host \
        --memory-swappiness=0 \
        --init \
        --stop-timeout 5 \
        -u "$(id -u):$(id -g)" \
        -e HOME=/work/.home_cache \
        -e PYTHONDONTWRITEBYTECODE=1 \
        -e PYTHONUTF8=1 \
        -e PYTHONPATH=/work/src:/work/scripts \
        -e LD_LIBRARY_PATH=/llama_lib:/ggml_lib \
        -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False,max_split_size_mb:512" \
        -e HY4_SSD_ENABLE=1 \
        -e HY4_DETERMINISTIC_MOE=1 \
        -e VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}" \
        -e CUBLAS_WORKSPACE_CONFIG=":4096:8" \
        -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
        -e VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/work/.home_cache/fi_autotune_det \
        -e HY4_WORK_DIR=/work \
        -e HY4_REAL_MODEL_DIR=/hy4 \
        -e HY4_SSD_BUILD_DIR=/work/build \
        -e HY4_DS_ENGRAM_GGUF=/ds/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file \
        -e HY4_DS_VOCAB_GGUF=/ds/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
        -e HY4_DS_META_JSON=/ds_assets/ds41_engram_meta.json \
        -e HY4_DS_TOKEN_MAP_BIN=/ds_assets/ds41_token_map.bin \
        -e HY4_DS_DATA_DIR=/ds_data \
        -e HY4_DS_ADAPTER_DIR=/work/adapters/hy4_m4_sparse \
        -e HY4_DS_ADAPTER_REGISTRY_DIR=/work/adapters/phase4_registry \
        -e HY4_BENCH_DATA_DIR=/bench_data \
        -v "${WORK_ROOT}:/work" \
        -v "$HOME"/models/RadixArk/Hy4.1-flash-NVFP4:/hy4:ro \
        -v "$HOME"/llm/deepseek-v41-spark/models/unsloth:/ds:ro \
        -v "$HOME"/llm/deepseek-v41-spark/models/atomicchat:/ds_atomic:ro \
        -v "$HOME"/llm/nemochonk-step2/engram_graft/assets:/ds_assets:ro \
        -v "$HOME"/llm/nemochonk-step2/engram_graft/data:/ds_data:ro \
        -v "$HOME"/llm/nemochonk-step2/engram_graft/data_aaii:/bench_data:ro \
        -v "$HOME"/llm/nemochonk-step2/engram_graft/verify-8daeed4.x8PzR9xh:/llama_lib:ro \
        -v "$HOME"/llm/nemochonk-step2/src/llama.cpp/build-sm121/bin:/ggml_lib:ro \
        --entrypoint bash \
        "${DOCKER_IMAGE}" \
        -lc "${INNER_CMD}"
)
log "Phase 4 workload completed normally; cleanup trap will now restore ${SERVICE_NAME}."
