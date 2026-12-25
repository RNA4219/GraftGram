"""Non-destructive vLLM V1 runtime integration for Hy4.1 Flash NVFP4 + DS1214 Engram SSD Offload.

Supports all 6+3 experimental modes via atomic Worker RPC (`switch_engram_mode`):
  - `A0`: ZERO_ENGRAM (pure backbone baseline; preserves iHC carry flush boundaries)
  - `A` : HY_ONLY (native 4-layer BF16 SSD mmap offload, zero DS dependency)
  - `B` / `B_SHUF`: DS_ONLY (native 4-layer skipped, Layer-1 DS1214 Q8_0 SSD mmap TRUE / SHUFFLED)
  - `C` / `C_SHUF`: PARALLEL (Layer-1 Hy4[L1] || DS[L1] concurrent C++ fetch + async L11/21/31)
  - `D-1`: SERIAL_BOTH (Layer-1 Hy4[L1] -> DS[L1] strict barrier + async L11/21/31)
  - `D-2` / `D-2_SHUF`: ALTERNATE_TOKENS (saturation-credit alternation; non-selected tokens
    sliced out so `value_proj.bias` unit-RMS amplification never leaks!)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
import inspect
import json
import os
import pathlib
import time
from typing import Any

import torch
import torch.nn.functional as F

from .ds_adapter import DS1214HashMetadata, DSVocabTokenizer, Hy4DS1214Adapter, Hy4RawByteVocab
from .native_reader import HY4_NATIVE_TABLE_SPECS, NativeEngramSSDReader
from .utf8_bridge import CausalRequestBridgeState

VALID_ENGRAM_MODES = frozenset(
    {"A0", "A", "B", "B_SHUF", "C", "C_SHUF", "D-1", "D-2", "D-2_SHUF"}
)
HY_MODES = frozenset({"A", "C", "C_SHUF", "D-1", "D-2", "D-2_SHUF"})
DS_MODES = frozenset({"B", "B_SHUF", "C", "C_SHUF", "D-1", "D-2", "D-2_SHUF"})
SHUF_MODES = frozenset({"B_SHUF", "C_SHUF", "D-2_SHUF"})

EXCLUDED_ENGRAM_TABLE_NAMES = frozenset(
    {
        f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
        for l in (1, 11, 21, 31)
    }
    | {
        f"layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
        for l in (1, 11, 21, 31)
    }
)

# Exact 7-tensor DFly2.1 logit_correction allowlist present in RadixArk/Hy4.1-flash-NVFP4 Shard 28
# (upstream vLLM 82b5942db listed 'hidden_correction.' instead of 'logit_correction.').
DFLY21_LOGIT_CORRECTION_WEIGHTS = frozenset(
    {
        "model.dfly_layers.logit_correction.down_proj.weight",
        "model.dfly_layers.logit_correction.embed_norm.weight",
        "model.dfly_layers.logit_correction.gate_proj.weight",
        "model.dfly_layers.logit_correction.hidden_norm.weight",
        "model.dfly_layers.logit_correction.out_proj.weight",
        "model.dfly_layers.logit_correction.slot_scale",
        "model.dfly_layers.logit_correction.up_proj.weight",
    }
)


def read_meminfo_snapshot() -> dict[str, float]:
    info: dict[str, int] = {}
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
    mem_avail_gib = info.get("MemAvailable", 0) / (1024.0 * 1024.0)
    swap_used_mib = (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1024.0
    return {
        "mem_available_gib": round(mem_avail_gib, 4),
        "swap_used_mib": round(swap_used_mib, 2),
    }


class EngramSSDController:
    """Per-worker singleton managing SSD mmap handles, mode switching, causal request states, and telemetry."""

    def __init__(self) -> None:
        self.mode: str = os.environ.get("HY4_ENGRAM_MODE", "A").strip().upper()
        if self.mode not in VALID_ENGRAM_MODES:
            raise ValueError(f"Unknown HY4_ENGRAM_MODE: {self.mode!r}")

        self.model_dir = os.environ.get("HY4_REAL_MODEL_DIR", "").strip()
        self.so_dir = pathlib.Path(os.environ.get("HY4_SSD_BUILD_DIR", "/work/build"))
        self.ds_gguf_path = os.environ.get("HY4_DS_ENGRAM_GGUF", "").strip()
        self.ds_vocab_gguf_path = os.environ.get("HY4_DS_VOCAB_GGUF", "").strip()
        self.ds_meta_json = os.environ.get("HY4_DS_META_JSON", "").strip()
        self.ds_token_map_bin = os.environ.get("HY4_DS_TOKEN_MAP_BIN", "").strip()
        self.ds_adapter_dir = os.environ.get("HY4_DS_ADAPTER_DIR", "").strip()
        self.allow_stub_adapter = os.environ.get("HY4_ALLOW_STUB_ADAPTER", "0").strip() == "1"
        self.hot_cache_slots = int(os.environ.get("HY4_HOT_CACHE_SLOTS", "0"))
        self.use_char_parity = os.environ.get("HY4_D2_CHAR_PARITY", "1").strip() != "0"
        self.shuffle_seed = int(os.environ.get("HY4_SHUFFLE_SEED", "1337"))

        self.reader: NativeEngramSSDReader | None = None
        self.hy_vocab: Hy4RawByteVocab | None = None
        self.ds_tokenizer: DSVocabTokenizer | None = None
        self.ds_meta: DS1214HashMetadata | None = None
        self.ds_adapter: Hy4DS1214Adapter | None = None

        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="hy4-ssd-prefetch")
        self._active_futures: list[Future[Any]] = []
        self._d2h_events: dict[int, torch.cuda.Event] = {}
        self.generation_id: int = 1
        self.req_states_map: dict[str, CausalRequestBridgeState] = {}
        self.current_step_batch: list[tuple[str, int, int]] = []
        self.current_step_num_actual: int = 0
        self.is_dummy_step: bool = True
        self.verified_headers: set[int] = set()
        self._step_ctx: dict[str, Any] | None = None

        self.baseline_mem = read_meminfo_snapshot()
        self.telemetry: dict[str, Any] = self._empty_telemetry()

    def _empty_telemetry(self) -> dict[str, Any]:
        return {
            "mode": getattr(self, "mode", "A"),
            "generation_id": getattr(self, "generation_id", 1),
            "steps": 0,
            "hy_selected_positions": 0,
            "hy_total_lookups": 0,
            "hy_unique_rows": 0,
            "hy_cache_hits": 0,
            "hy_residual_updates": 0,
            "hy_read_bytes": 0,
            "hy_l1_elapsed_us_sum": 0.0,
            "ds_selected_positions": 0,
            "ds_incomplete_utf8_withheld": 0,
            "ds_live_tokens": 0,
            "ds_total_lookups": 0,
            "ds_unique_rows": 0,
            "ds_cache_hits": 0,
            "ds_gate_passed_tokens": 0,
            "ds_residual_updates": 0,
            "ds_read_bytes": 0,
            "ds_l1_elapsed_us_sum": 0.0,
            "dual_l1_records": [],
            "min_mem_available_gib": 999.0,
            "max_swap_delta_mib": 0.0,
            "last_switch_ms": 0.0,
        }

    def sync_stream(self, device: torch.device) -> None:
        """Explicitly fence current CUDA stream before host/UMA reads (GB10 coherency guard)."""
        if device.type != "cuda":
            return
        idx = device.index if device.index is not None else torch.cuda.current_device()
        ev = self._d2h_events.get(idx)
        if ev is None:
            ev = torch.cuda.Event(enable_timing=False)
            self._d2h_events[idx] = ev
        stream = torch.cuda.current_stream(device)
        ev.record(stream)
        ev.synchronize()

    def drain_pending_futures(self) -> None:
        """Wait for any in-flight ThreadPoolExecutor SSD prefetch tasks before touching C++ tables."""
        if self._active_futures:
            wait_futures(self._active_futures)
            for fut in self._active_futures:
                try:
                    fut.result()
                except Exception:
                    pass
            self._active_futures.clear()
        self._step_ctx = None

    def record_memory_sample(self) -> None:
        snap = read_meminfo_snapshot()
        if snap["mem_available_gib"] > 0:
            self.telemetry["min_mem_available_gib"] = min(
                self.telemetry["min_mem_available_gib"], snap["mem_available_gib"]
            )
        swap_delta = max(0.0, snap["swap_used_mib"] - self.baseline_mem["swap_used_mib"])
        self.telemetry["max_swap_delta_mib"] = max(self.telemetry["max_swap_delta_mib"], round(swap_delta, 2))

    def ensure_reader(self) -> NativeEngramSSDReader:
        if self.reader is None:
            self.reader = NativeEngramSSDReader(self.so_dir / "libhy4_ssd_reader.so")
        return self.reader

    def verify_and_prepare_for_model(self, model_path: str, local_layer_ids_1based: list[int], device: torch.device) -> None:
        mdir = pathlib.Path(self.model_dir or model_path)
        self.model_dir = str(mdir)
        if self.hy_vocab is None:
            self.hy_vocab = Hy4RawByteVocab(mdir / "tokenizer.json")

        # Always verify Safetensors headers for declared native Engram layers (even in Mode B/A0!)
        spec_by_layer0 = {l0: (slot, fname, rows, off) for slot, (l0, fname, rows, off) in enumerate(HY4_NATIVE_TABLE_SPECS)}
        for lid1 in local_layer_ids_1based:
            l0 = lid1 - 1
            if l0 not in spec_by_layer0:
                continue
            _, fname, exp_rows, exp_off = spec_by_layer0[l0]
            fpath = mdir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing native Engram shard {fpath}")
            with fpath.open("rb") as f:
                hdr_len = int.from_bytes(f.read(8), "little")
                if 8 + hdr_len != exp_off:
                    raise ValueError(f"Unexpected header offset in {fpath}: {8 + hdr_len} != {exp_off}")
                hdr = json.loads(f.read(hdr_len))
            key = f"model.layers.{l0}.engram_layer.multi_head_embedding.embedding.weight"
            tinfo = hdr.get(key)
            if not isinstance(tinfo, dict) or tinfo.get("dtype") != "BF16" or tinfo.get("shape") != [exp_rows, 96]:
                raise ValueError(f"Invalid Engram shard header in {fpath}: {tinfo}")
            if exp_off + exp_rows * 192 != fpath.stat().st_size:
                raise ValueError(f"Truncated or oversized Engram shard {fpath}")
            self.verified_headers.add(l0)

        self._apply_mode_resources(self.mode, device=device, alpha_override=None, drop_page_cache=False)

    def _apply_mode_resources(
        self,
        new_mode: str,
        *,
        device: torch.device,
        alpha_override: float | None,
        drop_page_cache: bool,
    ) -> float:
        if new_mode not in VALID_ENGRAM_MODES:
            raise ValueError(f"Unknown engram_mode: {new_mode!r}")
        t0 = time.perf_counter()
        self.drain_pending_futures()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        reader = self.ensure_reader()
        needs_hy = new_mode in HY_MODES
        needs_ds = new_mode in DS_MODES

        # Validate DS prerequisites fail-closed BEFORE mutating current mode!
        if needs_ds:
            if not self.ds_gguf_path or not os.path.isfile(self.ds_gguf_path):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_ENGRAM_GGUF, got {self.ds_gguf_path!r}")
            if not self.ds_vocab_gguf_path or not os.path.isfile(self.ds_vocab_gguf_path):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_VOCAB_GGUF, got {self.ds_vocab_gguf_path!r}")
            if not self.ds_meta_json or not os.path.isfile(self.ds_meta_json):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_META_JSON, got {self.ds_meta_json!r}")
            if not self.ds_token_map_bin or not os.path.isfile(self.ds_token_map_bin):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_TOKEN_MAP_BIN, got {self.ds_token_map_bin!r}")
            if not self.ds_adapter_dir and not self.allow_stub_adapter:
                raise FileNotFoundError(
                    f"Mode {new_mode} requires verified HY4_DS_ADAPTER_DIR (stub disabled)"
                )

        # Release unused mappings & clear all request/cache states
        self.req_states_map.clear()
        self.current_step_batch.clear()
        self.generation_id += 1

        if not needs_hy and any(reader.hy_opened):
            reader.close_hy4_tables(drop_page_cache=True)
        if not needs_ds:
            if reader.ds_opened:
                reader.close_ds_table(drop_page_cache=True)
            self.ds_adapter = None

        if needs_hy:
            if not all(reader.hy_opened):
                # Open only verified layers (supports 3-layer smoke test as well as 42-layer full run!)
                mdir = pathlib.Path(self.model_dir)
                for slot_idx, (l0, fname, exp_rows, exp_off) in enumerate(HY4_NATIVE_TABLE_SPECS):
                    if l0 in self.verified_headers and not reader.hy_opened[slot_idx]:
                        rc = reader._lib.hy4_open_bf16_table(
                            slot_idx,
                            str(mdir / fname).encode("utf-8"),
                            int(exp_rows),
                            int(exp_off),
                            int(self.hot_cache_slots),
                        )
                        if rc != 0:
                            raise RuntimeError(f"hy4_open_bf16_table slot={slot_idx} failed rc={rc}")
                        reader.hy_opened[slot_idx] = True

        if needs_ds:
            if self.ds_meta is None:
                self.ds_meta = DS1214HashMetadata.load(self.ds_meta_json, self.ds_token_map_bin)
            if self.ds_tokenizer is None:
                self.ds_tokenizer = DSVocabTokenizer(
                    self.so_dir / "libds_vocab_bridge.so", self.ds_vocab_gguf_path
                )
            if not reader.ds_opened:
                reader.open_ds_table(
                    self.ds_gguf_path,
                    head_offsets=self.ds_meta.head_offsets,
                    head_primes=self.ds_meta.head_primes,
                    hot_cache_slots=self.hot_cache_slots,
                )
            if self.ds_adapter_dir and os.path.isdir(self.ds_adapter_dir):
                self.ds_adapter = Hy4DS1214Adapter.from_dir(
                    self.ds_adapter_dir, device=device, alpha_override=alpha_override
                )
            elif self.allow_stub_adapter:
                eff_alpha = 0.05 if alpha_override is None else float(alpha_override)
                self.ds_adapter = Hy4DS1214Adapter.create_deterministic_test_stub(
                    device=device, alpha=eff_alpha
                )

        if drop_page_cache:
            reader.drop_all_page_caches()

        self.mode = new_mode
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.telemetry = self._empty_telemetry()
        self.telemetry["last_switch_ms"] = elapsed_ms
        self.baseline_mem = read_meminfo_snapshot()
        self.record_memory_sample()
        return elapsed_ms


_CONTROLLER: EngramSSDController | None = None


def get_controller() -> EngramSSDController:
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = EngramSSDController()
    return _CONTROLLER


def _install_deterministic_sm121_moe_wrapper() -> None:
    """Disable non-associative CTA atomicAdd (`use_fused_finalize=True`) in FlashInfer CUTLASS NVFP4 MoE."""
    if os.environ.get("HY4_DETERMINISTIC_MOE", "1").strip() == "0":
        return
    os.environ.setdefault("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "/work/.home_cache/fi_autotune_det")

    def _wrap_fn(orig_fn: Any) -> Any:
        if getattr(orig_fn, "_hy4_det_wrapped", False):
            return orig_fn
        sig = inspect.signature(orig_fn)
        accepts = "use_fused_finalize" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not accepts:
            return orig_fn

        def _det_wrapper(*args: Any, **kwargs: Any) -> Any:
            if os.environ.get("HY4_DETERMINISTIC_MOE", "1").strip() != "0":
                kwargs["use_fused_finalize"] = False
            return orig_fn(*args, **kwargs)

        _det_wrapper._hy4_det_wrapped = True  # type: ignore[attr-defined]
        return _det_wrapper

    for mod_name, attr_name in (
        ("vllm.utils.flashinfer", "flashinfer_cutlass_fused_moe"),
        ("vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe", "flashinfer_cutlass_fused_moe"),
        ("flashinfer.fused_moe", "cutlass_fused_moe"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            fn = getattr(mod, attr_name, None)
            if callable(fn):
                setattr(mod, attr_name, _wrap_fn(fn))
        except Exception:
            continue


def _install_uma_per_shard_safetensors_eviction() -> None:
    """Evict each ~3.9 GiB safetensors shard from GB10 UMA OS page cache immediately after loading it.

    UMA page-cache detachment fix:
      - `safe_open(st_file, framework="pt")` shares a single `Arc<Mmap>` across all yielded tensors, and
        outer generator frames (`WeightsMapper.apply`, `AutoWeightsLoader._groupby_prefix`) hold the
        last yielded tensor across `next()` into the next shard. Without `.clone()`, the 3.9 GiB VMA
        remains mapped in `/proc/self/maps` when `with safe_open` exits, turning `POSIX_FADV_DONTNEED`
        into a kernel no-op and accumulating 35+ GiB of page cache by shard 9/24 (`kswapd` swap push).
      - Yielding `f.get_tensor(name).clone()` detaches every tensor from `safe_open`'s `Arc<Mmap>` so
        `VMA_ALIVE == False` upon exiting `with safe_open`, and `torch.cuda.synchronize()` +
        `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` reclaims 100% of each shard immediately.
    """
    from safetensors import safe_open
    from vllm.model_executor.model_loader import default_loader, weight_utils

    if getattr(weight_utils.safetensors_weights_iterator, "_hy4_uma_wrapped", False):
        return

    _posix_dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    _o_cloexec = getattr(os, "O_CLOEXEC", 0)
    _sort_key = getattr(weight_utils, "_natural_sort_key", None)

    def _uma_per_shard_safetensors_weights_iterator(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool,
        safetensors_load_strategy: str | None = None,
        local_expert_ids: set[int] | None = None,
        *,
        safetensors_prefetch_num_threads: int = 1,
        safetensors_prefetch_block_size: int = 16 * 1024 * 1024,
        shuffle_safetensors_files: bool = False,
    ) -> Any:
        del use_tqdm_on_load, safetensors_prefetch_num_threads, safetensors_prefetch_block_size
        if safetensors_load_strategy not in (None, "lazy"):
            raise ValueError(
                f"GB10 UMA per-shard eviction requires lazy safetensors loading, got {safetensors_load_strategy!r}"
            )
        if shuffle_safetensors_files:
            raise ValueError("shuffle_safetensors_files=True is forbidden under audited deterministic UMA loading")

        sorted_files = sorted(hf_weights_files, key=_sort_key) if _sort_key is not None else sorted(hf_weights_files)
        n_files = len(sorted_files)
        for idx_f, st_file in enumerate(sorted_files, start=1):
            t_sh0 = time.perf_counter()
            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():
                    if weight_utils.should_skip_weight(name, local_expert_ids):
                        continue
                    if name in EXCLUDED_ENGRAM_TABLE_NAMES:
                        continue
                    param = f.get_tensor(name).clone()
                    yield name, param
                    param = None
            del f
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if hasattr(os, "posix_fadvise"):
                fd = os.open(st_file, os.O_RDONLY | _o_cloexec)
                try:
                    os.posix_fadvise(fd, 0, 0, _posix_dontneed)
                finally:
                    os.close(fd)
            snap = read_meminfo_snapshot()
            print(
                f"[UMA-ShardLoader {idx_f:2d}/{n_files}] Loaded & evicted {os.path.basename(st_file)} "
                f"in {time.perf_counter()-t_sh0:.2f}s | MemAvailable={snap['mem_available_gib']:.2f}GiB "
                f"SwapUsed={snap['swap_used_mib']:.1f}MiB",
                flush=True,
            )

    _uma_per_shard_safetensors_weights_iterator._hy4_uma_wrapped = True  # type: ignore[attr-defined]
    weight_utils.safetensors_weights_iterator = _uma_per_shard_safetensors_weights_iterator
    default_loader.safetensors_weights_iterator = _uma_per_shard_safetensors_weights_iterator


def install() -> None:
    """Install non-destructive SSD mmap offload & 6+3 mode hooks into vLLM `hy_v4_flash`."""
    if getattr(install, "_installed", False):
        return

    _install_deterministic_sm121_moe_wrapper()
    _install_uma_per_shard_safetensors_eviction()

    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )
    try:
        from vllm.config import CUDAGraphMode
    except ImportError:
        from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.models.hy_v4.common.mrope import set_token_rope
    from vllm.models.hy_v4_flash.common import engram as hy_engram
    from vllm.models.hy_v4_flash.common import engram_ops as hy_ops
    from vllm.models.hy_v4_flash.common import model as hy_common_model
    from vllm.models.hy_v4_flash.common import vl_model as hy_vl_model
    from vllm.models.hy_v4_flash.nvidia import model as hy_nv_model
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu_worker import Worker as GpuWorker

    # 1. Unused checkpoint weight filter + release_weight_page_cache enforcement
    _orig_vl_is_unused = getattr(
        hy_vl_model.HYV4FlashVLForConditionalGeneration, "is_unused_checkpoint_weight", None
    )
    _orig_lm_is_unused = getattr(
        hy_nv_model.HYV4FlashForCausalLM, "is_unused_checkpoint_weight", None
    )

    def _make_is_unused(orig_fn: Any) -> Any:
        def _is_unused_checkpoint_weight(self: Any, weight_name: str) -> bool:
            if any(weight_name == n or weight_name.endswith("." + n) for n in EXCLUDED_ENGRAM_TABLE_NAMES):
                return True
            if weight_name.startswith(
                (
                    "model.dfly_layers.",
                    "model.mtp_layers.",
                    "dfly_layers.",
                    "mtp_layers.",
                    "language_model.model.dfly_layers.",
                    "language_model.model.mtp_layers.",
                )
            ):
                return True
            if orig_fn is not None and orig_fn(self, weight_name):
                return True
            return False

        return _is_unused_checkpoint_weight

    hy_vl_model.HYV4FlashVLForConditionalGeneration.is_unused_checkpoint_weight = _make_is_unused(
        _orig_vl_is_unused
    )
    hy_nv_model.HYV4FlashForCausalLM.is_unused_checkpoint_weight = _make_is_unused(
        _orig_lm_is_unused
    )

    _orig_init_weight_loading = hy_common_model.HYV4FlashForCausalLMMixin.init_weight_loading
    _orig_target_weights = hy_common_model.HYV4FlashForCausalLMMixin._target_weights

    def _ssd_init_weight_loading(self: Any, vllm_config: Any) -> None:
        vllm_config.load_config.release_weight_page_cache = True
        _orig_init_weight_loading(self, vllm_config)

    def _ssd_target_weights(self: Any, weights: Any) -> Any:
        dfly_count = int(getattr(self.config, "dfly_num_hidden_layers", 0) or 0)

        def _pre_filtered() -> Any:
            for name, value in weights:
                if (
                    dfly_count > 0
                    and name in DFLY21_LOGIT_CORRECTION_WEIGHTS
                ) or (name in EXCLUDED_ENGRAM_TABLE_NAMES):
                    if name in self._seen_weights:
                        raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
                    self._seen_weights.add(name)
                    continue
                yield name, value

        yield from _orig_target_weights(self, _pre_filtered())

    hy_common_model.HYV4FlashForCausalLMMixin.init_weight_loading = _ssd_init_weight_loading
    hy_common_model.HYV4FlashForCausalLMMixin._target_weights = _ssd_target_weights

    # 2. Prevent 118.02 GiB Parameter allocation in FlashEmbedding (real, dummy, and profile_run!)
    def _ssd_flash_embedding_init(self: Any, sizes: list[int], dim: int, dtype: Any, cpu_offload: bool) -> None:
        torch.nn.Module.__init__(self)
        self.tp_size = hy_engram.get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = hy_engram.head_range(
            sizes, self.tp_size, hy_engram.get_tensor_model_parallel_rank()
        )
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.n_hash_cols = len(sizes)
        self.dim = dim
        self.cpu_offload = False
        self.fp8 = False
        self.embedding = torch.nn.Module()
        self._uva_weight = None
        self._uva_scale = None

    hy_engram.FlashEmbedding.__init__ = _ssd_flash_embedding_init

    # Reserve max_num_batched_tokens temporary buffer on FlashEngram so profile_run accounts for peak RAM
    _orig_flash_engram_init = hy_engram.FlashEngram.__init__

    def _ssd_flash_engram_init(
        self: Any,
        vllm_config: Any,
        layout: Any,
        layer_id: int,
        prefix: str,
        prefetch_stream: torch.cuda.Stream | None = None,
    ) -> None:
        _orig_flash_engram_init(self, vllm_config, layout, layer_id, prefix, prefetch_stream=None)
        max_toks = int(vllm_config.scheduler_config.max_num_batched_tokens)
        ws = torch.empty(
            (max_toks * 16, layout.head_dim),
            dtype=vllm_config.model_config.dtype,
            device=vllm_config.device_config.device,
        )
        self.register_buffer("_ssd_workspace_reservation", ws, persistent=False)

    hy_engram.FlashEngram.__init__ = _ssd_flash_engram_init

    # 3. Audited verify_loaded_parts: checks Safetensors shard headers instead of full-table Parameter
    def _ssd_verify_loaded_parts(self: Any) -> None:
        ctrl = get_controller()
        dev = next(self.parameters()).device
        ctrl.verify_and_prepare_for_model(
            os.environ.get("HY4_REAL_MODEL_DIR", ""),
            list(self.local_engram_layer_ids),
            device=dev,
        )
        for layer_id in self.local_engram_layer_ids:
            prefix = f"layers.{layer_id - 1}.engram_layer."
            required = {prefix + "lookup_table"}
            missing = required - self.loaded_parts.keys()
            if missing:
                raise ValueError(f"Missing Engram checkpoint weights: {sorted(missing)}")
            if (layer_id - 1) not in ctrl.verified_headers:
                raise ValueError(f"Unverified Engram SSD shard header for layer {layer_id - 1}")

        for name, parts in self.loaded_parts.items():
            if None in parts:
                continue
            module_name, _, leaf = name.rpartition(".")
            module = self.get_submodule(module_name)
            if leaf.startswith(("w13_", "w2_")):
                expert_map = module.expert_map_manager.expert_map
                local_ids = (
                    range(self.config.num_experts)
                    if expert_map is None
                    else (expert_map >= 0).nonzero().flatten().tolist()
                )
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                expected = {(i, s) for i in local_ids for s in shards}
            elif hasattr(module, "output_sizes"):
                expected = set(range(len(module.output_sizes)))
            else:
                expected = set(range(getattr(module, leaf).shape[0]))
            per_tensor = leaf.endswith(("_input_scale", "_weight_scale_2"))
            if (
                leaf.startswith(("w13_", "w2_"))
                and leaf.endswith("_input_scale")
                and getattr(module.quant_method, "use_global_sf", False)
            ):
                expected = {
                    (i, s)
                    for i in range(module.expert_map_manager.global_num_experts)
                    for s in shards
                }
            if not (expected <= parts if per_tensor else parts == expected):
                raise ValueError(f"Incomplete Flash checkpoint shards: {name}")

    hy_common_model.HYV4FlashModelMixin.verify_loaded_parts = _ssd_verify_loaded_parts

    # 4. HYV4FlashSSDModelState: tracks request lifecycle & batch slice boundaries across V1/V2 steps.
    #    Note (CUDA Graph compatibility): preserve super().get_additional_cg_support() (ALWAYS) so vLLM V1
    #    activates Breakable Piecewise CUDA Graphs (`cudagraph_mode="PIECEWISE"`) rather than degrading to NONE!
    class HYV4FlashSSDModelState(DeepseekV41ModelState):
        def add_request(self, req_index: int, new_req_data: Any) -> None:
            super().add_request(req_index, new_req_data)
            rid = str(new_req_data.req_id)
            if rid.startswith("_dummy_"):
                return
            ctrl = get_controller()
            prompt_tids = list(getattr(new_req_data, "prompt_token_ids", None) or [])
            ctrl.req_states_map[rid] = CausalRequestBridgeState(
                req_id=rid,
                generation_id=ctrl.generation_id,
                prompt_token_ids=prompt_tids,
            )

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            get_controller().req_states_map.pop(str(req_id), None)

        def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
            out = super().prepare_inputs(input_batch, req_states)
            ctrl = get_controller()
            num_reqs = int(input_batch.num_reqs)
            qsl = input_batch.query_start_loc_np[: num_reqs + 1]
            req_ids = input_batch.req_ids[:num_reqs]
            if num_reqs == 0 or all(str(rid).startswith("_dummy_") for rid in req_ids):
                ctrl.current_step_batch = []
                ctrl.current_step_num_actual = 0
                ctrl.is_dummy_step = True
                return out
            slices: list[tuple[str, int, int]] = []
            for r in range(num_reqs):
                s = int(qsl[r])
                e = int(qsl[r + 1])
                slices.append((str(req_ids[r]), s, e))
            ctrl.current_step_batch = slices
            ctrl.current_step_num_actual = int(qsl[num_reqs]) if num_reqs > 0 else 0
            ctrl.is_dummy_step = False
            return out

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
            ctrl = get_controller()
            ctrl.current_step_batch = []
            ctrl.current_step_num_actual = 0
            ctrl.is_dummy_step = True
            return super().prepare_dummy_inputs(num_reqs, num_tokens)

    hy_common_model.HYV4FlashForCausalLMMixin.get_model_state_cls = staticmethod(lambda: HYV4FlashSSDModelState)
    hy_vl_model.HYV4FlashVLForConditionalGeneration.get_model_state_cls = staticmethod(
        lambda: HYV4FlashSSDModelState
    )

    # 5. Safe in-place SSD Engram layer helper (never executes F.linear/gated_update on non-selected tokens or U==0!)
    def _apply_ssd_hy_engram_inplace(
        engram_layer: Any,
        h_pre: torch.Tensor,                # [T, 4, 3072] (read-only query reference)
        h_out: torch.Tensor,                # [T, 4, 3072] (caller-owned output buffer, initially == h_pre)
        uniq_bf16_cpu: torch.Tensor,        # [U, 96]
        local_ids_sel_cpu: torch.Tensor,    # [T_sel, 16]
        sel_indices_gpu: torch.Tensor | None,  # [T_sel] or None (= all [0..T_actual-1])
        t_actual: int,
    ) -> int:
        u = int(uniq_bf16_cpu.shape[0])
        if u == 0 or t_actual == 0:
            return 0
        if sel_indices_gpu is not None:
            if sel_indices_gpu.numel() == 0:
                return 0
            h_in = h_pre.index_select(0, sel_indices_gpu)
        else:
            h_in = h_pre[:t_actual]

        dev = h_in.device
        local = engram_layer.multi_head_embedding
        temp_table = uniq_bf16_cpu.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
        local_ids_gpu = local_ids_sel_cpu.to(device=dev, dtype=torch.int32, non_blocking=True)

        x = hy_ops.lookup_norm(
            temp_table,
            None,
            local_ids_gpu[:, local.head_start : local.head_end].contiguous(),
            0,
            u,
            engram_layer.lookup_norm_weight,
            h_in.dtype,
        )
        proj = F.linear(x, engram_layer.proj_weight.flatten(0, 1), engram_layer.proj_bias.flatten())
        if local.tp_size > 1:
            proj = tensor_model_parallel_all_reduce(proj)
        updated = hy_ops.gated_update(
            h_in,
            proj,
            local_ids_gpu,
            engram_layer.key_norm_weight,
            engram_layer.query_norm_weight,
            engram_layer.unified_pre_gamma,
            engram_layer.hc_scale_weight,
        )
        live_updates = int((local_ids_sel_cpu.max(dim=-1).values >= 0).sum().item())

        if sel_indices_gpu is not None:
            h_out.index_copy_(0, sel_indices_gpu, updated)
        else:
            h_out[:t_actual].copy_(updated)
        return live_updates

    # 6. Breakable-CUDAGraph-safe SSD dispatch + per-layer in-place update hooks
    slot_by_layer0 = {l0: slot for slot, (l0, _, _, _) in enumerate(HY4_NATIVE_TABLE_SPECS)}

    @eager_break_during_capture
    def _ssd_dispatch_step(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hashes: torch.Tensor,
    ) -> None:
        ctrl = get_controller()
        fwd_ctx = get_forward_context()
        if getattr(fwd_ctx, "cudagraph_runtime_mode", None) == CUDAGraphMode.FULL:
            raise RuntimeError(
                "CUDAGraphMode.FULL is incompatible with host-driven SSD mmap Engram offload! "
                "Use compilation_config={'cudagraph_mode': 'PIECEWISE', 'use_breakable_cudagraph': True} or enforce_eager=True."
            )
        if (
            BreakableCUDAGraphCapture.is_active()
            or ctrl.is_dummy_step
            or fwd_ctx.attn_metadata is None
        ):
            ctrl._step_ctx = None
            return

        total_t = input_ids.numel()
        t_actual = ctrl.current_step_num_actual if ctrl.current_step_num_actual > 0 else total_t
        t_actual = min(t_actual, total_t)
        if t_actual <= 0:
            ctrl._step_ctx = None
            return

        ctrl.drain_pending_futures()
        ctrl.telemetry["steps"] += 1
        ctrl.record_memory_sample()
        mode = ctrl.mode
        needs_hy = mode in HY_MODES
        needs_ds = mode in DS_MODES
        is_d2 = mode in {"D-2", "D-2_SHUF"}
        is_shuf = mode in SHUF_MODES
        reader = ctrl.ensure_reader()

        hash_indices = {
            layer_id - 1: index
            for index, layer_id in enumerate(self.config.engram_layer_ids)
            if self.start_layer <= layer_id - 1 < self.end_layer
        }

        if needs_hy or needs_ds or is_d2:
            ctrl.sync_stream(input_ids.device)

        hashes_cpu = hashes[:, :t_actual, :].to("cpu") if (needs_hy or is_d2) else None
        ids_cpu = input_ids[:t_actual].to("cpu").tolist() if (needs_ds or is_d2) else []
        if needs_ds or is_d2:
            pos_1d = positions[0] if positions.ndim == 2 else positions.reshape(-1)
            pos_cpu = pos_1d[:t_actual].to("cpu").tolist()
        else:
            pos_cpu = []

        hy_sel_list: list[int] = []
        ds_sel_list: list[int] = []
        ds_rids_all: list[list[int]] = []
        ds_live_all: list[bool] = []

        if needs_ds or is_d2:
            assert ctrl.hy_vocab is not None
            donor_enc = ctrl.ds_tokenizer.encode_utf8 if ctrl.ds_tokenizer is not None else (lambda _: [])
            slices = ctrl.current_step_batch or [("__default__", 0, t_actual)]
            for req_id, s_idx, e_idx in slices:
                st = ctrl.req_states_map.get(req_id)
                if st is None or st.generation_id != ctrl.generation_id:
                    st = CausalRequestBridgeState(req_id=req_id, generation_id=ctrl.generation_id)
                    ctrl.req_states_map[req_id] = st
                e_clamped = min(e_idx, t_actual)
                for pos_i in range(s_idx, e_clamped):
                    w_before = st.incomplete_utf8_withheld
                    hy_s, ds_s, dead, donor_ids = st.step_at_position(
                        int(pos_cpu[pos_i]),
                        int(ids_cpu[pos_i]),
                        decode_piece=ctrl.hy_vocab.decode_piece,
                        is_control=ctrl.hy_vocab.is_control,
                        donor_encode_utf8=donor_enc,
                        need_donor_in_all_positions=(not is_d2),
                        use_char_completion_parity=ctrl.use_char_parity,
                    )
                    if st.incomplete_utf8_withheld > w_before:
                        ctrl.telemetry["ds_incomplete_utf8_withheld"] += 1
                    if is_d2:
                        if hy_s:
                            hy_sel_list.append(pos_i)
                        if ds_s:
                            ds_sel_list.append(pos_i)
                    if needs_ds:
                        assert ctrl.ds_meta is not None
                        if dead or (is_d2 and not ds_s):
                            ds_rids_all.append([-1] * 24)
                            ds_live_all.append(False)
                        else:
                            r24 = ctrl.ds_meta.row_ids_from_donor_tokens(donor_ids, dead=False)
                            live = any(x >= 0 for x in r24)
                            ds_rids_all.append(r24)
                            ds_live_all.append(live)

        hy_sel_gpu: torch.Tensor | None = None
        ds_sel_gpu: torch.Tensor | None = None
        if is_d2:
            hy_sel_cpu = torch.tensor(hy_sel_list, dtype=torch.int64)
            ds_sel_cpu = torch.tensor(ds_sel_list, dtype=torch.int64)
            hy_sel_gpu = hy_sel_cpu.to(device=input_ids.device, non_blocking=True)
            ds_sel_gpu = ds_sel_cpu.to(device=input_ids.device, non_blocking=True)
            ctrl.telemetry["hy_selected_positions"] += len(hy_sel_list)
            ctrl.telemetry["ds_selected_positions"] += len(ds_sel_list)
        else:
            if needs_hy:
                ctrl.telemetry["hy_selected_positions"] += t_actual
            if needs_ds:
                ctrl.telemetry["ds_selected_positions"] += t_actual

        hy_futures: dict[int, Future[Any]] = {}
        hy_ready: dict[int, tuple[torch.Tensor, torch.Tensor, dict[str, Any]]] = {}
        ds_rows_f32: torch.Tensor | None = None
        ds_live_mask_cpu: torch.Tensor | None = None

        def _hy_hashes_for_hidx(hidx: int) -> torch.Tensor:
            assert hashes_cpu is not None
            h_slice = hashes_cpu[hidx]
            if is_d2:
                if len(hy_sel_list) == 0:
                    return torch.empty((0, h_slice.shape[1]), dtype=torch.int32)
                return h_slice[hy_sel_cpu].contiguous()
            return h_slice.contiguous()

        if mode in {"C", "C_SHUF", "D-1"} and 1 in hash_indices:
            # Submit L11, L21, L31 background prefetches BEFORE synchronous L1 dual fetch so all 4 layers overlap!
            for l0, hidx in sorted(hash_indices.items()):
                if l0 == 1:
                    continue
                slot_i = slot_by_layer0[l0]
                h_in = _hy_hashes_for_hidx(hidx)
                fut = ctrl.pool.submit(reader.fetch_hy4_slot, slot_i, h_in)
                hy_futures[l0] = fut
                ctrl._active_futures.append(fut)
            hidx_l1 = hash_indices[1]
            hy_l1_in = _hy_hashes_for_hidx(hidx_l1)
            ds_rids_t = (
                torch.tensor(ds_rids_all, dtype=torch.int64)
                if t_actual > 0
                else torch.empty((0, 24), dtype=torch.int64)
            )
            ds_live_mask_cpu = torch.tensor(ds_live_all, dtype=torch.bool)
            u_l1, lid_l1, ds_rows_f32, m_hy1, m_ds1 = reader.fetch_layer1_dual(
                serial=(mode == "D-1"),
                hy_l1_hashes_i32=hy_l1_in,
                ds_row_ids_i64=ds_rids_t,
                ds_shuffled=is_shuf,
                ds_shuffle_seed=ctrl.shuffle_seed,
            )
            hy_ready[1] = (u_l1, lid_l1, m_hy1)
            ctrl.telemetry["hy_l1_elapsed_us_sum"] += m_hy1["elapsed_us"]
            ctrl.telemetry["ds_l1_elapsed_us_sum"] += m_ds1["elapsed_us"]
            ctrl.telemetry["ds_total_lookups"] += m_ds1["total_lookups"]
            ctrl.telemetry["ds_unique_rows"] += m_ds1["unique_rows"]
            ctrl.telemetry["ds_cache_hits"] += m_ds1["cache_hits"]
            ctrl.telemetry["ds_read_bytes"] += m_ds1["proc_read_bytes_delta"]
            if len(ctrl.telemetry["dual_l1_records"]) < 64:
                ctrl.telemetry["dual_l1_records"].append(
                    {
                        "mode": mode,
                        "hy_start_ns": m_hy1["start_ns"],
                        "hy_end_ns": m_hy1["end_ns"],
                        "ds_start_ns": m_ds1["start_ns"],
                        "ds_end_ns": m_ds1["end_ns"],
                    }
                )
        else:
            if needs_hy:
                for l0, hidx in sorted(hash_indices.items()):
                    slot_i = slot_by_layer0[l0]
                    h_in = _hy_hashes_for_hidx(hidx)
                    if l0 == 1:
                        hy_ready[l0] = reader.fetch_hy4_slot(slot_i, h_in)
                        ctrl.telemetry["hy_l1_elapsed_us_sum"] += hy_ready[l0][2]["elapsed_us"]
                    else:
                        fut = ctrl.pool.submit(reader.fetch_hy4_slot, slot_i, h_in)
                        hy_futures[l0] = fut
                        ctrl._active_futures.append(fut)
            if needs_ds:
                if is_d2:
                    ds_sel_rids = [ds_rids_all[i] for i in ds_sel_list]
                    ds_sel_live = [ds_live_all[i] for i in ds_sel_list]
                    ds_rids_t = (
                        torch.tensor(ds_sel_rids, dtype=torch.int64)
                        if ds_sel_rids
                        else torch.empty((0, 24), dtype=torch.int64)
                    )
                    ds_live_mask_cpu = torch.tensor(ds_sel_live, dtype=torch.bool)
                else:
                    ds_rids_t = (
                        torch.tensor(ds_rids_all, dtype=torch.int64)
                        if t_actual > 0
                        else torch.empty((0, 24), dtype=torch.int64)
                    )
                    ds_live_mask_cpu = torch.tensor(ds_live_all, dtype=torch.bool)
                ds_rows_f32, m_ds = reader.fetch_ds_dequant(
                    ds_rids_t,
                    shuffled=is_shuf,
                    shuffle_seed=ctrl.shuffle_seed,
                )
                ctrl.telemetry["ds_l1_elapsed_us_sum"] += m_ds["elapsed_us"]
                ctrl.telemetry["ds_total_lookups"] += m_ds["total_lookups"]
                ctrl.telemetry["ds_unique_rows"] += m_ds["unique_rows"]
                ctrl.telemetry["ds_cache_hits"] += m_ds["cache_hits"]
                ctrl.telemetry["ds_read_bytes"] += m_ds["proc_read_bytes_delta"]

        last_engram_l0 = max(hash_indices.keys()) if hash_indices else -1
        ctrl._step_ctx = {
            "mode": mode,
            "t_actual": t_actual,
            "needs_hy": needs_hy,
            "needs_ds": needs_ds,
            "is_d2": is_d2,
            "hy_sel_gpu": hy_sel_gpu,
            "ds_sel_gpu": ds_sel_gpu,
            "hy_ready": hy_ready,
            "hy_futures": hy_futures,
            "ds_rows_f32": ds_rows_f32,
            "ds_live_mask_cpu": ds_live_mask_cpu,
            "last_engram_l0": last_engram_l0,
        }

    @eager_break_during_capture
    def _ssd_apply_layer_engram_inplace(
        self: Any,
        index: int,
        h_pre: torch.Tensor,
        h_out: torch.Tensor,
    ) -> None:
        ctrl = get_controller()
        if BreakableCUDAGraphCapture.is_active():
            return
        ctx = ctrl._step_ctx
        if ctx is None:
            return

        t_actual: int = ctx["t_actual"]
        is_d2: bool = ctx["is_d2"]

        if ctx["needs_hy"]:
            hy_ready = ctx["hy_ready"]
            hy_futures = ctx["hy_futures"]
            u_buf, lid_buf, m_hy = (
                hy_ready[index] if index in hy_ready else hy_futures[index].result()
            )
            ctrl.telemetry["hy_total_lookups"] += m_hy["total_lookups"]
            ctrl.telemetry["hy_unique_rows"] += m_hy["unique_rows"]
            ctrl.telemetry["hy_cache_hits"] += m_hy["cache_hits"]
            ctrl.telemetry["hy_read_bytes"] += m_hy["proc_read_bytes_delta"]
            n_upd = _apply_ssd_hy_engram_inplace(
                self.layers[index].engram_layer,
                h_pre,
                h_out,
                u_buf,
                lid_buf,
                ctx["hy_sel_gpu"] if is_d2 else None,
                t_actual,
            )
            ctrl.telemetry["hy_residual_updates"] += n_upd

        if ctx["needs_ds"] and index == 1 and ctx["ds_rows_f32"] is not None and ctx["ds_live_mask_cpu"] is not None:
            assert ctrl.ds_adapter is not None
            ds_sel_gpu: torch.Tensor | None = ctx["ds_sel_gpu"]
            if is_d2:
                if ds_sel_gpu is not None and ds_sel_gpu.numel() > 0:
                    h_ds_in = h_pre.index_select(0, ds_sel_gpu)
                    delta_ds, ds_st = ctrl.ds_adapter.compute_delta(
                        h_ds_in, ctx["ds_rows_f32"], ctx["ds_live_mask_cpu"]
                    )
                    if delta_ds is not None:
                        h_out.index_add_(0, ds_sel_gpu, delta_ds)
                else:
                    ds_st = {"ds_live_tokens": 0, "ds_gate_passed_tokens": 0, "ds_residual_updates": 0}
            else:
                # Always query h_pre[:t_actual], then add in fixed order (h_hy + delta_ds) in-place into h_out!
                delta_ds, ds_st = ctrl.ds_adapter.compute_delta(
                    h_pre[:t_actual], ctx["ds_rows_f32"], ctx["ds_live_mask_cpu"]
                )
                if delta_ds is not None:
                    h_out[:t_actual].add_(delta_ds)
            ctrl.telemetry["ds_live_tokens"] += ds_st["ds_live_tokens"]
            ctrl.telemetry["ds_gate_passed_tokens"] += ds_st["ds_gate_passed_tokens"]
            ctrl.telemetry["ds_residual_updates"] += ds_st["ds_residual_updates"]

        if index == ctx.get("last_engram_l0", -1):
            ctrl._active_futures.clear()
            ctrl._step_ctx = None

    hy_nv_model.HYV4FlashModel._ssd_dispatch_step = _ssd_dispatch_step
    hy_nv_model.HYV4FlashModel._ssd_apply_layer_engram_inplace = _ssd_apply_layer_engram_inplace

    def _ssd_hyv4_flash_forward(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden = intermediate_tensors["hidden_states"]

        if self.engram_hash is None:
            for rotary_emb in self.rotary_embs[1:]:
                set_token_rope(rotary_emb, positions, hidden)
            return super(hy_nv_model.HYV4FlashModel, self).forward(
                input_ids, positions, intermediate_tensors, hidden
            )
        if input_ids is None:
            raise ValueError("Flash Engram requires original input token IDs")
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            hy_nv_model.copy_pp_buffers(intermediate_tensors, self.pp_buffers)
        for rotary_emb in self.rotary_embs:
            set_token_rope(rotary_emb, positions, hidden)

        num_engram_layers = len(self.config.engram_layer_ids)
        total_t = input_ids.numel()
        hashes = input_ids.new_empty(
            (num_engram_layers, total_t, self.engram_hash.offsets.shape[1]),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(
            input_ids,
            lookback_token_ids,
            self.engram_metadata_layer,
            hashes,
        )
        self._ssd_dispatch_step(input_ids, positions, hashes)

        hash_indices = {
            layer_id - 1: index for index, layer_id in enumerate(self.config.engram_layer_ids)
        }
        fused = self.uses_fused_ihc()
        carry = None

        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            if index in hash_indices:
                # Maintain identical iHC carry flush & prepare_input across ALL modes (including A0 & B!)
                if carry is not None:
                    hidden = self.layers[index - 1].hc_mlp_layer.post(*carry)
                    carry = None
                h_pre = layer.hc_attn_layer.prepare_input(hidden)
                h_out = h_pre.clone()
                self._ssd_apply_layer_engram_inplace(index, h_pre, h_out)
                hidden = h_out
            if fused:
                carry = layer.forward_ihc_fused(positions, hidden, carry)
            else:
                hidden, _ = layer(positions, hidden, None)

        is_last_rank = get_pp_group().is_last_rank
        if carry is not None:
            output = self.hc_head.fused_post(*carry, self.norm) if is_last_rank else None
            if output is not None:
                return output
            hidden = layer.hc_mlp_layer.post(*carry)
        if not is_last_rank:
            buffers = {k: v[: positions.shape[-1]] for k, v in self.pp_buffers.items()}
            return IntermediateTensors({"hidden_states": hidden.flatten(1), **buffers})
        return self.norm(self.hc_head(hidden))

    hy_nv_model.HYV4FlashModel.forward = _ssd_hyv4_flash_forward

    # 7. Attach collective_rpc methods onto vLLM V1 GpuWorker
    def _worker_switch_engram_mode(
        self: Any,
        new_mode: str,
        alpha_override: float | None = None,
        drop_page_cache: bool = False,
    ) -> dict[str, Any]:
        ctrl = get_controller()
        dev = getattr(self, "device", torch.device("cuda", 0))
        ms = ctrl._apply_mode_resources(
            new_mode.strip().upper(),
            device=dev,
            alpha_override=alpha_override,
            drop_page_cache=bool(drop_page_cache),
        )
        return {"mode": ctrl.mode, "switch_ms": ms, "generation_id": ctrl.generation_id}

    def _worker_get_engram_telemetry(self: Any, reset: bool = False) -> dict[str, Any]:
        ctrl = get_controller()
        ctrl.record_memory_sample()
        snap = dict(ctrl.telemetry)
        if reset:
            ctrl.telemetry = ctrl._empty_telemetry()
            ctrl.baseline_mem = read_meminfo_snapshot()
        return snap

    def _worker_drop_engram_caches(self: Any) -> dict[str, int]:
        ctrl = get_controller()
        ctrl.drain_pending_futures()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return ctrl.ensure_reader().drop_all_page_caches()

    def _worker_get_kv_cache_groups_info(self: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        mr = getattr(self, "model_runner", None)
        kvc = getattr(mr, "kv_cache_config", None) if mr is not None else None
        groups = getattr(kvc, "kv_cache_groups", None) or []
        for idx_g, g in enumerate(groups):
            spec = getattr(g, "kv_cache_spec", None)
            out.append(
                {
                    "group_idx": idx_g,
                    "spec_cls": type(spec).__name__ if spec is not None else None,
                    "block_size": getattr(spec, "block_size", None),
                    "page_size_bytes": getattr(spec, "page_size_bytes", None),
                    "sliding_window": getattr(spec, "sliding_window", None),
                    "num_layers": len(getattr(g, "layer_names", None) or []),
                }
            )
        return out

    GpuWorker.switch_engram_mode = _worker_switch_engram_mode
    GpuWorker.get_engram_telemetry = _worker_get_engram_telemetry
    GpuWorker.drop_engram_caches = _worker_drop_engram_caches
    GpuWorker.get_kv_cache_groups_info = _worker_get_kv_cache_groups_info

    install._installed = True  # type: ignore[attr-defined]
