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
import hashlib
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

# Canonical per-layer Engram provider identifiers (Section 2 unified interface)
PROV_DISABLED = "disabled"
PROV_NATIVE = "native"
PROV_DS1 = "ds_layer_1"
PROV_DS1_SHUF = "ds_layer_1_shuf"
PROV_DS14 = "ds_layer_14"
PROV_DS14_SHUF = "ds_layer_14_shuf"
PROV_PAR_HY_DS1 = "parallel_hy_ds1"
PROV_PAR_HY_DS1_SHUF = "parallel_hy_ds1_shuf"
PROV_PAR_HY_DS14 = "parallel_hy_ds14"
PROV_PAR_HY_DS14_SHUF = "parallel_hy_ds14_shuf"
PROV_SER_HY_DS1 = "serial_hy_ds1"
PROV_ALT_HY_DS1 = "alt_hy_ds1"
PROV_ALT_HY_DS1_SHUF = "alt_hy_ds1_shuf"


def _prov_has_hy(p: str) -> bool:
    return p in {
        PROV_NATIVE,
        PROV_PAR_HY_DS1,
        PROV_PAR_HY_DS1_SHUF,
        PROV_PAR_HY_DS14,
        PROV_PAR_HY_DS14_SHUF,
        PROV_SER_HY_DS1,
        PROV_ALT_HY_DS1,
        PROV_ALT_HY_DS1_SHUF,
    }


def _prov_has_ds(p: str) -> bool:
    return p in {
        PROV_DS1,
        PROV_DS1_SHUF,
        PROV_DS14,
        PROV_DS14_SHUF,
        PROV_PAR_HY_DS1,
        PROV_PAR_HY_DS1_SHUF,
        PROV_PAR_HY_DS14,
        PROV_PAR_HY_DS14_SHUF,
        PROV_SER_HY_DS1,
        PROV_ALT_HY_DS1,
        PROV_ALT_HY_DS1_SHUF,
    }


def _prov_ds_slot(p: str) -> int:
    if p in {PROV_DS14, PROV_DS14_SHUF, PROV_PAR_HY_DS14, PROV_PAR_HY_DS14_SHUF}:
        return 1
    return 0


def _prov_is_shuf(p: str) -> bool:
    return p in {
        PROV_DS1_SHUF,
        PROV_DS14_SHUF,
        PROV_PAR_HY_DS1_SHUF,
        PROV_PAR_HY_DS14_SHUF,
        PROV_ALT_HY_DS1_SHUF,
    }


def _slots4(p1: str, p11: str, p21: str, p31: str) -> dict[int, str]:
    return {1: p1, 11: p11, 21: p21, 31: p31}


MODE_SPECS: dict[str, dict[str, Any]] = {
    # === Phase 3 canonical modes (preserved 100% bit-identical) ===
    "A0": {"layers": _slots4(PROV_DISABLED, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "NONE", "alpha_policy": "DEFAULT"},
    "A": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "NONE", "alpha_policy": "DEFAULT"},
    "B": {"layers": _slots4(PROV_DS1, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "B_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "C": {"layers": _slots4(PROV_PAR_HY_DS1, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "C_SHUF": {"layers": _slots4(PROV_PAR_HY_DS1_SHUF, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "D-1": {"layers": _slots4(PROV_SER_HY_DS1, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "D-2": {"layers": _slots4(PROV_ALT_HY_DS1, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    "D-2_SHUF": {"layers": _slots4(PROV_ALT_HY_DS1_SHUF, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "LEGACY_L1", "alpha_policy": "DEFAULT"},
    # === Phase 4 Baselines ===
    "A1": {"layers": _slots4(PROV_NATIVE, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "NONE", "alpha_policy": "DEFAULT"},
    "A4": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "NONE", "alpha_policy": "DEFAULT"},
    "B1": {"layers": _slots4(PROV_DS1, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "B1_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DISABLED, PROV_DISABLED, PROV_DISABLED), "family": "FITTED", "alpha_policy": "DEFAULT"},
    # === Phase 4 Leave-One-Out Controls ===
    "L1": {"layers": _slots4(PROV_DISABLED, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "NONE", "alpha_policy": "DEFAULT"},
    "L11": {"layers": _slots4(PROV_NATIVE, PROV_DISABLED, PROV_NATIVE, PROV_NATIVE), "family": "NONE", "alpha_policy": "DEFAULT"},
    "L21": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_DISABLED, PROV_NATIVE), "family": "NONE", "alpha_policy": "DEFAULT"},
    "L31": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_DISABLED), "family": "NONE", "alpha_policy": "DEFAULT"},
    # === Phase 4 Single-Layer Replacement (FITTED primary + SHARED ablation + SHUF controls) ===
    "R1": {"layers": _slots4(PROV_DS1, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R1_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_NATIVE, PROV_NATIVE, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R11": {"layers": _slots4(PROV_NATIVE, PROV_DS14, PROV_NATIVE, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R11_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_DS14_SHUF, PROV_NATIVE, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R11_SHARED": {"layers": _slots4(PROV_NATIVE, PROV_DS14, PROV_NATIVE, PROV_NATIVE), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "R11_SHARED_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_DS14_SHUF, PROV_NATIVE, PROV_NATIVE), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "R21": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_DS14, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R21_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_DS14_SHUF, PROV_NATIVE), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R21_SHARED": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_DS14, PROV_NATIVE), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "R21_SHARED_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_DS14_SHUF, PROV_NATIVE), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "R31": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R31_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "R31_SHARED": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_DS14), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "R31_SHARED_SHUF": {"layers": _slots4(PROV_NATIVE, PROV_NATIVE, PROV_NATIVE, PROV_DS14_SHUF), "family": "SHARED", "alpha_policy": "DEFAULT"},
    # === Phase 4 Full 4-Layer Replacement (F1 primary; F2..F5 exploratory; SHARED & SHUF controls) ===
    "F1": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F1_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F1_SHARED": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "F1_SHARED_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "F2": {"layers": _slots4(PROV_DS1, PROV_DS1, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F2_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F3": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS1, PROV_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F3_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS14_SHUF, PROV_DS1_SHUF, PROV_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F4": {"layers": _slots4(PROV_DS1, PROV_DS1, PROV_DS1, PROV_DS1), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F4_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F4_SHARED": {"layers": _slots4(PROV_DS1, PROV_DS1, PROV_DS1, PROV_DS1), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "F4_SHARED_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "B4_SHARED": {"layers": _slots4(PROV_DS1, PROV_DS1, PROV_DS1, PROV_DS1), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "B4_SHARED_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF, PROV_DS1_SHUF), "family": "SHARED", "alpha_policy": "DEFAULT"},
    "F5": {"layers": _slots4(PROV_DS14, PROV_DS14, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "F5_SHUF": {"layers": _slots4(PROV_DS14_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF, PROV_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    # === Phase 4 Donor Original 2-Layer Placements ===
    "B2_NATIVE": {"layers": {1: PROV_DS1, 11: PROV_DISABLED, 14: PROV_DS14, 21: PROV_DISABLED, 31: PROV_DISABLED}, "family": "FITTED", "alpha_policy": "DEFAULT"},
    "B2_NATIVE_SHUF": {"layers": {1: PROV_DS1_SHUF, 11: PROV_DISABLED, 14: PROV_DS14_SHUF, 21: PROV_DISABLED, 31: PROV_DISABLED}, "family": "FITTED", "alpha_policy": "DEFAULT"},
    "B2_NATIVE_OFF_CTRL": {"layers": {1: PROV_DISABLED, 11: PROV_DISABLED, 14: PROV_DISABLED, 21: PROV_DISABLED, 31: PROV_DISABLED}, "family": "NONE", "alpha_policy": "DEFAULT"},
    "B2_ALIGNED": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DISABLED, PROV_DISABLED), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "B2_ALIGNED_SHUF": {"layers": _slots4(PROV_DS1_SHUF, PROV_DS14_SHUF, PROV_DISABLED, PROV_DISABLED), "family": "FITTED", "alpha_policy": "DEFAULT"},
    # === Phase 4 Dual 4-Layer Parallel Exploratory ===
    "C4": {"layers": _slots4(PROV_PAR_HY_DS1, PROV_PAR_HY_DS14, PROV_PAR_HY_DS14, PROV_PAR_HY_DS14), "family": "FITTED", "alpha_policy": "DEFAULT"},
    "C4_SHUF": {"layers": _slots4(PROV_PAR_HY_DS1_SHUF, PROV_PAR_HY_DS14_SHUF, PROV_PAR_HY_DS14_SHUF, PROV_PAR_HY_DS14_SHUF), "family": "FITTED", "alpha_policy": "DEFAULT"},
    # === Phase 4 Injection-Strength & Distillation Sensitivity Conditions ===
    "F1_ALPHA_NATRMS": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "NATRMS"},
    "F1_ALPHA_RMS": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "RMS_4L"},
    "F1_ALPHA_LIN": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "FITTED", "alpha_policy": "LIN_4L"},
    "F1_DISTILLED": {"layers": _slots4(PROV_DS1, PROV_DS14, PROV_DS14, PROV_DS14), "family": "DISTILLED", "alpha_policy": "DEFAULT"},
}

VALID_ENGRAM_MODES = frozenset(MODE_SPECS.keys())
HY_MODES = frozenset(
    m for m, sp in MODE_SPECS.items() if any(_prov_has_hy(p) for p in sp["layers"].values())
)
DS_MODES = frozenset(
    m for m, sp in MODE_SPECS.items() if any(_prov_has_ds(p) for p in sp["layers"].values())
)
SHUF_MODES = frozenset(
    m for m, sp in MODE_SPECS.items() if any(_prov_is_shuf(p) for p in sp["layers"].values())
)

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
        default_reg = (
            str(pathlib.Path(self.ds_adapter_dir).resolve().parent / "phase4_registry")
            if self.ds_adapter_dir
            else ""
        )
        self.ds_adapter_registry_dir = os.environ.get("HY4_DS_ADAPTER_REGISTRY_DIR", default_reg).strip()
        self.allow_stub_adapter = os.environ.get("HY4_ALLOW_STUB_ADAPTER", "0").strip() == "1"
        self.hot_cache_slots = int(os.environ.get("HY4_HOT_CACHE_SLOTS", "0"))
        self.use_char_parity = os.environ.get("HY4_D2_CHAR_PARITY", "1").strip() != "0"
        self.shuffle_seed = int(os.environ.get("HY4_SHUFFLE_SEED", "1337"))
        self.collect_hy_rms = os.environ.get("HY4_COLLECT_HY_RMS", "1").strip() != "0"

        self.reader: NativeEngramSSDReader | None = None
        self.hy_vocab: Hy4RawByteVocab | None = None
        self.ds_tokenizer: DSVocabTokenizer | None = None
        self.ds_meta: DS1214HashMetadata | None = None
        self.ds_adapter: Hy4DS1214Adapter | None = None
        self.ds_adapters_by_layer: dict[int, Hy4DS1214Adapter] = {}

        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hy4-ssd-prefetch")
        self._active_futures: list[Future[Any]] = []
        self._d2h_events: dict[int, torch.cuda.Event] = {}
        self.generation_id: int = 1
        self.req_states_map: dict[str, CausalRequestBridgeState] = {}
        self.current_step_batch: list[tuple[str, int, int]] = []
        self.current_step_num_actual: int = 0
        self.is_dummy_step: bool = True
        self.verified_headers: set[int] = set()
        self._step_ctx: dict[str, Any] | None = None
        self.trace_enabled: bool = False
        self.trace_records: list[dict[str, Any]] = []

        self.baseline_mem = read_meminfo_snapshot()
        self.telemetry: dict[str, Any] = self._empty_telemetry()

    @staticmethod
    def _empty_layer_telemetry(provider: str = PROV_DISABLED) -> dict[str, Any]:
        return {
            "provider": provider,
            "donor_slot": _prov_ds_slot(provider) if _prov_has_ds(provider) else None,
            "adapter_sha256": None,
            "adapter_is_stub": False,
            "alpha": 0.0,
            "calls": 0,
            "tokens_evaluated": 0,
            "hy_lookups": 0,
            "hy_unique_rows": 0,
            "hy_cache_hits": 0,
            "hy_read_bytes": 0,
            "hy_logical_read_bytes": 0,
            "hy_residual_updates": 0,
            "hy_pre_rms_sq_sum": 0.0,
            "hy_delta_rms_sq_sum": 0.0,
            "hy_post_rms_sq_sum": 0.0,
            "ds_live_tokens": 0,
            "ds_gate_passed_tokens": 0,
            "ds_residual_updates": 0,
            "ds_min_row_id": None,
            "ds_max_row_id": None,
            "raw_gate_sum": 0.0,
            "raw_gate_sq_sum": 0.0,
            "raw_gate_max": 0.0,
            "eff_gate_sum": 0.0,
            "eff_gate_sq_sum": 0.0,
            "eff_gate_max": 0.0,
            "per_stream_gate_passed": [0, 0, 0, 0],
            "per_stream_delta_sq_sum": [0.0, 0.0, 0.0, 0.0],
            "pre_rms_sq_sum": 0.0,
            "delta_rms_sq_sum": 0.0,
            "post_rms_sq_sum": 0.0,
            "cos_pre_post_sum": 0.0,
            "nan_inf_count": 0,
        }

    @staticmethod
    def _empty_ds_slot_telemetry(slot: int) -> dict[str, Any]:
        return {
            "ds_slot": slot,
            "donor_layer_0based": 1 if slot == 0 else 14,
            "fetch_calls": 0,
            "total_lookups": 0,
            "unique_rows": 0,
            "cache_hits": 0,
            "logical_read_bytes": 0,
            "physical_read_bytes": 0,
            "elapsed_us_sum": 0.0,
            "min_physical_row_id": None,
            "max_physical_row_id": None,
        }

    def _empty_telemetry(self) -> dict[str, Any]:
        m = getattr(self, "mode", "A")
        sp = MODE_SPECS.get(m, MODE_SPECS["A"])
        per_layer = {
            str(l0): self._empty_layer_telemetry(prov)
            for l0, prov in sorted(sp["layers"].items())
        }
        return {
            "mode": m,
            "adapter_family": sp["family"],
            "alpha_policy": sp["alpha_policy"],
            "generation_id": getattr(self, "generation_id", 1),
            "steps": 0,
            "prefill_steps": 0,
            "decode_steps": 0,
            "hy_selected_positions": 0,
            "hy_total_lookups": 0,
            "hy_unique_rows": 0,
            "hy_cache_hits": 0,
            "hy_residual_updates": 0,
            "hy_read_bytes": 0,
            "hy_logical_read_bytes": 0,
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
            "ds_logical_read_bytes": 0,
            "ds_l1_elapsed_us_sum": 0.0,
            "adapter_memory_bytes": 0,
            "unexpected_layer_calls": 0,
            "nan_inf_total": 0,
            "per_layer": per_layer,
            "per_ds_slot": {
                "0": self._empty_ds_slot_telemetry(0),
                "1": self._empty_ds_slot_telemetry(1),
            },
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

    def _resolve_adapter_dir_for_layer(self, family: str, l0: int, ds_slot: int) -> pathlib.Path | None:
        reg = pathlib.Path(self.ds_adapter_registry_dir) if self.ds_adapter_registry_dir else None
        d_tag = "D1" if ds_slot == 0 else "D14"
        if family == "LEGACY_L1":
            if ds_slot != 0 or l0 != 1:
                raise ValueError(f"LEGACY_L1 only supports (ds_slot=0, l0=1), got ({ds_slot}, {l0})")
            return pathlib.Path(self.ds_adapter_dir) if (self.ds_adapter_dir and os.path.isdir(self.ds_adapter_dir)) else None
        if family == "SHARED":
            if reg is not None and (reg / "shared" / d_tag).is_dir():
                return reg / "shared" / d_tag
            if ds_slot == 0 and self.ds_adapter_dir and os.path.isdir(self.ds_adapter_dir):
                return pathlib.Path(self.ds_adapter_dir)
            if self.allow_stub_adapter:
                return None
            raise FileNotFoundError(
                f"SHARED adapter missing for {d_tag} (expected {reg / 'shared' / d_tag if reg else 'phase4_registry/shared/' + d_tag})"
            )
        if family == "FITTED":
            pair_name = f"{d_tag}_H{l0}"
            if reg is not None and (reg / "fitted" / pair_name).is_dir():
                return reg / "fitted" / pair_name
            if ds_slot == 0 and l0 == 1 and self.ds_adapter_dir and os.path.isdir(self.ds_adapter_dir):
                return pathlib.Path(self.ds_adapter_dir)
            if self.allow_stub_adapter:
                return None
            raise FileNotFoundError(
                f"FITTED adapter missing for ({d_tag} -> H{l0}) (expected {reg / 'fitted' / pair_name if reg else pair_name})"
            )
        if family == "DISTILLED":
            pair_name = f"{d_tag}_H{l0}"
            if reg is not None and (reg / "distilled" / pair_name).is_dir():
                return reg / "distilled" / pair_name
            if ds_slot == 0 and l0 == 1 and self.ds_adapter_dir and os.path.isdir(self.ds_adapter_dir):
                return pathlib.Path(self.ds_adapter_dir)
            if self.allow_stub_adapter:
                return None
            raise FileNotFoundError(
                f"DISTILLED adapter missing for ({d_tag} -> H{l0}) (expected {reg / 'distilled' / pair_name if reg else pair_name})"
            )
        raise ValueError(f"Unsupported adapter family {family!r}")

    @staticmethod
    def _resolve_layer_alpha_override(
        alpha_override: float | dict[Any, float] | None,
        alpha_policy: str,
        l0: int,
        adir: pathlib.Path | None,
    ) -> float | None:
        if isinstance(alpha_override, dict):
            if l0 in alpha_override:
                return float(alpha_override[l0])
            if str(l0) in alpha_override:
                return float(alpha_override[str(l0)])
        elif alpha_override is not None:
            return float(alpha_override)

        if alpha_policy == "DEFAULT":
            return None
        if alpha_policy == "RMS_4L":
            return 0.0118
        if alpha_policy == "LIN_4L":
            return 0.0059
        if alpha_policy == "NATRMS":
            if adir is None:
                return 0.0236
            cfg = json.loads((adir / "hy4_adapter_config.json").read_text(encoding="utf-8"))
            if "alpha_native_rms_matched" not in cfg:
                raise KeyError(f"Missing alpha_native_rms_matched in {adir / 'hy4_adapter_config.json'}")
            return float(cfg["alpha_native_rms_matched"])
        raise ValueError(f"Unknown alpha_policy: {alpha_policy!r}")

    def _apply_mode_resources(
        self,
        new_mode: str,
        *,
        device: torch.device,
        alpha_override: float | dict[Any, float] | None,
        drop_page_cache: bool,
    ) -> float:
        if new_mode not in VALID_ENGRAM_MODES:
            raise ValueError(f"Unknown engram_mode: {new_mode!r}")
        t0 = time.perf_counter()
        self.drain_pending_futures()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        spec = MODE_SPECS[new_mode]
        reader = self.ensure_reader()
        needs_hy = new_mode in HY_MODES
        needs_ds = new_mode in DS_MODES

        # Validate DS prerequisites & resolve every required per-layer adapter dir fail-closed BEFORE mutating current mode!
        resolved_layer_dirs: dict[int, tuple[int, pathlib.Path | None, float | None]] = {}
        if needs_ds:
            if not self.ds_gguf_path or not os.path.isfile(self.ds_gguf_path):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_ENGRAM_GGUF, got {self.ds_gguf_path!r}")
            if not self.ds_vocab_gguf_path or not os.path.isfile(self.ds_vocab_gguf_path):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_VOCAB_GGUF, got {self.ds_vocab_gguf_path!r}")
            if not self.ds_meta_json or not os.path.isfile(self.ds_meta_json):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_META_JSON, got {self.ds_meta_json!r}")
            if not self.ds_token_map_bin or not os.path.isfile(self.ds_token_map_bin):
                raise FileNotFoundError(f"Mode {new_mode} requires HY4_DS_TOKEN_MAP_BIN, got {self.ds_token_map_bin!r}")
            if not self.ds_adapter_dir and not self.ds_adapter_registry_dir and not self.allow_stub_adapter:
                raise FileNotFoundError(
                    f"Mode {new_mode} requires verified HY4_DS_ADAPTER_DIR / HY4_DS_ADAPTER_REGISTRY_DIR (stub disabled)"
                )
            for l0, prov in sorted(spec["layers"].items()):
                if not _prov_has_ds(prov):
                    continue
                if self.verified_headers and l0 in (1, 11, 21, 31) and l0 not in self.verified_headers:
                    # Layer lies outside current model slice (e.g., 2-layer or 3-layer test slice)
                    continue
                ds_slot = _prov_ds_slot(prov)
                adir = self._resolve_adapter_dir_for_layer(spec["family"], l0, ds_slot)
                a_ov = self._resolve_layer_alpha_override(alpha_override, spec["alpha_policy"], l0, adir)
                resolved_layer_dirs[l0] = (ds_slot, adir, a_ov)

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
            self.ds_adapters_by_layer.clear()

        if needs_hy:
            mdir = pathlib.Path(self.model_dir)
            for slot_idx, (l0, fname, exp_rows, exp_off) in enumerate(HY4_NATIVE_TABLE_SPECS):
                prov_l0 = spec["layers"].get(l0, PROV_DISABLED)
                want_slot = (l0 in self.verified_headers) and _prov_has_hy(prov_l0)
                if want_slot and not reader.hy_opened[slot_idx]:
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
                elif not want_slot and reader.hy_opened[slot_idx]:
                    reader._lib.hy4_close_bf16_table(slot_idx, 1)
                    reader.hy_opened[slot_idx] = False

        adapter_mem_bytes = 0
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
                    head_offsets=self.ds_meta.all_head_offsets or self.ds_meta.head_offsets,
                    head_primes=self.ds_meta.all_head_primes or self.ds_meta.head_primes,
                    hot_cache_slots=self.hot_cache_slots,
                )
            new_by_layer: dict[int, Hy4DS1214Adapter] = {}
            weight_cache: dict[tuple[str, float | None], Hy4DS1214Adapter] = {}
            unique_objs: dict[int, Hy4DS1214Adapter] = {}
            for l0, (ds_slot, adir, a_ov) in sorted(resolved_layer_dirs.items()):
                if any(ds_slot >= self.ds_meta.num_slots for ds_slot, _, _ in [resolved_layer_dirs[l0]]):
                    raise ValueError(
                        f"Mode {new_mode} requires DS1214 slot={ds_slot}, but metadata only defines {self.ds_meta.num_slots} slot(s)"
                    )
                cache_key = (str(adir) if adir is not None else "__stub__", a_ov)
                if cache_key in weight_cache:
                    ad_obj = weight_cache[cache_key]
                else:
                    if adir is not None:
                        ad_obj = Hy4DS1214Adapter.from_dir(adir, device=device, alpha_override=a_ov)
                    elif self.allow_stub_adapter:
                        eff_alpha = 0.05 if a_ov is None else float(a_ov)
                        ad_obj = Hy4DS1214Adapter.create_deterministic_test_stub(device=device, alpha=eff_alpha)
                    else:
                        raise RuntimeError(f"Refusing stub adapter in production mode {new_mode} at layer {l0}")
                    if not self.allow_stub_adapter and ad_obj.is_stub:
                        raise RuntimeError(f"Test stub adapter detected in production mode {new_mode}!")
                    weight_cache[cache_key] = ad_obj
                    unique_objs[id(ad_obj)] = ad_obj
                new_by_layer[l0] = ad_obj
            self.ds_adapters_by_layer = new_by_layer
            self.ds_adapter = new_by_layer.get(1) or (next(iter(new_by_layer.values())) if new_by_layer else None)
            adapter_mem_bytes = sum(
                int(a.w_kv.numel() * a.w_kv.element_size() + a.w_gate.numel() * a.w_gate.element_size())
                for a in unique_objs.values()
            )

        if drop_page_cache:
            reader.drop_all_page_caches()

        self.mode = new_mode
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.telemetry = self._empty_telemetry()
        self.telemetry["last_switch_ms"] = elapsed_ms
        self.telemetry["adapter_memory_bytes"] = adapter_mem_bytes
        for l0, ad_obj in self.ds_adapters_by_layer.items():
            lk = str(l0)
            if lk in self.telemetry["per_layer"]:
                self.telemetry["per_layer"][lk]["adapter_sha256"] = ad_obj.adapter_sha256
                self.telemetry["per_layer"][lk]["adapter_is_stub"] = ad_obj.is_stub
                self.telemetry["per_layer"][lk]["alpha"] = ad_obj.alpha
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

    def _bf16_tensor_sha256(t: torch.Tensor) -> str:
        raw_u16 = t.detach().contiguous().view(torch.uint16).to("cpu").numpy().tobytes()
        return hashlib.sha256(raw_u16).hexdigest()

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
        slices = ctrl.current_step_batch or [("__default__", 0, t_actual)]
        if any((min(e, t_actual) - s) > 1 for _, s, e in slices):
            ctrl.telemetry["prefill_steps"] += 1
            step_phase = "prefill"
        else:
            ctrl.telemetry["decode_steps"] += 1
            step_phase = "decode"

        ctrl.record_memory_sample()
        mode = ctrl.mode
        spec = MODE_SPECS[mode]
        is_d2 = mode in {"D-2", "D-2_SHUF"}
        reader = ctrl.ensure_reader()

        hash_indices = {
            layer_id - 1: index
            for index, layer_id in enumerate(self.config.engram_layer_ids)
            if self.start_layer <= layer_id - 1 < self.end_layer
        }
        local_providers = {
            l0: prov
            for l0, prov in spec["layers"].items()
            if self.start_layer <= l0 < self.end_layer
        }
        hook_layers = sorted(set(hash_indices.keys()) | set(local_providers.keys()))
        active_hy_layers = sorted(
            l0 for l0, prov in local_providers.items() if _prov_has_hy(prov) and l0 in hash_indices
        )
        active_ds_layers = [
            (l0, _prov_ds_slot(prov), _prov_is_shuf(prov))
            for l0, prov in sorted(local_providers.items())
            if _prov_has_ds(prov)
        ]
        needs_hy = len(active_hy_layers) > 0
        needs_ds = len(active_ds_layers) > 0

        unique_ds_reqs: list[tuple[int, bool]] = []
        for _, ds_slot, shuf_flag in active_ds_layers:
            req_key = (ds_slot, shuf_flag)
            if req_key not in unique_ds_reqs:
                unique_ds_reqs.append(req_key)
        needed_ds_slots = sorted({s for s, _ in unique_ds_reqs})

        if needs_hy or needs_ds or is_d2 or ctrl.trace_enabled:
            ctrl.sync_stream(input_ids.device)

        hashes_cpu = hashes[:, :t_actual, :].to("cpu") if (needs_hy or is_d2 or ctrl.trace_enabled) else None
        ids_cpu = input_ids[:t_actual].to("cpu").tolist() if (needs_ds or is_d2 or ctrl.trace_enabled) else []
        if needs_ds or is_d2 or ctrl.trace_enabled:
            pos_1d = positions[0] if positions.ndim == 2 else positions.reshape(-1)
            pos_cpu = pos_1d[:t_actual].to("cpu").tolist()
        else:
            pos_cpu = []

        hy_sel_list: list[int] = []
        ds_sel_list: list[int] = []
        ds_rids_by_slot: dict[int, list[list[int]]] = {s: [] for s in needed_ds_slots}
        ds_live_by_slot: dict[int, list[bool]] = {s: [] for s in needed_ds_slots}
        ds_min_rid_by_slot: dict[int, int | None] = {s: None for s in needed_ds_slots}
        ds_max_rid_by_slot: dict[int, int | None] = {s: None for s in needed_ds_slots}

        if needs_ds or is_d2:
            assert ctrl.hy_vocab is not None
            donor_enc = ctrl.ds_tokenizer.encode_utf8 if ctrl.ds_tokenizer is not None else (lambda _: [])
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
                        for ds_slot in needed_ds_slots:
                            if dead or (is_d2 and not ds_s):
                                ds_rids_by_slot[ds_slot].append([-1] * 24)
                                ds_live_by_slot[ds_slot].append(False)
                            else:
                                r24 = ctrl.ds_meta.row_ids_from_donor_tokens(
                                    donor_ids, dead=False, slot=ds_slot
                                )
                                valid_r = [x for x in r24 if x >= 0]
                                live = len(valid_r) > 0
                                if valid_r:
                                    r_lo, r_hi = min(valid_r), max(valid_r)
                                    cur_lo = ds_min_rid_by_slot[ds_slot]
                                    cur_hi = ds_max_rid_by_slot[ds_slot]
                                    ds_min_rid_by_slot[ds_slot] = r_lo if cur_lo is None else min(cur_lo, r_lo)
                                    ds_max_rid_by_slot[ds_slot] = r_hi if cur_hi is None else max(cur_hi, r_hi)
                                ds_rids_by_slot[ds_slot].append(r24)
                                ds_live_by_slot[ds_slot].append(live)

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
        ds_futures: dict[tuple[int, bool], Future[Any]] = {}
        ds_ready: dict[tuple[int, bool], tuple[torch.Tensor, dict[str, Any]]] = {}
        ds_rids_tensor_by_slot: dict[int, torch.Tensor] = {}
        ds_live_mask_by_slot: dict[int, torch.Tensor] = {}

        for ds_slot in needed_ds_slots:
            if is_d2:
                sel_rids = [ds_rids_by_slot[ds_slot][i] for i in ds_sel_list]
                sel_live = [ds_live_by_slot[ds_slot][i] for i in ds_sel_list]
                ds_rids_tensor_by_slot[ds_slot] = (
                    torch.tensor(sel_rids, dtype=torch.int64)
                    if sel_rids
                    else torch.empty((0, 24), dtype=torch.int64)
                )
                ds_live_mask_by_slot[ds_slot] = torch.tensor(sel_live, dtype=torch.bool)
            else:
                ds_rids_tensor_by_slot[ds_slot] = (
                    torch.tensor(ds_rids_by_slot[ds_slot], dtype=torch.int64)
                    if t_actual > 0
                    else torch.empty((0, 24), dtype=torch.int64)
                )
                ds_live_mask_by_slot[ds_slot] = torch.tensor(ds_live_by_slot[ds_slot], dtype=torch.bool)

        def _hy_hashes_for_hidx(hidx: int) -> torch.Tensor:
            assert hashes_cpu is not None
            h_slice = hashes_cpu[hidx]
            if is_d2:
                if len(hy_sel_list) == 0:
                    return torch.empty((0, h_slice.shape[1]), dtype=torch.int32)
                return h_slice[hy_sel_cpu].contiguous()
            return h_slice.contiguous()

        def _record_ds_slot_fetch(ds_slot: int, m_ds: dict[str, Any]) -> None:
            ctrl.telemetry["ds_total_lookups"] += m_ds["total_lookups"]
            ctrl.telemetry["ds_unique_rows"] += m_ds["unique_rows"]
            ctrl.telemetry["ds_cache_hits"] += m_ds["cache_hits"]
            ctrl.telemetry["ds_read_bytes"] += m_ds["proc_read_bytes_delta"]
            ctrl.telemetry["ds_logical_read_bytes"] += int(m_ds["unique_rows"]) * 272
            st_slot = ctrl.telemetry["per_ds_slot"][str(ds_slot)]
            st_slot["fetch_calls"] += 1
            st_slot["total_lookups"] += m_ds["total_lookups"]
            st_slot["unique_rows"] += m_ds["unique_rows"]
            st_slot["cache_hits"] += m_ds["cache_hits"]
            st_slot["logical_read_bytes"] += int(m_ds["unique_rows"]) * 272
            st_slot["physical_read_bytes"] += m_ds["proc_read_bytes_delta"]
            st_slot["elapsed_us_sum"] += m_ds["elapsed_us"]
            r_lo = ds_min_rid_by_slot.get(ds_slot)
            r_hi = ds_max_rid_by_slot.get(ds_slot)
            if r_lo is not None:
                st_slot["min_physical_row_id"] = (
                    r_lo if st_slot["min_physical_row_id"] is None else min(st_slot["min_physical_row_id"], r_lo)
                )
            if r_hi is not None:
                st_slot["max_physical_row_id"] = (
                    r_hi if st_slot["max_physical_row_id"] is None else max(st_slot["max_physical_row_id"], r_hi)
                )

        p1 = local_providers.get(1, PROV_DISABLED)
        l1_ds_req = (_prov_ds_slot(p1), _prov_is_shuf(p1)) if _prov_has_ds(p1) else None
        use_l1_dual = (
            (1 in active_hy_layers)
            and (l1_ds_req is not None)
            and (l1_ds_req[0] == 0)
            and (not is_d2)
        )

        # 1. Submit all deep native shards (l0 > 1) and all non-Layer-1 DS slots asynchronously first!
        for l0 in active_hy_layers:
            if l0 == 1:
                continue
            slot_i = slot_by_layer0[l0]
            h_in = _hy_hashes_for_hidx(hash_indices[l0])
            fut = ctrl.pool.submit(reader.fetch_hy4_slot, slot_i, h_in)
            hy_futures[l0] = fut
            ctrl._active_futures.append(fut)

        for req_key in unique_ds_reqs:
            if req_key == l1_ds_req:
                continue
            ds_slot, shuf_flag = req_key
            fut_ds = ctrl.pool.submit(
                reader.fetch_ds_slot_dequant,
                ds_slot,
                ds_rids_tensor_by_slot[ds_slot],
                shuffled=shuf_flag,
                shuffle_seed=ctrl.shuffle_seed,
            )
            ds_futures[req_key] = fut_ds
            ctrl._active_futures.append(fut_ds)

        # 2. Execute Layer-1 synchronous (or dual parallel/serial) fetch
        if use_l1_dual:
            assert l1_ds_req is not None
            hy_l1_in = _hy_hashes_for_hidx(hash_indices[1])
            u_l1, lid_l1, ds_rows_l1, m_hy1, m_ds1 = reader.fetch_layer1_dual(
                serial=(p1 == PROV_SER_HY_DS1),
                hy_l1_hashes_i32=hy_l1_in,
                ds_row_ids_i64=ds_rids_tensor_by_slot[0],
                ds_shuffled=l1_ds_req[1],
                ds_shuffle_seed=ctrl.shuffle_seed,
            )
            hy_ready[1] = (u_l1, lid_l1, m_hy1)
            ds_ready[l1_ds_req] = (ds_rows_l1, m_ds1)
            ctrl.telemetry["hy_l1_elapsed_us_sum"] += m_hy1["elapsed_us"]
            ctrl.telemetry["ds_l1_elapsed_us_sum"] += m_ds1["elapsed_us"]
            _record_ds_slot_fetch(0, m_ds1)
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
            if 1 in active_hy_layers:
                hy_ready[1] = reader.fetch_hy4_slot(slot_by_layer0[1], _hy_hashes_for_hidx(hash_indices[1]))
                ctrl.telemetry["hy_l1_elapsed_us_sum"] += hy_ready[1][2]["elapsed_us"]
            if l1_ds_req is not None:
                ds_slot_1, shuf_1 = l1_ds_req
                ds_rows_1, m_ds1 = reader.fetch_ds_slot_dequant(
                    ds_slot_1,
                    ds_rids_tensor_by_slot[ds_slot_1],
                    shuffled=shuf_1,
                    shuffle_seed=ctrl.shuffle_seed,
                )
                ds_ready[l1_ds_req] = (ds_rows_1, m_ds1)
                ctrl.telemetry["ds_l1_elapsed_us_sum"] += m_ds1["elapsed_us"]
                _record_ds_slot_fetch(ds_slot_1, m_ds1)

        last_engram_l0 = max(hook_layers) if hook_layers else -1
        ctrl._step_ctx = {
            "mode": mode,
            "step_phase": step_phase,
            "t_actual": t_actual,
            "is_d2": is_d2,
            "local_providers": local_providers,
            "hash_indices": hash_indices,
            "hashes_cpu": hashes_cpu,
            "ids_cpu": ids_cpu,
            "hy_sel_gpu": hy_sel_gpu,
            "ds_sel_gpu": ds_sel_gpu,
            "hy_ready": hy_ready,
            "hy_futures": hy_futures,
            "ds_ready": ds_ready,
            "ds_futures": ds_futures,
            "ds_rids_tensor_by_slot": ds_rids_tensor_by_slot,
            "ds_live_mask_by_slot": ds_live_mask_by_slot,
            "ds_min_rid_by_slot": ds_min_rid_by_slot,
            "ds_max_rid_by_slot": ds_max_rid_by_slot,
            "record_ds_slot_fetch": _record_ds_slot_fetch,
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
        local_providers: dict[int, str] = ctx["local_providers"]
        if index not in local_providers:
            ctrl.telemetry["unexpected_layer_calls"] += 1
            return

        prov = local_providers[index]
        lk = str(index)
        if lk not in ctrl.telemetry["per_layer"]:
            ctrl.telemetry["per_layer"][lk] = ctrl._empty_layer_telemetry(prov)
        ltel = ctrl.telemetry["per_layer"][lk]
        ltel["calls"] += 1
        ltel["tokens_evaluated"] += t_actual

        if _prov_has_hy(prov) and index in ctx["hash_indices"]:
            hy_ready = ctx["hy_ready"]
            hy_futures = ctx["hy_futures"]
            u_buf, lid_buf, m_hy = (
                hy_ready[index] if index in hy_ready else hy_futures[index].result()
            )
            log_bytes_hy = int(m_hy["unique_rows"]) * 192
            ctrl.telemetry["hy_total_lookups"] += m_hy["total_lookups"]
            ctrl.telemetry["hy_unique_rows"] += m_hy["unique_rows"]
            ctrl.telemetry["hy_cache_hits"] += m_hy["cache_hits"]
            ctrl.telemetry["hy_read_bytes"] += m_hy["proc_read_bytes_delta"]
            ctrl.telemetry["hy_logical_read_bytes"] += log_bytes_hy
            ltel["hy_lookups"] += m_hy["total_lookups"]
            ltel["hy_unique_rows"] += m_hy["unique_rows"]
            ltel["hy_cache_hits"] += m_hy["cache_hits"]
            ltel["hy_read_bytes"] += m_hy["proc_read_bytes_delta"]
            ltel["hy_logical_read_bytes"] += log_bytes_hy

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
            ltel["hy_residual_updates"] += n_upd
            if ctrl.collect_hy_rms and t_actual > 0:
                hp_f = h_pre[:t_actual].float()
                ho_f = h_out[:t_actual].float()
                hd_f = ho_f - hp_f
                ltel["hy_pre_rms_sq_sum"] += float(hp_f.pow(2).mean(dim=(1, 2)).sum().item())
                ltel["hy_delta_rms_sq_sum"] += float(hd_f.pow(2).mean(dim=(1, 2)).sum().item())
                ltel["hy_post_rms_sq_sum"] += float(ho_f.pow(2).mean(dim=(1, 2)).sum().item())
                nan_hy = int((~torch.isfinite(ho_f)).sum().item())
                ltel["nan_inf_count"] += nan_hy
                ctrl.telemetry["nan_inf_total"] += nan_hy

        ds_gate_trace: dict[str, Any] | None = None
        if _prov_has_ds(prov):
            ds_slot = _prov_ds_slot(prov)
            shuf_flag = _prov_is_shuf(prov)
            req_key = (ds_slot, shuf_flag)
            ds_ready = ctx["ds_ready"]
            if req_key not in ds_ready:
                ds_rows_f32, m_ds = ctx["ds_futures"][req_key].result()
                ds_ready[req_key] = (ds_rows_f32, m_ds)
                ctx["record_ds_slot_fetch"](ds_slot, m_ds)
            else:
                ds_rows_f32, _ = ds_ready[req_key]

            ds_live_mask_cpu = ctx["ds_live_mask_by_slot"][ds_slot]
            adapter = ctrl.ds_adapters_by_layer[index]
            if not ctrl.allow_stub_adapter and adapter.is_stub:
                raise RuntimeError(f"Stub adapter forbidden in production evaluation at layer {index}!")

            r_lo = ctx["ds_min_rid_by_slot"].get(ds_slot)
            r_hi = ctx["ds_max_rid_by_slot"].get(ds_slot)
            if r_lo is not None:
                ltel["ds_min_row_id"] = r_lo if ltel["ds_min_row_id"] is None else min(ltel["ds_min_row_id"], r_lo)
            if r_hi is not None:
                ltel["ds_max_row_id"] = r_hi if ltel["ds_max_row_id"] is None else max(ltel["ds_max_row_id"], r_hi)

            ds_sel_gpu: torch.Tensor | None = ctx["ds_sel_gpu"]
            if is_d2:
                if ds_sel_gpu is not None and ds_sel_gpu.numel() > 0:
                    h_ds_in = h_pre.index_select(0, ds_sel_gpu)
                    delta_ds, ds_st = adapter.compute_delta(h_ds_in, ds_rows_f32, ds_live_mask_cpu)
                    if delta_ds is not None:
                        h_out.index_add_(0, ds_sel_gpu, delta_ds)
                else:
                    ds_st = {
                        "n_tokens": 0,
                        "ds_live_tokens": 0,
                        "ds_gate_passed_tokens": 0,
                        "ds_residual_updates": 0,
                        "raw_gate_sum": 0.0,
                        "raw_gate_sq_sum": 0.0,
                        "raw_gate_max": 0.0,
                        "eff_gate_sum": 0.0,
                        "eff_gate_sq_sum": 0.0,
                        "eff_gate_max": 0.0,
                        "per_stream_gate_passed": [0, 0, 0, 0],
                        "per_stream_delta_sq_sum": [0.0, 0.0, 0.0, 0.0],
                        "pre_rms_sq_sum": 0.0,
                        "delta_rms_sq_sum": 0.0,
                        "post_rms_sq_sum": 0.0,
                        "cos_pre_post_sum": 0.0,
                        "nan_inf_count": 0,
                    }
            else:
                # Always query pre-injection h_pre[:t_actual] at THIS layer `index` independently!
                delta_ds, ds_st = adapter.compute_delta(h_pre[:t_actual], ds_rows_f32, ds_live_mask_cpu)
                if delta_ds is not None:
                    h_out[:t_actual].add_(delta_ds)

            ds_gate_trace = ds_st
            ctrl.telemetry["ds_live_tokens"] += ds_st["ds_live_tokens"]
            ctrl.telemetry["ds_gate_passed_tokens"] += ds_st["ds_gate_passed_tokens"]
            ctrl.telemetry["ds_residual_updates"] += ds_st["ds_residual_updates"]
            ctrl.telemetry["nan_inf_total"] += ds_st.get("nan_inf_count", 0)

            ltel["ds_live_tokens"] += ds_st["ds_live_tokens"]
            ltel["ds_gate_passed_tokens"] += ds_st["ds_gate_passed_tokens"]
            ltel["ds_residual_updates"] += ds_st["ds_residual_updates"]
            ltel["raw_gate_sum"] += ds_st.get("raw_gate_sum", 0.0)
            ltel["raw_gate_sq_sum"] += ds_st.get("raw_gate_sq_sum", 0.0)
            ltel["raw_gate_max"] = max(ltel["raw_gate_max"], ds_st.get("raw_gate_max", 0.0))
            ltel["eff_gate_sum"] += ds_st.get("eff_gate_sum", 0.0)
            ltel["eff_gate_sq_sum"] += ds_st.get("eff_gate_sq_sum", 0.0)
            ltel["eff_gate_max"] = max(ltel["eff_gate_max"], ds_st.get("eff_gate_max", 0.0))
            ps_gp = ds_st.get("per_stream_gate_passed", [0, 0, 0, 0])
            ps_dsq = ds_st.get("per_stream_delta_sq_sum", [0.0, 0.0, 0.0, 0.0])
            for s in range(4):
                ltel["per_stream_gate_passed"][s] += ps_gp[s]
                ltel["per_stream_delta_sq_sum"][s] += ps_dsq[s]
            ltel["pre_rms_sq_sum"] += ds_st.get("pre_rms_sq_sum", 0.0)
            ltel["delta_rms_sq_sum"] += ds_st.get("delta_rms_sq_sum", 0.0)
            ltel["post_rms_sq_sum"] += ds_st.get("post_rms_sq_sum", 0.0)
            ltel["cos_pre_post_sum"] += ds_st.get("cos_pre_post_sum", 0.0)
            ltel["nan_inf_count"] += ds_st.get("nan_inf_count", 0)

        if ctrl.trace_enabled and len(ctrl.trace_records) < 256:
            hp_s = h_pre[:t_actual]
            ho_s = h_out[:t_actual]
            hd_s = (ho_s.float() - hp_s.float()).to(dtype=hp_s.dtype)
            ds_slot_tr = _prov_ds_slot(prov) if _prov_has_ds(prov) else None
            rids_sample: list[Any] = []
            if ds_slot_tr is not None and ds_slot_tr in ctx["ds_rids_tensor_by_slot"]:
                rids_sample = ctx["ds_rids_tensor_by_slot"][ds_slot_tr][: min(4, t_actual)].tolist()
            elif _prov_has_hy(prov) and index in ctx["hash_indices"] and ctx["hashes_cpu"] is not None:
                hidx = ctx["hash_indices"][index]
                rids_sample = ctx["hashes_cpu"][hidx, : min(4, t_actual)].tolist()
            ctrl.trace_records.append(
                {
                    "step": ctrl.telemetry["steps"],
                    "phase": ctx["step_phase"],
                    "mode": ctx["mode"],
                    "layer_id_0based": index,
                    "provider": prov,
                    "donor_table_id": (f"D{1 if ds_slot_tr == 0 else 14}" if ds_slot_tr is not None else ("NATIVE" if _prov_has_hy(prov) else "OFF")),
                    "t_actual": t_actual,
                    "token_ids_head": ctx["ids_cpu"][: min(8, len(ctx["ids_cpu"]))],
                    "hash_row_ids_head": rids_sample,
                    "pre_hidden_sha256": _bf16_tensor_sha256(hp_s),
                    "delta_sha256": _bf16_tensor_sha256(hd_s),
                    "post_hidden_sha256": _bf16_tensor_sha256(ho_s),
                    "pre_rms": round(float(hp_s.float().pow(2).mean().sqrt().item()), 6) if t_actual > 0 else 0.0,
                    "delta_rms": round(float((ho_s.float() - hp_s.float()).pow(2).mean().sqrt().item()), 6) if t_actual > 0 else 0.0,
                    "post_rms": round(float(ho_s.float().pow(2).mean().sqrt().item()), 6) if t_actual > 0 else 0.0,
                    "gate_stats": ds_gate_trace,
                }
            )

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

        ctrl = get_controller()
        hash_indices = {
            layer_id - 1: index for index, layer_id in enumerate(self.config.engram_layer_ids)
        }
        mode_layers = MODE_SPECS[ctrl.mode]["layers"]
        hook_indices = set(hash_indices.keys()) | set(mode_layers.keys())
        fused = self.uses_fused_ihc()
        carry = None

        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            if index in hook_indices:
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
        alpha_override: float | dict[Any, float] | None = None,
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
        snap = json.loads(json.dumps(ctrl.telemetry))
        if reset:
            ctrl.telemetry = ctrl._empty_telemetry()
            ctrl.baseline_mem = read_meminfo_snapshot()
        return snap

    def _worker_set_engram_trace(self: Any, enabled: bool = True, clear: bool = True) -> dict[str, Any]:
        ctrl = get_controller()
        if clear:
            ctrl.trace_records.clear()
        ctrl.trace_enabled = bool(enabled)
        return {"trace_enabled": ctrl.trace_enabled, "records": len(ctrl.trace_records)}

    def _worker_get_engram_trace(self: Any, clear: bool = False) -> list[dict[str, Any]]:
        ctrl = get_controller()
        out = list(ctrl.trace_records)
        if clear:
            ctrl.trace_records.clear()
        return out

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
    GpuWorker.set_engram_trace = _worker_set_engram_trace
    GpuWorker.get_engram_trace = _worker_get_engram_trace
    GpuWorker.drop_engram_caches = _worker_drop_engram_caches
    GpuWorker.get_kv_cache_groups_info = _worker_get_kv_cache_groups_info

    install._installed = True  # type: ignore[attr-defined]
