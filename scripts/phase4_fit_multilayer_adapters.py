"""Phase 4A: DS1214 2-Table Completeness Audit & Multi-Layer Frozen M4-Sparse Adapter Fitter.

Audits both DeepSeek-V4.1-Flash-1214 Engram tables (`D1 = blk.1`, `D14 = blk.14`) against official
DeepSeek `llama.cpp` teacher captures, captures frozen 32-layer Hy4.1-Flash activations at layers
`[1, 11, 14, 21, 31]` strictly on the benchmark-disjoint calibration corpus (`94 train + 15 val`),
and exports SHA-256-verified adapters under `adapters/phase4_registry/` plus `reports/phase4/adapter_manifest.json`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from hy4_engram_ssd.ds_adapter import DS1214HashMetadata, DSVocabTokenizer, Hy4RawByteVocab
from hy4_engram_ssd.native_reader import NativeEngramSSDReader, ensure_compiled_library
from hy4_engram_ssd.utf8_bridge import CausalRequestBridgeState
from phase2_extract_and_train_adapter import (
    DS_EMBD,
    DS_HC,
    FLT_EPSILON,
    HY4_BOS_ID,
    HY_EMBD,
    HY_HC,
    ROW_DIM,
    SENTINEL_BEND,
    engram_gate,
    extract_shared_lexical_anchors,
    rms_norm,
    topk_retrieval,
)

TARGET_HY_LAYERS: tuple[int, ...] = (1, 11, 14, 21, 31)
NATIVE_HY_LAYERS: frozenset[int] = frozenset({1, 11, 21, 31})
PRIMARY_FIXED_ALPHA: float = 0.0236
PRIMARY_TAU: float = 0.05


def read_full_2slot_ds_teacher_bin(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Read 2-slot official `llama.cpp` DS1214 teacher capture (`blk.1` + `blk.14`)."""
    sec: dict[str, dict[str, np.ndarray]] = {}
    with path.open("rb") as f:
        (ns,) = struct.unpack("<I", f.read(4))
        for _ in range(ns):
            (lid,) = struct.unpack("<I", f.read(4))
            sid = f.read(lid).decode("utf-8")
            if sid in sec:
                raise ValueError(f"Duplicate segment {sid!r} in {path}")
            (n,) = struct.unpack("<I", f.read(4))
            tokens = np.fromfile(f, dtype="<i4", count=n)
            bends = np.fromfile(f, dtype="<u4", count=n)
            x0 = np.fromfile(f, dtype="<f2", count=n * DS_HC * DS_EMBD).reshape(n, DS_HC, DS_EMBD)
            x1 = np.fromfile(f, dtype="<f2", count=n * DS_HC * DS_EMBD).reshape(n, DS_HC, DS_EMBD)
            lo0 = np.fromfile(f, dtype="<f2", count=n * DS_HC * DS_EMBD).reshape(n, DS_HC, DS_EMBD)
            lo1 = np.fromfile(f, dtype="<f2", count=n * DS_HC * DS_EMBD).reshape(n, DS_HC, DS_EMBD)
            dot0 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            dot1 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            g0 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            g1 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            for name, arr in (
                ("x0", x0),
                ("x1", x1),
                ("lo0", lo0),
                ("lo1", lo1),
                ("dot0", dot0),
                ("dot1", dot1),
                ("g0", g0),
                ("g1", g1),
            ):
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite teacher tensor {name} in {path} segment {sid}")
            sec[sid] = {
                "tokens": tokens,
                "bends": bends,
                "x": (x0, x1),
                "lo": (lo0, lo1),
                "dot": (dot0, dot1),
                "g": (g0, g1),
            }
        if f.tell() != path.stat().st_size:
            raise ValueError(f"Trailing bytes in {path}: {f.tell()} != {path.stat().st_size}")
    return sec


def verify_zero_benchmark_leakage(
    train_corpus: list[dict[str, Any]],
    val_corpus: list[dict[str, Any]],
    bench_data_dir: pathlib.Path,
) -> dict[str, Any]:
    """Fail-closed check ensuring 0% text/question overlap between calibration corpora and all 3 evaluation suites."""
    bench_questions: set[str] = set()
    counts: dict[str, int] = {}
    for fn in ("aa_omniscience_all.jsonl", "aa_omniscience_100.jsonl", "aaii_128.jsonl"):
        p = bench_data_dir / fn
        lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts[fn] = len(lines)
        for item in lines:
            q = " ".join(str(item["question"]).strip().lower().split())
            if len(q) >= 20:
                bench_questions.add(q[:80])

    cal_norm = [
        " ".join(str(item["text"]).strip().lower().split())
        for item in (train_corpus + val_corpus)
    ]
    overlaps = 0
    for q_pref in bench_questions:
        if any(q_pref in c for c in cal_norm):
            overlaps += 1
    if overlaps != 0:
        raise AssertionError(f"FATAL: Calibration corpus has {overlaps} overlaps with benchmark items!")
    return {
        "train_segments": len(train_corpus),
        "val_segments": len(val_corpus),
        "benchmark_files_checked": counts,
        "overlap_count": 0,
    }


def audit_ds1214_two_table_parity(
    ds_meta: DS1214HashMetadata,
    ds_assets_dir: pathlib.Path,
    ds_val_sec: dict[str, dict[str, np.ndarray]],
    reader: NativeEngramSSDReader,
) -> dict[str, Any]:
    """Audit Section 1: physical bounds, fail-closed cross-slot rejection, shuffle bounds, and official teacher parity."""
    assert ds_meta.num_slots == 2, f"Expected 2 DS1214 slots, got {ds_meta.num_slots}"
    b0 = ds_meta.slot_bounds(0)
    b1 = ds_meta.slot_bounds(1)
    assert b0 == (0, 384_006_168), f"Unexpected slot 0 bounds {b0}"
    assert b1 == (384_006_168, 768_022_850), f"Unexpected slot 1 bounds {b1}"

    # Verify fail-closed C++ boundary rejection when slot-0 row IDs are passed to slot-1 and vice versa
    sample_seg = next(iter(ds_val_sec.values()))
    sample_win = sample_seg["tokens"][:4].tolist()
    r0_sample = ds_meta.row_ids_from_donor_tokens(sample_win, dead=False, slot=0)
    r1_sample = ds_meta.row_ids_from_donor_tokens(sample_win, dead=False, slot=1)
    assert r0_sample != r1_sample
    assert all(b0[0] <= r < b0[1] for r in r0_sample)
    assert all(b1[0] <= r < b1[1] for r in r1_sample)

    cross_slot_rejected_0_into_1 = False
    try:
        reader.fetch_ds_slot_dequant(1, torch.tensor([r0_sample], dtype=torch.int64))
    except RuntimeError as exc:
        cross_slot_rejected_0_into_1 = "rc=-11" in str(exc)
    cross_slot_rejected_1_into_0 = False
    try:
        reader.fetch_ds_slot_dequant(0, torch.tensor([r1_sample], dtype=torch.int64))
    except RuntimeError as exc:
        cross_slot_rejected_1_into_0 = "rc=-11" in str(exc)
    if not (cross_slot_rejected_0_into_1 and cross_slot_rejected_1_into_0):
        raise AssertionError("C++ ds_fetch_q8_slot_dequant failed to reject cross-slot row IDs with rc=-11!")

    # Official DeepSeek teacher parity across all 15 validation segments (both blk.1 and blk.14)
    parity: dict[str, Any] = {
        "slot_0_bounds": list(b0),
        "slot_1_bounds": list(b1),
        "cross_slot_0_into_1_rejected_rc_minus11": cross_slot_rejected_0_into_1,
        "cross_slot_1_into_0_rejected_rc_minus11": cross_slot_rejected_1_into_0,
        "slots": {},
    }
    for slot, blk_name in ((0, "blk1"), (1, "blk14")):
        w_kv = torch.from_numpy(np.load(str(ds_assets_dir / f"ds41_{blk_name}_engram_kv_f16.npy")).astype(np.float32))
        w_g = torch.from_numpy(np.load(str(ds_assets_dir / f"ds41_{blk_name}_engram_gate_f32.npy")).astype(np.float32))
        w_k = w_kv[: DS_HC * DS_EMBD]
        dots_calc_all, dots_ref_all = [], []
        gates_calc_all, gates_ref_all = [], []
        min_rid_obs, max_rid_obs = 10**15, -1
        tot_lookups = 0
        for item in ds_val_sec.values():
            toks = item["tokens"]
            rids = [
                ds_meta.row_ids_from_donor_tokens(toks[max(0, i - 3) : i + 1].tolist(), dead=False, slot=slot)
                for i in range(len(toks))
            ]
            rids_t = torch.tensor(rids, dtype=torch.int64)
            min_rid_obs = min(min_rid_obs, int(rids_t.min().item()))
            max_rid_obs = max(max_rid_obs, int(rids_t.max().item()))
            rows_f32, m_fetch = reader.fetch_ds_slot_dequant(slot, rids_t, shuffled=False)
            # Also verify shuffled fetch succeeds and differs from unshuffled!
            rows_shuf, _ = reader.fetch_ds_slot_dequant(slot, rids_t, shuffled=True, shuffle_seed=1337)
            assert not torch.allclose(rows_f32, rows_shuf)
            tot_lookups += int(m_fetch["total_lookups"])
            keys = (rows_f32 @ w_k.T).view(-1, DS_HC, DS_EMBD)
            k_n = keys * torch.rsqrt(keys.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            x_t = torch.from_numpy(item["x"][slot].astype(np.float32))
            x_n = x_t * torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            dot_c = (x_n * w_g.unsqueeze(0) * k_n).sum(dim=-1) / (DS_EMBD ** 0.5)
            g_c = engram_gate(dot_c)
            dots_calc_all.append(dot_c[1:].flatten().numpy())
            dots_ref_all.append(item["dot"][slot][1:].flatten())
            gates_calc_all.append(g_c[1:].flatten().numpy())
            gates_ref_all.append(item["g"][slot][1:].flatten())
        dc = np.concatenate(dots_calc_all)
        dr = np.concatenate(dots_ref_all)
        gc = np.concatenate(gates_calc_all)
        gr = np.concatenate(gates_ref_all)
        corr_dot = float(np.corrcoef(dc, dr)[0, 1])
        corr_gate = float(np.corrcoef(gc, gr)[0, 1])
        mean_g_diff = float(np.mean(np.abs(gc - gr)))
        if corr_dot < 0.95 or mean_g_diff > 0.01:
            raise AssertionError(f"DS1214 teacher parity failed on slot={slot}: corr_dot={corr_dot}, diff={mean_g_diff}")
        parity["slots"][str(slot)] = {
            "donor_block": blk_name,
            "observed_min_row_id": min_rid_obs,
            "observed_max_row_id": max_rid_obs,
            "total_val_lookups": tot_lookups,
            "dot_pearson_r_vs_official_llamacpp": round(corr_dot, 6),
            "gate_pearson_r_vs_official_llamacpp": round(corr_gate, 6),
            "gate_mean_abs_diff_vs_official_llamacpp": round(mean_g_diff, 6),
        }
    return parity


def build_klayer_slice_dir(real_model_dir: pathlib.Path, out_dir: pathlib.Path, *, keep_n: int = 32) -> pathlib.Path:
    """Build 32-layer (`layers 0..31`) slice symlinked to real shards so layers 1, 11, 14, 21, 31 run in one pass."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        src = real_model_dir / fname
        if src.exists() and not (out_dir / fname).exists():
            os.symlink(src, out_dir / fname)

    cfg = json.loads((real_model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    orig_n = int(tcfg["num_hidden_layers"])
    tcfg["num_hidden_layers"] = keep_n
    tcfg["num_nextn_predict_layers"] = 0
    if "dfly_num_hidden_layers" in tcfg:
        tcfg["dfly_num_hidden_layers"] = 0
    for k, v in list(tcfg.items()):
        if isinstance(v, list) and len(v) == orig_n:
            tcfg[k] = v[:keep_n]
    tcfg["engram_layer_ids"] = [lid for lid in tcfg["engram_layer_ids"] if int(lid) <= keep_n]
    tcfg["engram_layer_head_vocab_sizes"] = {
        str(lid): tcfg["engram_layer_head_vocab_sizes"][str(lid)]
        for lid in tcfg["engram_layer_ids"]
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    idx = json.loads((real_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]

    def keep_tensor(name: str) -> bool:
        for pfx in ("model.layers.", "language_model.model.layers."):
            if name.startswith(pfx):
                lnum = name[len(pfx) :].split(".", 1)[0]
                return lnum.isdigit() and int(lnum) < keep_n
        if name.startswith(("model.dfly_layers.", "model.mtp_layers.", "vit.")):
            return False
        return True

    needed_by_shard: dict[str, list[str]] = {}
    all_by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        all_by_shard.setdefault(sh, []).append(k)
        if keep_tensor(k):
            needed_by_shard.setdefault(sh, []).append(k)

    new_wmap: dict[str, str] = {}
    filtered: dict[str, torch.Tensor] = {}
    for sh, keys in sorted(needed_by_shard.items()):
        if len(keys) == len(all_by_shard[sh]):
            dst = out_dir / sh
            if not dst.exists():
                os.symlink(real_model_dir / sh, dst)
            for k in keys:
                new_wmap[k] = sh
        else:
            with safe_open(str(real_model_dir / sh), framework="pt", device="cpu") as f:
                for k in keys:
                    filtered[k] = f.get_tensor(k)
                    new_wmap[k] = "slice-partial.safetensors"
    if filtered:
        save_file(filtered, str(out_dir / "slice-partial.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": idx.get("metadata", {}), "weight_map": new_wmap}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def capture_multilayer_hy4_splits(
    real_model_dir: pathlib.Path,
    train_corpus: list[dict[str, Any]],
    val_corpus: list[dict[str, Any]],
    ds_train_sec: dict[str, dict[str, np.ndarray]],
    ds_val_sec: dict[str, dict[str, np.ndarray]],
    hy_vocab: Hy4RawByteVocab,
    ds_tok: DSVocabTokenizer,
    ds_meta: DS1214HashMetadata,
    reader: NativeEngramSSDReader,
) -> tuple[dict[str, Any], dict[str, Any], list[float]]:
    """Capture frozen Hy4.1 activations at layers `[1, 11, 14, 21, 31]` in Mode A0 and Mode A4."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HY4_SSD_ENABLE"] = "1"
    os.environ["HY4_DETERMINISTIC_MOE"] = "1"
    os.environ["HY4_ENGRAM_MODE"] = "A0"

    import hy4_engram_ssd.vllm_patch as vllm_patch

    vllm_patch.install()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.distributed import get_pp_group
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.hy_v4.common.mrope import set_token_rope
    from vllm.models.hy_v4_flash.nvidia import model as hy_nv_model

    cap_box: dict[str, Any] = {
        "active": False,
        "h_pre": {},
        "h_post": {},
        "lo": {},
        "readout_prior": None,
    }

    orig_fwd = hy_nv_model.HYV4FlashModel.forward

    def capture_forward(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
        lookback_token_ids: Any = None,
    ) -> Any:
        if not cap_box["active"]:
            return orig_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids)

        ctrl = vllm_patch.get_controller()
        if cap_box["readout_prior"] is None:
            ro = [0.25, 0.25, 0.25, 0.25]
            for k_cand, p in self.hc_head.named_parameters():
                flat = p.detach().float().cpu().numpy().reshape(-1)
                if flat.size == 4 and ("base" in k_cand or "bias" in k_cand or "weight" in k_cand):
                    sig = 1.0 / (1.0 + np.exp(-flat.astype(np.float64))) + 1e-6
                    ro = [round(float(x / sig.sum()), 6) for x in sig]
                    break
            cap_box["readout_prior"] = ro

        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        for rotary_emb in self.rotary_embs:
            set_token_rope(rotary_emb, positions, hidden)

        num_engram_layers = len(self.config.engram_layer_ids)
        total_t = input_ids.numel()
        hashes = input_ids.new_empty(
            (num_engram_layers, total_t, self.engram_hash.offsets.shape[1]),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(
            input_ids, lookback_token_ids, self.engram_metadata_layer, hashes
        )
        self._ssd_dispatch_step(input_ids, positions, hashes)

        t_act = ctrl.current_step_num_actual if ctrl.current_step_num_actual > 0 else total_t
        hash_indices = {layer_id - 1: idx for idx, layer_id in enumerate(self.config.engram_layer_ids)}
        hook_set = set(hash_indices.keys()) | set(TARGET_HY_LAYERS)
        fused = self.uses_fused_ihc()
        carry = None

        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            if index in hook_set:
                if carry is not None:
                    hidden = self.layers[index - 1].hc_mlp_layer.post(*carry)
                    carry = None
                h_pre = layer.hc_attn_layer.prepare_input(hidden)
                h_out = h_pre.clone()
                if index in hash_indices:
                    self._ssd_apply_layer_engram_inplace(index, h_pre, h_out)
                if index in TARGET_HY_LAYERS:
                    cap_box["h_pre"][index] = h_pre[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)
                    cap_box["h_post"][index] = h_out[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)
                hidden = h_out

            if fused:
                carry = layer.forward_ihc_fused(positions, hidden, carry)
                if index in TARGET_HY_LAYERS:
                    lo_t = layer.hc_mlp_layer.post(*carry)
                    cap_box["lo"][index] = lo_t[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)
            else:
                hidden, _ = layer(positions, hidden, None)
                if index in TARGET_HY_LAYERS:
                    cap_box["lo"][index] = hidden[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)

        if carry is not None:
            output = self.hc_head.fused_post(*carry, self.norm) if get_pp_group().is_last_rank else None
            if output is not None:
                return output
            hidden = layer.hc_mlp_layer.post(*carry)
        return self.norm(self.hc_head(hidden))

    hy_nv_model.HYV4FlashModel.forward = capture_forward
    hf_tok = AutoTokenizer.from_pretrained(str(real_model_dir), trust_remote_code=True)
    work_tmp_root = pathlib.Path(os.environ.get("HY4_WORK_DIR", "/work")) / ".tmp_slice"
    work_tmp_root.mkdir(parents=True, exist_ok=True)
    slice_dir = pathlib.Path(tempfile.mkdtemp(prefix="hy4_phase4_32layer_", dir=str(work_tmp_root)))
    try:
        t_sl0 = time.perf_counter()
        build_klayer_slice_dir(real_model_dir, slice_dir, keep_n=32)
        print(f"Built 32-layer symlinked slice in {time.perf_counter() - t_sl0:.1f}s ({slice_dir})", flush=True)

        ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
        llm_kw: dict[str, Any] = {
            "model": str(slice_dir),
            "trust_remote_code": True,
            "language_model_only": True,
            "kv_cache_dtype": "fp8_ds_mla",
            "max_model_len": 4096,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 4096,
            "gpu_memory_utilization": 0.72,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "generation_config": "vllm",
            "disable_log_stats": True,
        }
        if "kv_cache_memory_bytes" in ea_fields:
            llm_kw["kv_cache_memory_bytes"] = 536_870_912
        if "enable_extensible_kv_cache" in ea_fields:
            llm_kw["enable_extensible_kv_cache"] = False

        llm = LLM(**llm_kw)
        sp_1tok = SamplingParams(temperature=0.0, max_tokens=1)

        def run_seg(tids: list[int], mode: str) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
            llm.collective_rpc("switch_engram_mode", args=(mode, None, False))
            cap_box["h_pre"] = {}
            cap_box["h_post"] = {}
            cap_box["lo"] = {}
            cap_box["active"] = True
            llm.generate([{"prompt_token_ids": tids}], sp_1tok, use_tqdm=False)
            cap_box["active"] = False
            hp = {l: cap_box["h_pre"][l].numpy() for l in TARGET_HY_LAYERS}
            ho = {l: cap_box["h_post"][l].numpy() for l in TARGET_HY_LAYERS}
            lo = {l: cap_box["lo"][l].numpy() for l in TARGET_HY_LAYERS}
            return hp, ho, lo

        def collect_split(split_name: str, corpus: list[dict[str, Any]], ds_sec: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
            t_sp0 = time.perf_counter()
            x_ds = {0: [], 1: []}
            lo_ds = {0: [], 1: []}
            g_ds = {0: [], 1: []}
            rids_ds = {0: [], 1: []}
            rows_ds = {0: [], 1: []}
            h_pre_a0 = {l: [] for l in TARGET_HY_LAYERS}
            lo_a0 = {l: [] for l in TARGET_HY_LAYERS}
            h_pre_nat = {l: [] for l in NATIVE_HY_LAYERS}
            h_post_nat = {l: [] for l in NATIVE_HY_LAYERS}
            hy_tids_all: list[np.ndarray] = []

            for item in sorted(corpus, key=lambda d: d["id"]):
                sid = item["id"]
                text: str = item["text"]
                raw_bytes = text.encode("utf-8")
                body_tids: list[int] = hf_tok.encode(text, add_special_tokens=False)
                tids = [HY4_BOS_ID] + body_tids
                hy_bends = np.empty(len(tids), dtype=np.uint32)
                hy_bends[0] = SENTINEL_BEND
                recon = bytearray()
                for idx_b, tid in enumerate(body_tids):
                    recon.extend(hy_vocab.decode_piece(int(tid)))
                    hy_bends[idx_b + 1] = len(recon)
                if bytes(recon) != raw_bytes:
                    raise ValueError(f"{sid}: byte roundtrip mismatch")

                st = CausalRequestBridgeState(req_id=sid, generation_id=1, prompt_token_ids=tids)
                seg_rids0: list[list[int]] = []
                seg_rids1: list[list[int]] = []
                seg_live = np.zeros(len(tids), dtype=np.bool_)
                for idx_t, tid in enumerate(tids):
                    _, _, dead, donor_ids = st.step_at_position(
                        idx_t,
                        int(tid),
                        decode_piece=hy_vocab.decode_piece,
                        is_control=hy_vocab.is_control,
                        donor_encode_utf8=ds_tok.encode_utf8,
                        need_donor_in_all_positions=True,
                        use_char_completion_parity=True,
                    )
                    if dead:
                        seg_rids0.append([-1] * 24)
                        seg_rids1.append([-1] * 24)
                    else:
                        r0 = ds_meta.row_ids_from_donor_tokens(donor_ids, dead=False, slot=0)
                        r1 = ds_meta.row_ids_from_donor_tokens(donor_ids, dead=False, slot=1)
                        live = any(r >= 0 for r in r0) and any(r >= 0 for r in r1)
                        seg_rids0.append(r0)
                        seg_rids1.append(r1)
                        seg_live[idx_t] = live

                ds_item = ds_sec[sid]
                bmap = {int(be): j for j, be in enumerate(ds_item["bends"]) if int(be) != SENTINEL_BEND}
                id_hy, id_ds = [], []
                for i, be in enumerate(hy_bends):
                    be_i = int(be)
                    if be_i != SENTINEL_BEND and seg_live[i] and be_i in bmap:
                        id_hy.append(i)
                        id_ds.append(bmap[be_i])
                if not id_hy:
                    continue

                hp_a0, _, lo_a0_seg = run_seg(tids, "A0")
                hp_nat, ho_nat, _ = run_seg(tids, "A4")

                id_hy_arr = np.array(id_hy, dtype=np.int64)
                id_ds_arr = np.array(id_ds, dtype=np.int64)
                r0_t = torch.tensor([seg_rids0[i] for i in id_hy], dtype=torch.int64)
                r1_t = torch.tensor([seg_rids1[i] for i in id_hy], dtype=torch.int64)
                rows0_f32, _ = reader.fetch_ds_slot_dequant(0, r0_t, shuffled=False)
                rows1_f32, _ = reader.fetch_ds_slot_dequant(1, r1_t, shuffled=False)
                rows0_np = rows0_f32.numpy().astype(np.float16)
                rows1_np = rows1_f32.numpy().astype(np.float16)
                nz = np.any(rows0_np != 0, axis=1) & np.any(rows1_np != 0, axis=1)
                if not np.all(nz):
                    id_hy_arr = id_hy_arr[nz]
                    id_ds_arr = id_ds_arr[nz]
                    r0_t = r0_t[torch.from_numpy(nz)]
                    r1_t = r1_t[torch.from_numpy(nz)]
                    rows0_np = rows0_np[nz]
                    rows1_np = rows1_np[nz]

                for s_idx, r_t, r_np in ((0, r0_t, rows0_np), (1, r1_t, rows1_np)):
                    x_ds[s_idx].append(ds_item["x"][s_idx][id_ds_arr])
                    lo_ds[s_idx].append(ds_item["lo"][s_idx][id_ds_arr])
                    g_ds[s_idx].append(ds_item["g"][s_idx][id_ds_arr])
                    rids_ds[s_idx].append(r_t.numpy())
                    rows_ds[s_idx].append(r_np)
                for l in TARGET_HY_LAYERS:
                    h_pre_a0[l].append(hp_a0[l][id_hy_arr])
                    lo_a0[l].append(lo_a0_seg[l][id_hy_arr])
                for l in NATIVE_HY_LAYERS:
                    h_pre_nat[l].append(hp_nat[l][id_hy_arr])
                    h_post_nat[l].append(ho_nat[l][id_hy_arr])
                hy_tids_all.append(np.array(tids, dtype=np.int32)[id_hy_arr])

            print(f"[{split_name}] Captured {len(corpus)} segments across 5 layers in {time.perf_counter()-t_sp0:.1f}s", flush=True)
            return {
                "x_ds": {s: np.concatenate(x_ds[s]) for s in (0, 1)},
                "lo_ds": {s: np.concatenate(lo_ds[s]) for s in (0, 1)},
                "g_ds": {s: np.concatenate(g_ds[s]) for s in (0, 1)},
                "rids": {s: np.concatenate(rids_ds[s]) for s in (0, 1)},
                "rows": {s: np.concatenate(rows_ds[s]) for s in (0, 1)},
                "h_pre_a0": {l: np.concatenate(h_pre_a0[l]) for l in TARGET_HY_LAYERS},
                "lo_a0": {l: np.concatenate(lo_a0[l]) for l in TARGET_HY_LAYERS},
                "h_pre_nat": {l: np.concatenate(h_pre_nat[l]) for l in NATIVE_HY_LAYERS},
                "h_post_nat": {l: np.concatenate(h_post_nat[l]) for l in NATIVE_HY_LAYERS},
                "hy_tids": np.concatenate(hy_tids_all),
            }

        tr_split = collect_split("train", train_corpus, ds_train_sec)
        va_split = collect_split("val", val_corpus, ds_val_sec)
        ro_prior = list(cap_box["readout_prior"] or [0.25, 0.25, 0.25, 0.25])
        del llm
        torch.cuda.empty_cache()
        return tr_split, va_split, ro_prior
    finally:
        hy_nv_model.HYV4FlashModel.forward = orig_fwd
        shutil.rmtree(slice_dir, ignore_errors=True)


def fit_single_pair_adapter(
    *,
    pair_id: str,
    ds_slot: int,
    hy_layer: int,
    tr_split: dict[str, Any],
    va_split: dict[str, Any],
    readout_prior: list[float],
    lex: dict[str, torch.Tensor],
    ds_assets_dir: pathlib.Path,
    reader: NativeEngramSSDReader,
    out_dir: pathlib.Path,
    device: torch.device,
    distill_native: bool = False,
    shared_subspace_from: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit (or fold shared subspace for) `(ds_slot, hy_layer)` and export SHA-256-verified adapter directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blk_name = "blk1" if ds_slot == 0 else "blk14"
    w_kv_ds = np.load(str(ds_assets_dir / f"ds41_{blk_name}_engram_kv_f16.npy")).astype(np.float32)
    w_k_ds = torch.from_numpy(w_kv_ds[: DS_HC * DS_EMBD]).to(device)
    w_v_ds = torch.from_numpy(w_kv_ds[DS_HC * DS_EMBD :]).to(device)

    rng = np.random.default_rng(2026)
    n_lex = int(lex["count"].item())
    perm = rng.permutation(n_lex)
    nv = n_lex // 10
    iv, it = perm[:nv], perm[nv:]
    ds_emb_tr, ds_emb_va = lex["ds_emb"][it], lex["ds_emb"][iv]
    hy_emb_tr, hy_emb_va = lex["hy_emb"][it], lex["hy_emb"][iv]
    ds_out_tr, ds_out_va = lex["ds_out"][it], lex["ds_out"][iv]
    hy_out_tr, hy_out_va = lex["hy_out"][it], lex["hy_out"][iv]

    x_ds_tr = torch.from_numpy(tr_split["x_ds"][ds_slot]).to(device, torch.float32)
    x_ds_va = torch.from_numpy(va_split["x_ds"][ds_slot]).to(device, torch.float32)
    lo_ds_tr = torch.from_numpy(tr_split["lo_ds"][ds_slot]).to(device, torch.float32)
    lo_ds_va = torch.from_numpy(va_split["lo_ds"][ds_slot]).to(device, torch.float32)
    g_ds_tr = torch.from_numpy(tr_split["g_ds"][ds_slot]).to(device, torch.float32)

    h_pre_tr = torch.from_numpy(tr_split["h_pre_a0"][hy_layer]).to(device, torch.float32)
    h_pre_va = torch.from_numpy(va_split["h_pre_a0"][hy_layer]).to(device, torch.float32)
    lo_a0_tr = torch.from_numpy(tr_split["lo_a0"][hy_layer]).to(device, torch.float32)
    lo_a0_va = torch.from_numpy(va_split["lo_a0"][hy_layer]).to(device, torch.float32)
    rows_tr = torch.from_numpy(tr_split["rows"][ds_slot]).to(device, torch.float32)
    rows_va = torch.from_numpy(va_split["rows"][ds_slot]).to(device, torch.float32)

    # Pure A0 4-stream write mask from A0 block-update dynamic excess (p95 - p50) — zero Native Engram leakage!
    if shared_subspace_from is not None:
        stream_mask = list(shared_subspace_from["stream_mask"])
    else:
        pure_blk_delta = (lo_a0_tr - h_pre_tr).detach().cpu().numpy()
        tok_s_rms = np.sqrt(np.mean(pure_blk_delta ** 2, axis=-1))
        dyn_ex = [
            max(1e-6, float(np.quantile(tok_s_rms[:, s], 0.95) - np.quantile(tok_s_rms[:, s], 0.50)))
            for s in range(4)
        ]
        dyn_sum = sum(dyn_ex)
        stream_mask = [round(x / dyn_sum, 6) for x in dyn_ex]

    sm_2d = torch.tensor(stream_mask, device=device, dtype=torch.float32).view(1, 4)
    sm_t = sm_2d.view(1, 4, 1)
    ro_t = torch.tensor(readout_prior, device=device, dtype=torch.float32).view(1, 4, 1)

    va_rids_t = torch.from_numpy(va_split["rids"][ds_slot]).to(torch.int64)
    shuf_rows_va: dict[int, torch.Tensor] = {}
    shuf_k_ds_va: dict[int, torch.Tensor] = {}
    for s_seed in (42, 43, 44):
        r_shuf_f32, _ = reader.fetch_ds_slot_dequant(ds_slot, va_rids_t, shuffled=True, shuffle_seed=s_seed)
        r_shuf_gpu = r_shuf_f32.to(device=device, dtype=torch.float32)
        shuf_rows_va[s_seed] = r_shuf_gpu
        with torch.no_grad():
            shuf_k_ds_va[s_seed] = (r_shuf_gpu @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)

    q_tr_n = rms_norm(h_pre_tr)
    q_va_n = rms_norm(h_pre_va)

    if shared_subspace_from is not None:
        best_state = {
            "Q_eff": shared_subspace_from["Q_eff"].to(device),
            "S_K": shared_subspace_from["S_K"].to(device),
            "w_g": shared_subspace_from["w_g"].to(device),
            "epoch": int(shared_subspace_from["epoch"]),
        }
        w_align = shared_subspace_from["w_align"].to(device)
        r2_du = float(shared_subspace_from["r2_du"])
        ret_e = dict(shared_subspace_from["ret_e"])
        ret_o = dict(shared_subspace_from["ret_o"])
    else:
        with torch.no_grad():
            k_ds_tr = (rows_tr @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)
            k_ds_va = (rows_va @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)

        g_tr_mean = g_ds_tr.mean(dim=1)
        q90_g = float(torch.quantile(g_tr_mean, 0.90).item())
        q75_g = float(torch.quantile(g_tr_mean, 0.75).item())

        torch.manual_seed(4040 + ds_slot * 100 + hy_layer)
        rank_lr = 16
        q_0 = torch.nn.Parameter(torch.empty(HY_EMBD, DS_EMBD, device=device))
        torch.nn.init.orthogonal_(q_0)
        u_lr = torch.nn.Parameter(torch.zeros(HY_HC, HY_EMBD, rank_lr, device=device))
        v_lr = torch.nn.Parameter(0.02 * torch.randn(HY_HC, rank_lr, DS_EMBD, device=device))
        s_k = torch.nn.Parameter(
            torch.eye(DS_HC, device=device) * 0.75
            + torch.full((HY_HC, DS_HC), 0.25 / DS_HC, device=device)
            + 0.02 * torch.randn(HY_HC, DS_HC, device=device)
        )
        w_g = torch.nn.Parameter(torch.full((HY_HC, HY_EMBD), 0.8, device=device))

        opt = torch.optim.AdamW(
            [
                {"params": [q_0, s_k, w_g], "weight_decay": 3e-2},
                {"params": [u_lr, v_lr], "weight_decay": 1e-1},
            ],
            lr=5e-3,
        )
        n_tr, bs, epochs = rows_tr.shape[0], 512, 45
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n_tr + bs - 1) // bs))
        eye_hy = torch.eye(HY_EMBD, device=device)

        def current_q_eff() -> torch.Tensor:
            return q_0.unsqueeze(0) + torch.bmm(u_lr, v_lr)

        def fwd_k4(kd: torch.Tensor) -> torch.Tensor:
            mixed = torch.einsum("sj,bjd->bsd", s_k, kd)
            proj = torch.einsum("bsd,sod->bso", mixed, current_q_eff())
            return rms_norm(proj)

        best_sel = -1e9
        best_state = {}
        for ep in range(epochs):
            perm_b = torch.randperm(n_tr, device=device)
            for step_i, i in enumerate(range(0, n_tr, bs)):
                idx = perm_b[i : i + bs]
                b_len = len(idx)
                if b_len < 128:
                    continue
                qx = q_tr_n[idx]
                kd = k_ds_tr[idx]
                gt_s = g_ds_tr[idx]
                gt_m = g_tr_mean[idx]

                k4 = fwd_k4(kd)
                xq = qx * w_g.unsqueeze(0)
                xq_flat = F.normalize((xq * sm_t).sum(dim=1), dim=-1)
                k4_flat = F.normalize((k4 * sm_t).sum(dim=1), dim=-1)
                sim = (xq_flat @ k4_flat.T) * 16.0
                labels = torch.arange(b_len, device=device)
                loss_nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

                dp = (xq * k4).sum(dim=-1) / (HY_EMBD ** 0.5)
                shift = int(torch.randint(1, b_len, (1,), device=device).item())
                dn = (xq * torch.roll(k4, shifts=shift, dims=0)).sum(dim=-1) / (HY_EMBD ** 0.5)

                loss_neg = 3.5 * F.relu(dn - (-11.5)).pow(2).mean()
                tgt = -9.5 + 9.0 * (gt_s / max(q90_g, 0.04)).clamp(0.0, 1.0)
                act = (gt_m > q75_g).float().unsqueeze(1)
                loss_pos = ((0.5 + 2.0 * act) * F.smooth_l1_loss(dp, tgt, reduction="none", beta=2.0)).mean()
                loss_m = ((0.5 + 2.5 * act) * F.relu(9.0 - (dp - dn))).mean()
                if step_i % 4 == 0:
                    qqt = q_0 @ q_0.T
                    loss_orth = 0.02 * ((qqt - eye_hy).pow(2).sum() / HY_EMBD)
                else:
                    loss_orth = torch.tensor(0.0, device=device)

                loss = 2.5 * loss_nce + loss_neg + loss_pos + loss_m + loss_orth
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q_0, u_lr, v_lr, s_k, w_g], 2.0)
                opt.step()
                sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                with torch.no_grad():
                    kv_t = fwd_k4(k_ds_va)
                    kv_s = fwd_k4(shuf_k_ds_va[42])
                    gt_v = engram_gate((q_va_n * kv_t * w_g.unsqueeze(0)).sum(dim=-1) / (HY_EMBD ** 0.5))
                    gs_v = engram_gate((q_va_n * kv_s * w_g.unsqueeze(0)).sum(dim=-1) / (HY_EMBD ** 0.5))
                    eff_t = (F.relu(gt_v - PRIMARY_TAU) * sm_2d).sum(dim=-1)
                    eff_s = (F.relu(gs_v - PRIMARY_TAU) * sm_2d).sum(dim=-1)
                    at_t = float((eff_t > 0.0).float().mean().item())
                    at_s = float((eff_s > 0.0).float().mean().item())
                    max_stream_shuf = float((gs_v > PRIMARY_TAU).float().mean(dim=0).max().item())
                    sel = (
                        (at_t - 6.0 * at_s - 4.0 * max_stream_shuf)
                        + 2.0 * (float(eff_t.mean().item()) / max(float(eff_s.mean().item()), 1e-6))
                    )
                    if sel > best_sel:
                        best_sel = sel
                        best_state = {
                            "Q_eff": current_q_eff().detach().clone(),
                            "S_K": s_k.detach().clone(),
                            "w_g": w_g.detach().clone(),
                            "epoch": ep + 1,
                        }

        with torch.no_grad():
            x_ds_tr_n = rms_norm(x_ds_tr.mean(dim=1))
            du_ds_tr_n = rms_norm((lo_ds_tr - x_ds_tr).mean(dim=1))
            du_ds_va_n = rms_norm((lo_ds_va - x_ds_va).mean(dim=1))

            hy_pre_tr_n = rms_norm((h_pre_tr * ro_t).sum(dim=1))
            du_hy_tr_n = rms_norm(((lo_a0_tr - h_pre_tr) * ro_t).sum(dim=1))
            du_hy_va_n = rms_norm(((lo_a0_va - h_pre_va) * ro_t).sum(dim=1))

            xtx_e = (ds_emb_tr.T @ ds_emb_tr) / ds_emb_tr.shape[0]
            xty_e = (ds_emb_tr.T @ hy_emb_tr) / ds_emb_tr.shape[0]
            xtx_o = (ds_out_tr.T @ ds_out_tr) / ds_out_tr.shape[0]
            xty_o = (ds_out_tr.T @ hy_out_tr) / ds_out_tr.shape[0]
            xtx_x = (x_ds_tr_n.T @ x_ds_tr_n) / x_ds_tr_n.shape[0]
            xty_x = (x_ds_tr_n.T @ hy_pre_tr_n) / x_ds_tr_n.shape[0]
            xtx_d = (du_ds_tr_n.T @ du_ds_tr_n) / du_ds_tr_n.shape[0]
            xty_d = (du_ds_tr_n.T @ du_hy_tr_n) / du_ds_tr_n.shape[0]
            eye = torch.eye(DS_EMBD, device=device)

            if distill_native and hy_layer in NATIVE_HY_LAYERS:
                # Isolated knowledge-distillation condition ONLY (explicitly tagged distillation_used=True!)
                hp_nat_tr = torch.from_numpy(tr_split["h_pre_nat"][hy_layer]).to(device, torch.float32)
                ho_nat_tr = torch.from_numpy(tr_split["h_post_nat"][hy_layer]).to(device, torch.float32)
                nat_du_tr_n = rms_norm(((ho_nat_tr - hp_nat_tr) * ro_t).sum(dim=1))
                v_ds_raw_n = rms_norm(rows_tr @ w_v_ds.T)
                xtx_n = (v_ds_raw_n.T @ v_ds_raw_n) / v_ds_raw_n.shape[0]
                xty_n = (v_ds_raw_n.T @ nat_du_tr_n) / v_ds_raw_n.shape[0]
                w_align = torch.linalg.solve(
                    0.05 * xtx_e + 0.35 * xtx_o + 0.10 * xtx_x + 0.20 * xtx_d + 0.30 * xtx_n + 1e-4 * eye,
                    0.05 * xty_e + 0.35 * xty_o + 0.10 * xty_x + 0.20 * xty_d + 0.30 * xty_n,
                )
            else:
                we, wo, wx, wd, lam = 0.10, 0.50, 0.10, 0.30, 1e-4
                w_align = torch.linalg.solve(
                    we * xtx_e + wo * xtx_o + wx * xtx_x + wd * xtx_d + lam * eye,
                    we * xty_e + wo * xty_o + wx * xty_x + wd * xty_d,
                )

            ret_e = topk_retrieval(ds_emb_va[:2048] @ w_align, hy_emb_va[:2048], (1, 5))
            ret_o = topk_retrieval(ds_out_va[:2048] @ w_align, hy_out_va[:2048], (1, 5))
            r2_du = 1.0 - (
                (du_ds_va_n @ w_align - du_hy_va_n).pow(2).sum().item() / du_hy_va_n.pow(2).sum().item()
            )

    with torch.no_grad():
        wk4_ds = w_k_ds.reshape(DS_HC, DS_EMBD, ROW_DIM)
        wkm = torch.einsum("sj,jdr->sdr", best_state["S_K"], wk4_ds)
        wk_full = torch.bmm(best_state["Q_eff"], wkm).reshape(HY_HC * HY_EMBD, ROW_DIM)
        wg_full = best_state["w_g"].contiguous()

        w_v_hy = w_align.T @ w_v_ds
        r_mean_tr = rows_tr.mean(dim=0)
        r_mean_norm2 = float(r_mean_tr.pow(2).sum().item())
        if r_mean_norm2 > 1e-8:
            w_v_hy = w_v_hy - torch.outer(w_v_hy @ r_mean_tr, r_mean_tr) / r_mean_norm2
        wv_rms = float(w_v_hy.pow(2).mean().sqrt().item())
        if wv_rms > 0:
            w_v_hy = w_v_hy * (0.05 / wv_rms)

        w_kv_fp32_pre = torch.cat([wk_full, w_v_hy], dim=0)
        kv_f16_np = w_kv_fp32_pre.cpu().numpy().astype(np.float16)
        wg_f32_np = wg_full.cpu().numpy().astype(np.float32)
        w_kv_rt = torch.from_numpy(kv_f16_np).to(device=device, dtype=torch.float32)

        # Compute train-only Native-RMS-matched alpha (strictly for F1_ALPHA_NATRMS sensitivity condition!)
        kv_tr = F.linear(rows_tr, w_kv_rt).view(-1, 5, HY_EMBD)
        k_tr_rt = rms_norm(kv_tr[:, :4, :])
        v_tr_rt = rms_norm(kv_tr[:, 4, :])
        dot_tr = (q_tr_n * wg_full.unsqueeze(0) * k_tr_rt).sum(dim=-1) / (HY_EMBD ** 0.5)
        eff_g_tr = F.relu(engram_gate(dot_tr) - PRIMARY_TAU).unsqueeze(-1) * sm_t
        active_tr = eff_g_tr.max(dim=1).values.squeeze(-1) > 0.0
        nat_rms_tr = None
        if hy_layer in NATIVE_HY_LAYERS:
            hp_nat_tr = torch.from_numpy(tr_split["h_pre_nat"][hy_layer]).to(device, torch.float32)
            ho_nat_tr = torch.from_numpy(tr_split["h_post_nat"][hy_layer]).to(device, torch.float32)
            # Dynamic active native RMS = sqrt(max(0, rms_all^2 - p50_static_floor^2))
            nd_tr = ho_nat_tr - hp_nat_tr
            tok_nd_rms = nd_tr.pow(2).mean(dim=(1, 2)).sqrt()
            p50_floor = float(torch.quantile(tok_nd_rms, 0.50).item())
            tot_nd_rms = float(nd_tr.pow(2).mean().sqrt().item())
            nat_rms_tr = float((max(1e-8, tot_nd_rms**2 - p50_floor**2)) ** 0.5)

        if int(active_tr.sum().item()) > 0 and nat_rms_tr is not None:
            unit_delta_all = eff_g_tr * v_tr_rt.unsqueeze(1)
            unit_all_rms = float(unit_delta_all.pow(2).mean().sqrt().item())
            rel_unit = unit_delta_all[active_tr].flatten(1).norm(dim=-1) / h_pre_tr[active_tr].flatten(1).norm(dim=-1).clamp_min(1e-6)
            p99_unit = float(torch.quantile(rel_unit, 0.99).item())
            alpha_cap = 0.25 / max(p99_unit, 1e-6)
            alpha_natrms = round(min(4.0, alpha_cap, nat_rms_tr / max(unit_all_rms, 1e-6)), 4)
        else:
            alpha_natrms = PRIMARY_FIXED_ALPHA

        # Validation split diagnostics (Section 4 mandatory fields)
        kv_va = F.linear(rows_va, w_kv_rt).view(-1, 5, HY_EMBD)
        k_va_rt = rms_norm(kv_va[:, :4, :])
        v_va_rt = rms_norm(kv_va[:, 4, :])
        raw_g_va = engram_gate((q_va_n * wg_full.unsqueeze(0) * k_va_rt).sum(dim=-1) / (HY_EMBD ** 0.5))
        eff_g_va = F.relu(raw_g_va - PRIMARY_TAU).unsqueeze(-1) * sm_t
        fired_va = eff_g_va.max(dim=1).values.squeeze(-1) > 0.0
        delta_va = PRIMARY_FIXED_ALPHA * eff_g_va * v_va_rt.unsqueeze(1)
        post_va = h_pre_va + delta_va

        tr_row_hashes = {hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in tr_split["rows"][ds_slot]}
        va_unseen_mask = torch.tensor(
            [hashlib.blake2b(r.tobytes(), digest_size=16).digest() not in tr_row_hashes for r in va_split["rows"][ds_slot]],
            device=device,
            dtype=torch.bool,
        )

        shuf_rates: dict[str, float] = {}
        for s_seed, r_shuf_gpu in shuf_rows_va.items():
            kv_s = F.linear(r_shuf_gpu, w_kv_rt).view(-1, 5, HY_EMBD)
            g_s = engram_gate((q_va_n * wg_full.unsqueeze(0) * rms_norm(kv_s[:, :4, :])).sum(dim=-1) / (HY_EMBD ** 0.5))
            eff_s = F.relu(g_s - PRIMARY_TAU).unsqueeze(-1) * sm_t
            shuf_rates[str(s_seed)] = round(float((eff_s.max(dim=1).values.squeeze(-1) > 0.0).float().mean().item()), 6)

        du_hy_va_raw = ((lo_a0_va - h_pre_va) * ro_t).sum(dim=1)
        fired_unseen = fired_va & va_unseen_mask
        if int(fired_unseen.sum().item()) > 0:
            cos_val_du = round(
                float(F.cosine_similarity(v_va_rt[fired_unseen], du_hy_va_raw[fired_unseen], dim=-1).mean().item()),
                6,
            )
        else:
            cos_val_du = 0.0
        cos_pre_post = round(
            float(F.cosine_similarity(h_pre_va.flatten(1), post_va.flatten(1), dim=-1).mean().item()),
            6,
        )
        pre_rms = float(h_pre_va.pow(2).mean().sqrt().item())
        del_rms = float(delta_va.pow(2).mean().sqrt().item())
        del_active_rms = float(delta_va[fired_va].pow(2).mean().sqrt().item()) if int(fired_va.sum().item()) > 0 else 0.0
        post_rms = float(post_va.pow(2).mean().sqrt().item())

        kv_bytes = kv_f16_np.tobytes()
        gt_bytes = wg_f32_np.tobytes()
        comb_sha = hashlib.sha256(kv_bytes + gt_bytes).hexdigest()
        (out_dir / "adapter_hy4_slot0_kv_f16.bin").write_bytes(kv_bytes)
        (out_dir / "adapter_hy4_slot0_gate_f32.bin").write_bytes(gt_bytes)

        cfg = {
            "schema": "hy4-ds1214-m4-sparse-adapter/v4-phase4",
            "pair_id": pair_id,
            "donor_model": "DeepSeek-V4.1-Flash-1214-engram-Q8_0",
            "donor_slot": ds_slot,
            "donor_layer_0based": 1 if ds_slot == 0 else 14,
            "recipient_model": "RadixArk/Hy4.1-flash-NVFP4",
            "layer_index_0based": hy_layer,
            "hc_streams": 4,
            "hidden_size": 3072,
            "row_dim": 6144,
            "tau": PRIMARY_TAU,
            "alpha": PRIMARY_FIXED_ALPHA,
            "alpha_native_rms_matched": alpha_natrms,
            "v_scale": 1.0,
            "unit_rms_val": True,
            "eps": FLT_EPSILON,
            "stream_mask": stream_mask,
            "distillation_used": bool(distill_native),
            "shared_subspace": bool(shared_subspace_from is not None),
            "calibration_split": "train",
            "weights_sha256": comb_sha,
        }
        (out_dir / "hy4_adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        manifest_entry = {
            "pair_id": pair_id,
            "adapter_dir": str(out_dir),
            "weights_sha256": comb_sha,
            "donor_table": f"D{1 if ds_slot == 0 else 14}",
            "donor_slot": ds_slot,
            "recipient_layer_0based": hy_layer,
            "distillation_used": bool(distill_native),
            "shared_subspace": bool(shared_subspace_from is not None),
            "projection_dimensions": {
                "w_key": [4, 3072, 6144],
                "w_value": [3072, 6144],
                "w_kv_packed_fp16": [15360, 6144],
                "w_gate_fp32": [4, 3072],
            },
            "calibration_sample_count": int(rows_tr.shape[0]),
            "held_out_sample_count": int(rows_va.shape[0]),
            "held_out_unseen_sample_count": int(va_unseen_mask.sum().item()),
            "best_gate_epoch": int(best_state["epoch"]),
            "projection_r2_pure_block_du": round(float(r2_du), 6),
            "lexical_retrieval_emb": ret_e,
            "lexical_retrieval_out": ret_o,
            "cosine_similarity_unseen_value_vs_block_du": cos_val_du,
            "cosine_similarity_pre_vs_post_residual": cos_pre_post,
            "gate_pass_rate_val_true": round(float(fired_va.float().mean().item()), 6),
            "gate_pass_rate_val_shuffled_splitmix64": shuf_rates,
            "raw_gate_distribution_val": {
                "mean": round(float(raw_g_va.mean().item()), 6),
                "std": round(float(raw_g_va.std().item()), 6),
                "p50": round(float(torch.quantile(raw_g_va.flatten(), 0.50).item()), 6),
                "p90": round(float(torch.quantile(raw_g_va.flatten(), 0.90).item()), 6),
                "p99": round(float(torch.quantile(raw_g_va.flatten(), 0.99).item()), 6),
                "max": round(float(raw_g_va.max().item()), 6),
            },
            "effective_gate_distribution_val": {
                "mean": round(float(eff_g_va.mean().item()), 6),
                "p90": round(float(torch.quantile(eff_g_va.flatten(), 0.90).item()), 6),
                "p99": round(float(torch.quantile(eff_g_va.flatten(), 0.99).item()), 6),
                "max": round(float(eff_g_va.max().item()), 6),
            },
            "stream_mask": stream_mask,
            "stream_wise_gate_pass_rate_val": [
                round(float((raw_g_va[:, s] > PRIMARY_TAU).float().mean().item()), 6) for s in range(4)
            ],
            "per_stream_pre_residual_rms_val": [
                round(float(h_pre_va[:, s, :].pow(2).mean().sqrt().item()), 6) for s in range(4)
            ],
            "per_stream_delta_rms_val": [
                round(float(delta_va[:, s, :].pow(2).mean().sqrt().item()), 6) for s in range(4)
            ],
            "pre_injection_residual_rms_val": round(pre_rms, 6),
            "injection_delta_rms_all_val": round(del_rms, 6),
            "injection_delta_rms_active_val": round(del_active_rms, 6),
            "post_injection_residual_rms_val": round(post_rms, 6),
            "delta_to_residual_rms_ratio_all_val": round(del_rms / max(pre_rms, 1e-8), 6),
            "delta_to_residual_rms_ratio_active_val": round(del_active_rms / max(pre_rms, 1e-8), 6),
            "alpha_primary_fixed": PRIMARY_FIXED_ALPHA,
            "alpha_native_rms_matched_train": alpha_natrms,
            "native_dynamic_delta_rms_train": round(nat_rms_tr, 6) if nat_rms_tr is not None else None,
        }
        subspace_export = {
            "Q_eff": best_state["Q_eff"].detach().cpu(),
            "S_K": best_state["S_K"].detach().cpu(),
            "w_g": best_state["w_g"].detach().cpu(),
            "epoch": best_state["epoch"],
            "w_align": w_align.detach().cpu(),
            "stream_mask": stream_mask,
            "r2_du": r2_du,
            "ret_e": ret_e,
            "ret_o": ret_o,
        }
        print(
            f"  [FIT {pair_id}] sha={comb_sha[:12]} r2={r2_du:.4f} true_fire={manifest_entry['gate_pass_rate_val_true']:.4f} "
            f"shuf42={shuf_rates['42']:.4f} delta/pre={manifest_entry['delta_to_residual_rms_ratio_all_val']:.4f} "
            f"alpha_natrms={alpha_natrms:.4f}",
            flush=True,
        )
        return manifest_entry, subspace_export


def copy_verified_phase3_d1_h1_adapter(
    phase3_adapter_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    alpha_natrms_l1: float,
) -> dict[str, Any]:
    """Copy exact Phase 2/3 `D1 -> H1` (`2d0f141d...`) binary so `B1 == Phase 3 B` holds bit-for-bit."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    kv_b = (phase3_adapter_dir / "adapter_hy4_slot0_kv_f16.bin").read_bytes()
    gt_b = (phase3_adapter_dir / "adapter_hy4_slot0_gate_f32.bin").read_bytes()
    sha = hashlib.sha256(kv_b + gt_b).hexdigest()
    orig_cfg = json.loads((phase3_adapter_dir / "hy4_adapter_config.json").read_text(encoding="utf-8"))
    if orig_cfg.get("weights_sha256") and orig_cfg["weights_sha256"] != sha:
        raise ValueError(f"Phase 3 adapter SHA mismatch in {phase3_adapter_dir}")
    (dst_dir / "adapter_hy4_slot0_kv_f16.bin").write_bytes(kv_b)
    (dst_dir / "adapter_hy4_slot0_gate_f32.bin").write_bytes(gt_b)
    cfg = {
        **orig_cfg,
        "donor_slot": 0,
        "donor_layer_0based": 1,
        "layer_index_0based": 1,
        "alpha_native_rms_matched": alpha_natrms_l1,
        "distillation_used": False,
        "weights_sha256": sha,
    }
    (dst_dir / "hy4_adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def main() -> None:
    t0 = time.perf_counter()
    work_dir = pathlib.Path(os.environ.get("HY4_WORK_DIR", "/work"))
    real_model_dir = pathlib.Path(os.environ["HY4_REAL_MODEL_DIR"])
    ds_gguf = pathlib.Path(os.environ["HY4_DS_ENGRAM_GGUF"])
    ds_vocab_gguf = pathlib.Path(os.environ["HY4_DS_VOCAB_GGUF"])
    ds_meta_json = pathlib.Path(os.environ["HY4_DS_META_JSON"])
    ds_token_map = pathlib.Path(os.environ["HY4_DS_TOKEN_MAP_BIN"])
    ds_assets_dir = ds_meta_json.parent
    ds_data_dir = pathlib.Path(os.environ.get("HY4_DS_DATA_DIR", "/ds_data"))
    bench_data_dir = pathlib.Path(os.environ["HY4_BENCH_DATA_DIR"])
    phase3_adapter_dir = pathlib.Path(os.environ["HY4_DS_ADAPTER_DIR"])
    reg_dir = pathlib.Path(
        os.environ.get("HY4_DS_ADAPTER_REGISTRY_DIR", str(phase3_adapter_dir.parent / "phase4_registry"))
    )
    phase4_reports_dir = work_dir / "reports" / "phase4"
    phase4_reports_dir.mkdir(parents=True, exist_ok=True)

    # Recompile libhy4_ssd_reader.so if csrc/hy4_ssd_reader.cpp is newer!
    so_path = ensure_compiled_library(work_dir)
    print(f"Verified compiled 2-slot C++ reader: {so_path}", flush=True)

    train_corpus = json.loads((ds_data_dir / "engram_train_corpus.json").read_text(encoding="utf-8"))
    val_corpus = json.loads((ds_data_dir / "engram_val_corpus.json").read_text(encoding="utf-8"))
    leak_audit = verify_zero_benchmark_leakage(train_corpus, val_corpus, bench_data_dir)
    print(f"Zero benchmark leakage verified: {leak_audit}", flush=True)

    ds_train_sec = read_full_2slot_ds_teacher_bin(ds_data_dir / "ds41_teacher_train.bin")
    ds_val_sec = read_full_2slot_ds_teacher_bin(ds_data_dir / "ds41_teacher_val.bin")

    hy_vocab = Hy4RawByteVocab(real_model_dir / "tokenizer.json")
    ds_tok = DSVocabTokenizer(work_dir / "build" / "libds_vocab_bridge.so", ds_vocab_gguf)
    ds_meta = DS1214HashMetadata.load(ds_meta_json, ds_token_map)
    reader = NativeEngramSSDReader(so_path)
    reader.open_ds_table(
        ds_gguf,
        head_offsets=ds_meta.all_head_offsets,
        head_primes=ds_meta.all_head_primes,
    )

    two_table_parity = audit_ds1214_two_table_parity(ds_meta, ds_assets_dir, ds_val_sec, reader)
    print(f"DS1214 2-table parity verified: {json.dumps(two_table_parity, indent=2)}", flush=True)

    tr_split, va_split, readout_prior = capture_multilayer_hy4_splits(
        real_model_dir,
        train_corpus,
        val_corpus,
        ds_train_sec,
        ds_val_sec,
        hy_vocab,
        ds_tok,
        ds_meta,
        reader,
    )

    device = torch.device("cuda", 0)
    lex = extract_shared_lexical_anchors(real_model_dir, ds_assets_dir, hy_vocab, ds_tok, device)

    entries: list[dict[str, Any]] = []

    # 1. Pure A0-calibrated D1->H1 subspace (provides Layer-1 subspace map for SHARED/D14 and alpha_natrms_l1!)
    d1_h1_pure_entry, l1_subspace = fit_single_pair_adapter(
        pair_id="fitted_pure_a0_diag/D1_H1",
        ds_slot=0,
        hy_layer=1,
        tr_split=tr_split,
        va_split=va_split,
        readout_prior=readout_prior,
        lex=lex,
        ds_assets_dir=ds_assets_dir,
        reader=reader,
        out_dir=reg_dir / "diag_pure_a0_d1_h1",
        device=device,
    )
    alpha_natrms_l1 = float(d1_h1_pure_entry["alpha_native_rms_matched_train"])
    entries.append(d1_h1_pure_entry)

    # Pin fitted/D1_H1 and shared/D1 to the exact audited Phase 3 binary (2d0f141d...) so B1 == B bit-for-bit!
    p3_cfg_fitted = copy_verified_phase3_d1_h1_adapter(
        phase3_adapter_dir, reg_dir / "fitted" / "D1_H1", alpha_natrms_l1=alpha_natrms_l1
    )
    copy_verified_phase3_d1_h1_adapter(
        phase3_adapter_dir, reg_dir / "shared" / "D1", alpha_natrms_l1=alpha_natrms_l1
    )
    entries.append(
        {
            **d1_h1_pure_entry,
            "pair_id": "fitted/D1_H1 (pinned_phase3_slot0_exact)",
            "adapter_dir": str(reg_dir / "fitted" / "D1_H1"),
            "weights_sha256": p3_cfg_fitted["weights_sha256"],
            "stream_mask": p3_cfg_fitted["stream_mask"],
        }
    )

    # 2. SHARED/D14: Layer-1 subspace map (Q_eff_H1, S_K_H1, W_align_H1) folded with D14's blk.14 engram_kv!
    shared_d14_entry, _ = fit_single_pair_adapter(
        pair_id="shared/D14",
        ds_slot=1,
        hy_layer=1,
        tr_split=tr_split,
        va_split=va_split,
        readout_prior=readout_prior,
        lex=lex,
        ds_assets_dir=ds_assets_dir,
        reader=reader,
        out_dir=reg_dir / "shared" / "D14",
        device=device,
        shared_subspace_from=l1_subspace,
    )
    entries.append(shared_d14_entry)

    # 3. FITTED per-(Donor Table x Recipient Layer) pure cross-graft adapters (zero Native-Engram distillation!)
    fitted_pairs = [
        (1, 11),  # D14 -> H11 (mandatory)
        (1, 21),  # D14 -> H21 (mandatory)
        (1, 31),  # D14 -> H31 (mandatory)
        (1, 14),  # D14 -> H14 (B2_NATIVE)
        (1, 1),   # D14 -> H1  (F5)
        (0, 11),  # D1  -> H11 (F2, F4)
        (0, 21),  # D1  -> H21 (F3, F4)
        (0, 31),  # D1  -> H31 (F4)
    ]
    for ds_slot, hy_l in fitted_pairs:
        d_tag = "D1" if ds_slot == 0 else "D14"
        ent, _ = fit_single_pair_adapter(
            pair_id=f"fitted/{d_tag}_H{hy_l}",
            ds_slot=ds_slot,
            hy_layer=hy_l,
            tr_split=tr_split,
            va_split=va_split,
            readout_prior=readout_prior,
            lex=lex,
            ds_assets_dir=ds_assets_dir,
            reader=reader,
            out_dir=reg_dir / "fitted" / f"{d_tag}_H{hy_l}",
            device=device,
            distill_native=False,
        )
        entries.append(ent)

    # 4. Isolated DISTILLED control adapters (F1_DISTILLED: D1->H1, D14->H11, D14->H21, D14->H31)
    for ds_slot, hy_l in ((0, 1), (1, 11), (1, 21), (1, 31)):
        d_tag = "D1" if ds_slot == 0 else "D14"
        ent_d, _ = fit_single_pair_adapter(
            pair_id=f"distilled/{d_tag}_H{hy_l}",
            ds_slot=ds_slot,
            hy_layer=hy_l,
            tr_split=tr_split,
            va_split=va_split,
            readout_prior=readout_prior,
            lex=lex,
            ds_assets_dir=ds_assets_dir,
            reader=reader,
            out_dir=reg_dir / "distilled" / f"{d_tag}_H{hy_l}",
            device=device,
            distill_native=True,
        )
        entries.append(ent_d)

    manifest = {
        "schema": "graftgram-phase4-adapter-manifest/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "zero_benchmark_leakage_audit": leak_audit,
        "ds1214_two_table_official_parity_audit": two_table_parity,
        "frozen_invariants": {
            "recipient_backbone_frozen": True,
            "donor_engram_frozen": True,
            "native_engram_frozen": True,
            "joint_retraining": False,
            "evaluation_data_used_for_fitting_or_alpha_or_tau": False,
        },
        "readout_prior_4stream": readout_prior,
        "adapters": entries,
    }
    manifest_path = phase4_reports_dir / "adapter_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== PHASE 4A ADAPTER REGISTRY & MANIFEST COMPLETE in {manifest['elapsed_sec']}s -> {manifest_path} ===", flush=True)


if __name__ == "__main__":
    main()
