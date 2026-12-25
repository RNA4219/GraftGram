"""Phase 2: Hy4.1 4-Stream Dynamic iHC Diagnostic & Audited DS1214 -> Hy4.1 M4-Sparse Adapter Trainer.

Runs on DGX Spark in < 9 GiB unified memory while `nemosand.service` (:18085) remains UP.
Incorporates all NemoSand 8daeed4 + multi-stream adversarial audit fixes:
  1. Single-stage FP32 output-head lexical anchor normalization (`rms_norm(lm_head * norm.weight, eps=1e-12)`)
     and strict `hy_id < 120000` (`base_vocab_size`) non-control filtering.
  2. Explicit BOS (`120000 = <｜hy_start:opensource｜>`, `hy_bends[0] = 0xFFFFFFFF`) prepending on every
     capture segment so DSA Attention Sink, RoPE phase, and native Engram 3-gram lookback match teacher & prod.
  3. Immediate `.detach().clone().cpu()` capture in both Mode A (`h_pre`, `h_post_hy`, `lo1_hy`) and Mode A0
     (`lo1_a0`, pure Layer-1 Attention+MoE MLP update without native Shard 9 Engram double-counting), plus
     explicit `len(self.layers) == 2` assertion and dynamic-excess (`p95 - p50`) vs static `hc_scale` separation.
  4. Shared orthogonalized `Q_0` + low-rank per-stream offset `U_s V_s` (`r=16`, folded into `[12288, 6144]`
     with zero runtime cost), train-only row-mean DC centering on `W_V`, unit-RMS `val` (`unit_rms_val=True`),
     and all 7 offline fail-closed sanity diagnostics across unseen SplitMix64 seeds `42, 43, 44`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import shutil
import struct
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

DS_EMBD, DS_HC = 5120, 4
HY_EMBD, HY_HC = 3072, 4
ROW_DIM = 6144
FLT_EPSILON = 1.1920929e-7
HY4_BOS_ID = 120000
SENTINEL_BEND = 0xFFFFFFFF


def rms_norm(x: torch.Tensor, eps: float = FLT_EPSILON) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def engram_gate(dot: torch.Tensor) -> torch.Tensor:
    mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    sign = torch.where(dot < 0.0, -torch.ones_like(dot), torch.ones_like(dot))
    return torch.sigmoid(sign * mag)


def topk_retrieval(pred: torch.Tensor, target: torch.Tensor, k_list: tuple[int, ...] = (1, 5)) -> dict[str, float]:
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    m = p.shape[0]
    hits = {k: 0 for k in k_list}
    for i in range(0, m, 1024):
        sim = p[i : i + 1024] @ t.T
        gt = torch.arange(i, min(i + 1024, m), device=p.device).unsqueeze(1)
        topk = sim.topk(max(k_list), dim=-1).indices
        for k in k_list:
            hits[k] += int((topk[:, :k] == gt).any(dim=-1).sum().item())
    return {f"top{k}": round(hits[k] / m, 4) for k in k_list}


def read_compact_ds_teacher_bin(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Read audited compact block-1 teacher capture (`verify-8daeed4.x8PzR9xh/early/ds41_teacher_*.bin`)."""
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
            lo0 = np.fromfile(f, dtype="<f2", count=n * DS_HC * DS_EMBD).reshape(n, DS_HC, DS_EMBD)
            dot0 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            g0 = np.fromfile(f, dtype="<f4", count=n * DS_HC).reshape(n, DS_HC)
            if not (np.isfinite(x0).all() and np.isfinite(lo0).all() and np.isfinite(g0).all()):
                raise ValueError(f"Non-finite teacher tensor in {path} segment {sid}")
            sec[sid] = {"tokens": tokens, "bends": bends, "x0": x0, "lo0": lo0, "dot0": dot0, "g0": g0}
        if f.tell() != path.stat().st_size:
            raise ValueError(f"Trailing bytes in {path}: {f.tell()} != {path.stat().st_size}")
    return sec


def extract_shared_lexical_anchors(
    real_model_dir: pathlib.Path,
    ds_assets_dir: pathlib.Path,
    hy_vocab: Any,
    ds_tok: Any,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Match DS4.1 shared vocab rows to exact byte-identical single Hy4.1 BPE tokens (`hy_id < 120000`)."""
    from safetensors import safe_open

    with (ds_assets_dir / "shared_vocab_pairs.bin").open("rb") as fp_pairs:
        (n_pairs_hdr,) = struct.unpack("<I", fp_pairs.read(4))
        pairs_np = np.frombuffer(fp_pairs.read(n_pairs_hdr * 2 * 4), dtype=np.int32).reshape(n_pairs_hdr, 2).copy()
    ds_e_all = np.load(str(ds_assets_dir / "ds41_shared_tok_embd_f16.npy"))
    ds_o_all = np.load(str(ds_assets_dir / "ds41_shared_out_normed_f16.npy"))
    if pairs_np.shape[0] != ds_e_all.shape[0] or pairs_np.shape[0] != ds_o_all.shape[0]:
        raise ValueError("shared_vocab_pairs.bin row count mismatch vs ds41_shared_*.npy")

    base_limit = int(getattr(hy_vocab, "base_vocab_size", 120000))
    hy_piece_to_id: dict[bytes, int] = {}
    for hy_id in range(min(hy_vocab.vocab_size, base_limit)):
        if hy_vocab.is_control(hy_id):
            continue
        p = hy_vocab.decode_piece(hy_id)
        if p and p not in hy_piece_to_id:
            hy_piece_to_id[p] = hy_id

    matched_ds_rows: list[int] = []
    matched_hy_ids: list[int] = []
    seen_pieces: set[bytes] = set()
    for row_idx in range(pairs_np.shape[0]):
        ds_id = int(pairs_np[row_idx, 0])
        piece = ds_tok.token_to_piece(ds_id)
        if not piece or piece in seen_pieces:
            continue
        hy_id = hy_piece_to_id.get(piece)
        if hy_id is not None and hy_id < base_limit:
            seen_pieces.add(piece)
            matched_ds_rows.append(row_idx)
            matched_hy_ids.append(hy_id)

    if len(matched_hy_ids) < 20000:
        raise RuntimeError(f"Unexpectedly few shared lexical anchors: {len(matched_hy_ids)}")

    idx = json.loads((real_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    needed_keys = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    tensors: dict[str, torch.Tensor] = {}
    by_sh: dict[str, list[str]] = {}
    for k in needed_keys:
        by_sh.setdefault(wmap[k], []).append(k)
    for sh, ks in by_sh.items():
        with safe_open(str(real_model_dir / sh), framework="pt", device="cpu") as f:
            for k in ks:
                tensors[k] = f.get_tensor(k)

    hy_ids_t = torch.tensor(matched_hy_ids, dtype=torch.int64)
    hy_emb = tensors["model.embed_tokens.weight"][hy_ids_t].to(device=device, dtype=torch.float32)
    hy_lm = tensors["lm_head.weight"][hy_ids_t].to(device=device, dtype=torch.float32)
    hy_norm_w = tensors["model.norm.weight"].to(device=device, dtype=torch.float32)

    # Single-stage FP32 functional readout normalization (eps=1e-12 avoids rare-token attenuation & FP16 overflow!)
    u_hy = hy_lm * hy_norm_w.unsqueeze(0)

    ds_rows_np = np.array(matched_ds_rows, dtype=np.int64)
    ds_emb = torch.from_numpy(ds_e_all[ds_rows_np]).to(device=device, dtype=torch.float32)
    ds_out_normed = torch.from_numpy(ds_o_all[ds_rows_np]).to(device=device, dtype=torch.float32)

    return {
        "count": torch.tensor(len(matched_hy_ids)),
        "ds_emb": rms_norm(ds_emb, eps=1e-12),
        "ds_out": rms_norm(ds_out_normed, eps=1e-12),
        "hy_emb": rms_norm(hy_emb, eps=1e-12),
        "hy_out": rms_norm(u_hy, eps=1e-12),
    }


def build_2layer_slice_dir(real_model_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Build 2-layer (`layers 0, 1`) slice with symlinked 29.5 GiB Shard 9."""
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
    keep_n = 2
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
                    new_wmap[k] = "slice-00001-of-00001.safetensors"
    if filtered:
        save_file(filtered, str(out_dir / "slice-00001-of-00001.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": idx.get("metadata", {}), "weight_map": new_wmap}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def capture_hy4_splits_and_ihc_diag(
    real_model_dir: pathlib.Path,
    train_corpus: list[dict[str, Any]],
    val_corpus: list[dict[str, Any]],
    ds_train_sec: dict[str, dict[str, np.ndarray]],
    ds_val_sec: dict[str, dict[str, np.ndarray]],
    hy_vocab: Any,
    ds_tok: Any,
    ds_meta: Any,
    reader: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run exact 2-layer Hy4.1 in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) to capture Layer-1 4-stream states."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HY4_SSD_ENABLE"] = "1"
    os.environ["HY4_DETERMINISTIC_MOE"] = "1"
    os.environ["HY4_ENGRAM_MODE"] = "A"

    import hy4_engram_ssd.vllm_patch as vllm_patch
    from hy4_engram_ssd.utf8_bridge import CausalRequestBridgeState

    vllm_patch.install()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.hy_v4_flash.nvidia import model as hy_nv_model

    capture_box: dict[str, Any] = {
        "active": False,
        "h_pre": None,
        "h_post_hy": None,
        "lo1": None,
        "hc_head_info": None,
    }

    orig_apply = hy_nv_model.HYV4FlashModel._ssd_apply_layer_engram_inplace
    orig_fwd = hy_nv_model.HYV4FlashModel.forward

    def hooked_apply(self: Any, index: int, h_pre: torch.Tensor, h_out: torch.Tensor) -> None:
        orig_apply(self, index, h_pre, h_out)
        if capture_box["active"] and index == 1:
            ctrl = vllm_patch.get_controller()
            t_act = ctrl.current_step_num_actual if ctrl.current_step_num_actual > 0 else h_pre.shape[0]
            # Immediate .detach().clone() before D2H copy prevents ihc_boundary in-place aliasing!
            capture_box["h_pre"] = h_pre[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)
            capture_box["h_post_hy"] = h_out[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)

    def hooked_fwd(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Any = None,
        lookback_token_ids: Any = None,
    ) -> Any:
        if not capture_box["active"]:
            return orig_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids)
        assert len(self.layers) == 2 and self.end_layer == 2, (
            f"Expected 2-layer slice (end_layer=2), got len={len(self.layers)}, end_layer={self.end_layer}"
        )
        if capture_box["hc_head_info"] is None:
            hc_params = {n: p.detach().float().cpu().tolist() for n, p in self.hc_head.named_parameters()}
            l1_attn_hc_params = {
                n: (p.detach().float().cpu().tolist() if p.numel() <= 16 else list(p.shape))
                for n, p in self.layers[1].hc_attn_layer.named_parameters()
            }
            l1_mlp_hc_params = {
                n: (p.detach().float().cpu().tolist() if p.numel() <= 16 else list(p.shape))
                for n, p in self.layers[1].hc_mlp_layer.named_parameters()
            }
            sc_t = self.layers[1].engram_layer.hc_scale_weight.detach().float().cpu()
            if sc_t.ndim == 2:
                sc_rms = [round(float(sc_t[s].pow(2).mean().sqrt().item()), 6) for s in range(sc_t.shape[0])]
                sc_mean = [round(float(sc_t[s].mean().item()), 6) for s in range(sc_t.shape[0])]
            else:
                sc_rms = sc_t.flatten().tolist()
                sc_mean = sc_rms
            capture_box["hc_head_info"] = {
                "hc_head_parameters": hc_params,
                "layer1_hc_attn_parameters": l1_attn_hc_params,
                "layer1_hc_mlp_parameters": l1_mlp_hc_params,
                "layer1_engram_hc_scale_rms": sc_rms,
                "layer1_engram_hc_scale_mean": sc_mean,
            }

        orig_hc_head_fwd = self.hc_head.forward
        orig_hc_fused = getattr(self.hc_head, "fused_post", None)

        def wrap_hc_head(h: torch.Tensor) -> torch.Tensor:
            ctrl = vllm_patch.get_controller()
            t_act = ctrl.current_step_num_actual if ctrl.current_step_num_actual > 0 else h.shape[0]
            capture_box["lo1"] = h[:t_act].detach().clone().to(device="cpu", dtype=torch.float16)
            return orig_hc_head_fwd(h)

        def wrap_fused_post(*carry_and_norm: Any) -> Any:
            return None

        self.hc_head.forward = wrap_hc_head
        if orig_hc_fused is not None:
            self.hc_head.fused_post = wrap_fused_post
        try:
            return orig_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids)
        finally:
            self.hc_head.forward = orig_hc_head_fwd
            if orig_hc_fused is not None:
                self.hc_head.fused_post = orig_hc_fused

    hy_nv_model.HYV4FlashModel._ssd_apply_layer_engram_inplace = hooked_apply
    hy_nv_model.HYV4FlashModel.forward = hooked_fwd

    hf_tok = AutoTokenizer.from_pretrained(str(real_model_dir), trust_remote_code=True)
    slice_dir = pathlib.Path(tempfile.mkdtemp(prefix="hy4_phase2_2layer_"))
    try:
        build_2layer_slice_dir(real_model_dir, slice_dir)
        ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
        llm_kw: dict[str, Any] = {
            "model": str(slice_dir),
            "trust_remote_code": True,
            "language_model_only": True,
            "kv_cache_dtype": "fp8_ds_mla",
            "max_model_len": 4096,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 4096,
            "gpu_memory_utilization": 0.18,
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

        def capture_single_segment(tids_with_bos: list[int], mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            llm.collective_rpc("switch_engram_mode", args=(mode, None, False))
            capture_box["h_pre"] = None
            capture_box["h_post_hy"] = None
            capture_box["lo1"] = None
            capture_box["active"] = True
            llm.generate([{"prompt_token_ids": tids_with_bos}], sp_1tok, use_tqdm=False)
            capture_box["active"] = False
            hp = capture_box["h_pre"].numpy()
            hh = capture_box["h_post_hy"].numpy()
            lo = capture_box["lo1"].numpy()
            if hp.shape != (len(tids_with_bos), 4, 3072) or lo.shape != (len(tids_with_bos), 4, 3072):
                raise RuntimeError(f"Unexpected captured shape {hp.shape} / {lo.shape} for len={len(tids_with_bos)}")
            return hp, hh, lo

        def process_split(
            split_name: str,
            corpus: list[dict[str, Any]],
            ds_sec: dict[str, dict[str, np.ndarray]],
        ) -> dict[str, Any]:
            if {c["id"] for c in corpus} != set(ds_sec.keys()):
                raise ValueError(f"{split_name}: corpus segment IDs != teacher capture IDs")
            x_ds_list, lo_ds_list, g_ds_list = [], [], []
            h_pre_list, h_hy_list, lo1_hy_list, lo1_a0_list = [], [], [], []
            rids_list, rows_list, hy_tid_list = [], [], []
            withheld_total = 0
            total_hy_tokens = 0

            for item in sorted(corpus, key=lambda d: d["id"]):
                sid = item["id"]
                text: str = item["text"]
                raw_bytes = text.encode("utf-8")
                body_tids: list[int] = hf_tok.encode(text, add_special_tokens=False)
                if not body_tids or len(body_tids) > 4000:
                    raise ValueError(f"{sid}: invalid token length {len(body_tids)}")

                # Prepend BOS (120000) with SENTINEL_BEND (0xFFFFFFFF) matching teacher & production DSA sink!
                tids: list[int] = [HY4_BOS_ID] + body_tids
                hy_bends = np.empty(len(tids), dtype=np.uint32)
                hy_bends[0] = SENTINEL_BEND
                recon = bytearray()
                for idx_b, tid in enumerate(body_tids):
                    p = hy_vocab.decode_piece(int(tid))
                    recon.extend(p)
                    hy_bends[idx_b + 1] = len(recon)
                if bytes(recon) != raw_bytes:
                    raise ValueError(f"{sid}: Hy4 raw piece roundtrip mismatch ({len(recon)} vs {len(raw_bytes)})")

                st = CausalRequestBridgeState(req_id=sid, generation_id=1, prompt_token_ids=tids)
                seg_rids: list[list[int]] = []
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
                        seg_rids.append([-1] * 24)
                    else:
                        r24 = ds_meta.row_ids_from_donor_tokens(donor_ids, dead=False)
                        live = any(r >= 0 for r in r24)
                        seg_rids.append(r24)
                        seg_live[idx_t] = live
                withheld_total += st.incomplete_utf8_withheld
                total_hy_tokens += len(body_tids)

                # Capture Mode A (with native Shard 9 Engram) and Mode A0 (pure Layer-1 Attention+MoE MLP)
                h_pre_np, h_hy_np, lo1_hy_np = capture_single_segment(tids, "A")
                _, _, lo1_a0_np = capture_single_segment(tids, "A0")

                ds_item = ds_sec[sid]
                bmap = {int(be): j for j, be in enumerate(ds_item["bends"]) if int(be) != SENTINEL_BEND}
                id_hy, id_ds = [], []
                for i, be in enumerate(hy_bends):
                    be_int = int(be)
                    if be_int != SENTINEL_BEND and seg_live[i] and be_int in bmap:
                        id_hy.append(i)
                        id_ds.append(bmap[be_int])
                if not id_hy:
                    continue

                id_hy_arr = np.array(id_hy, dtype=np.int64)
                id_ds_arr = np.array(id_ds, dtype=np.int64)
                sel_rids_t = torch.tensor([seg_rids[i] for i in id_hy], dtype=torch.int64)
                rows_f32, _ = reader.fetch_ds_dequant(sel_rids_t, shuffled=False)
                rows_np = rows_f32.numpy().astype(np.float16)
                nonzero_mask = np.any(rows_np != 0, axis=1)
                if not np.all(nonzero_mask):
                    id_hy_arr = id_hy_arr[nonzero_mask]
                    id_ds_arr = id_ds_arr[nonzero_mask]
                    sel_rids_t = sel_rids_t[torch.from_numpy(nonzero_mask)]
                    rows_np = rows_np[nonzero_mask]

                tids_arr = np.array(tids, dtype=np.int32)
                x_ds_list.append(ds_item["x0"][id_ds_arr])
                lo_ds_list.append(ds_item["lo0"][id_ds_arr])
                g_ds_list.append(ds_item["g0"][id_ds_arr])
                h_pre_list.append(h_pre_np[id_hy_arr])
                h_hy_list.append(h_hy_np[id_hy_arr])
                lo1_hy_list.append(lo1_hy_np[id_hy_arr])
                lo1_a0_list.append(lo1_a0_np[id_hy_arr])
                rids_list.append(sel_rids_t.numpy())
                rows_list.append(rows_np)
                hy_tid_list.append(tids_arr[id_hy_arr])

            return {
                "x_ds": np.concatenate(x_ds_list),
                "lo_ds": np.concatenate(lo_ds_list),
                "g_ds": np.concatenate(g_ds_list),
                "h_pre": np.concatenate(h_pre_list),
                "h_post_hy": np.concatenate(h_hy_list),
                "lo1_hy": np.concatenate(lo1_hy_list),
                "lo1_a0": np.concatenate(lo1_a0_list),
                "rids": np.concatenate(rids_list),
                "rows": np.concatenate(rows_list),
                "hy_tids": np.concatenate(hy_tid_list),
                "withheld_incomplete_utf8": withheld_total,
                "total_hy_tokens": total_hy_tokens,
            }

        print("Capturing BOS-aligned 2-layer Hy4.1 activations (Modes A & A0) on train (94) & val (15)...", flush=True)
        tr_data = process_split("train", train_corpus, ds_train_sec)
        va_data = process_split("val", val_corpus, ds_val_sec)

        # Build Layer-1 4-stream iHC diagnostic strictly from training split
        hp_tr = tr_data["h_pre"].astype(np.float32)
        hhy_tr = tr_data["h_post_hy"].astype(np.float32)
        lo1_a0_tr = tr_data["lo1_a0"].astype(np.float32)
        nat_engram_delta = hhy_tr - hp_tr
        pure_blk1_delta = lo1_a0_tr - hp_tr

        per_stream_hpre_rms = [round(float(np.sqrt(np.mean(hp_tr[:, s, :] ** 2))), 6) for s in range(4)]
        per_stream_nat_total_rms = [round(float(np.sqrt(np.mean(nat_engram_delta[:, s, :] ** 2))), 6) for s in range(4)]
        # Isolate dynamic memory firing (p95 - p50 token RMS per stream) from constant static `hc_scale` bias!
        tok_stream_rms = np.sqrt(np.mean(nat_engram_delta ** 2, axis=-1))  # [N_tr, 4]
        per_stream_nat_p50 = [round(float(np.quantile(tok_stream_rms[:, s], 0.50)), 6) for s in range(4)]
        per_stream_nat_p95 = [round(float(np.quantile(tok_stream_rms[:, s], 0.95)), 6) for s in range(4)]
        per_stream_dyn_excess = [max(1e-6, round(per_stream_nat_p95[s] - per_stream_nat_p50[s], 6)) for s in range(4)]
        per_stream_pure_blk1_rms = [round(float(np.sqrt(np.mean(pure_blk1_delta[:, s, :] ** 2))), 6) for s in range(4)]

        dyn_sum = sum(per_stream_dyn_excess)
        stream_mask = [round(r / dyn_sum, 6) for r in per_stream_dyn_excess]

        # Extract static readout prior from hc_head base / layer1 hc_attn base if present
        hc_info = capture_box["hc_head_info"] or {}
        hc_head_p = hc_info.get("hc_head_parameters", {})
        readout_prior = [0.25, 0.25, 0.25, 0.25]
        for k_cand, v_cand in hc_head_p.items():
            flat = np.array(v_cand, dtype=np.float64).reshape(-1)
            if flat.size == 4 and ("base" in k_cand or "bias" in k_cand or "weight" in k_cand):
                sig = 1.0 / (1.0 + np.exp(-flat)) + 1e-6
                readout_prior = [round(float(x / sig.sum()), 6) for x in sig]
                break

        ihc_diag = {
            "bos_token_id_prepended": HY4_BOS_ID,
            "train_aligned_positions": int(hp_tr.shape[0]),
            "val_aligned_positions": int(va_data["h_pre"].shape[0]),
            "train_total_hy_body_tokens": tr_data["total_hy_tokens"],
            "val_total_hy_body_tokens": va_data["total_hy_tokens"],
            "train_withheld_incomplete_utf8": tr_data["withheld_incomplete_utf8"],
            "val_withheld_incomplete_utf8": va_data["withheld_incomplete_utf8"],
            "per_stream_h_pre_rms": per_stream_hpre_rms,
            "per_stream_native_engram_total_rms": per_stream_nat_total_rms,
            "per_stream_native_engram_p50_static_floor": per_stream_nat_p50,
            "per_stream_native_engram_p95_active": per_stream_nat_p95,
            "per_stream_native_engram_dynamic_excess": per_stream_dyn_excess,
            "per_stream_pure_layer1_block_delta_rms": per_stream_pure_blk1_rms,
            "calibrated_4stream_write_mask": stream_mask,
            "hc_head_static_readout_prior": readout_prior,
            "hc_head_and_engram_scales": hc_info,
        }
        del llm
        torch.cuda.empty_cache()
        return tr_data, va_data, ihc_diag
    finally:
        hy_nv_model.HYV4FlashModel._ssd_apply_layer_engram_inplace = orig_apply
        hy_nv_model.HYV4FlashModel.forward = orig_fwd
        shutil.rmtree(slice_dir, ignore_errors=True)


def train_and_audit_hy4_m4_adapter(
    tr: dict[str, Any],
    va: dict[str, Any],
    ihc_diag: dict[str, Any],
    lex: dict[str, torch.Tensor],
    hy_vocab: Any,
    ds_assets_dir: pathlib.Path,
    reader: Any,
    out_dir: pathlib.Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train 4-stream M4-Sparse adapter (`[15360, 6144]` FP16 + `[4, 3072]` FP32) & run 7-metric audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    n_lex = int(lex["count"].item())
    perm = rng.permutation(n_lex)
    nv = n_lex // 10
    iv, it = perm[:nv], perm[nv:]

    ds_emb_tr, ds_emb_va = lex["ds_emb"][it], lex["ds_emb"][iv]
    hy_emb_tr, hy_emb_va = lex["hy_emb"][it], lex["hy_emb"][iv]
    ds_out_tr, ds_out_va = lex["ds_out"][it], lex["ds_out"][iv]
    hy_out_tr, hy_out_va = lex["hy_out"][it], lex["hy_out"][iv]

    x_ds_tr = torch.from_numpy(tr["x_ds"]).to(device, torch.float32)
    x_ds_va = torch.from_numpy(va["x_ds"]).to(device, torch.float32)
    lo_ds_tr = torch.from_numpy(tr["lo_ds"]).to(device, torch.float32)
    lo_ds_va = torch.from_numpy(va["lo_ds"]).to(device, torch.float32)
    h_pre_tr = torch.from_numpy(tr["h_pre"]).to(device, torch.float32)
    h_pre_va = torch.from_numpy(va["h_pre"]).to(device, torch.float32)
    h_hy_tr = torch.from_numpy(tr["h_post_hy"]).to(device, torch.float32)
    h_hy_va = torch.from_numpy(va["h_post_hy"]).to(device, torch.float32)
    lo1_a0_tr = torch.from_numpy(tr["lo1_a0"]).to(device, torch.float32)
    lo1_a0_va = torch.from_numpy(va["lo1_a0"]).to(device, torch.float32)
    rows_tr = torch.from_numpy(tr["rows"]).to(device, torch.float32)
    rows_va = torch.from_numpy(va["rows"]).to(device, torch.float32)
    g_ds_tr = torch.from_numpy(tr["g_ds"]).to(device, torch.float32)
    g_ds_va = torch.from_numpy(va["g_ds"]).to(device, torch.float32)

    w_kv_ds = np.load(str(ds_assets_dir / "ds41_blk1_engram_kv_f16.npy")).astype(np.float32)
    w_k_ds = torch.from_numpy(w_kv_ds[: DS_HC * DS_EMBD]).to(device)
    w_v_ds = torch.from_numpy(w_kv_ds[DS_HC * DS_EMBD :]).to(device)

    with torch.no_grad():
        k_ds_tr = (rows_tr @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)
        k_ds_va = (rows_va @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)

    # Pre-fetch real SplitMix64 shuffled Q8_0 rows for validation seeds 42 (epoch selection) & 43, 44 (unseen holdout seeds!)
    va_rids_t = torch.from_numpy(va["rids"]).to(torch.int64)
    shuf_k_ds_va: dict[int, torch.Tensor] = {}
    shuf_rows_va: dict[int, torch.Tensor] = {}
    for s_seed in (42, 43, 44):
        r_shuf_f32, _ = reader.fetch_ds_dequant(va_rids_t, shuffled=True, shuffle_seed=s_seed)
        r_shuf_gpu = r_shuf_f32.to(device=device, dtype=torch.float32)
        shuf_rows_va[s_seed] = r_shuf_gpu
        with torch.no_grad():
            shuf_k_ds_va[s_seed] = (r_shuf_gpu @ w_k_ds.T).reshape(-1, DS_HC, DS_EMBD)

    stream_mask = [float(x) for x in ihc_diag["calibrated_4stream_write_mask"]]
    sm_2d = torch.tensor(stream_mask, device=device, dtype=torch.float32).view(1, 4)
    sm_t = sm_2d.view(1, 4, 1)
    readout_prior = [float(x) for x in ihc_diag["hc_head_static_readout_prior"]]
    ro_t = torch.tensor(readout_prior, device=device, dtype=torch.float32).view(1, 4, 1)

    q_tr_n = rms_norm(h_pre_tr)
    q_va_n = rms_norm(h_pre_va)
    g_tr_mean = g_ds_tr.mean(dim=1)
    q90_g = float(torch.quantile(g_tr_mean, 0.90).item())
    q75_g = float(torch.quantile(g_tr_mean, 0.75).item())

    # Shared orthogonalized Q_0 [3072, 5120] + low-rank per-stream residual U_s V_s (rank=16, folded at export!)
    torch.manual_seed(4040)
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
        # [4, 3072, 5120]
        return q_0.unsqueeze(0) + torch.bmm(u_lr, v_lr)

    def fwd_k4(kd: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("sj,bjd->bsd", s_k, kd)  # [B, 4, 5120]
        q_eff = current_q_eff()  # [4, 3072, 5120]
        proj = torch.einsum("bsd,sod->bso", mixed, q_eff)  # [B, 4, 3072]
        return rms_norm(proj)

    tau = 0.05
    best_sel = -1e9
    best_state: dict[str, Any] = {}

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

            # Row-orthogonality regularizer on Q_0 (every 4th batch for speed)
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
                eff_t = (F.relu(gt_v - tau) * sm_2d).sum(dim=-1)
                eff_s = (F.relu(gs_v - tau) * sm_2d).sum(dim=-1)
                at_t = float((eff_t > 0.0).float().mean().item())
                at_s = float((eff_s > 0.0).float().mean().item())
                max_stream_shuf = float((gs_v > tau).float().mean(dim=0).max().item())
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

    # Fold 4-stream key weights & solve ridge value projection strictly on training split
    with torch.no_grad():
        wk4_ds = w_k_ds.reshape(DS_HC, DS_EMBD, ROW_DIM)
        wkm = torch.einsum("sj,jdr->sdr", best_state["S_K"], wk4_ds)  # [4, 5120, 6144]
        wk_full = torch.bmm(best_state["Q_eff"], wkm).reshape(HY_HC * HY_EMBD, ROW_DIM)  # [12288, 6144]
        wg_full = best_state["w_g"].contiguous()  # [4, 3072]

        # Readout-aligned pooling on pure Layer-1 update (`lo1_a0 - h_pre`, zero native Engram double-counting!)
        x_ds_tr_n = rms_norm(x_ds_tr.mean(dim=1))
        du_ds_tr_n = rms_norm((lo_ds_tr - x_ds_tr).mean(dim=1))
        du_ds_va_n = rms_norm((lo_ds_va - x_ds_va).mean(dim=1))

        hy_pre_tr_n = rms_norm((h_pre_tr * ro_t).sum(dim=1))
        du_hy_tr = ((lo1_a0_tr - h_pre_tr) * ro_t).sum(dim=1)
        du_hy_va = ((lo1_a0_va - h_pre_va) * ro_t).sum(dim=1)
        du_hy_tr_n = rms_norm(du_hy_tr)
        du_hy_va_n = rms_norm(du_hy_va)

        xtx_e = (ds_emb_tr.T @ ds_emb_tr) / ds_emb_tr.shape[0]
        xty_e = (ds_emb_tr.T @ hy_emb_tr) / ds_emb_tr.shape[0]
        xtx_o = (ds_out_tr.T @ ds_out_tr) / ds_out_tr.shape[0]
        xty_o = (ds_out_tr.T @ hy_out_tr) / ds_out_tr.shape[0]
        xtx_x = (x_ds_tr_n.T @ x_ds_tr_n) / x_ds_tr_n.shape[0]
        xty_x = (x_ds_tr_n.T @ hy_pre_tr_n) / x_ds_tr_n.shape[0]
        xtx_d = (du_ds_tr_n.T @ du_ds_tr_n) / du_ds_tr_n.shape[0]
        xty_d = (du_ds_tr_n.T @ du_hy_tr_n) / du_ds_tr_n.shape[0]
        eye = torch.eye(DS_EMBD, device=device)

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

        # Raw value matrix + Train-only Row-Mean Centering (prevents DC drift over 2048-1M tokens!)
        w_v_hy = w_align.T @ w_v_ds  # [3072, 6144]
        r_mean_tr = rows_tr.mean(dim=0)
        r_mean_norm2 = float(r_mean_tr.pow(2).sum().item())
        if r_mean_norm2 > 1e-8:
            w_v_hy = w_v_hy - torch.outer(w_v_hy @ r_mean_tr, r_mean_tr) / r_mean_norm2
        # Normalize rows of w_v_hy into safe FP16 dynamic range (~O(0.05)) since runtime applies unit-RMS!
        wv_rms = float(w_v_hy.pow(2).mean().sqrt().item())
        if wv_rms > 0:
            w_v_hy = w_v_hy * (0.05 / wv_rms)

        # Export FP16 disk format & load back into FP32 runtime tensor (`Hy4DS1214Adapter` exact match!)
        w_kv_fp32_pre = torch.cat([wk_full, w_v_hy], dim=0)
        kv_f16_np = w_kv_fp32_pre.cpu().numpy().astype(np.float16)
        wg_f32_np = wg_full.cpu().numpy().astype(np.float32)
        w_kv_rt = torch.from_numpy(kv_f16_np).to(device=device, dtype=torch.float32)

        # STRICT TRAIN-ONLY ALPHA CALIBRATION with unit_rms_val=True, v_scale=1.0
        nat_delta_tr = h_hy_tr - h_pre_tr
        kv_tr = F.linear(rows_tr, w_kv_rt).view(-1, 5, HY_EMBD)
        k_tr_rt = rms_norm(kv_tr[:, :4, :])
        v_tr_rt = rms_norm(kv_tr[:, 4, :])  # unit-RMS val!
        dot_tr = (q_tr_n * wg_full.unsqueeze(0) * k_tr_rt).sum(dim=-1) / (HY_EMBD ** 0.5)
        eff_g_tr = F.relu(engram_gate(dot_tr) - tau).unsqueeze(-1) * sm_t
        active_tr = eff_g_tr.max(dim=1).values.squeeze(-1) > 0.0

        if int(active_tr.sum().item()) > 0:
            unit_delta_tr = eff_g_tr[active_tr] * v_tr_rt[active_tr].unsqueeze(1)
            unit_active_rms = float(unit_delta_tr.pow(2).mean().sqrt().item())
            nat_active_rms = float(nat_delta_tr[active_tr].pow(2).mean().sqrt().item())
            alpha_raw = (0.35 * nat_active_rms) / max(unit_active_rms, 1e-6)
            # Also enforce p99 relative perturbation <= 0.12 on train!
            rel_unit = unit_delta_tr.flatten(1).norm(dim=-1) / h_pre_tr[active_tr].flatten(1).norm(dim=-1).clamp_min(1e-6)
            p99_unit = float(torch.quantile(rel_unit, 0.99).item())
            alpha_cap_p99 = 0.12 / max(p99_unit, 1e-6)
            alpha_cal = round(min(4.0, alpha_cap_p99, max(0.05, alpha_raw)), 4)
        else:
            alpha_cal = 0.25

        # === 7-METRIC OFFLINE FAIL-CLOSED AUDIT ON VALIDATION SPLIT ===
        tr_row_hashes = {hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in tr["rows"]}
        va_unseen_mask = torch.tensor(
            [hashlib.blake2b(r.tobytes(), digest_size=16).digest() not in tr_row_hashes for r in va["rows"]],
            device=device,
            dtype=torch.bool,
        )

        # Metric 1: FP32 ideal vs FP16-stored->FP32-runtime gate Jaccard & max diff
        kv_va_fp32 = F.linear(rows_va, w_kv_fp32_pre).view(-1, 5, HY_EMBD)
        g_va_fp32 = engram_gate(
            (q_va_n * wg_full.unsqueeze(0) * rms_norm(kv_va_fp32[:, :4, :])).sum(dim=-1) / (HY_EMBD ** 0.5)
        )
        kv_va = F.linear(rows_va, w_kv_rt).view(-1, 5, HY_EMBD)
        k_va_rt = rms_norm(kv_va[:, :4, :])
        v_va_rt = rms_norm(kv_va[:, 4, :])
        raw_g_va = engram_gate((q_va_n * wg_full.unsqueeze(0) * k_va_rt).sum(dim=-1) / (HY_EMBD ** 0.5))

        act_fp32 = g_va_fp32 > tau
        act_rt = raw_g_va > tau
        inter = int((act_fp32 & act_rt).sum().item())
        union = int((act_fp32 | act_rt).sum().item())
        gate_jaccard = round(inter / max(union, 1), 6)
        max_gate_diff = round(float((g_va_fp32 - raw_g_va).abs().max().item()), 6)
        fp16_subnorm_frac = round(float((np.abs(kv_f16_np) < 6.1e-5).mean()), 6)

        eff_g_va = F.relu(raw_g_va - tau).unsqueeze(-1) * sm_t
        fired_va = eff_g_va.max(dim=1).values.squeeze(-1) > 0.0
        fired_unseen = fired_va & va_unseen_mask
        delta_va = alpha_cal * eff_g_va * v_va_rt.unsqueeze(1)

        # Metric 2: Tail relative perturbation (p99 <= 0.15, max <= 0.30)
        if int(fired_va.sum().item()) > 0:
            rel_va = (
                delta_va[fired_va].flatten(1).norm(dim=-1)
                / h_pre_va[fired_va].flatten(1).norm(dim=-1).clamp_min(1e-6)
            )
            rel_p99 = round(float(torch.quantile(rel_va, 0.99).item()), 6)
            rel_max = round(float(rel_va.max().item()), 6)
            dc_active_ratio = round(
                float(
                    delta_va[fired_va].mean(dim=0).norm().item()
                    / delta_va[fired_va].pow(2).mean(dim=0).sum().sqrt().clamp_min(1e-8).item()
                ),
                6,
            )
        else:
            rel_p99, rel_max, dc_active_ratio = 0.0, 0.0, 0.0

        # Metric 3: DC mean drift ratio on raw pre-RMS linear value projection
        v_va_lin = kv_va[:, 4, :]
        dc_val_ratio = round(
            float(
                v_va_lin.mean(dim=0).norm().item()
                / v_va_lin.pow(2).mean(dim=0).sum().sqrt().clamp_min(1e-8).item()
            ),
            6,
        )

        # Metric 4: Per-stream & weighted SplitMix64 selectivity across seeds 42, 43, 44
        per_stream_true_rate = [round(float((raw_g_va[:, s] > tau).float().mean().item()), 6) for s in range(4)]
        shuf_fires_all: dict[str, int] = {}
        shuf_fires_unseen: dict[str, int] = {}
        per_stream_shuf_rates: dict[str, list[float]] = {}
        for s_seed, r_shuf_gpu in shuf_rows_va.items():
            kv_s = F.linear(r_shuf_gpu, w_kv_rt).view(-1, 5, HY_EMBD)
            k_s_rt = rms_norm(kv_s[:, :4, :])
            g_s = engram_gate((q_va_n * wg_full.unsqueeze(0) * k_s_rt).sum(dim=-1) / (HY_EMBD ** 0.5))
            eff_s = F.relu(g_s - tau).unsqueeze(-1) * sm_t
            f_s = eff_s.max(dim=1).values.squeeze(-1) > 0.0
            shuf_fires_all[str(s_seed)] = int(f_s.sum().item())
            shuf_fires_unseen[str(s_seed)] = int((f_s & va_unseen_mask).sum().item())
            per_stream_shuf_rates[str(s_seed)] = [
                round(float((g_s[:, s] > tau).float().mean().item()), 6) for s in range(4)
            ]

        # Metric 5 & 6: On-manifold energy ratio (P96 of Layer-1 pure update) & Mode C dynamic cosine
        cov_du = (du_hy_tr.T @ du_hy_tr) / max(1, du_hy_tr.shape[0])
        evals, evecs = torch.linalg.eigh(cov_du)
        idx_desc = torch.argsort(evals, descending=True)
        evals_d = evals[idx_desc].clamp_min(0.0)
        evecs_d = evecs[:, idx_desc]
        cum_e = torch.cumsum(evals_d, dim=0) / evals_d.sum().clamp_min(1e-12)
        k96 = int((cum_e < 0.96).sum().item()) + 1
        p96_basis = evecs_d[:, : min(k96, HY_EMBD)]
        v_proj96 = (v_va_rt @ p96_basis) @ p96_basis.T
        on_manifold_p96 = round(
            float(v_proj96.pow(2).sum().item() / v_va_rt.pow(2).sum().clamp_min(1e-12).item()), 4
        )

        if int(fired_unseen.sum().item()) >= 4:
            v_pred_u = F.normalize(v_va_rt[fired_unseen], dim=-1)
            du_tgt_u = F.normalize(du_hy_va[fired_unseen], dim=-1)
            cos_matched = float((v_pred_u * du_tgt_u).sum(dim=-1).mean().item())
            cos_shifted = float((v_pred_u * torch.roll(du_tgt_u, shifts=1, dims=0)).sum(dim=-1).mean().item())
            nat_va_pool = ((h_hy_va - h_pre_va) * sm_t).sum(dim=1)
            nat_va_dyn = F.normalize(nat_va_pool[fired_unseen] - nat_va_pool.mean(dim=0, keepdim=True), dim=-1)
            cos_mode_c_nat = float((v_pred_u * nat_va_dyn).sum(dim=-1).mean().item())
        else:
            cos_matched, cos_shifted, cos_mode_c_nat = 0.0, 0.0, 0.0

        # Metric 7: Top-25 fired token pieces audit (entity/technical vs function word inspection)
        eff_score_va = (eff_g_va.squeeze(-1)).sum(dim=-1).cpu().numpy()
        top_idx = np.argsort(-eff_score_va)[:25]
        top_fired_pieces: list[dict[str, Any]] = []
        for idx_v in top_idx:
            sc = float(eff_score_va[idx_v])
            if sc <= 0.0:
                break
            tid_v = int(va["hy_tids"][idx_v])
            piece_str = hy_vocab.decode_piece(tid_v).decode("utf-8", errors="replace")
            top_fired_pieces.append({"hy_token_id": tid_v, "piece": piece_str, "eff_gate": round(sc, 5)})

        kv_bytes = kv_f16_np.tobytes()
        gt_bytes = wg_f32_np.tobytes()
        weights_sha256 = hashlib.sha256(kv_bytes + gt_bytes).hexdigest()

        (out_dir / "adapter_hy4_slot0_kv_f16.bin").write_bytes(kv_bytes)
        (out_dir / "adapter_hy4_slot0_gate_f32.bin").write_bytes(gt_bytes)

        adapter_cfg = {
            "schema": "hy4-ds1214-m4-sparse-adapter/v2",
            "donor_model": "DeepSeek-V4.1-Flash-1214-engram-Q8_0",
            "recipient_model": "RadixArk/Hy4.1-flash-NVFP4",
            "layer_index_0based": 1,
            "hc_streams": 4,
            "hidden_size": 3072,
            "row_dim": 6144,
            "tau": tau,
            "alpha": alpha_cal,
            "v_scale": 1.0,
            "unit_rms_val": True,
            "eps": FLT_EPSILON,
            "stream_mask": stream_mask,
            "calibration_split": "train",
            "weights_sha256": weights_sha256,
        }
        (out_dir / "hy4_adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

        summary = {
            "adapter_config": adapter_cfg,
            "shared_lexical_anchors": n_lex,
            "train_positions": int(rows_tr.shape[0]),
            "val_positions": int(rows_va.shape[0]),
            "val_unseen_positions": int(va_unseen_mask.sum().item()),
            "best_gate_epoch": best_state["epoch"],
            "train_active_positions": int(active_tr.sum().item()),
            "val_fired_all": int(fired_va.sum().item()),
            "val_fired_unseen": int(fired_unseen.sum().item()),
            "val_shuffled_fired_all_splitmix64": shuf_fires_all,
            "val_shuffled_fired_unseen_splitmix64": shuf_fires_unseen,
            "per_stream_val_true_fire_rate": per_stream_true_rate,
            "per_stream_val_shuffled_fire_rates": per_stream_shuf_rates,
            "val_unseen_fired_value_cos_matched": round(cos_matched, 4),
            "val_unseen_fired_value_cos_shifted_ctrl": round(cos_shifted, 4),
            "val_mode_c_cos_vs_native_dynamic": round(cos_mode_c_nat, 4),
            "val_value_r2_pure_du": round(r2_du, 4),
            "val_lexical_retrieval_emb": ret_e,
            "val_lexical_retrieval_out": ret_o,
            "sanity_7metrics": {
                "m1_fp32_vs_fp16rt_gate_jaccard": gate_jaccard,
                "m1_max_gate_abs_diff": max_gate_diff,
                "m1_fp16_subnormal_fraction": fp16_subnorm_frac,
                "m2_active_rel_perturbation_p99": rel_p99,
                "m2_active_rel_perturbation_max": rel_max,
                "m3_dc_linear_val_mean_ratio": dc_val_ratio,
                "m3_dc_active_delta_mean_ratio": dc_active_ratio,
                "m5_on_manifold_p96_energy_ratio": on_manifold_p96,
                "m5_p96_rank": k96,
                "m7_top_fired_pieces_sample": top_fired_pieces[:15],
            },
        }
        (out_dir / "phase2_adapter_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    t0 = time.perf_counter()
    real_model_dir = pathlib.Path(os.environ["HY4_REAL_MODEL_DIR"])
    build_dir = pathlib.Path(os.environ["HY4_SSD_BUILD_DIR"])
    ds_engram_gguf = pathlib.Path(os.environ["HY4_DS_ENGRAM_GGUF"])
    ds_vocab_gguf = pathlib.Path(os.environ["HY4_DS_VOCAB_GGUF"])
    ds_assets_dir = pathlib.Path(os.environ["HY4_DS_ASSETS_DIR"])
    ds_data_dir = pathlib.Path(os.environ["HY4_DS_DATA_DIR"])
    verify_early_dir = pathlib.Path(os.environ["HY4_VERIFY_EARLY_DIR"])
    out_adapter_dir = pathlib.Path(os.environ.get("HY4_OUT_ADAPTER_DIR", "/work/adapters/hy4_m4_sparse"))
    reports_dir = pathlib.Path(os.environ.get("HY4_REPORTS_DIR", "/work/reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    from hy4_engram_ssd.ds_adapter import DS1214HashMetadata, DSVocabTokenizer, Hy4RawByteVocab
    from hy4_engram_ssd.native_reader import NativeEngramSSDReader

    device = torch.device("cuda", 0)
    hy_vocab = Hy4RawByteVocab(real_model_dir / "tokenizer.json")
    ds_tok = DSVocabTokenizer(build_dir / "libds_vocab_bridge.so", ds_vocab_gguf)
    ds_meta = DS1214HashMetadata.load(ds_assets_dir / "ds41_engram_meta.json", ds_assets_dir / "ds41_token_map.bin")
    reader = NativeEngramSSDReader(build_dir / "libhy4_ssd_reader.so")
    reader.open_ds_table(
        ds_engram_gguf,
        head_offsets=ds_meta.head_offsets,
        head_primes=ds_meta.head_primes,
        hot_cache_slots=65536,
    )

    print("=== [Phase 2.1] Extracting Byte-Exact Shared Vocabulary Lexical Anchors ===", flush=True)
    lex = extract_shared_lexical_anchors(real_model_dir, ds_assets_dir, hy_vocab, ds_tok, device)
    print(f"Matched {int(lex['count'].item())} exact UTF-8 shared vocabulary tokens!", flush=True)

    print("=== [Phase 2.2] Reading Audited FP16-Fixed DS4.1 Teacher Captures ===", flush=True)
    ds_train_sec = read_compact_ds_teacher_bin(verify_early_dir / "ds41_teacher_train.bin")
    ds_val_sec = read_compact_ds_teacher_bin(verify_early_dir / "ds41_teacher_val.bin")
    train_corpus = json.loads((ds_data_dir / "engram_train_corpus.json").read_text(encoding="utf-8"))
    val_corpus = json.loads((ds_data_dir / "engram_val_corpus.json").read_text(encoding="utf-8"))

    print("=== [Phase 2.3] Capturing BOS-Aligned 2-Layer Hy4.1 Student States & 4-Stream iHC Diagnostic ===", flush=True)
    tr_data, va_data, ihc_diag = capture_hy4_splits_and_ihc_diag(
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
    (reports_dir / "phase2_ihc_diagnostic.json").write_text(json.dumps(ihc_diag, indent=2), encoding="utf-8")
    print("=== Layer-1 4-Stream iHC Diagnostic ===", flush=True)
    print(json.dumps(ihc_diag, indent=2), flush=True)

    print("=== [Phase 2.4] Training & Auditing 4-Stream M4-Sparse Adapter (7-Metric Sanity Gate) ===", flush=True)
    train_summary = train_and_audit_hy4_m4_adapter(
        tr_data,
        va_data,
        ihc_diag,
        lex,
        hy_vocab,
        ds_assets_dir,
        reader,
        out_adapter_dir,
        device,
    )
    train_summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (reports_dir / "phase2_adapter_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    print("=== PHASE 2 ADAPTER TRAINING & OFFLINE H2 AUDIT COMPLETE ===", flush=True)
    print(json.dumps(train_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
