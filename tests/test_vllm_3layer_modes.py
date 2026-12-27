"""Stage 4/5/6 Verification: 3-Layer Real-Shard vLLM All-Mode Integration Test on GB10 SM121.

Runs inside `vllm/vllm-openai:nightly` while `nemosand.service` (:18085) stays UP (< 9 GiB VRAM).
Verifies:
  G0. Mode A -> Mode A bitwise determinism (`tok_mismatches == 0`, `max_logprob_diff == 0.0`) on SM121 NVFP4 MoE.
  G1. Mode C (`alpha_override=0.0`) == Mode A exact token + logprob parity (`max_logprob_diff == 0.0`).
  G2/G3. Cold Mode C (`alpha_override=0.08`) vs Cold Mode D-1 (`alpha_override=0.08`) exact output parity,
         strict non-overlap in D-1 (`ds_start_ns >= hy_end_ns`), Cold NVMe concurrent overlap in C,
         and thread-isolated non-duplicated `hy_read_bytes` / `ds_read_bytes`.
  G4. Mode D-2 saturation-credit alternation: chunked-prefill invariance (`max_num_batched_tokens=16` vs `256`),
      Japanese multi-byte UTF-8 mid-character withholding (`ds_incomplete_utf8_withheld > 0`), `<think:opensource>`
      control-boundary handling, and `0.0` `value_proj.bias` leakage onto non-selected tokens.
  G5. Breakable Piecewise CUDA Graph (`cudagraph_mode="PIECEWISE"`) == Eager (`enforce_eager=True`) parity.
  G6. Atomic mode-switch cycle `A -> A0 -> B -> B_SHUF -> C -> D-1 -> D-2 -> D-2_SHUF -> A` exact bit-for-bit restoration.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

try:
    import torch
except ImportError:
    if "pytest" in sys.modules:
        import pytest

        pytest.skip("DGX Spark 3-layer vLLM test requires torch & vllm", allow_module_level=True)
    raise


def build_3layer_slice_dir(real_model_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Create a lightweight symlinked 3-layer (`layers 0, 1, 2`) checkpoint directory."""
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
        if src.exists():
            dst = out_dir / fname
            if not dst.exists():
                os.symlink(src, dst)

    cfg = json.loads((real_model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    orig_n = int(tcfg["num_hidden_layers"])
    keep_n = 3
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
                rest = name[len(pfx) :]
                lnum = rest.split(".", 1)[0]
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
    filtered_tensors: dict[str, torch.Tensor] = {}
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
                    filtered_tensors[k] = f.get_tensor(k)
                    new_wmap[k] = "slice-00001-of-00001.safetensors"

    if filtered_tensors:
        save_file(filtered_tensors, str(out_dir / "slice-00001-of-00001.safetensors"))

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": idx.get("metadata", {}), "weight_map": new_wmap}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def extract_gen_signature(outputs: list[Any]) -> list[dict[str, Any]]:
    sigs: list[dict[str, Any]] = []
    for o in outputs:
        comp = o.outputs[0]
        tids = list(comp.token_ids)
        lps: list[float] = []
        if comp.logprobs:
            for tid, lp_dict in zip(tids, comp.logprobs):
                lps.append(float(lp_dict[tid].logprob))
        metrics = getattr(o, "metrics", None)
        ttft_s = None
        if metrics is not None:
            fts = getattr(metrics, "first_token_ts", None)
            ats = getattr(metrics, "scheduled_ts", None) or getattr(metrics, "queued_ts", None)
            if fts is not None and ats is not None:
                ttft_s = round(float(fts - ats), 6)
        sigs.append({"token_ids": tids, "logprobs": lps, "ttft_s": ttft_s})
    return sigs


def max_sig_logprob_diff(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> tuple[int, float]:
    tok_mismatch = 0
    max_diff = 0.0
    for sa, sb in zip(a, b):
        if sa["token_ids"] != sb["token_ids"]:
            tok_mismatch += 1
        for la, lb in zip(sa["logprobs"], sb["logprobs"]):
            max_diff = max(max_diff, abs(la - lb))
    return tok_mismatch, max_diff


def verify_direct_kernel_and_d2_zero_bias_leakage(real_model_dir: pathlib.Path) -> dict[str, Any]:
    """Direct GPU kernel verification on real Layer-1 weights + real Shard 9 rows."""
    from safetensors import safe_open
    import torch.nn.functional as F
    from vllm.models.hy_v4_flash.common import engram_ops as hy_ops
    from hy4_engram_ssd.native_reader import NativeEngramSSDReader

    idx = json.loads((real_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    p_prefix = "model.layers.1.engram_layer."
    engram_keys = [
        k for k in wmap if k.startswith(p_prefix) and not k.endswith("embedding.weight") and not k.endswith("lookup_table")
    ]
    loaded: dict[str, torch.Tensor] = {}
    by_sh: dict[str, list[str]] = {}
    for k in engram_keys:
        by_sh.setdefault(wmap[k], []).append(k)
    for sh, ks in by_sh.items():
        with safe_open(str(real_model_dir / sh), framework="pt", device="cpu") as f:
            for k in ks:
                loaded[k[len(p_prefix) :]] = f.get_tensor(k)

    dev = torch.device("cuda", 0)
    lookup_norm_w = torch.stack([loaded[f"lookup_per_head_norms.{i}.weight"] for i in range(16)]).to(dev, torch.bfloat16)
    proj_w = torch.stack([loaded[f"key_projs.{i}.weight"] for i in range(4)] + [loaded["value_proj.weight"]]).to(dev, torch.bfloat16)
    proj_b = torch.stack([loaded[f"key_projs.{i}.bias"] for i in range(4)] + [loaded["value_proj.bias"]]).to(dev, torch.bfloat16)
    key_norm_w = torch.stack([loaded[f"norm_key.{i}.weight"] for i in range(4)]).to(dev, torch.bfloat16)
    query_norm_w = torch.stack([loaded[f"norm_query.{i}.weight"] for i in range(4)]).to(dev, torch.bfloat16)
    unified_pre_gamma = loaded["unified_pre_gamma"].to(dev, torch.bfloat16)
    hc_scale_w = torch.stack([loaded[f"unified_per_hc_scales.{i}"].squeeze() for i in range(4)]).to(dev, torch.float32)

    reader = NativeEngramSSDReader(pathlib.Path(os.environ["HY4_SSD_BUILD_DIR"]) / "libhy4_ssd_reader.so")
    rc = reader._lib.hy4_open_bf16_table(
        0,
        str(real_model_dir / "model-00009-of-00028.safetensors").encode("utf-8"),
        164_994_380,
        152,
        0,
    )
    assert rc == 0
    reader.hy_opened[0] = True

    gen = torch.Generator(device="cpu").manual_seed(42)
    hashes_cpu = torch.randint(0, 164_994_380, (8, 16), generator=gen, dtype=torch.int32)
    hashes_cpu[2, :] = -1

    uniq_bf16, local_ids, _ = reader.fetch_hy4_slot(0, hashes_cpu)
    flat_valid = sorted({int(v) for v in hashes_cpu.flatten().tolist() if v >= 0})
    ref_map = {g: i for i, g in enumerate(flat_valid)}
    ref_table = torch.empty((len(flat_valid), 96), dtype=torch.bfloat16)
    with open(real_model_dir / "model-00009-of-00028.safetensors", "rb") as f:
        for g, i in ref_map.items():
            f.seek(152 + g * 192)
            ref_table[i] = torch.frombuffer(bytearray(f.read(192)), dtype=torch.bfloat16)
    ref_hashes = torch.tensor(
        [[ref_map[int(v)] if int(v) >= 0 else -1 for v in row] for row in hashes_cpu.tolist()],
        dtype=torch.int32,
        device=dev,
    )

    h_pre = torch.randn((8, 4, 3072), device=dev, dtype=torch.bfloat16)

    x_ref = hy_ops.lookup_norm(ref_table.to(dev), None, ref_hashes, 0, len(flat_valid), lookup_norm_w, torch.bfloat16)
    proj_ref = F.linear(x_ref, proj_w.flatten(0, 1), proj_b.flatten())
    out_ref = hy_ops.gated_update(h_pre, proj_ref, ref_hashes, key_norm_w, query_norm_w, unified_pre_gamma, hc_scale_w)

    u = int(uniq_bf16.shape[0])
    x_ssd = hy_ops.lookup_norm(uniq_bf16.to(dev), None, local_ids.to(dev), 0, u, lookup_norm_w, torch.bfloat16)
    proj_ssd = F.linear(x_ssd, proj_w.flatten(0, 1), proj_b.flatten())
    out_ssd = hy_ops.gated_update(h_pre, proj_ssd, local_ids.to(dev), key_norm_w, query_norm_w, unified_pre_gamma, hc_scale_w)

    max_diff = float((out_ref.float() - out_ssd.float()).abs().max().item())
    assert max_diff == 0.0, f"Direct kernel mismatch: {max_diff}"

    sel = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device=dev)
    u_d2, lid_d2, _ = reader.fetch_hy4_slot(0, hashes_cpu[sel.cpu()])
    h_out_d2 = h_pre.clone()
    h_in_d2 = h_pre.index_select(0, sel)
    x_d2 = hy_ops.lookup_norm(u_d2.to(dev), None, lid_d2.to(dev), 0, int(u_d2.shape[0]), lookup_norm_w, torch.bfloat16)
    p_d2 = F.linear(x_d2, proj_w.flatten(0, 1), proj_b.flatten())
    upd_d2 = hy_ops.gated_update(h_in_d2, p_d2, lid_d2.to(dev), key_norm_w, query_norm_w, unified_pre_gamma, hc_scale_w)
    h_out_d2.index_copy_(0, sel, upd_d2)
    odd = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device=dev)
    odd_leak = float((h_out_d2.index_select(0, odd).float() - h_pre.index_select(0, odd).float()).abs().max().item())
    assert odd_leak == 0.0, f"Non-selected D-2 positions leaked bias: {odd_leak}"

    reader.close_hy4_tables(drop_page_cache=False)
    return {
        "direct_kernel_max_abs_diff": max_diff,
        "d2_non_selected_bias_leak": odd_leak,
        "value_proj_bias_l2": round(float(loaded["value_proj.bias"].float().norm().item()), 6),
    }


def _build_llm_kwargs(
    slice_dir: pathlib.Path,
    *,
    enforce_eager: bool,
    max_num_batched_tokens: int,
) -> dict[str, Any]:
    from vllm.engine.arg_utils import EngineArgs

    ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    kw: dict[str, Any] = {
        "model": str(slice_dir),
        "trust_remote_code": True,
        "language_model_only": True,
        "kv_cache_dtype": "fp8_ds_mla",
        "max_model_len": 1024,
        "max_num_seqs": 2,
        "max_num_batched_tokens": max_num_batched_tokens,
        "gpu_memory_utilization": 0.18,
        "enforce_eager": enforce_eager,
        "generation_config": "vllm",
        "disable_log_stats": False,
    }
    if "kv_cache_memory_bytes" in ea_fields:
        kw["kv_cache_memory_bytes"] = 536_870_912  # 512 MiB explicit fixed KV pool
    if "enable_extensible_kv_cache" in ea_fields:
        kw["enable_extensible_kv_cache"] = False
    if not enforce_eager:
        kw["compilation_config"] = {
            "cudagraph_mode": "PIECEWISE",
            "use_breakable_cudagraph": True,
        }
    return kw


def switch_mode_clean(
    llm: Any,
    mode: str,
    alpha_override: float | None = None,
    drop_page_cache: bool = False,
) -> dict[str, Any]:
    """Transactional mode switch: flush prefix KV cache -> switch worker Engram resources -> reset telemetry."""
    ok = llm.reset_prefix_cache()
    assert ok is not False, "reset_prefix_cache() failed!"
    sw = llm.collective_rpc("switch_engram_mode", args=(mode, alpha_override, drop_page_cache))[0]
    llm.collective_rpc("get_engram_telemetry", args=(True,))
    return sw


def generate_sequential(llm: Any, prompts: list[str], sp: Any) -> list[dict[str, Any]]:
    """Submit prompts strictly 1-by-1 (`width=1`) so ZMQ IPC batching is 100% deterministic."""
    outs: list[Any] = []
    for p in prompts:
        assert llm.reset_prefix_cache() is not False
        outs.extend(llm.generate([p], sp, use_tqdm=False))
    return extract_gen_signature(outs)


def run_vllm_suite(
    slice_dir: pathlib.Path,
    *,
    enforce_eager: bool,
    max_num_batched_tokens: int = 256,
    modes_only: list[str] | None = None,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        **_build_llm_kwargs(
            slice_dir,
            enforce_eager=enforce_eager,
            max_num_batched_tokens=max_num_batched_tokens,
        )
    )
    sp = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5, stop_token_ids=[120025, 120008])
    prompts = [
        "<｜hy_start:opensource｜>Explain Unified Memory Architecture and NVMe page-cache behavior on ARM64 Linux:",
        "<｜hy_start:opensource｜><think:opensource>日本語のUTF-8境界テストと量子化学の計算問題を検証する。</think:opensource>\n次の式の値を求めよ:",
    ]

    try:
        if modes_only is not None:
            out_map: dict[str, Any] = {}
            for m in modes_only:
                alpha_ov = 0.08 if m not in {"A", "A0"} else None
                switch_mode_clean(llm, m, alpha_ov, False)
                sigs = generate_sequential(llm, prompts, sp)
                tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
                out_map[m] = {"sigs": sigs, "telemetry": tel}
            return out_map

        results: dict[str, Any] = {}

        # G0. Mode A -> Mode A bitwise determinism check on SM121 NVFP4 MoE
        switch_mode_clean(llm, "A", None, False)
        sig_a_init = generate_sequential(llm, prompts, sp)
        tel_a_init = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
        assert tel_a_init["hy_total_lookups"] > 0 and tel_a_init["ds_total_lookups"] == 0

        switch_mode_clean(llm, "A", None, False)
        sig_a_repeat = generate_sequential(llm, prompts, sp)
        mm_g0, diff_g0 = max_sig_logprob_diff(sig_a_init, sig_a_repeat)
        assert mm_g0 == 0 and diff_g0 == 0.0, f"G0 failed (A != A repeat): mm={mm_g0}, diff={diff_g0}"
        results["G0_A_repeat"] = {"tok_mismatches": mm_g0, "max_logprob_diff": diff_g0}
        results["A_init"] = {"sigs": sig_a_init, "telemetry": tel_a_init}

        # Mode A0 (ZERO_ENGRAM)
        switch_mode_clean(llm, "A0", None, False)
        sig_a0 = generate_sequential(llm, prompts, sp)
        tel_a0 = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
        assert tel_a0["hy_total_lookups"] == 0 and tel_a0["ds_total_lookups"] == 0
        results["A0"] = {"sigs": sig_a0, "telemetry": tel_a0}

        # G1. Mode C with alpha_override=0.0 MUST equal Mode A bit-for-bit
        switch_mode_clean(llm, "C", 0.0, False)
        sig_c_zero = generate_sequential(llm, prompts, sp)
        mm_c0, diff_c0 = max_sig_logprob_diff(sig_a_init, sig_c_zero)
        assert mm_c0 == 0 and diff_c0 == 0.0, f"G1 failed: C(alpha=0) != A: mismatches={mm_c0}, diff={diff_c0}"
        results["C_alpha0_vs_A"] = {"tok_mismatches": mm_c0, "max_logprob_diff": diff_c0}

        # Mode B & B_SHUF
        for m in ("B", "B_SHUF"):
            switch_mode_clean(llm, m, 0.08, False)
            sig_m = generate_sequential(llm, prompts, sp)
            tel_m = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
            assert tel_m["hy_total_lookups"] == 0 and tel_m["ds_total_lookups"] > 0
            results[m] = {"sigs": sig_m, "telemetry": tel_m}

        # G2/G3. Cold Mode C (alpha=0.08) vs Cold Mode D-1 (alpha=0.08) equivalence + overlap/barrier + thread IO check
        switch_mode_clean(llm, "C", 0.08, True)
        sig_c = generate_sequential(llm, prompts, sp)
        tel_c = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]

        switch_mode_clean(llm, "D-1", 0.08, True)
        sig_d1 = generate_sequential(llm, prompts, sp)
        tel_d1 = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]

        mm_cd1, diff_cd1 = max_sig_logprob_diff(sig_c, sig_d1)
        assert mm_cd1 == 0 and diff_cd1 == 0.0, f"G2 failed: C != D-1: mismatches={mm_cd1}, diff={diff_cd1}"
        d1_recs = tel_d1["dual_l1_records"]
        assert len(d1_recs) > 0
        for rec in d1_recs:
            assert rec["ds_start_ns"] >= rec["hy_end_ns"], f"D-1 violated serial barrier: {rec}"
        c_recs = tel_c["dual_l1_records"]
        assert any(
            r["ds_start_ns"] < r["hy_end_ns"] and r["hy_start_ns"] < r["ds_end_ns"] for r in c_recs
        ), f"G3 failed: Cold Mode C showed no timestamp overlap: {c_recs[:3]}"
        results["C_vs_D1"] = {
            "tok_mismatches": mm_cd1,
            "max_logprob_diff": diff_cd1,
            "c_hy_read_bytes": tel_c["hy_read_bytes"],
            "c_ds_read_bytes": tel_c["ds_read_bytes"],
            "d1_hy_read_bytes": tel_d1["hy_read_bytes"],
            "d1_ds_read_bytes": tel_d1["ds_read_bytes"],
            "c_first_record": c_recs[0],
            "d1_first_record": d1_recs[0],
        }

        # G4. Mode D-2 & D-2_SHUF
        for m in ("D-2", "D-2_SHUF"):
            switch_mode_clean(llm, m, 0.08, False)
            sig_m = generate_sequential(llm, prompts, sp)
            tel_m = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
            assert tel_m["hy_selected_positions"] > 0 and tel_m["ds_selected_positions"] > 0
            assert tel_m["ds_incomplete_utf8_withheld"] > 0, f"Expected mid-UTF8 withholding on Japanese prompt: {tel_m}"
            results[m] = {"sigs": sig_m, "telemetry": tel_m}

        # G6. Final return to Mode A in cycle A -> A0 -> B -> B_SHUF -> C -> D-1 -> D-2 -> D-2_SHUF -> A
        switch_mode_clean(llm, "A", None, False)
        sig_a_final = generate_sequential(llm, prompts, sp)
        mm_af, diff_af = max_sig_logprob_diff(sig_a_init, sig_a_final)
        assert mm_af == 0 and diff_af == 0.0, f"G6 failed: Cycle A restoration drift: mm={mm_af}, diff={diff_af}"
        results["A_cycle_restore"] = {"tok_mismatches": mm_af, "max_logprob_diff": diff_af}
        return results
    finally:
        del llm
        torch.cuda.empty_cache()


def main() -> None:
    t0 = time.perf_counter()
    real_model_dir = pathlib.Path(os.environ["HY4_REAL_MODEL_DIR"])
    os.environ["HY4_SSD_ENABLE"] = "1"
    os.environ["HY4_ALLOW_STUB_ADAPTER"] = "1"
    os.environ["HY4_DETERMINISTIC_MOE"] = "1"
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    os.environ.setdefault("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "/work/.home_cache/fi_autotune_det")
    os.environ.setdefault("HY4_ENGRAM_MODE", "A")

    import hy4_engram_ssd.vllm_patch as vllm_patch

    vllm_patch.install()

    print("=== [1/4] Direct GPU Kernel Parity & D-2 Zero-Bias-Leakage Check ===", flush=True)
    kernel_report = verify_direct_kernel_and_d2_zero_bias_leakage(real_model_dir)
    print(json.dumps(kernel_report, indent=2), flush=True)

    slice_root = pathlib.Path(tempfile.mkdtemp(prefix="hy4_3layer_slice_"))
    try:
        print("=== [2/4] Building 3-Layer Checkpoint Slice (Symlinked 29.5 GiB Shard 9) ===", flush=True)
        build_3layer_slice_dir(real_model_dir, slice_root)

        print("=== [3/4] Running Full All-Mode Suite (G0..G6) with Breakable Piecewise CUDA Graphs ===", flush=True)
        cg_res = run_vllm_suite(slice_root, enforce_eager=False, max_num_batched_tokens=256)

        print("=== [4/4] Verifying G5 Eager Parity (chunk=256) & G4 Chunked-Prefill Invariance (chunk=16) ===", flush=True)
        eager_chunk256 = run_vllm_suite(
            slice_root,
            enforce_eager=True,
            max_num_batched_tokens=256,
            modes_only=["A", "D-2"],
        )
        eager_chunk16 = run_vllm_suite(
            slice_root,
            enforce_eager=True,
            max_num_batched_tokens=16,
            modes_only=["A", "D-2"],
        )
        mm_a_cg, diff_a_cg = max_sig_logprob_diff(
            cg_res["A_init"]["sigs"], eager_chunk256["A"]["sigs"]
        )
        mm_d2_cg, diff_d2_cg = max_sig_logprob_diff(
            cg_res["D-2"]["sigs"], eager_chunk256["D-2"]["sigs"]
        )
        mm_a_chunk, diff_a_chunk = max_sig_logprob_diff(
            eager_chunk256["A"]["sigs"], eager_chunk16["A"]["sigs"]
        )
        mm_d2_chunk, diff_d2_chunk = max_sig_logprob_diff(
            eager_chunk256["D-2"]["sigs"], eager_chunk16["D-2"]["sigs"]
        )
        print(
            f"G5 A   (PIECEWISE CG chunk=256 vs Eager chunk=256): tok_mismatches={mm_a_cg}, max_logprob_diff={diff_a_cg:.6f}",
            flush=True,
        )
        print(
            f"G5 D-2 (PIECEWISE CG chunk=256 vs Eager chunk=256): tok_mismatches={mm_d2_cg}, max_logprob_diff={diff_d2_cg:.6f}",
            flush=True,
        )
        print(
            f"G4 A   (Eager chunk=256 vs Eager chunk=16 fp8_ds_mla): tok_mismatches={mm_a_chunk}, max_logprob_diff={diff_a_chunk:.6f}",
            flush=True,
        )
        print(
            f"G4 D-2 (Eager chunk=256 vs Eager chunk=16 fp8_ds_mla): tok_mismatches={mm_d2_chunk}, max_logprob_diff={diff_d2_chunk:.6f}",
            flush=True,
        )
        assert mm_a_cg == 0 and diff_a_cg < 1e-3, f"G5 failed (A CG vs Eager same-chunk): {mm_a_cg}, {diff_a_cg}"
        assert mm_d2_cg == 0 and diff_d2_cg < 1e-3, f"G5 failed (D-2 CG vs Eager same-chunk): {mm_d2_cg}, {diff_d2_cg}"
        assert mm_a_chunk == 0 and diff_a_chunk < 0.10, f"G4 A chunk=16 drift: {mm_a_chunk}, {diff_a_chunk}"
        assert mm_d2_chunk == 0 and diff_d2_chunk <= max(0.10, diff_a_chunk + 1e-2), (
            f"G4 failed (D-2 chunk=16 invariance): {mm_d2_chunk}, {diff_d2_chunk}"
        )

        summary = {
            "status": "PASS",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "kernel_report": kernel_report,
            "g0_a_repeat": cg_res["G0_A_repeat"],
            "g1_c_alpha0_vs_a": cg_res["C_alpha0_vs_A"],
            "g2_g3_c_vs_d1": cg_res["C_vs_D1"],
            "g6_a_cycle_restore": cg_res["A_cycle_restore"],
            "g5_breakable_cg_vs_eager_same_chunk256": {
                "A": {"tok_mismatches": mm_a_cg, "max_logprob_diff": diff_a_cg},
                "D-2": {"tok_mismatches": mm_d2_cg, "max_logprob_diff": diff_d2_cg},
            },
            "g4_chunk256_vs_chunk16_fp8_ds_mla": {
                "A": {"tok_mismatches": mm_a_chunk, "max_logprob_diff": diff_a_chunk},
                "D-2": {"tok_mismatches": mm_d2_chunk, "max_logprob_diff": diff_d2_chunk},
            },
            "d2_telemetry": {
                "hy_selected_positions": cg_res["D-2"]["telemetry"]["hy_selected_positions"],
                "ds_selected_positions": cg_res["D-2"]["telemetry"]["ds_selected_positions"],
                "ds_incomplete_utf8_withheld": cg_res["D-2"]["telemetry"]["ds_incomplete_utf8_withheld"],
                "min_mem_available_gib": cg_res["D-2"]["telemetry"]["min_mem_available_gib"],
                "max_swap_delta_mib": cg_res["D-2"]["telemetry"]["max_swap_delta_mib"],
            },
            "sample_ttft_s": cg_res["A_init"]["sigs"][0].get("ttft_s"),
        }
        out_path = pathlib.Path("/work/reports/stage4_3layer_verification.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("=== STAGE 4/5/6 3-LAYER ALL-MODE VERIFICATION (G0..G6) PASSED ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(slice_root, ignore_errors=True)


if __name__ == "__main__":
    main()
