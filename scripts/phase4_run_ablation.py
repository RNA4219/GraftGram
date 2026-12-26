"""Phase 4B: Depth-Matched & Injection-Timing-Matched Engram Replacement Evaluation Harness.

Executes:
  1. Mandatory 16-point Pre-Evaluation Sanity & Equivalence Gate + Fixed-Input Checksum Dump
     (`reports/phase4/equivalence_checks.json`, fail-closed).
  2. Stage P2: `AA-Omniscience-300` Teacher-Forced NLL across core replacement & leave-one-out modes
     + automatic `reports/phase4/interim_report.md` emission (without altering pre-registered conditions).
  3. Stage P3-P5: Full `AA-Omniscience-300` NLL, `AAII-128` (`batch=16`), `AA-Omniscience-100` (`width=1`),
     Shuffle controls, `SHARED` vs `FITTED` comparisons, `F2..F5`, `B2_NATIVE` / `B2_ALIGNED`, `C4`,
     injection-strength sensitivity (`NATRMS`, `RMS`, `LIN`), isolated `DISTILLED` control, and
     Cold/Warm Systems Benchmark (`width=1` & `batch=16`).
  4. Full pre-registered statistical compilation (`m=16` Holm-Bonferroni, Exact McNemar, Agresti-Min 95% CI,
     100k paired sign-flip permutation, 10k paired bootstrap 95% CI, Cohen's d_z, Layerwise Recovery Ratios,
     and paired interactions) into `reports/phase4/`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import shutil
import statistics
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from phase3_audited_eval import (
    DIAGNOSTIC_PARSER,
    EOS_ID,
    EOT_ID,
    FORCED_SUFFIX_IDS,
    PAD_ID,
    WARMUP_PROMPTS,
    _run_aaii_chunk,
    agresti_min_95ci,
    encode_chat,
    exact_mcnemar_two_sided,
    grade_item,
    grade_item_diagnostic_constrained,
    prepare_suite_tasks,
    run_mode_warmup,
    safe_reset_prefix_cache,
    sign_flip_permutation_pvalue,
)

# Stage-ordered mode schedules matching Section 8 (P1 -> P2 -> P3 -> P4 -> P5)
P2_TF300_MODES: tuple[str, ...] = (
    "A0",
    "A1",
    "A4",
    "B1",
    "B1_SHUF",
    "L1",
    "L11",
    "L21",
    "L31",
    "R1",
    "R11",
    "R21",
    "R31",
    "F1",
    "R11_SHARED",
    "R21_SHARED",
    "R31_SHARED",
    "F1_SHARED",
    "F4_SHARED",
)

P4_TF300_EXTRA_MODES: tuple[str, ...] = (
    "B2_NATIVE",
    "B2_NATIVE_SHUF",
    "B2_ALIGNED",
    "B2_ALIGNED_SHUF",
    "R1_SHUF",
    "R11_SHUF",
    "R21_SHUF",
    "R31_SHUF",
    "F1_SHUF",
    "F2",
    "F2_SHUF",
    "F3",
    "F3_SHUF",
    "F4",
    "F4_SHUF",
    "F4_SHARED_SHUF",
    "F5",
    "C4",
    "C4_SHUF",
    "F1_ALPHA_NATRMS",
    "F1_ALPHA_RMS",
    "F1_ALPHA_LIN",
    "F1_DISTILLED",
)

P3_AAII_CORE_MODES: tuple[str, ...] = (
    "A0",
    "A4",
    "B1",
    "B1_SHUF",
    "A1",
    "L1",
    "L11",
    "L21",
    "L31",
    "R1",
    "R11",
    "R21",
    "R31",
    "F1",
    "B2_NATIVE",
    "B2_ALIGNED",
)

P4_AAII_EXTRA_MODES: tuple[str, ...] = (
    "R1_SHUF",
    "R11_SHUF",
    "R21_SHUF",
    "R31_SHUF",
    "F1_SHUF",
    "B2_NATIVE_SHUF",
    "F1_SHARED",
    "F4_SHARED",
    "F4_SHARED_SHUF",
    "F2",
    "F2_SHUF",
    "F3",
    "F3_SHUF",
    "F4",
    "F5",
    "F1_ALPHA_LIN",
    "F1_ALPHA_NATRMS",
    "C4",
    "C4_SHUF",
)

P5_OMNI_MODES: tuple[str, ...] = (
    "A0",
    "A1",
    "A4",
    "B1",
    "B1_SHUF",
    "L1",
    "L11",
    "L21",
    "L31",
    "R1",
    "R1_SHUF",
    "R11",
    "R11_SHUF",
    "R21",
    "R21_SHUF",
    "R31",
    "R31_SHUF",
    "F1",
    "F1_SHUF",
    "F1_SHARED",
    "F4_SHARED",
    "F4_SHARED_SHUF",
    "F2",
    "F2_SHUF",
    "F3",
    "F3_SHUF",
    "F4",
    "F5",
    "B2_NATIVE",
    "B2_NATIVE_SHUF",
    "B2_ALIGNED",
    "C4",
    "C4_SHUF",
    "F1_ALPHA_LIN",
    "F1_ALPHA_NATRMS",
)

TIER1_AAII_CORE_MODES: tuple[str, ...] = (
    "A0",
    "A4",
    "B1",
    "B1_SHUF",
    "A1",
    "F1",
    "F1_SHUF",
    "B2_NATIVE",
    "B2_ALIGNED",
)

TIER1_OMNI_CORE_MODES: tuple[str, ...] = (
    "A0",
    "A1",
    "A4",
    "B1",
    "B1_SHUF",
    "L1",
    "L11",
    "L21",
    "L31",
    "R1",
    "R11",
    "R21",
    "R31",
    "F1",
    "F1_SHUF",
    "F1_SHARED",
    "F4_SHARED",
    "B2_NATIVE",
    "B2_NATIVE_SHUF",
    "B2_ALIGNED",
)

TIER3_AAII_CONTINUATION_MODES: tuple[str, ...] = (
    "L1",
    "L11",
    "L21",
    "L31",
    "R1",
    "R1_SHUF",
    "R11",
    "R11_SHUF",
    "R21",
    "R21_SHUF",
    "R31",
    "R31_SHUF",
    "B2_NATIVE_SHUF",
    "F1_SHARED",
    "F4_SHARED",
    "F4_SHARED_SHUF",
    "F2",
    "F2_SHUF",
    "F3",
    "F3_SHUF",
    "F4",
    "F5",
    "F1_ALPHA_LIN",
    "F1_ALPHA_NATRMS",
    "C4",
    "C4_SHUF",
)

SYSTEM_BENCH_MODES: tuple[str, ...] = (
    "A0",
    "A1",
    "A4",
    "B1",
    "R11",
    "F1",
    "F1_SHARED",
    "F4_SHARED",
    "B2_NATIVE",
    "B2_ALIGNED",
    "C4",
)

PHASE3_EQUIV_MAP: dict[str, str] = {
    "A0": "A0",
    "A4": "A",
    "B1": "B",
    "B1_SHUF": "B_SHUF",
}


def read_proc_faults_and_rss() -> dict[str, float]:
    minflt = 0
    majflt = 0
    rss_mib = 0.0
    hwm_mib = 0.0
    if os.path.exists("/proc/self/stat"):
        raw = pathlib.Path("/proc/self/stat").read_text(encoding="utf-8", errors="ignore")
        rparen = raw.rfind(")")
        if rparen > 0:
            fields = raw[rparen + 2 :].split()
            if len(fields) > 10:
                minflt = int(fields[7])
                majflt = int(fields[9])
    if os.path.exists("/proc/self/status"):
        for line in pathlib.Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                rss_mib = round(int(line.split()[1]) / 1024.0, 2)
            elif line.startswith("VmHWM:"):
                hwm_mib = round(int(line.split()[1]) / 1024.0, 2)
    return {
        "minflt": minflt,
        "majflt": majflt,
        "rss_mib": rss_mib,
        "peak_rss_mib": max(rss_mib, hwm_mib),
    }


def paired_bootstrap_95ci(
    deltas: list[float],
    *,
    seed: int = 20261226,
    n_boot: int = 10_000,
) -> tuple[float, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    if float(np.std(arr)) == 0.0:
        v = round(float(arr.mean()), 6)
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (round(float(lo), 6), round(float(hi), 6))


def paired_cohens_dz(deltas: list[float]) -> float:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return round(float(arr.mean()) / sd, 6)


def _eval_tf_prefix(
    llm: Any,
    docs: list[dict[str, Any]],
    n_items: int = 16,
) -> list[float]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    vals: list[float] = []
    for doc in docs[:n_items]:
        pids = doc["prompt_ids"]
        aids = doc["ans_ids"]
        full_ids = pids + aids
        safe_reset_prefix_cache(llm)
        out = llm.generate([TokensPrompt(prompt_token_ids=full_ids)], sp_tf, use_tqdm=False)[0]
        plps = out.prompt_logprobs or []
        tok_nlls = [
            -float(plps[len(pids) + off][tid].logprob)
            for off, tid in enumerate(aids)
            if (len(pids) + off) < len(plps) and plps[len(pids) + off] is not None and tid in plps[len(pids) + off]
        ]
        vals.append(float(statistics.mean(tok_nlls)))
    return vals


def _fixed_gen_probe(
    llm: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int = 12,
) -> tuple[list[int], str, list[float]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    safe_reset_prefix_cache(llm)
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=max_tokens,
        prompt_logprobs=1,
        stop_token_ids=[EOS_ID, EOT_ID],
    )
    out = llm.generate([TokensPrompt(prompt_token_ids=prompt_ids)], sp, use_tqdm=False)[0]
    gids = list(out.outputs[0].token_ids)
    sha = hashlib.sha256(",".join(map(str, gids)).encode("ascii")).hexdigest()
    plps = out.prompt_logprobs or []
    tail_lps: list[float] = []
    for pos in range(max(1, len(prompt_ids) - 6), len(prompt_ids)):
        tid = prompt_ids[pos]
        if pos < len(plps) and plps[pos] is not None and tid in plps[pos]:
            tail_lps.append(round(float(plps[pos][tid].logprob), 6))
    return gids, sha, tail_lps


def run_mandatory_16point_gate(
    llm: Any,
    tok: Any,
    tasks_by_suite: dict[str, list[dict[str, Any]]],
    phase3_raw_dir: pathlib.Path,
    phase4_reports_dir: pathlib.Path,
) -> dict[str, Any]:
    """Execute all 16 mandatory pre-evaluation checks in Section 5 + fixed-input checksum trace dump."""
    from vllm import SamplingParams

    print("=== RUNNING MANDATORY 16-POINT PRE-EVALUATION SANITY & EQUIVALENCE GATE ===", flush=True)
    t0 = time.perf_counter()
    adapter_manifest_path = phase4_reports_dir / "adapter_manifest.json"
    if not adapter_manifest_path.is_file():
        raise FileNotFoundError(f"Missing {adapter_manifest_path}; run phase4_fit_multilayer_adapters.py first!")
    adapter_manifest = json.loads(adapter_manifest_path.read_text(encoding="utf-8"))

    probe_prompt = (
        "Explain the physical relationship between Tokyo Tower (東京タワー, 333 m) and "
        "electromagnetic wavelength λ = c / f in two concise sentences."
    )
    probe_ids = encode_chat(tok, "Answer concisely and accurately.", probe_prompt, reasoning_effort="no_think")
    tf_docs = tasks_by_suite["tf300"]
    aaii_docs = tasks_by_suite["aaii"]

    # 1-3. Equivalence against saved Phase 3 results (tf300 prefix 16 + AAII-128 fixed batch=16 chunk 0!)
    phase3_equiv_results: dict[str, Any] = {}
    sp_s1 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=2048, stop_token_ids=[EOS_ID, EOT_ID])
    sp_s2 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=32, stop_token_ids=[EOS_ID, EOT_ID])
    chunk0 = [(idx, aaii_docs[idx]) for idx in range(16)]

    for p4_mode, p3_mode in PHASE3_EQUIV_MAP.items():
        run_mode_warmup(llm, tok, p4_mode)
        tf16 = _eval_tf_prefix(llm, tf_docs, 16)
        p3_tf_path = phase3_raw_dir / f"{p3_mode}.tf300.jsonl"
        p3_tf_rows = [json.loads(l) for l in p3_tf_path.read_text(encoding="utf-8").splitlines() if l.strip()][:16]
        tf_max_diff = max(abs(a - float(b["mean_nll"])) for a, b in zip(tf16, p3_tf_rows))

        run_mode_warmup(llm, tok, p4_mode)
        c0_recs = _run_aaii_chunk(llm, tok, p4_mode, chunk0, sp_s1, sp_s2, batch_size_cfg=16)
        p3_aaii_path = phase3_raw_dir / f"{p3_mode}.aaii.jsonl"
        p3_aaii_rows = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in p3_aaii_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        sha_matches = sum(
            1 for r in c0_recs if r["gen_ids_sha256"] == p3_aaii_rows[r["task_id"]]["gen_ids_sha256"]
        )
        verdict_matches = sum(
            1 for r in c0_recs if int(r["correct"]) == int(p3_aaii_rows[r["task_id"]]["correct"])
        )
        phase3_equiv_results[p4_mode] = {
            "phase3_mode": p3_mode,
            "tf300_prefix16_max_abs_diff": round(tf_max_diff, 8),
            "aaii_chunk0_16_exact_sha256_matches": sha_matches,
            "aaii_chunk0_16_verdict_matches": verdict_matches,
            "exact_match": (tf_max_diff <= 1e-5 and sha_matches == 16),
        }
        print(f"  [Equiv {p4_mode} vs Phase3 {p3_mode}] tf_diff={tf_max_diff:.7f} aaii_sha={sha_matches}/16", flush=True)

    # 4-11, 13, 15, 16. Fixed-input per-layer checksum trace dump across A0, A1, A4, B1, F1, F4_SHARED, B2_NATIVE
    traces_by_mode: dict[str, list[dict[str, Any]]] = {}
    tels_by_mode: dict[str, dict[str, Any]] = {}
    probe_outputs: dict[str, dict[str, Any]] = {}

    for m_tr in ("A0", "A1", "A4", "B1", "L11", "L21", "L31", "F1", "F4_SHARED", "B2_NATIVE", "B2_NATIVE_OFF_CTRL"):
        llm.collective_rpc("switch_engram_mode", args=(m_tr, None, True))
        llm.collective_rpc("get_engram_telemetry", args=(True,))
        llm.collective_rpc("set_engram_trace", args=(True, True))
        gids, sha, tail_lps = _fixed_gen_probe(llm, probe_ids, max_tokens=4)
        llm.collective_rpc("set_engram_trace", args=(False, False))
        tr_recs = llm.collective_rpc("get_engram_trace", args=(True,))[0]
        tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
        traces_by_mode[m_tr] = tr_recs
        tels_by_mode[m_tr] = tel
        probe_outputs[m_tr] = {"gen_ids": gids, "gen_ids_sha256": sha, "tail_prompt_logprobs": tail_lps}

    # 12. alpha=0 equivalence checks
    alpha_zero_checks: dict[str, Any] = {}
    alpha_zero_specs = [
        ("F1_alpha0_eq_A0", "F1", 0.0, "A0"),
        ("F4_SHARED_alpha0_eq_A0", "F4_SHARED", 0.0, "A0"),
        ("R11_alpha11_0_eq_L11", "R11", {11: 0.0}, "L11"),
        ("R21_alpha21_0_eq_L21", "R21", {21: 0.0}, "L21"),
        ("R31_alpha31_0_eq_L31", "R31", {31: 0.0}, "L31"),
        ("F1_deep_alpha0_eq_B1", "F1", {11: 0.0, 21: 0.0, 31: 0.0}, "B1"),
        ("C4_ds_alpha0_eq_A4", "C4", 0.0, "A4"),
        ("B2_NATIVE_alpha0_eq_OFF_CTRL", "B2_NATIVE", 0.0, "B2_NATIVE_OFF_CTRL"),
    ]
    for chk_name, m_test, a_ov, m_ref in alpha_zero_specs:
        llm.collective_rpc("switch_engram_mode", args=(m_test, a_ov, False))
        gids, sha, tail_lps = _fixed_gen_probe(llm, probe_ids, max_tokens=4)
        ref = probe_outputs[m_ref]
        lp_diff = max((abs(x - y) for x, y in zip(tail_lps, ref["tail_prompt_logprobs"])), default=0.0)
        alpha_zero_checks[chk_name] = {
            "test_mode": m_test,
            "alpha_override": a_ov,
            "reference_mode": m_ref,
            "sha256_equal": (sha == ref["gen_ids_sha256"]),
            "max_prompt_logprob_abs_diff": round(lp_diff, 8),
            "passed": (sha == ref["gen_ids_sha256"] and lp_diff == 0.0),
        }
    # Also record B2_NATIVE_OFF_CTRL vs A0 comparison (tests whether carry flush at L14 affects A0)
    lp_diff_b2_a0 = max(
        (abs(x - y) for x, y in zip(probe_outputs["B2_NATIVE_OFF_CTRL"]["tail_prompt_logprobs"], probe_outputs["A0"]["tail_prompt_logprobs"])),
        default=0.0,
    )
    alpha_zero_checks["B2_NATIVE_OFF_CTRL_vs_A0_diagnostic"] = {
        "sha256_equal": (probe_outputs["B2_NATIVE_OFF_CTRL"]["gen_ids_sha256"] == probe_outputs["A0"]["gen_ids_sha256"]),
        "max_prompt_logprob_abs_diff": round(lp_diff_b2_a0, 8),
    }

    # 14. Mode-switch cycle invariance (A4 -> F1 -> B2_NATIVE -> A0 -> A4)
    for m_cyc in ("F1", "B2_NATIVE", "A0", "A4"):
        llm.collective_rpc("switch_engram_mode", args=(m_cyc, None, False))
        if m_cyc != "A4":
            _fixed_gen_probe(llm, probe_ids, max_tokens=4)
    _, sha_a4_after, lps_a4_after = _fixed_gen_probe(llm, probe_ids, max_tokens=4)
    mode_switch_clean = (
        sha_a4_after == probe_outputs["A4"]["gen_ids_sha256"]
        and lps_a4_after == probe_outputs["A4"]["tail_prompt_logprobs"]
    )

    # Extract specific trace assertions on F1, F4_SHARED, A1, A4, B1, A0
    f1_prefill = [r for r in traces_by_mode["F1"] if r["phase"] == "prefill"]
    f1_decode = [r for r in traces_by_mode["F1"] if r["phase"] == "decode"]
    f4s_prefill = [r for r in traces_by_mode["F4_SHARED"] if r["phase"] == "prefill"]
    a1_prefill = [r for r in traces_by_mode["A1"] if r["phase"] == "prefill"]
    a4_l1 = next(r for r in traces_by_mode["A4"] if r["phase"] == "prefill" and r["layer_id_0based"] == 1)
    b1_l1 = next(r for r in traces_by_mode["B1"] if r["phase"] == "prefill" and r["layer_id_0based"] == 1)
    a0_l1 = next(r for r in traces_by_mode["A0"] if r["phase"] == "prefill" and r["layer_id_0based"] == 1)

    f1_tel = tels_by_mode["F1"]
    slot0_tel = f1_tel["per_ds_slot"]["0"]
    slot1_tel = f1_tel["per_ds_slot"]["1"]

    checks_16 = {
        "01_native_provider_equals_phase3_A": phase3_equiv_results["A4"]["exact_match"],
        "02_disabled_provider_equals_phase3_A0": phase3_equiv_results["A0"]["exact_match"],
        "03_d1_single_layer_equals_phase3_B": (
            phase3_equiv_results["B1"]["exact_match"] and phase3_equiv_results["B1_SHUF"]["exact_match"]
        ),
        "04_ds_layer14_real_read_verified": (
            int(slot1_tel["fetch_calls"]) > 0
            and int(slot1_tel["unique_rows"]) > 0
            and int(slot1_tel["logical_read_bytes"]) > 0
        ),
        "05_ds_layer1_and_14_hash_parity_verified": (
            adapter_manifest["ds1214_two_table_official_parity_audit"]["slots"]["0"]["dot_pearson_r_vs_official_llamacpp"] > 0.95
            and adapter_manifest["ds1214_two_table_official_parity_audit"]["slots"]["1"]["dot_pearson_r_vs_official_llamacpp"] > 0.95
        ),
        "06_ds_row_ids_within_physical_bounds": (
            slot0_tel["min_physical_row_id"] is not None
            and 0 <= int(slot0_tel["min_physical_row_id"]) <= int(slot0_tel["max_physical_row_id"]) < 384_006_168
            and slot1_tel["min_physical_row_id"] is not None
            and 384_006_168 <= int(slot1_tel["min_physical_row_id"]) <= int(slot1_tel["max_physical_row_id"]) < 768_022_850
        ),
        "07_all_4_layers_actively_inject": (
            len(f1_prefill) == 4
            and all(r["delta_rms"] > 0.0 and r["pre_hidden_sha256"] != r["post_hidden_sha256"] for r in f1_prefill)
        ),
        "08_zero_misinjection_on_non_target_layers": (
            all(int(t["unexpected_layer_calls"]) == 0 for t in tels_by_mode.values())
            and len([r for r in a1_prefill if r["layer_id_0based"] in (11, 21, 31)]) == 3
            and all(
                (r["delta_rms"] == 0.0 and r["pre_hidden_sha256"] == r["post_hidden_sha256"])
                for r in a1_prefill
                if r["layer_id_0based"] in (11, 21, 31)
            )
            and all(
                int(tels_by_mode["A1"]["per_layer"][lk]["hy_lookups"]) == 0
                and int(tels_by_mode["A1"]["per_layer"][lk]["hy_residual_updates"]) == 0
                for lk in ("11", "21", "31")
            )
        ),
        "09_independent_hidden_state_per_layer": (
            len({r["pre_hidden_sha256"] for r in f1_prefill}) == 4
            and len({r["pre_hidden_sha256"] for r in f4s_prefill}) == 4
        ),
        "10_independent_gate_recalculation_per_layer": (
            len({r["delta_sha256"] for r in f4s_prefill}) == 4
            and len({round(float((r["gate_stats"] or {}).get("raw_gate_sum", 0.0)), 6) for r in f4s_prefill}) == 4
        ),
        "11_native_and_ds_injection_graph_position_identical": (
            a4_l1["pre_hidden_sha256"] == b1_l1["pre_hidden_sha256"] == a0_l1["pre_hidden_sha256"]
        ),
        "12_alpha_zero_equals_corresponding_off": all(
            v["passed"] for k, v in alpha_zero_checks.items() if k != "B2_NATIVE_OFF_CTRL_vs_A0_diagnostic"
        ),
        "13_prefill_and_decode_both_inject": (
            any(r["delta_rms"] > 0.0 for r in f1_prefill)
            and any(r["delta_rms"] > 0.0 for r in f1_decode)
        ),
        "14_mode_switch_zero_kv_cache_contamination": mode_switch_clean,
        "15_zero_nan_or_inf": all(int(t["nan_inf_total"]) == 0 for t in tels_by_mode.values()),
        "16_zero_test_stub_in_production": all(
            not bool(linfo.get("adapter_is_stub", False))
            for t in tels_by_mode.values()
            for linfo in t["per_layer"].values()
        ),
    }

    all_passed = all(checks_16.values())
    gate_bundle = {
        "schema": "graftgram-phase4-equivalence-and-sanity-gate/v1",
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_16_mandatory_gates_passed": all_passed,
        "mandatory_16_checks": checks_16,
        "phase3_baseline_equivalence": phase3_equiv_results,
        "alpha_zero_equivalence": alpha_zero_checks,
        "fixed_input_probe": {
            "prompt": probe_prompt,
            "prompt_token_count": len(probe_ids),
            "mode_outputs": probe_outputs,
            "f1_per_ds_slot_telemetry": f1_tel["per_ds_slot"],
            "f1_trace_dump": traces_by_mode["F1"],
            "f4_shared_trace_dump": traces_by_mode["F4_SHARED"],
            "b2_native_trace_dump": traces_by_mode["B2_NATIVE"],
            "a1_trace_dump": traces_by_mode["A1"],
            "a4_layer1_trace": a4_l1,
            "b1_layer1_trace": b1_l1,
            "a0_layer1_trace": a0_l1,
        },
    }
    out_path = phase4_reports_dir / "equivalence_checks.json"
    out_path.write_text(json.dumps(gate_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== 16-POINT MANDATORY GATE RESULT: all_passed={all_passed} ({gate_bundle['elapsed_sec']}s) ===", flush=True)
    if not all_passed:
        failed = [k for k, v in checks_16.items() if not v]
        raise RuntimeError(f"FAIL-CLOSED: Mandatory Phase 4 pre-evaluation gate failed on: {failed}")
    return gate_bundle


def run_tf300_phase4_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    p4_raw_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    ckpt_path = p4_raw_dir / f"{mode}.tf300.jsonl"
    tel_path = p4_raw_dir / f"{mode}.tf300.telemetry.json"
    if ckpt_path.is_file() and tel_path.is_file():
        existing = [json.loads(l) for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(existing) == len(docs):
            print(f"[tf300 | {mode}] Already complete ({len(existing)}/300)", flush=True)
            return existing

    run_mode_warmup(llm, tok, mode)
    proc0 = read_proc_faults_and_rss()
    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    tot_prompt_toks = 0
    tot_pf_s = 0.0
    for idx, doc in enumerate(docs):
        pids = doc["prompt_ids"]
        aids = doc["ans_ids"]
        if not aids:
            continue
        full_ids = pids + aids
        safe_reset_prefix_cache(llm)
        out = llm.generate([TokensPrompt(prompt_token_ids=full_ids)], sp_tf, use_tqdm=False)[0]
        m = out.metrics
        if m is not None:
            tot_pf_s += max(0.0, float(m.first_token_ts - m.scheduled_ts))
        tot_prompt_toks += len(full_ids)
        plps = out.prompt_logprobs or []
        tok_nlls: list[float] = []
        for offset, target_tid in enumerate(aids):
            pos = len(pids) + offset
            if pos < len(plps) and plps[pos] is not None and target_tid in plps[pos]:
                tok_nlls.append(-float(plps[pos][target_tid].logprob))
        mean_nll = float(statistics.mean(tok_nlls)) if tok_nlls else float("nan")
        records.append(
            {
                "idx": idx,
                "suite": "tf300",
                "mode": mode,
                "task_id": doc["task_id"],
                "domain": doc["domain"],
                "prompt_tokens": len(pids),
                "ans_tokens": len(tok_nlls),
                "mean_nll": round(mean_nll, 6),
                "sum_nll": round(float(sum(tok_nlls)), 6),
            }
        )

    wall_s = time.perf_counter() - t0
    proc1 = read_proc_faults_and_rss()
    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    if int(tel.get("nan_inf_total", 0)) != 0:
        raise RuntimeError(f"NaN/Inf detected during tf300 mode {mode}: {tel['nan_inf_total']}")
    tel["wall_s"] = round(wall_s, 3)
    tel["prefill_s_total"] = round(tot_pf_s, 4)
    tel["total_input_tokens"] = tot_prompt_toks
    tel["minflt_delta"] = int(proc1["minflt"] - proc0["minflt"])
    tel["majflt_delta"] = int(proc1["majflt"] - proc0["majflt"])
    tel["peak_rss_mib"] = proc1["peak_rss_mib"]

    with ckpt_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tel_path.write_text(json.dumps(tel, indent=2), encoding="utf-8")

    mean_all = statistics.mean(r["mean_nll"] for r in records if not math.isnan(r["mean_nll"]))
    sum_all = statistics.mean(r["sum_nll"] for r in records if not math.isnan(r["sum_nll"]))
    print(
        f"[tf300 | {mode}] DONE: mean_tok_nll={mean_all:.4f} mean_sum_nll={sum_all:.4f} in {wall_s:.1f}s",
        flush=True,
    )
    return records


def run_omni100_phase4_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    p4_raw_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    ckpt_path = p4_raw_dir / f"{mode}.omni.jsonl"
    tel_path = p4_raw_dir / f"{mode}.omni.telemetry.json"
    done_by_tid: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_by_tid[r["task_id"]] = r
    if len(done_by_tid) == len(docs) and tel_path.is_file():
        print(f"[omni | {mode}] Already complete ({len(done_by_tid)}/100)", flush=True)
        return [done_by_tid[d["task_id"]] for d in docs]

    run_mode_warmup(llm, tok, mode)
    proc0 = read_proc_faults_and_rss()
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=64,
        stop_token_ids=[EOS_ID, EOT_ID],
    )
    t0_all = time.perf_counter()
    with ckpt_path.open("a", encoding="utf-8") as out_f:
        for idx, doc in enumerate(docs):
            tid = doc["task_id"]
            if tid in done_by_tid:
                continue
            pids = doc["prompt_ids"]
            safe_reset_prefix_cache(llm)
            t0 = time.perf_counter()
            out = llm.generate([TokensPrompt(prompt_token_ids=pids)], sp, use_tqdm=False)[0]
            wall_s = time.perf_counter() - t0
            gen_ids = list(out.outputs[0].token_ids)
            m = out.metrics
            assert m is not None
            pf_s = max(0.0, float(m.first_token_ts - m.scheduled_ts))
            dc_s = max(0.0, float(m.last_token_ts - m.first_token_ts)) if len(gen_ids) > 1 else 0.0
            eos_hit = int(bool(gen_ids and gen_ids[-1] in (EOS_ID, EOT_ID)))
            decode_ids = [g for g in gen_ids if g not in (EOS_ID, EOT_ID, PAD_ID)]
            txt = tok.decode(decode_ids, skip_special_tokens=False)
            verdict = grade_item("omni", doc, txt)
            gen_csv = ",".join(map(str, gen_ids))
            rec = {
                "idx": idx,
                "suite": "omni",
                "mode": mode,
                "batch_size": 1,
                "task_id": tid,
                "domain": doc["domain"],
                "prompt_len": len(pids),
                "generated": len(gen_ids),
                "pure_steps": max(0, len(gen_ids) - 1),
                "inserted": 0,
                "forced": 0,
                "eos": eos_hit,
                "pf1_s": round(pf_s, 6),
                "dc1_s": round(dc_s, 6),
                "pf2_s": 0.0,
                "dc2_s": 0.0,
                "pf_share_s": round(pf_s, 6),
                "dc_share_s": round(dc_s, 6),
                "dc_eff_share_s": round(dc_s, 6),
                "wall_s": round(wall_s, 6),
                "verdict": verdict,
                "correct": int(verdict == "correct"),
                "diag_verdict": verdict,
                "diag_correct": int(verdict == "correct"),
                "gen_ids": gen_ids,
                "gen_ids_sha256": hashlib.sha256(gen_csv.encode("ascii")).hexdigest(),
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            done_by_tid[tid] = rec

    proc1 = read_proc_faults_and_rss()
    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    if int(tel.get("nan_inf_total", 0)) != 0:
        raise RuntimeError(f"NaN/Inf detected during omni mode {mode}!")
    tel["minflt_delta"] = int(proc1["minflt"] - proc0["minflt"])
    tel["majflt_delta"] = int(proc1["majflt"] - proc0["majflt"])
    tel["peak_rss_mib"] = proc1["peak_rss_mib"]
    tel_path.write_text(json.dumps(tel, indent=2), encoding="utf-8")
    cor = sum(int(r["correct"]) for r in done_by_tid.values())
    print(f"[omni | {mode}] DONE: {cor}/100 correct in {time.perf_counter()-t0_all:.1f}s", flush=True)
    return [done_by_tid[d["task_id"]] for d in docs]


def run_aaii128_phase4_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    p4_raw_dir: pathlib.Path,
    *,
    phase3_raw_dir: pathlib.Path | None = None,
    equiv_verified: bool = False,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    ckpt_path = p4_raw_dir / f"{mode}.aaii.jsonl"
    tel_path = p4_raw_dir / f"{mode}.aaii.telemetry.json"

    # Verified Phase 3 equivalence reuse rule (strictly for A0, A4, B1, B1_SHUF after 16/16 chunk-0 SHA match!)
    if (
        not ckpt_path.is_file()
        and equiv_verified
        and phase3_raw_dir is not None
        and mode in PHASE3_EQUIV_MAP
    ):
        p3_mode = PHASE3_EQUIV_MAP[mode]
        p3_ckpt = phase3_raw_dir / f"{p3_mode}.aaii.jsonl"
        p3_tel = phase3_raw_dir / f"{p3_mode}.aaii.telemetry.json"
        if p3_ckpt.is_file():
            p3_rows = [json.loads(l) for l in p3_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(p3_rows) == len(docs):
                # The generation is reusable even when the diagnostic parser has changed.
                by_id = {d["task_id"]: d for d in docs}
                for row in p3_rows:
                    verdict = grade_item_diagnostic_constrained(
                        "aaii", by_id[row["task_id"]],
                        tok.decode(row["gen_ids"], skip_special_tokens=False),
                        forced=bool(row["forced"]),
                    )
                    row.update(
                        diag_verdict=verdict,
                        diag_correct=int(verdict == "correct"),
                        diag_parser=DIAGNOSTIC_PARSER,
                    )
                # Rewrite mode label cleanly into Phase 4 checkpoint dir (never touching Phase 3 files!)
                with ckpt_path.open("w", encoding="utf-8") as f:
                    for r in p3_rows:
                        r_copy = dict(r)
                        r_copy["mode"] = mode
                        r_copy["reused_verified_phase3_mode"] = p3_mode
                        f.write(json.dumps(r_copy, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                # Collect fresh chunk-0 Phase 4 per-layer telemetry if tel_path not yet present
                if not tel_path.is_file():
                    run_mode_warmup(llm, tok, mode)
                    proc0 = read_proc_faults_and_rss()
                    sp_s1 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=2048, stop_token_ids=[EOS_ID, EOT_ID])
                    sp_s2 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=32, stop_token_ids=[EOS_ID, EOT_ID])
                    _run_aaii_chunk(llm, tok, mode, [(i, docs[i]) for i in range(16)], sp_s1, sp_s2, batch_size_cfg=batch_size)
                    proc1 = read_proc_faults_and_rss()
                    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
                    if p3_tel.is_file():
                        tel["phase3_full128_telemetry"] = json.loads(p3_tel.read_text(encoding="utf-8"))
                    tel["reused_verified_phase3_mode"] = p3_mode
                    tel["minflt_delta"] = int(proc1["minflt"] - proc0["minflt"])
                    tel["majflt_delta"] = int(proc1["majflt"] - proc0["majflt"])
                    tel["peak_rss_mib"] = proc1["peak_rss_mib"]
                    tel_path.write_text(json.dumps(tel, indent=2), encoding="utf-8")
                print(f"[aaii | {mode}] Reused bit-identical verified Phase 3 {p3_mode} (128/128) + fresh Phase 4 layer telemetry", flush=True)

    done_by_tid: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_by_tid[r["task_id"]] = r
    if len(done_by_tid) == len(docs) and tel_path.is_file():
        print(f"[aaii | {mode}] Already complete ({len(done_by_tid)}/128)", flush=True)
        return [done_by_tid[d["task_id"]] for d in docs]

    run_mode_warmup(llm, tok, mode)
    proc0 = read_proc_faults_and_rss()
    sp_s1 = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=2048,
        stop_token_ids=[EOS_ID, EOT_ID],
    )
    sp_s2 = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=32,
        stop_token_ids=[EOS_ID, EOT_ID],
    )

    t_suite0 = time.perf_counter()
    with ckpt_path.open("a", encoding="utf-8") as out_f:
        for c_start in range(0, len(docs), batch_size):
            c_end = min(c_start + batch_size, len(docs))
            pending = [(idx, docs[idx]) for idx in range(c_start, c_end) if docs[idx]["task_id"] not in done_by_tid]
            if not pending:
                continue
            if len(pending) != (c_end - c_start) and batch_size > 1:
                raise ValueError(f"Partial chunk in {ckpt_path} at [{c_start}:{c_end}]")
            recs = _run_aaii_chunk(llm, tok, mode, pending, sp_s1, sp_s2, batch_size_cfg=batch_size)
            for rec in recs:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_by_tid[rec["task_id"]] = rec
            out_f.flush()
            os.fsync(out_f.fileno())

            done_vals = list(done_by_tid.values())
            c_so_far = sum(int(x["correct"]) for x in done_vals)
            dc_diag = sum(int(x.get("diag_correct", x["correct"])) for x in done_vals)
            p_steps = sum(int(x.get("pure_steps", 0)) for x in done_vals)
            d_s = sum(float(x.get("dc_share_s", x["dc1_s"])) for x in done_vals)
            print(
                f"  [aaii | {mode} | {len(done_vals):3d}/128] correct={c_so_far} ({100.0*c_so_far/len(done_vals):.1f}%) "
                f"[strict={dc_diag}] tps={p_steps/max(1e-6, d_s):.2f} elapsed={time.perf_counter()-t_suite0:.1f}s",
                flush=True,
            )

    proc1 = read_proc_faults_and_rss()
    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    if int(tel.get("nan_inf_total", 0)) != 0:
        raise RuntimeError(f"NaN/Inf detected during aaii mode {mode}!")
    tel["minflt_delta"] = int(proc1["minflt"] - proc0["minflt"])
    tel["majflt_delta"] = int(proc1["majflt"] - proc0["majflt"])
    tel["peak_rss_mib"] = proc1["peak_rss_mib"]
    tel_path.write_text(json.dumps(tel, indent=2), encoding="utf-8")
    return [done_by_tid[d["task_id"]] for d in docs]


def run_systems_cold_warm_benchmark(
    llm: Any,
    tok: Any,
    aaii_docs: list[dict[str, Any]],
    omni_docs: list[dict[str, Any]],
    phase4_reports_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    """Run dedicated Cold vs Warm systems benchmark at width=1 and batch=16 (Section 6 & Prompt 1 #7.4)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    print("=== RUNNING PHASE 4 SYSTEMS COLD/WARM BENCHMARK (width=1 & batch=16) ===", flush=True)
    w1_prompts = [TokensPrompt(prompt_token_ids=omni_docs[i]["prompt_ids"]) for i in range(4)]
    b16_prompts = [TokensPrompt(prompt_token_ids=aaii_docs[i]["prompt_ids"]) for i in range(16)]
    sp_sys = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        min_tokens=32,
        max_tokens=32,
        ignore_eos=True,
    )

    rows: list[dict[str, Any]] = []
    for mode in SYSTEM_BENCH_MODES:
        # Warm CUDA graphs first, then drop OS page cache for cold measurement!
        run_mode_warmup(llm, tok, mode)
        for batch_cfg, prompts in ((1, w1_prompts), (16, b16_prompts)):
            for cache_state in ("cold", "warm"):
                safe_reset_prefix_cache(llm)
                if cache_state == "cold":
                    llm.collective_rpc("drop_engram_caches")
                llm.collective_rpc("get_engram_telemetry", args=(True,))
                proc0 = read_proc_faults_and_rss()
                t0 = time.perf_counter()
                if batch_cfg == 1:
                    outs = []
                    for p in prompts:
                        safe_reset_prefix_cache(llm)
                        outs.append(llm.generate([p], sp_sys, use_tqdm=False)[0])
                else:
                    outs = llm.generate(prompts, sp_sys, use_tqdm=False)
                wall_s = time.perf_counter() - t0
                proc1 = read_proc_faults_and_rss()
                tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]

                ttfts = [max(0.0, float(o.metrics.first_token_ts - o.metrics.scheduled_ts)) for o in outs if o.metrics]
                dcs = [max(0.0, float(o.metrics.last_token_ts - o.metrics.first_token_ts)) for o in outs if o.metrics]
                tot_prompt_tok = sum(len(o.prompt_token_ids) for o in outs)
                tot_gen_tok = sum(len(o.outputs[0].token_ids) for o in outs)
                tot_decode_steps = sum(max(0, len(o.outputs[0].token_ids) - 1) for o in outs)

                if batch_cfg == 1:
                    prefill_s = sum(ttfts)
                    decode_s = sum(dcs)
                    tpot_ms = (decode_s / max(1, tot_decode_steps)) * 1000.0
                else:
                    decode_s = max(dcs, default=0.0)
                    prefill_s = max(1e-6, wall_s - decode_s)
                    tpot_ms = (decode_s / 31.0) * 1000.0  # per-step batch latency in ms

                d1_slot = tel["per_ds_slot"]["0"]
                d14_slot = tel["per_ds_slot"]["1"]
                rows.append(
                    {
                        "mode": mode,
                        "batch_size": batch_cfg,
                        "cache_state": cache_state,
                        "n_requests": len(outs),
                        "prompt_tokens": tot_prompt_tok,
                        "generated_tokens": tot_gen_tok,
                        "wall_s": round(wall_s, 4),
                        "ttft_mean_ms": round(statistics.mean(ttfts) * 1000.0, 3) if ttfts else 0.0,
                        "tpot_ms": round(tpot_ms, 3),
                        "prefill_tok_s": round(tot_prompt_tok / max(1e-6, prefill_s), 2),
                        "decode_tok_s": round(tot_decode_steps / max(1e-6, decode_s), 2),
                        "throughput_total_tok_s": round((tot_prompt_tok + tot_gen_tok) / max(1e-6, wall_s), 2),
                        "hy_logical_read_bytes": int(tel.get("hy_logical_read_bytes", 0)),
                        "hy_physical_read_bytes": int(tel.get("hy_read_bytes", 0)),
                        "ds_logical_read_bytes": int(tel.get("ds_logical_read_bytes", 0)),
                        "ds_physical_read_bytes": int(tel.get("ds_read_bytes", 0)),
                        "ds_slot0_d1_unique_rows": int(d1_slot["unique_rows"]),
                        "ds_slot0_d1_physical_read_bytes": int(d1_slot["physical_read_bytes"]),
                        "ds_slot1_d14_unique_rows": int(d14_slot["unique_rows"]),
                        "ds_slot1_d14_physical_read_bytes": int(d14_slot["physical_read_bytes"]),
                        "ssd_total_logical_read_bytes": int(tel.get("hy_logical_read_bytes", 0)) + int(tel.get("ds_logical_read_bytes", 0)),
                        "ssd_total_physical_read_bytes": int(tel.get("hy_read_bytes", 0)) + int(tel.get("ds_read_bytes", 0)),
                        "minflt_delta": int(proc1["minflt"] - proc0["minflt"]),
                        "majflt_delta": int(proc1["majflt"] - proc0["majflt"]),
                        "peak_rss_mib": proc1["peak_rss_mib"],
                        "min_mem_available_gib": tel.get("min_mem_available_gib"),
                        "swap_delta_mib": tel.get("max_swap_delta_mib"),
                        "adapter_memory_bytes": int(tel.get("adapter_memory_bytes", 0)),
                    }
                )
                print(
                    f"  [sys | {mode:10s} | b={batch_cfg:2d} | {cache_state:4s}] "
                    f"TTFT={rows[-1]['ttft_mean_ms']:.1f}ms TPOT={rows[-1]['tpot_ms']:.2f}ms "
                    f"dec_tps={rows[-1]['decode_tok_s']:.2f} phys_MB={rows[-1]['ssd_total_physical_read_bytes']/1e6:.2f}",
                    flush=True,
                )

    out_csv = phase4_reports_dir / "system_benchmark.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def _summarize_layer_telemetry_record(suite: str, mode: str, lkey: str, linfo: dict[str, Any]) -> dict[str, Any]:
    tok_n = max(1, int(linfo.get("tokens_evaluated", 0)))
    live_n = max(1, int(linfo.get("ds_live_tokens", 0)))
    live_cells = max(1, live_n * 4)
    prov = str(linfo.get("provider", "disabled"))
    has_ds = linfo.get("donor_slot") is not None
    if has_ds:
        pre_rms = math.sqrt(max(0.0, float(linfo.get("pre_rms_sq_sum", 0.0)) / tok_n))
        del_rms = math.sqrt(max(0.0, float(linfo.get("delta_rms_sq_sum", 0.0)) / tok_n))
        post_rms = math.sqrt(max(0.0, float(linfo.get("post_rms_sq_sum", 0.0)) / tok_n))
        cos_mean = float(linfo.get("cos_pre_post_sum", 0.0)) / tok_n if float(linfo.get("cos_pre_post_sum", 0.0)) > 0 else 1.0
    else:
        pre_rms = math.sqrt(max(0.0, float(linfo.get("hy_pre_rms_sq_sum", 0.0)) / tok_n))
        del_rms = math.sqrt(max(0.0, float(linfo.get("hy_delta_rms_sq_sum", 0.0)) / tok_n))
        post_rms = math.sqrt(max(0.0, float(linfo.get("hy_post_rms_sq_sum", 0.0)) / tok_n))
        cos_mean = None

    rg_mean = float(linfo.get("raw_gate_sum", 0.0)) / live_cells if has_ds else 0.0
    rg_var = max(0.0, float(linfo.get("raw_gate_sq_sum", 0.0)) / live_cells - rg_mean**2) if has_ds else 0.0
    eg_mean = float(linfo.get("eff_gate_sum", 0.0)) / live_cells if has_ds else 0.0
    ps_rms = [
        round(math.sqrt(max(0.0, float(x) / tok_n)), 6)
        for x in linfo.get("per_stream_delta_sq_sum", [0.0, 0.0, 0.0, 0.0])
    ]
    ps_rate = [
        round(int(c) / live_n, 6) if int(linfo.get("ds_live_tokens", 0)) > 0 else 0.0
        for c in linfo.get("per_stream_gate_passed", [0, 0, 0, 0])
    ]
    return {
        "suite": suite,
        "mode": mode,
        "layer_0based": int(lkey),
        "provider": prov,
        "donor_slot": linfo.get("donor_slot"),
        "adapter_sha256": linfo.get("adapter_sha256"),
        "adapter_is_stub": bool(linfo.get("adapter_is_stub", False)),
        "alpha": linfo.get("alpha", 0.0),
        "calls": int(linfo.get("calls", 0)),
        "tokens_evaluated": int(linfo.get("tokens_evaluated", 0)),
        "hy_lookups": int(linfo.get("hy_lookups", 0)),
        "hy_unique_rows": int(linfo.get("hy_unique_rows", 0)),
        "hy_logical_read_bytes": int(linfo.get("hy_logical_read_bytes", 0)),
        "hy_physical_read_bytes": int(linfo.get("hy_read_bytes", 0)),
        "hy_residual_updates": int(linfo.get("hy_residual_updates", 0)),
        "ds_live_tokens": int(linfo.get("ds_live_tokens", 0)),
        "ds_gate_passed_tokens": int(linfo.get("ds_gate_passed_tokens", 0)),
        "ds_gate_pass_rate": round(int(linfo.get("ds_gate_passed_tokens", 0)) / live_n, 6) if int(linfo.get("ds_live_tokens", 0)) > 0 else 0.0,
        "ds_residual_updates": int(linfo.get("ds_residual_updates", 0)),
        "ds_min_row_id": linfo.get("ds_min_row_id"),
        "ds_max_row_id": linfo.get("ds_max_row_id"),
        "raw_gate_mean": round(rg_mean, 6),
        "raw_gate_std": round(math.sqrt(rg_var), 6),
        "raw_gate_max": round(float(linfo.get("raw_gate_max", 0.0)), 6),
        "eff_gate_mean": round(eg_mean, 6),
        "eff_gate_max": round(float(linfo.get("eff_gate_max", 0.0)), 6),
        "per_stream_gate_pass_rate": ps_rate,
        "per_stream_delta_rms": ps_rms,
        "pre_residual_rms": round(pre_rms, 6),
        "injection_delta_rms": round(del_rms, 6),
        "post_residual_rms": round(post_rms, 6),
        "delta_to_residual_rms_ratio": round(del_rms / max(pre_rms, 1e-8), 6) if pre_rms > 0 else 0.0,
        "cos_pre_post_mean": round(cos_mean, 6) if cos_mean is not None else None,
        "nan_inf_count": int(linfo.get("nan_inf_count", 0)),
    }


def compile_phase4_deliverables(
    p4_raw_dir: pathlib.Path,
    phase4_reports_dir: pathlib.Path,
    prereg: dict[str, Any],
) -> dict[str, Any]:
    """Compile benchmark_summary.csv, statistical_tests.csv, per_layer_telemetry.jsonl, raw_predictions.jsonl, teacher_forced_nll.jsonl."""
    tf_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    gen_by_suite_mode: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    tel_by_suite_mode: dict[tuple[str, str], dict[str, Any]] = {}

    all_tf_records: list[dict[str, Any]] = []
    all_raw_preds: list[dict[str, Any]] = []
    all_layer_tel: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # Discover all completed modes in deterministic order
    seen_modes: list[str] = []
    for m in list(P2_TF300_MODES) + list(P4_TF300_EXTRA_MODES):
        if m not in seen_modes:
            seen_modes.append(m)

    for p_tel in sorted(p4_raw_dir.glob("*.telemetry.json")):
        stem = p_tel.name[: -len(".telemetry.json")]
        mode_n, suite_n = stem.rsplit(".", 1)
        tel_obj = json.loads(p_tel.read_text(encoding="utf-8"))
        tel_by_suite_mode[(suite_n, mode_n)] = tel_obj
        for lkey, linfo in sorted(tel_obj.get("per_layer", {}).items(), key=lambda kv: int(kv[0])):
            all_layer_tel.append(_summarize_layer_telemetry_record(suite_n, mode_n, lkey, linfo))

    # 1. Teacher-forced NLL (tf300)
    for mode in seen_modes:
        p = p4_raw_dir / f"{mode}.tf300.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) != 300:
            continue
        rows.sort(key=lambda r: int(r["idx"]))
        tf_by_mode[mode] = {r["task_id"]: r for r in rows}
        all_tf_records.extend(rows)

        tel = tel_by_suite_mode.get(("tf300", mode), {})
        d1_s = tel.get("per_ds_slot", {}).get("0", {})
        d14_s = tel.get("per_ds_slot", {}).get("1", {})
        gate_rates = {
            f"L{lk}": round(
                int(li.get("ds_gate_passed_tokens", 0)) / max(1, int(li.get("ds_live_tokens", 0))), 4
            )
            for lk, li in sorted(tel.get("per_layer", {}).items(), key=lambda kv: int(kv[0]))
            if int(li.get("ds_live_tokens", 0)) > 0
        }
        tot_tok = int(tel.get("total_input_tokens", sum(int(r.get("prompt_tokens", 0)) + int(r.get("ans_tokens", 0)) for r in rows)))
        pf_s = float(tel.get("prefill_s_total", tel.get("wall_s", 0.0)))
        summary_rows.append(
            {
                "suite": "tf300",
                "mode": mode,
                "n": len(rows),
                "batch_size": 1,
                "primary_correct": None,
                "primary_accuracy_pct": None,
                "strict_parser_correct": None,
                "strict_parser_accuracy_pct": None,
                "mean_token_nll": round(statistics.mean(float(r["mean_nll"]) for r in rows), 6),
                "mean_sum_nll": round(statistics.mean(float(r["sum_nll"]) for r in rows), 6),
                "forced_close_count": 0,
                "forced_close_rate_pct": 0.0,
                "ttft_ms": round((pf_s / len(rows)) * 1000.0, 3) if pf_s > 0 else None,
                "tpot_ms": None,
                "prefill_tok_s": round(tot_tok / max(1e-6, pf_s), 2) if pf_s > 0 else None,
                "decode_tok_s": None,
                "hy_logical_read_bytes": int(tel.get("hy_logical_read_bytes", 0)),
                "hy_physical_read_bytes": int(tel.get("hy_read_bytes", 0)),
                "ds_logical_read_bytes": int(tel.get("ds_logical_read_bytes", 0)),
                "ds_physical_read_bytes": int(tel.get("ds_read_bytes", 0)),
                "ds_d1_unique_rows": int(d1_s.get("unique_rows", 0)),
                "ds_d14_unique_rows": int(d14_s.get("unique_rows", 0)),
                "page_faults_minflt": tel.get("minflt_delta"),
                "page_faults_majflt": tel.get("majflt_delta"),
                "peak_rss_mib": tel.get("peak_rss_mib"),
                "min_mem_available_gib": tel.get("min_mem_available_gib"),
                "swap_delta_mib": tel.get("max_swap_delta_mib"),
                "adapter_memory_bytes": int(tel.get("adapter_memory_bytes", 0)),
                "per_layer_gate_selectivity_json": json.dumps(gate_rates),
                "wall_s": tel.get("wall_s"),
            }
        )

    # 2. Generative suites (aaii=128, omni=100)
    for suite, exp_n in (("aaii", 128), ("omni", 100)):
        for mode in seen_modes:
            p = p4_raw_dir / f"{mode}.{suite}.jsonl"
            if not p.is_file():
                continue
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) != exp_n:
                continue
            rows.sort(key=lambda r: int(r["idx"]))
            gen_by_suite_mode[(suite, mode)] = {r["task_id"]: r for r in rows}
            all_raw_preds.extend(rows)

            tel = tel_by_suite_mode.get((suite, mode), {})
            p3_full_tel = tel.get("phase3_full128_telemetry", {})
            d1_s = tel.get("per_ds_slot", {}).get("0", {})
            d14_s = tel.get("per_ds_slot", {}).get("1", {})

            prim_c = sum(int(r["correct"]) for r in rows)
            strict_c = sum(int(r.get("diag_correct", r["correct"])) for r in rows)
            forced_cnt = sum(int(r.get("forced", 0)) for r in rows)
            bs = int(rows[0].get("batch_size", 1))
            tot_prompt = sum(int(r.get("prompt_len", 0)) for r in rows)
            tot_pf = sum(float(r.get("pf_share_s", r["pf1_s"])) for r in rows)
            tot_dc = sum(float(r.get("dc_share_s", float(r["dc1_s"]) + float(r.get("dc2_s", 0.0)))) for r in rows)
            pure_steps = sum(int(r.get("pure_steps", max(0, int(r["generated"]) - 1))) for r in rows)
            wall_s = sum(float(r["wall_s"]) for r in rows)
            ttft_ms = (statistics.mean(float(r["pf1_s"]) for r in rows)) * 1000.0
            tpot_ms = (tot_dc / max(1, pure_steps)) * 1000.0
            gate_rates = {
                f"L{lk}": round(
                    int(li.get("ds_gate_passed_tokens", 0)) / max(1, int(li.get("ds_live_tokens", 0))), 4
                )
                for lk, li in sorted(tel.get("per_layer", {}).items(), key=lambda kv: int(kv[0]))
                if int(li.get("ds_live_tokens", 0)) > 0
            }
            summary_rows.append(
                {
                    "suite": suite,
                    "mode": mode,
                    "n": exp_n,
                    "batch_size": bs,
                    "primary_correct": prim_c,
                    "primary_accuracy_pct": round(100.0 * prim_c / exp_n, 4),
                    "strict_parser_correct": strict_c,
                    "strict_parser_accuracy_pct": round(100.0 * strict_c / exp_n, 4),
                    "mean_token_nll": None,
                    "mean_sum_nll": None,
                    "forced_close_count": forced_cnt,
                    "forced_close_rate_pct": round(100.0 * forced_cnt / exp_n, 3),
                    "ttft_ms": round(ttft_ms, 3),
                    "tpot_ms": round(tpot_ms, 3),
                    "prefill_tok_s": round(tot_prompt / max(1e-6, tot_pf), 2),
                    "decode_tok_s": round(pure_steps / max(1e-6, tot_dc), 3),
                    "hy_logical_read_bytes": int(tel.get("hy_logical_read_bytes", int(p3_full_tel.get("hy_unique_rows", 0)) * 192)),
                    "hy_physical_read_bytes": int(p3_full_tel.get("hy_read_bytes", tel.get("hy_read_bytes", 0))),
                    "ds_logical_read_bytes": int(tel.get("ds_logical_read_bytes", int(p3_full_tel.get("ds_unique_rows", 0)) * 272)),
                    "ds_physical_read_bytes": int(p3_full_tel.get("ds_read_bytes", tel.get("ds_read_bytes", 0))),
                    "ds_d1_unique_rows": int(d1_s.get("unique_rows", p3_full_tel.get("ds_unique_rows", 0))),
                    "ds_d14_unique_rows": int(d14_s.get("unique_rows", 0)),
                    "page_faults_minflt": tel.get("minflt_delta"),
                    "page_faults_majflt": tel.get("majflt_delta"),
                    "peak_rss_mib": tel.get("peak_rss_mib"),
                    "min_mem_available_gib": p3_full_tel.get("min_mem_available_gib", tel.get("min_mem_available_gib")),
                    "swap_delta_mib": p3_full_tel.get("max_swap_delta_mib", tel.get("max_swap_delta_mib")),
                    "adapter_memory_bytes": int(tel.get("adapter_memory_bytes", 0)),
                    "per_layer_gate_selectivity_json": json.dumps(gate_rates),
                    "wall_s": round(wall_s, 3),
                }
            )

    # Write JSONL deliverables
    with (phase4_reports_dir / "teacher_forced_nll.jsonl").open("w", encoding="utf-8") as f:
        for r in all_tf_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (phase4_reports_dir / "raw_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_raw_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (phase4_reports_dir / "per_layer_telemetry.jsonl").open("w", encoding="utf-8") as f:
        for r in all_layer_tel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if summary_rows:
        with (phase4_reports_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    # 3. Pre-registered Statistical Tests (Confirmatory m=16 + Secondary + Interactions + Recovery Ratios)
    stat_rows: list[dict[str, Any]] = []
    conf_m16 = prereg["statistics"]["confirmatory_family_m16"]
    sec_list = prereg["statistics"]["secondary_structural_contrasts"]

    def _add_nll_contrasts(family_tag: str, contrasts: list[dict[str, Any]], m_lock: int | None) -> None:
        for metric_col, metric_name in (("mean_nll", "tf300_token_nll"), ("sum_nll", "tf300_sum_nll")):
            temp: list[dict[str, Any]] = []
            for idx_c, cspec in enumerate(contrasts):
                tr_m, ct_m = cspec["treatment"], cspec["control"]
                if tr_m not in tf_by_mode or ct_m not in tf_by_mode:
                    continue
                keys = sorted(set(tf_by_mode[tr_m]) & set(tf_by_mode[ct_m]))
                # Positive improvement = NLL(control) - NLL(treatment) > 0; raw delta = NLL(treat) - NLL(ctrl)
                deltas = [float(tf_by_mode[tr_m][k][metric_col]) - float(tf_by_mode[ct_m][k][metric_col]) for k in keys]
                perm = sign_flip_permutation_pvalue(deltas, seed=20261226, n_perm=100_000)
                ci_lo, ci_hi = paired_bootstrap_95ci(deltas, seed=20261226, n_boot=10_000)
                dz = paired_cohens_dz(deltas)
                tr_mean = statistics.mean(float(tf_by_mode[tr_m][k][metric_col]) for k in keys)
                ct_mean = statistics.mean(float(tf_by_mode[ct_m][k][metric_col]) for k in keys)
                wins = sum(1 for d in deltas if d < -1e-9)
                losses = sum(1 for d in deltas if d > 1e-9)
                temp.append(
                    {
                        "_ord": idx_c,
                        "family": family_tag,
                        "hypothesis_id": cspec["id"],
                        "suite_metric": metric_name,
                        "treatment": tr_m,
                        "control": ct_m,
                        "n_items": len(keys),
                        "treatment_value": round(tr_mean, 6),
                        "control_value": round(ct_mean, 6),
                        "paired_delta_treat_minus_ctrl": perm["mean_delta"],
                        "improvement_direction_gain": round(ct_mean - tr_mean, 6),
                        "b_treatment_better": wins,
                        "c_control_better": losses,
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "effect_size_dz_or_g": dz,
                        "raw_p": perm["p_two_sided"],
                    }
                )
            eff_m = m_lock if m_lock is not None else max(1, len(temp))
            complete = (m_lock is None) or (len(temp) == m_lock)
            ordered = sorted(temp, key=lambda r: (r["raw_p"], r["_ord"]))
            run_max = 0.0
            by_ord: dict[int, dict[str, Any]] = {}
            for rank, rc in enumerate(ordered):
                run_max = max(run_max, (eff_m - rank) * rc["raw_p"])
                p_holm = round(min(1.0, run_max), 6)
                if p_holm < 0.05 and rc["improvement_direction_gain"] > 0:
                    verd = "SIGNIFICANT_IMPROVEMENT"
                elif p_holm < 0.05 and rc["improvement_direction_gain"] < 0:
                    verd = "SIGNIFICANT_DEGRADATION"
                else:
                    verd = "INCONCLUSIVE"
                if not complete:
                    verd = f"PARTIAL_{verd}"
                row_out = {k: v for k, v in rc.items() if k != "_ord"}
                row_out["holm_p"] = p_holm
                row_out["family_m"] = eff_m
                row_out["verdict"] = verd
                by_ord[rc["_ord"]] = row_out
            for k in sorted(by_ord):
                stat_rows.append(by_ord[k])

    def _add_binary_contrasts(suite: str, col: str, metric_name: str, family_tag: str, contrasts: list[dict[str, Any]], m_lock: int | None) -> None:
        temp: list[dict[str, Any]] = []
        for idx_c, cspec in enumerate(contrasts):
            tr_m, ct_m = cspec["treatment"], cspec["control"]
            tr_d = gen_by_suite_mode.get((suite, tr_m))
            ct_d = gen_by_suite_mode.get((suite, ct_m))
            if tr_d is None or ct_d is None:
                continue
            keys = sorted(set(tr_d) & set(ct_d))
            b_gain = sum(1 for k in keys if int(tr_d[k].get(col, tr_d[k]["correct"])) == 1 and int(ct_d[k].get(col, ct_d[k]["correct"])) == 0)
            c_loss = sum(1 for k in keys if int(tr_d[k].get(col, tr_d[k]["correct"])) == 0 and int(ct_d[k].get(col, ct_d[k]["correct"])) == 1)
            tr_c = sum(int(tr_d[k].get(col, tr_d[k]["correct"])) for k in keys)
            ct_c = sum(int(ct_d[k].get(col, ct_d[k]["correct"])) for k in keys)
            p_raw = exact_mcnemar_two_sided(b_gain, c_loss)
            ci_lo, ci_hi = agresti_min_95ci(b_gain, c_loss, len(keys))
            cohen_g = round((b_gain / (b_gain + c_loss)) - 0.5, 4) if (b_gain + c_loss) > 0 else 0.0
            temp.append(
                {
                    "_ord": idx_c,
                    "family": family_tag,
                    "hypothesis_id": cspec["id"],
                    "suite_metric": metric_name,
                    "treatment": tr_m,
                    "control": ct_m,
                    "n_items": len(keys),
                    "treatment_value": tr_c,
                    "control_value": ct_c,
                    "paired_delta_treat_minus_ctrl": b_gain - c_loss,
                    "improvement_direction_gain": b_gain - c_loss,
                    "b_treatment_better": b_gain,
                    "c_control_better": c_loss,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "effect_size_dz_or_g": cohen_g,
                    "raw_p": round(p_raw, 8),
                }
            )
        eff_m = m_lock if m_lock is not None else max(1, len(temp))
        complete = (m_lock is None) or (len(temp) == m_lock)
        ordered = sorted(temp, key=lambda r: (r["raw_p"], r["_ord"]))
        run_max = 0.0
        by_ord: dict[int, dict[str, Any]] = {}
        for rank, rc in enumerate(ordered):
            run_max = max(run_max, (eff_m - rank) * rc["raw_p"])
            p_holm = round(min(1.0, run_max), 8)
            if p_holm < 0.05 and rc["improvement_direction_gain"] > 0:
                verd = "SIGNIFICANT_IMPROVEMENT"
            elif p_holm < 0.05 and rc["improvement_direction_gain"] < 0:
                verd = "SIGNIFICANT_DEGRADATION"
            else:
                verd = "INCONCLUSIVE"
            if not complete:
                verd = f"PARTIAL_{verd}"
            row_out = {k: v for k, v in rc.items() if k != "_ord"}
            row_out["holm_p"] = p_holm
            row_out["family_m"] = eff_m
            row_out["verdict"] = verd
            by_ord[rc["_ord"]] = row_out
        for k in sorted(by_ord):
            stat_rows.append(by_ord[k])

    _add_nll_contrasts("CONFIRMATORY_M16", conf_m16, 16)
    _add_nll_contrasts("SECONDARY_STRUCTURAL", sec_list, None)
    _add_binary_contrasts("aaii", "correct", "aaii128_primary", "CONFIRMATORY_M16", conf_m16, 16)
    _add_binary_contrasts("aaii", "diag_correct", "aaii128_strict_5tier", "CONFIRMATORY_M16", conf_m16, 16)
    _add_binary_contrasts("aaii", "correct", "aaii128_primary", "SECONDARY_STRUCTURAL", sec_list, None)
    _add_binary_contrasts("omni", "correct", "omni100_primary", "CONFIRMATORY_M16", conf_m16, 16)
    _add_binary_contrasts("omni", "correct", "omni100_primary", "SECONDARY_STRUCTURAL", sec_list, None)

    # Paired Multi-Layer x Donor-Origin Interaction Tests: (M4_DS - B1) - (A4 - A1)
    for iid, ds4_mode in (("I01_F1_MULTILAYER_INTERACTION", "F1"), ("I02_F4SHARED_MULTILAYER_INTERACTION", "F4_SHARED")):
        if all(m in tf_by_mode for m in (ds4_mode, "B1", "A4", "A1")):
            keys = sorted(set(tf_by_mode[ds4_mode]) & set(tf_by_mode["B1"]) & set(tf_by_mode["A4"]) & set(tf_by_mode["A1"]))
            # NLL improvement of 4L over 1L: gain_ds = NLL(B1)-NLL(ds4), gain_hy = NLL(A1)-NLL(A4); interaction = gain_ds - gain_hy
            inter_d = [
                (float(tf_by_mode["B1"][k]["mean_nll"]) - float(tf_by_mode[ds4_mode][k]["mean_nll"]))
                - (float(tf_by_mode["A1"][k]["mean_nll"]) - float(tf_by_mode["A4"][k]["mean_nll"]))
                for k in keys
            ]
            perm = sign_flip_permutation_pvalue(inter_d, seed=20261226, n_perm=100_000)
            ci_lo, ci_hi = paired_bootstrap_95ci(inter_d, seed=20261226, n_boot=10_000)
            stat_rows.append(
                {
                    "family": "INTERACTION",
                    "hypothesis_id": iid,
                    "suite_metric": "tf300_token_nll_gain_interaction",
                    "treatment": f"({ds4_mode}-B1)",
                    "control": "(A4-A1)",
                    "n_items": len(keys),
                    "treatment_value": round(statistics.mean(float(tf_by_mode["B1"][k]["mean_nll"]) - float(tf_by_mode[ds4_mode][k]["mean_nll"]) for k in keys), 6),
                    "control_value": round(statistics.mean(float(tf_by_mode["A1"][k]["mean_nll"]) - float(tf_by_mode["A4"][k]["mean_nll"]) for k in keys), 6),
                    "paired_delta_treat_minus_ctrl": perm["mean_delta"],
                    "improvement_direction_gain": perm["mean_delta"],
                    "b_treatment_better": sum(1 for d in inter_d if d > 0),
                    "c_control_better": sum(1 for d in inter_d if d < 0),
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "effect_size_dz_or_g": paired_cohens_dz(inter_d),
                    "raw_p": perm["p_two_sided"],
                    "holm_p": perm["p_two_sided"],
                    "family_m": 2,
                    "verdict": "SIGNIFICANT_INTERACTION" if perm["p_two_sided"] < 0.05 else "INCONCLUSIVE",
                }
            )
        if all(("aaii", m) in gen_by_suite_mode for m in (ds4_mode, "B1", "A4", "A1")):
            keys = sorted(set(gen_by_suite_mode[("aaii", ds4_mode)]))
            inter_acc = [
                (int(gen_by_suite_mode[("aaii", ds4_mode)][k]["correct"]) - int(gen_by_suite_mode[("aaii", "B1")][k]["correct"]))
                - (int(gen_by_suite_mode[("aaii", "A4")][k]["correct"]) - int(gen_by_suite_mode[("aaii", "A1")][k]["correct"]))
                for k in keys
            ]
            perm = sign_flip_permutation_pvalue([float(x) for x in inter_acc], seed=20261226, n_perm=100_000)
            ci_lo, ci_hi = paired_bootstrap_95ci([float(x) for x in inter_acc], seed=20261226, n_boot=10_000)
            stat_rows.append(
                {
                    "family": "INTERACTION",
                    "hypothesis_id": iid,
                    "suite_metric": "aaii128_primary_gain_interaction",
                    "treatment": f"({ds4_mode}-B1)",
                    "control": "(A4-A1)",
                    "n_items": len(keys),
                    "treatment_value": sum(int(gen_by_suite_mode[("aaii", ds4_mode)][k]["correct"]) - int(gen_by_suite_mode[("aaii", "B1")][k]["correct"]) for k in keys),
                    "control_value": sum(int(gen_by_suite_mode[("aaii", "A4")][k]["correct"]) - int(gen_by_suite_mode[("aaii", "A1")][k]["correct"]) for k in keys),
                    "paired_delta_treat_minus_ctrl": perm["mean_delta"],
                    "improvement_direction_gain": perm["mean_delta"],
                    "b_treatment_better": sum(1 for d in inter_acc if d > 0),
                    "c_control_better": sum(1 for d in inter_acc if d < 0),
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "effect_size_dz_or_g": paired_cohens_dz([float(x) for x in inter_acc]),
                    "raw_p": perm["p_two_sided"],
                    "holm_p": perm["p_two_sided"],
                    "family_m": 2,
                    "verdict": "SIGNIFICANT_INTERACTION" if perm["p_two_sided"] < 0.05 else "INCONCLUSIVE",
                }
            )

    if stat_rows:
        with (phase4_reports_dir / "statistical_tests.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
            w.writeheader()
            w.writerows(stat_rows)

    # 4. Layerwise Native / Disabled / DS Replacement Recovery Triads (Section 7 Core Metric)
    triads: list[dict[str, Any]] = []
    triad_specs = [
        ("Layer_1_Single_Replacement", "A4", "L1", "R1"),
        ("Layer_11_Single_Replacement", "A4", "L11", "R11"),
        ("Layer_21_Single_Replacement", "A4", "L21", "R21"),
        ("Layer_31_Single_Replacement", "A4", "L31", "R31"),
        ("Layer_1_Standalone", "A1", "A0", "B1"),
        ("Full_4Layer_Replacement_F1", "A4", "A0", "F1"),
        ("Full_4Layer_Shared_F1_SHARED", "A4", "A0", "F1_SHARED"),
        ("Full_4Layer_Shared_D1_F4_SHARED", "A4", "A0", "F4_SHARED"),
    ]
    for t_label, m_nat, m_dis, m_rep in triad_specs:
        if all(m in tf_by_mode for m in (m_nat, m_dis, m_rep)):
            nll_nat = statistics.mean(float(r["mean_nll"]) for r in tf_by_mode[m_nat].values())
            nll_dis = statistics.mean(float(r["mean_nll"]) for r in tf_by_mode[m_dis].values())
            nll_rep = statistics.mean(float(r["mean_nll"]) for r in tf_by_mode[m_rep].values())
            nat_c = nll_dis - nll_nat
            don_c = nll_dis - nll_rep
            rec_ratio = round(don_c / nat_c, 4) if nat_c >= 0.010 else None
            triads.append(
                {
                    "triad": t_label,
                    "suite_metric": "tf300_token_nll",
                    "native_mode": m_nat,
                    "disabled_mode": m_dis,
                    "replacement_mode": m_rep,
                    "native_score": round(nll_nat, 6),
                    "disabled_score": round(nll_dis, 6),
                    "replacement_score": round(nll_rep, 6),
                    "native_contribution": round(nat_c, 6),
                    "donor_contribution": round(don_c, 6),
                    "recovery_ratio": rec_ratio,
                    "denominator_stable": (nat_c >= 0.010),
                }
            )
        for suite_s in ("aaii", "omni"):
            if all((suite_s, m) in gen_by_suite_mode for m in (m_nat, m_dis, m_rep)):
                acc_nat = sum(int(r["correct"]) for r in gen_by_suite_mode[(suite_s, m_nat)].values())
                acc_dis = sum(int(r["correct"]) for r in gen_by_suite_mode[(suite_s, m_dis)].values())
                acc_rep = sum(int(r["correct"]) for r in gen_by_suite_mode[(suite_s, m_rep)].values())
                nat_c = acc_nat - acc_dis
                don_c = acc_rep - acc_dis
                rec_ratio = round(don_c / nat_c, 4) if nat_c >= 2 else None
                triads.append(
                    {
                        "triad": t_label,
                        "suite_metric": f"{suite_s}_correct_items",
                        "native_mode": m_nat,
                        "disabled_mode": m_dis,
                        "replacement_mode": m_rep,
                        "native_score": acc_nat,
                        "disabled_score": acc_dis,
                        "replacement_score": acc_rep,
                        "native_contribution": nat_c,
                        "donor_contribution": don_c,
                        "recovery_ratio": rec_ratio,
                        "denominator_stable": (nat_c >= 2),
                    }
                )

    detail_bundle = {
        "compiled_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary_rows": summary_rows,
        "recovery_triads": triads,
        "statistical_tests": stat_rows,
    }
    (phase4_reports_dir / "statistical_tests_detail.json").write_text(
        json.dumps(detail_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return detail_bundle


def emit_p2_interim_report(
    phase4_reports_dir: pathlib.Path,
    detail_bundle: dict[str, Any],
) -> None:
    """Emit `reports/phase4/interim_report.md` immediately upon completing Stage P2 (`tf300`), never overwriting once written."""
    interim_path = phase4_reports_dir / "interim_report.md"
    if interim_path.is_file():
        return
    tf_rows = [r for r in detail_bundle["summary_rows"] if r["suite"] == "tf300"]
    triads = [t for t in detail_bundle["recovery_triads"] if t["suite_metric"] == "tf300_token_nll"]

    lines = [
        "# GraftGram Phase 4 中間レポート（Stage P2: AA-Omniscience-300 Teacher-Forced NLL 完了時点）",
        "",
        f"- 生成日時: `{time.strftime('%Y-%m-%dT%H:%M:%S%z')}`",
        "- ステータス: **P0（DS1214二層監査・事前登録）・P1（共通Provider・16項目必須ゲート通過）・P2（Omniscience-300 NLL先行評価）完了**",
        "- 事前登録遵守宣言: 本中間結果に基づいて事前登録済み主要比較条件（`F1`, `alpha=0.0236`, `m=16` Holm-Bonferroni検定群）は一切変更せず、直ちに後続の P3〜P5 実機評価へ継続する。",
        "",
        "## 1. AA-Omniscience-300 Teacher-Forced NLL 実測一覧（低いほど良好）",
        "",
        "| Mode | mean_token_nll | mean_sum_nll | D1 unique_rows | D14 unique_rows | Per-Layer Gate Selectivity |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in tf_rows:
        lines.append(
            f"| `{r['mode']}` | {r['mean_token_nll']:.6f} | {r['mean_sum_nll']:.6f} | "
            f"{r['ds_d1_unique_rows']} | {r['ds_d14_unique_rows']} | `{r['per_layer_gate_selectivity_json']}` |"
        )
    lines.extend(
        [
            "",
            "## 2. 層別寄与（Native contribution / Donor contribution / Recovery ratio, NLL基準）",
            "",
            "| Triad | Native (`M_nat`) | Disabled (`M_dis`) | DS Replacement (`M_rep`) | Native Contrib (`NLL_dis - NLL_nat`) | Donor Contrib (`NLL_dis - NLL_rep`) | Recovery Ratio |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for t in triads:
        rr = f"{t['recovery_ratio']:.4f}" if t["recovery_ratio"] is not None else "N/A (denom < 0.010)"
        lines.append(
            f"| `{t['triad']}` | `{t['native_mode']}` ({t['native_score']:.4f}) | `{t['disabled_mode']}` ({t['disabled_score']:.4f}) | "
            f"`{t['replacement_mode']}` ({t['replacement_score']:.4f}) | {t['native_contribution']:+.6f} | {t['donor_contribution']:+.6f} | {rr} |"
        )
    lines.append("")
    interim_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"=== EMITTED P2 INTERIM REPORT -> {interim_path} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        default="all",
        choices=("gate", "p2", "p3", "p4", "p5", "p3_p4_p5", "tier1_then_tier3", "sys", "compile", "gate_and_tf300", "all"),
        help="Execution stage selector (resumable via checkpoints in results/phase4/raw/)",
    )
    ap.add_argument("--modes", default="", help="Optional explicit comma-separated mode override")
    ap.add_argument("--suites", default="", help="Optional explicit comma-separated suite override (tf300,aaii,omni)")
    args = ap.parse_args()

    work_dir = pathlib.Path(os.environ.get("HY4_WORK_DIR", str(ROOT)))
    p3_raw_dir = work_dir / "results" / "raw"
    p4_raw_dir = work_dir / "results" / "phase4" / "raw"
    p4_reports_dir = work_dir / "reports" / "phase4"
    p4_raw_dir.mkdir(parents=True, exist_ok=True)
    p4_reports_dir.mkdir(parents=True, exist_ok=True)

    prereg = json.loads((p4_reports_dir / "preregistration.json").read_text(encoding="utf-8"))

    if args.stage == "compile":
        bundle = compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
        print(f"Compiled {len(bundle['summary_rows'])} summary rows and {len(bundle['statistical_tests'])} tests.", flush=True)
        return

    import torch

    os.environ["HY4_SSD_ENABLE"] = "1"
    os.environ["HY4_DETERMINISTIC_MOE"] = "1"
    os.environ["HY4_ALLOW_STUB_ADAPTER"] = "0"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    os.environ["HY4_ENGRAM_MODE"] = "A0"

    real_model_dir = pathlib.Path(os.environ["HY4_REAL_MODEL_DIR"])
    bench_data_dir = pathlib.Path(os.environ["HY4_BENCH_DATA_DIR"])

    import hy4_engram_ssd.vllm_patch as vllm_patch
    from hy4_engram_ssd.native_reader import ensure_compiled_library

    ensure_compiled_library(work_dir)
    vllm_patch.install()

    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    tok = AutoTokenizer.from_pretrained(str(real_model_dir), trust_remote_code=True)
    tasks_by_suite = prepare_suite_tasks(tok, bench_data_dir)

    ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kw: dict[str, Any] = {
        "model": str(real_model_dir),
        "trust_remote_code": True,
        "language_model_only": True,
        "speculative_config": None,
        "kv_cache_dtype": "fp8_ds_mla",
        "max_model_len": 32768,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 2304,
        "gpu_memory_utilization": 0.82,
        "enforce_eager": False,
        "compilation_config": {
            "cudagraph_mode": "PIECEWISE",
            "use_breakable_cudagraph": True,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
        },
        "generation_config": "vllm",
        "disable_log_stats": False,
    }
    if "enable_prefix_caching" in ea_fields:
        llm_kw["enable_prefix_caching"] = False
    if "kv_cache_memory_bytes" in ea_fields:
        llm_kw["kv_cache_memory_bytes"] = 2_684_354_560
    if "enable_extensible_kv_cache" in ea_fields:
        llm_kw["enable_extensible_kv_cache"] = False

    print(f"=== Loading 42-Layer Hy4.1-flash-NVFP4 for Phase 4 stage={args.stage!r} ===", flush=True)
    llm = LLM(**llm_kw)
    try:
        equiv_path = p4_reports_dir / "equivalence_checks.json"
        if args.stage in ("gate", "gate_and_tf300", "all") or not equiv_path.is_file():
            gate_bundle = run_mandatory_16point_gate(llm, tok, tasks_by_suite, p3_raw_dir, p4_reports_dir)
        else:
            gate_bundle = json.loads(equiv_path.read_text(encoding="utf-8"))
            if not gate_bundle.get("all_16_mandatory_gates_passed"):
                raise RuntimeError("Refusing benchmark run: equivalence_checks.json did not pass all 16 gates!")
        equiv_ok = bool(gate_bundle["all_16_mandatory_gates_passed"])

        if args.modes.strip() and args.suites.strip():
            custom_modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]
            custom_suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
            for s in custom_suites:
                for m in custom_modes:
                    if s == "tf300":
                        run_tf300_phase4_mode(llm, tok, m, tasks_by_suite["tf300"], p4_raw_dir)
                    elif s == "aaii":
                        run_aaii128_phase4_mode(
                            llm, tok, m, tasks_by_suite["aaii"], p4_raw_dir,
                            phase3_raw_dir=p3_raw_dir, equiv_verified=equiv_ok, batch_size=16,
                        )
                    elif s == "omni":
                        run_omni100_phase4_mode(llm, tok, m, tasks_by_suite["omni"], p4_raw_dir)
                    compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            return

        if args.stage in ("p2", "gate_and_tf300", "all"):
            for m in P2_TF300_MODES:
                run_tf300_phase4_mode(llm, tok, m, tasks_by_suite["tf300"], p4_raw_dir)
            b_p2 = compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            emit_p2_interim_report(p4_reports_dir, b_p2)

        if args.stage in ("gate_and_tf300",):
            for m in P4_TF300_EXTRA_MODES:
                run_tf300_phase4_mode(llm, tok, m, tasks_by_suite["tf300"], p4_raw_dir)
            run_systems_cold_warm_benchmark(llm, tok, tasks_by_suite["aaii"], tasks_by_suite["omni"], p4_reports_dir)
            compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)

        if args.stage == "tier1_then_tier3":
            for m in TIER1_AAII_CORE_MODES:
                run_aaii128_phase4_mode(
                    llm, tok, m, tasks_by_suite["aaii"], p4_raw_dir,
                    phase3_raw_dir=p3_raw_dir, equiv_verified=equiv_ok, batch_size=16,
                )
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            for m in TIER1_OMNI_CORE_MODES:
                run_omni100_phase4_mode(llm, tok, m, tasks_by_suite["omni"], p4_raw_dir)
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            (p4_reports_dir / "tier1_ready.flag").write_text(
                time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8"
            )
            print("=== TIER 1 MINIMUM-COMPLETE CORE FINISHED; CONTINUING SEAMLESSLY INTO TIER 3 ===", flush=True)

            for m in TIER3_AAII_CONTINUATION_MODES:
                run_aaii128_phase4_mode(
                    llm, tok, m, tasks_by_suite["aaii"], p4_raw_dir,
                    phase3_raw_dir=p3_raw_dir, equiv_verified=equiv_ok, batch_size=16,
                )
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            for m in P5_OMNI_MODES:
                run_omni100_phase4_mode(llm, tok, m, tasks_by_suite["omni"], p4_raw_dir)
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            (p4_reports_dir / "tier3_ready.flag").write_text(
                time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8"
            )
            print("=== TIER 3 FULL ABLATION MATRIX COMPLETE ===", flush=True)
            return

        if args.stage in ("p3", "p3_p4_p5", "all"):
            for m in ("B2_NATIVE", "B2_ALIGNED"):
                run_tf300_phase4_mode(llm, tok, m, tasks_by_suite["tf300"], p4_raw_dir)
            for m in P3_AAII_CORE_MODES:
                run_aaii128_phase4_mode(
                    llm, tok, m, tasks_by_suite["aaii"], p4_raw_dir,
                    phase3_raw_dir=p3_raw_dir, equiv_verified=equiv_ok, batch_size=16,
                )
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)

        if args.stage in ("p5", "p3_p4_p5", "all"):
            for m in P5_OMNI_MODES:
                run_omni100_phase4_mode(llm, tok, m, tasks_by_suite["omni"], p4_raw_dir)
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            if not (p4_reports_dir / "system_benchmark.csv").is_file():
                run_systems_cold_warm_benchmark(llm, tok, tasks_by_suite["aaii"], tasks_by_suite["omni"], p4_reports_dir)
            compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)

        if args.stage in ("p4", "p3_p4_p5", "all"):
            for m in P4_TF300_EXTRA_MODES:
                run_tf300_phase4_mode(llm, tok, m, tasks_by_suite["tf300"], p4_raw_dir)
            compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)
            for m in P4_AAII_EXTRA_MODES:
                run_aaii128_phase4_mode(
                    llm, tok, m, tasks_by_suite["aaii"], p4_raw_dir,
                    phase3_raw_dir=p3_raw_dir, equiv_verified=equiv_ok, batch_size=16,
                )
                compile_phase4_deliverables(p4_raw_dir, p4_reports_dir, prereg)

        if args.stage == "sys":
            run_systems_cold_warm_benchmark(llm, tok, tasks_by_suite["aaii"], tasks_by_suite["omni"], p4_reports_dir)
    finally:
        del llm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
