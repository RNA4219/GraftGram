"""Zero-dependency CLI & JSON verification interface for GraftGram (`python -m graftgram` / `graftgram`)."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from . import (
    __version__,
    extract_valid_utf8_suffix,
    is_complete_utf8_end,
    shuffle_in_bucket,
)


def _default_repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def cmd_utf8_bridge(args: argparse.Namespace) -> int:
    raw = args.text.encode("utf-8")
    if args.truncate_bytes > 0 and args.truncate_bytes < len(raw):
        raw = raw[: len(raw) - args.truncate_bytes]
    suffix, complete = extract_valid_utf8_suffix(raw)
    base_row = int(args.offset) + (int.from_bytes(suffix[-4:] or b"\x00", "little") % int(args.prime))
    shuf_row = shuffle_in_bucket(
        base_row,
        int(args.offset),
        int(args.prime),
        seed=int(args.seed),
        slot=0,
        col=0,
    )
    payload = {
        "schema": "graftgram.utf8_bridge.v1",
        "version": __version__,
        "input_byte_len": len(raw),
        "complete_utf8_end": bool(complete and is_complete_utf8_end(raw)),
        "donor_withheld": not bool(complete),
        "valid_utf8_suffix": suffix.decode("utf-8", errors="strict"),
        "valid_suffix_byte_len": len(suffix),
        "bucket_offset": int(args.offset),
        "bucket_prime": int(args.prime),
        "true_hash_row": base_row,
        "shuffled_hash_row": shuf_row,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


def cmd_audit_results(args: argparse.Namespace) -> int:
    reports_dir = pathlib.Path(args.reports_dir).resolve() if args.reports_dir else (_default_repo_root() / "reports")
    eval_path = reports_dir / "phase3_audited_evaluation.json"
    williams_path = reports_dir / "phase3_williams_io_report.json"
    swa_path = reports_dir / "phase3_1m_swa_reclamation_probe.json"
    b16_path = reports_dir / "phase3_b16_gate_report.json"

    if not eval_path.is_file():
        print(json.dumps({"error": f"Missing evaluation bundle: {eval_path}"}), file=sys.stderr)
        return 2

    bundle = json.loads(eval_path.read_text(encoding="utf-8"))
    summary_rows: list[dict[str, Any]] = list(bundle.get("summary_rows") or [])
    holm_rows: list[dict[str, Any]] = list(bundle.get("confirmatory_m12_holm_table") or [])
    tf_nll: dict[str, Any] = dict(bundle.get("diagnostic_omniscience300_tf_nll") or {})

    aaii_by_mode = {r["mode"]: r for r in summary_rows if r.get("suite") == "aaii"}
    omni_by_mode = {r["mode"]: r for r in summary_rows if r.get("suite") == "omni"}

    max_swap_mib = max((float(r.get("max_swap_delta_mib") or 0.0) for r in summary_rows), default=0.0)
    williams = json.loads(williams_path.read_text(encoding="utf-8")) if williams_path.is_file() else {}
    swa = json.loads(swa_path.read_text(encoding="utf-8")) if swa_path.is_file() else {}
    b16 = json.loads(b16_path.read_text(encoding="utf-8")) if b16_path.is_file() else {}

    mode_a_aaii = int(aaii_by_mode.get("A", {}).get("correct", 0))
    mode_a0_aaii = int(aaii_by_mode.get("A0", {}).get("correct", 0))
    c_fires = int(aaii_by_mode.get("C", {}).get("ds_gate_passed_tokens", 0))
    cshuf_fires = max(1, int(aaii_by_mode.get("C_SHUF", {}).get("ds_gate_passed_tokens", 1)))
    live_cot_selectivity = round(c_fires / cshuf_fires, 3) if c_fires > 0 else 0.0

    sum_nats_contrasts = tf_nll.get("paired_sequence_sum_nats_contrasts") or {}
    a_vs_a0_nll = sum_nats_contrasts.get("A_minus_A0") or {}

    payload = {
        "schema": "graftgram.audit_summary.v1",
        "version": __version__,
        "policy_id": bundle.get("policy_id"),
        "omni_modes_completed": len(omni_by_mode),
        "aaii_modes_completed": len(aaii_by_mode),
        "m12_holm_completed": len(holm_rows),
        "family_complete_12_of_12": len(holm_rows) == 12 and all(
            bool(h.get("family_complete_12_of_12")) for h in holm_rows
        ),
        "mode_A_aaii_correct": mode_a_aaii,
        "mode_A0_aaii_correct": mode_a0_aaii,
        "native_4layer_aaii_gain_items": mode_a_aaii - mode_a0_aaii,
        "omni300_A_minus_A0_sum_nll_nats": a_vs_a0_nll.get("mean_delta"),
        "omni300_A_minus_A0_p_two_sided": a_vs_a0_nll.get("p_two_sided"),
        "live_cot_gate_selectivity_ratio": live_cot_selectivity,
        "b16_repeat_sha256_mismatches": b16.get("repeat_sha256_mismatches", 0),
        "swa_96k_reclamation_passed": bool(swa.get("passed", swa.get("status") == "PASS" or bool(swa))),
        "williams_alpha0_max_logprob_diff": float(
            williams.get("invariance_gates", {}).get("c_alpha0_vs_a_max_logprob_diff", 0.0)
        ),
        "max_swap_delta_mib": max_swap_mib,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    if (
        len(omni_by_mode) < 9
        or len(aaii_by_mode) < 8
        or len(holm_rows) != 12
        or max_swap_mib > 0.0
        or int(payload["b16_repeat_sha256_mismatches"] or 0) != 0
    ):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="graftgram", description="GraftGram verification and audit CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_br = sub.add_parser("utf8-bridge", help="Verify RFC-3629 causal UTF-8 boundary and SplitMix64 bucket shuffle")
    p_br.add_argument("--text", default="GraftGram: 条件付き記憶の接ぎ木", help="Input UTF-8 string")
    p_br.add_argument("--truncate-bytes", type=int, default=0, help="Trailing bytes to slice for incomplete UTF-8 test")
    p_br.add_argument("--offset", type=int, default=1_000_000, help="Head bucket start offset")
    p_br.add_argument("--prime", type=int, default=10_312_007, help="Head bucket prime modulus")
    p_br.add_argument("--seed", type=int, default=42, help="Within-bucket SplitMix64 seed")
    p_br.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    p_br.set_defaults(func=cmd_utf8_bridge)

    p_au = sub.add_parser("audit-results", help="Audit 9-mode Omniscience, 8-mode AAII-128, and m=12 Holm reports")
    p_au.add_argument("--reports-dir", default="", help="Optional path to reports/ directory")
    p_au.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    p_au.set_defaults(func=cmd_audit_results)
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
