"""No external tokenizer, reference set or GPU needed for these checks."""

import csv
import json
from pathlib import Path

import pytest
from rescore_aaii import replay, rescore, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_keyless_replay_checks_choice_identity_and_never_selects_by_score():
    row = {
        "bench": "mmlu_prox_ja",
        "task_id": "test",
        "mode": "A",
        "forced": 0,
        "correct": 1,
        "diag_correct": 0,
    }
    text = "</think:opensource>説明文です。\nB"
    assert rescore(row, text, None) == (1, "same_primary_choice")
    assert rescore(dict(row, correct=0, diag_correct=1), text, None) == (0, "same_primary_choice")
    assert rescore(row, "</think:opensource>説明文だけです。", None) == (0, "unchanged")
    # A new prediction cannot inherit a grade for a different letter.
    with pytest.raises(ValueError, match="--answers"):
        rescore(dict(row, forced=1), text + "</think:opensource>C", None)
    reference = {"bench": "mmlu_prox_ja", "task_id": "test", "answer": "C"}
    assert rescore(row, text, reference) == (0, "reference")


def test_replay_rejects_token_corruption(tmp_path):
    row = {
        "suite": "aaii",
        "mode": "A",
        "task_id": "test",
        "bench": "gpqa_diamond",
        "gen_ids": [32],
        "gen_ids_sha256": "corrupt",
    }
    path = tmp_path / "A.aaii.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        replay(path, None, None)


def test_public_replay_matches_frozen_inputs_and_reused_phase4_items():
    folder = ROOT / "reports" / "aaii_replay"
    with (folder / "items.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("primary", "previous", "corrected"):
            row[key] = int(row[key])
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in summarize(rows)]
    scores = {(r["mode"], r["task_id"]): r for r in rows}
    assert len(scores) == len(rows) == 8 * 128
    for path in (ROOT / "results/raw").glob("*.aaii.jsonl"):
        for rec in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            r = scores[rec["mode"], rec["task_id"]]
            assert (r["primary"], r["previous"]) == (rec["correct"], rec["diag_correct"])
            assert r["corrected"] == (r["primary"] if r["source"] == "same_primary_choice" else r["previous"])

    frozen = ROOT / "reports/phase4/tier1/generation_scores.jsonl"
    task_ids = sorted(task for mode, task in scores if mode == "A")
    reused = {"A0": "A0", "A4": "A", "B1": "B", "B1_SHUF": "B_SHUF"}
    seen = set()
    for rec in map(json.loads, frozen.read_text(encoding="utf-8").splitlines()):
        if rec["suite"] == "aaii" and rec["mode"] in reused:
            src = rec["reused_verified_phase3_mode"]
            assert src == reused[rec["mode"]]
            task = task_ids[int(rec["task_id"])]
            r = scores[src, task]
            assert (rec["correct"], rec["diag_correct"]) == (r["primary"], r["previous"])
            seen.add((src, task))
    assert len(seen) == 4 * 128
