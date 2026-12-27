"""Replay the AAII-128 diagnostic parser on saved Hy4 tokens without generating text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from phase3_audited_eval import (
    DIAGNOSTIC_PARSER,
    diagnostic_candidate,
    grade_item_diagnostic_constrained,
    primary_mcq_letter,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHES = ("aa_omniscience", "gpqa_diamond", "hle_gold", "mmlu_prox_ja")
TOKENIZER_SHA256 = "2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83"


def read_rows(path: Path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def rescore(row: dict[str, Any], text: str, doc: dict[str, Any] | None) -> tuple[int, str]:
    """With no key, transfer a saved exact-match verdict only for the same choice."""
    bench, forced = row["bench"], bool(row["forced"])
    if doc is not None:
        if doc["bench"] != bench or doc["task_id"] != row["task_id"]:
            raise ValueError("Benchmark or task mismatch")
        verdict = grade_item_diagnostic_constrained("aaii", doc, text, forced=forced)
        return int(verdict == "correct"), "reference"

    stored = int(row["diag_correct"])
    if bench == "aa_omniscience" or row.get("diag_parser") == DIAGNOSTIC_PARSER:
        return stored, "unchanged"
    old = diagnostic_candidate(bench, text, forced=forced, allow_final_line=False)
    new = diagnostic_candidate(bench, text, forced=forced)
    if old == new:
        return stored, "unchanged"
    # HLE's option set depends on the original question. Never infer it for a change.
    if bench in ("gpqa_diamond", "mmlu_prox_ja") and new and new == primary_mcq_letter(bench, text):
        return int(row["correct"]), "same_primary_choice"
    raise ValueError(f"{row['mode']}/{row['task_id']}: need --answers for the changed choice")


def replay(raw: Path, tokenizer: Any, docs: dict | None) -> list[dict]:
    paths = sorted(raw.glob("*.aaii.jsonl")) if raw.is_dir() else [raw]
    seen = defaultdict(dict)
    scores = []
    for path in paths:
        for row in read_rows(path):
            if row["suite"] != "aaii":
                continue
            mode, task = row["mode"], row["task_id"]
            if task in seen[mode]:
                raise ValueError(f"Duplicate {mode}/{task}")
            seen[mode][task] = row["bench"]
            ids = row["gen_ids"]
            digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
            if digest != row["gen_ids_sha256"]:
                raise ValueError(f"Token checksum mismatch for {mode}/{task}")
            text = tokenizer.decode(ids, skip_special_tokens=False)
            corrected, source = rescore(row, text, None if docs is None else docs[task])
            scores.append(
                {
                    "mode": mode,
                    "task_id": task,
                    "bench": row["bench"],
                    "primary": row["correct"],
                    "previous": row["diag_correct"],
                    "corrected": corrected,
                    "source": source,
                }
            )
    if not seen:
        raise ValueError("No AAII generations found")
    first = next(iter(seen.values()))
    for mode, tasks in seen.items():
        if tasks != first or Counter(tasks.values()) != {b: 32 for b in BENCHES}:
            raise ValueError(f"{mode}: expected the same 32 tasks per benchmark in every mode")
    return scores


def summarize(scores: list[dict]):
    for mode in sorted({r["mode"] for r in scores}):
        rows = [r for r in scores if r["mode"] == mode]
        yield dict(
            mode=mode,
            n=len(rows),
            primary=sum(r["primary"] for r in rows),
            previous=sum(r["previous"] for r in rows),
            corrected=sum(r["corrected"] for r in rows),
            gained=sum(r["corrected"] > r["previous"] for r in rows),
            lost=sum(r["corrected"] < r["previous"] for r in rows),
            **{b: sum(r["corrected"] for r in rows if r["bench"] == b) for b in BENCHES},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Hy4.1-flash tokenizer.json")
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "results/raw",
        help="Directory of *.aaii.jsonl or a raw_predictions.jsonl file",
    )
    parser.add_argument("--answers", type=Path, help="Original aaii_128.jsonl for direct grading")
    parser.add_argument("--items", action="store_true", help="Print item scores instead of mode totals")
    args = parser.parse_args()
    from tokenizers import Tokenizer

    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        parser.error("Expected the Hy4.1-flash tokenizer.json used for the replay")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if not hasattr(tokenizer, "decode"):
        tokenizer = tokenizer.compile()  # tokenizers 1.x
    docs = None
    if args.answers:
        references = list(read_rows(args.answers))
        docs = {d["task_id"]: d for d in references}
        if len(references) != 128 or len(docs) != 128:
            parser.error("Expected 128 unique reference items")
    scores = replay(args.raw, tokenizer, docs)
    rows = scores if args.items else list(summarize(scores))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
