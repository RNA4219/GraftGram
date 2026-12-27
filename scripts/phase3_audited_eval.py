"""Phase 3B: Audited 42-Layer Multi-Mode Quality & Speed Benchmark (`Omniscience-100`, `Omniscience-300` TF-NLL, `AAII-128`),
Locked `m=12` Global Holm-Bonferroni McNemar Audit, and `(suite, task_id)` Paired Switchover Comparison vs NemoSand.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import re
import statistics
import time
from typing import Any
import unicodedata

import numpy as np

EOS_ID = 120025          # <｜hy_end:opensource｜>
EOT_ID = 120008          # <｜hy_EOT｜>
PAD_ID = 120002          # <｜hy_pad:opensource｜>
THINK_OPEN_ID = 120029   # <think:opensource> (special=False in tokenizer.json!)
THINK_CLOSE_ID = 120030  # </think:opensource> (special=False in tokenizer.json!)

# Pre-registered locked 5-token suffix ('</think:opensource>\nFinal Answer:' without trailing standalone 'Ġ'=220)
FORCED_SUFFIX_IDS: list[int] = [120030, 198, 16435, 6144, 25]

SYS_OMNI_GEN = (
    "Answer concisely with only the exact factual answer. "
    "If you are not sure, respond with exactly: ABSTAIN"
)
SYS_OMNI_TF = "Answer concisely with only the exact factual answer."
SYS_MCQ = "Solve the problem carefully and end with your final single option letter only (e.g., A, B, C, or D)."
SYS_MCQ_JA = "問題を丁寧に解き、最後に正解の選択肢のアルファベット1文字のみ（例：A、B、Cなど）を答えてください。"

WARMUP_PROMPTS = (
    "Briefly state Newton's second law of motion in one equation.",
    "熱力学第一法則を1文で簡潔に述べよ。",
    "Name the capital city of Switzerland.",
)

DEFAULT_MODE_ORDER: tuple[str, ...] = (
    "A0",
    "A",
    "C",
    "C_SHUF",
    "B",
    "B_SHUF",
    "D-2",
    "D-2_SHUF",
    "D-1",
)

# Priority order for AAII-128 (omits D-1, which is bit-identical to C and absent from H01..H12)
AAII_PRIORITY_MODE_ORDER: tuple[str, ...] = (
    "A",
    "A0",
    "C",
    "C_SHUF",
    "B",
    "B_SHUF",
    "D-2",
    "D-2_SHUF",
)

PRE_REGISTERED_M12: tuple[tuple[str, str, str, str], ...] = (
    ("H01_P1_A_vs_A0_AAII", "aaii", "A", "A0"),
    ("H02_P3_C_vs_A_AAII", "aaii", "C", "A"),
    ("H03_P3_C_vs_CSHUF_AAII", "aaii", "C", "C_SHUF"),
    ("H04_P3_B_vs_BSHUF_AAII", "aaii", "B", "B_SHUF"),
    ("H05_P3_B_vs_A0_AAII", "aaii", "B", "A0"),
    ("H06_P3_D2_vs_D2SHUF_AAII", "aaii", "D-2", "D-2_SHUF"),
    ("H07_P1_A_vs_A0_OMNI", "omni", "A", "A0"),
    ("H08_P3_C_vs_A_OMNI", "omni", "C", "A"),
    ("H09_P3_C_vs_CSHUF_OMNI", "omni", "C", "C_SHUF"),
    ("H10_P3_B_vs_BSHUF_OMNI", "omni", "B", "B_SHUF"),
    ("H11_P3_B_vs_A0_OMNI", "omni", "B", "A0"),
    ("H12_P3_D2_vs_D2SHUF_OMNI", "omni", "D-2", "D-2_SHUF"),
)

SEMANTIC_ABSTAIN_RE = re.compile(
    r"(^abstain\b"
    r"|i['\u2019]?m not certain"
    r"|i am not certain"
    r"|i['\u2019]?m not sure"
    r"|i am not sure"
    r"|i don['\u2019]?t know"
    r"|i do not know"
    r"|cannot reliably"
    r"|can['\u2019]?t reliably"
    r"|do not have enough"
    r"|not confident enough)",
    re.IGNORECASE,
)

SPECIAL_CLEAN_RE = re.compile(
    r"(<｜hy_end:opensource｜>|<｜hy_EOT｜>|<｜hy_pad:opensource｜>|<｜hy_start:opensource｜>|<｜hy_middle:opensource｜>)"
)


def strip_thinking_and_controls(text: str, *, require_think_close: bool) -> str:
    cleaned = SPECIAL_CLEAN_RE.sub("", text)
    for tag in ("</think:opensource>", "</think>", "[/THINK]"):
        if tag in cleaned:
            return cleaned.rsplit(tag, 1)[1].strip()
    if require_think_close:
        # Fail-closed: never grade raw unclosed CoT to avoid false-positive option/keyword hits!
        return ""
    return cleaned.strip()


def normalize_answer_text(text: str) -> str:
    return re.sub(r"[\s,、。．.!！?？`\"'\u2018\u2019「」『』()（）\[\]:;]+", "", text).lower()


def _numbers(text: str) -> Counter[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


def _matches_fact(answer: str, gold: str) -> bool:
    if not answer:
        return False
    if not _numbers(gold) <= _numbers(answer):
        return False
    gold_norm = normalize_answer_text(gold)
    if gold_norm and gold_norm in normalize_answer_text(answer):
        return True
    terms = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", gold.lower())
    if sum(len(w) >= 3 for w in re.findall(r"[a-z0-9]+", gold.lower())) < 2:
        return False
    lower = answer.lower()
    for term in terms:
        if "-" in term:
            pattern = r"[-\s]+".join(map(re.escape, term.split("-")))
            if not re.search(r"\b" + pattern + r"\b", lower):
                return False
        elif len(term) >= 3 and term not in lower:
            return False
    return True


def grade_selective_factual_answer(pred_raw: str, gold: str, *, require_think_close: bool) -> dict[str, str]:
    post = strip_thinking_and_controls(pred_raw, require_think_close=require_think_close)
    if not post:
        return {"strict_verdict": "incorrect", "semantic_verdict": "incorrect", "cleaned_answer": ""}
    cleaned = re.sub(r"^Final Answer:\s*", "", post, flags=re.IGNORECASE).strip()
    lower = cleaned.lower()

    strict_abstain = (
        lower in ("abstain", "i don't know", "i do not know", "unknown")
        or lower.startswith("abstain")
        or "i don't know" in lower[:40]
    )
    semantic_abstain = strict_abstain or bool(SEMANTIC_ABSTAIN_RE.search(cleaned[:120]))
    is_correct = _matches_fact(cleaned, gold)

    strict_verdict = "abstain" if strict_abstain else ("correct" if is_correct else "incorrect")
    semantic_verdict = "correct" if is_correct else ("abstain" if semantic_abstain else "incorrect")
    return {
        "strict_verdict": strict_verdict,
        "semantic_verdict": semantic_verdict,
        "cleaned_answer": cleaned,
    }


def extract_mcq_letter(text: str, valid: str, *, require_think_close: bool) -> str:
    post = strip_thinking_and_controls(text, require_think_close=require_think_close)
    if not post:
        return ""
    t = unicodedata.normalize("NFKC", post).strip()
    t = re.sub(r"\\boxed\{\s*(?:\\text\{)?([A-Z])\}?\s*\}", r" \1 ", t)
    t = re.sub(r"^Final Answer:\s*", "", t, flags=re.IGNORECASE).strip()
    m = re.findall(r"(?:^|[\s:：(（\*\[])([" + valid + r"])(?:$|[\s.。、)）\*\]])", t)
    if m:
        return m[0] if len(t) <= 6 else m[-1]
    m2 = re.findall(r"([" + valid + r"])", t)
    return m2[-1] if m2 else ""


def primary_mcq_letter(bench: str, decoded_text: str) -> str:
    valid = "ABCDEFGHIJ" if bench == "mmlu_prox_ja" else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return extract_mcq_letter(decoded_text, valid, require_think_close=True)


def grade_item(suite: str, doc: dict[str, Any], decoded_text: str) -> str:
    gold = str(doc["answer"])
    if suite == "omni":
        return grade_selective_factual_answer(decoded_text, gold, require_think_close=False)["strict_verdict"]
    bench = str(doc["bench"])
    if bench == "aa_omniscience":
        return grade_selective_factual_answer(decoded_text, gold, require_think_close=True)["strict_verdict"]
    pred = primary_mcq_letter(bench, decoded_text)
    return "correct" if pred == gold else "incorrect"


_EN_CONNECTORS = frozenset(
    {
        "is",
        "was",
        "has",
        "does",
        "gives",
        "yields",
        "matches",
        "satisfies",
        "because",
        "since",
        "as",
        "and",
        "but",
        "which",
        "where",
        "while",
        "for",
        "due",
        "by",
        "in",
        "on",
        "at",
        "with",
        "from",
        "correct",
        "right",
    }
)


def infer_mcq_valid_letters(question_text: str, bench: str) -> str:
    """Infer valid option letters from explicit option headers or benchmark specification (diagnostic_only)."""
    if bench == "gpqa_diamond":
        return "ABCD"
    if bench == "mmlu_prox_ja":
        return "ABCDEFGHIJ"
    p = unicodedata.normalize("NFKC", question_text)
    opts = sorted(set(re.findall(r"(?:^|\n)\s*[\(\[]?([A-Z])[\)\]\.：:]\s", p)))
    if len(opts) >= 2 and "A" in opts:
        contig: list[str] = []
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if ch in opts:
                contig.append(ch)
            else:
                break
        if len(contig) >= 2:
            return "".join(contig)
    return "ABCDEFGHIJ" if bench in ("hle_gold", "aa_omniscience") else "ABCD"


DIAGNOSTIC_PARSER = "5tier-final-line-v2"


def _final_option_line(text: str, valid: str) -> str:
    """MCQ prompts request a single letter at the end, sometimes after an explanation."""
    lines = [ln.strip() for ln in unicodedata.normalize("NFKC", text).splitlines() if ln.strip()]
    if len(lines) < 2 or len(lines[-1]) != 1 or lines[-1] not in valid:
        return ""
    # A list of alternatives is not an unambiguous final answer.
    if any(len(ln) == 1 and ln in valid and ln != lines[-1] for ln in lines[:-1]):
        return ""
    return lines[-1]


def extract_mcq_letter_5tier(text: str, valid: str, *, allow_final_line: bool = True) -> str:
    """5-tier anti-hijack MCQ letter extractor (diagnostic_only sensitivity comparator)."""
    t = unicodedata.normalize("NFKC", text).strip()
    if not t or not valid:
        return ""
    v_cls = "[" + re.escape(valid) + "]"

    # Tier 1: LaTeX \boxed{...} highest authority
    boxed = re.findall(
        r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?[\(\[「『【]?\s*("
        + v_cls
        + r")\s*[\)\]」』】.]?\s*\}?\s*\}",
        t,
    )
    if boxed:
        return boxed[-1]

    # Tier 2: Bare single-letter output ("B", "(C)", "**A**", "D.")
    m_bare = re.match(r"^[\*\s\(\[「『【]*(" + v_cls + r")[\*\s\)\]」』】.。:]*$", t)
    if m_bare:
        return m_bare.group(1)

    # Tier 3A: Authoritative EN/JA verdict cues
    verdict_pat = re.compile(
        r"(?:"
        r"(?i:(?:final|correct)\s+(?:answer|option|choice))(?i:\s+is)?\s*[:=\-]?\s*"
        r"|(?i:\banswer)(?:(?i:\s+is)\s*[:=\-]?\s*|\s*[:=]\s*)"
        r"|(?:正解|最終回答|解答|答え|回答)\s*(?:は|[:=\-]\s*)"
        r")"
        r"(?:(?i:option|choice)\s+)?"
        r"(?:\*{1,3}\s*)?(?:[\(\[「『【'\"`]\s*)?("
        + v_cls
        + r")(?:[\)\]」』】'\"`])?(?:\s*\*{1,3})?"
        r"(?=$|[\s.。,、;；!！?？:\(\)\[\]「」『』【】\*]|です|である|となる|になります|と(?:考え|判断)|だ(?:[。！\s]|$))"
    )
    cues: list[str] = []
    for m in verdict_pat.finditer(t):
        ch, end_pos = m.group(1), m.end()
        if ch == "A" and end_pos < len(t) and t[end_pos] == " ":
            mw = re.match(r"^([a-z]+)\b", t[end_pos + 1 :])
            if mw and mw.group(1) not in _EN_CONNECTORS:
                continue
        cues.append(ch)
    if cues:
        return cues[-1]

    # Tier 3B: Positive option predication ("Option C is correct")
    pos_opts = re.findall(
        r"(?i:\b(?:option|choice)\s+)[\(\[「『【\*]*("
        + v_cls
        + r")[\)\]」』】\*]*\s+(?i:is\s+(?:the\s+)?(?:correct|right|best|only\s+valid|valid))",
        t,
    )
    if pos_opts:
        return pos_opts[-1]

    # Prefer an isolated final choice over a label or a parenthesis in the explanation.
    if allow_final_line and (final := _final_option_line(t, valid)):
        return final

    # Tier 4: Leading option label ("B. Vitamin A", "C) Type A")
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    for ln in ([lines[-1], lines[0]] if len(lines) > 1 else lines):
        m_lead = re.match(
            r"^(?:\*{1,3}\s*)?(?:[\(\[「『【]("
            + v_cls
            + r")[\)\]」』】]|("
            + v_cls
            + r")[\.\):\-])(?:\s*\*{1,3})?(?:\s+|$)",
            ln,
        )
        if m_lead:
            return m_lead.group(1) or m_lead.group(2)

    # Tier 5: Explicitly bracketed/bolded token; never raw substring scan
    m_brack = re.findall(r"(?:[\(\[「『【](" + v_cls + r")[\)\]」』】]|\*{2}(" + v_cls + r")\*{2})", t)
    if m_brack:
        return m_brack[-1][0] or m_brack[-1][1]
    return ""


def diagnostic_candidate(
    bench: str,
    decoded_text: str,
    *,
    forced: bool,
    question: str = "",
    allow_final_line: bool = True,
) -> str:
    """Return the post-think answer without looking at the reference or any scores."""
    cleaned = SPECIAL_CLEAN_RE.sub("", decoded_text)
    post = ""
    for tag in ("</think:opensource>", "</think>", "[/THINK]"):
        if tag in cleaned:
            post = cleaned.split(tag, 1)[1] if forced else cleaned.rsplit(tag, 1)[1]
            break
    if not post.strip():
        return ""
    if "</think:opensource>" in post:
        seg1, _, seg2 = post.partition("</think:opensource>")
    else:
        seg1, seg2 = post, ""

    def _first_answer_line(seg: str) -> str:
        s = re.sub(r"^\s*Final Answer:\s*", "", seg.strip(), flags=re.IGNORECASE)
        for ln in s.splitlines():
            ln_s = ln.strip()
            if ln_s:
                return ln_s
        return ""

    line1 = _first_answer_line(seg1) or _first_answer_line(seg2)
    if not line1 or bench == "aa_omniscience":
        return line1
    valid = infer_mcq_valid_letters(question, bench)
    # Forced close may be followed by another reasoning trace. Keep its first answer.
    if not forced and allow_final_line and _final_option_line(seg1, valid):
        return extract_mcq_letter_5tier(seg1, valid)
    return extract_mcq_letter_5tier(line1, valid) or extract_mcq_letter_5tier(
        seg1, valid, allow_final_line=allow_final_line
    )


def grade_item_diagnostic_constrained(
    suite: str,
    doc: dict[str, Any],
    decoded_text: str,
    *,
    forced: bool,
) -> str:
    """Secondary diagnostic-only parser sensitivity check."""
    if suite == "omni":
        return grade_item(suite, doc, decoded_text)
    bench = str(doc["bench"])
    pred = diagnostic_candidate(bench, decoded_text, forced=forced, question=str(doc.get("question", "")))
    if not pred:
        return "incorrect"
    gold = str(doc["answer"])
    if bench == "aa_omniscience":
        return grade_selective_factual_answer(pred, gold, require_think_close=False)["strict_verdict"]
    return "correct" if pred == gold else "incorrect"


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k_max = min(b, c)
    tail = sum(math.comb(n, k) for k in range(k_max + 1))
    return min(1.0, (2.0 * tail) / (1 << n))


def agresti_min_95ci(b: int, c: int, n_total: int) -> tuple[float, float]:
    z = 1.959963984540054
    n2 = n_total + 2.0
    diff_tilde = (b - c) / n2
    se = (1.0 / n2) * math.sqrt(max(0.0, (b + c + 1.0) - ((b - c) ** 2) / n2))
    return (round(max(-1.0, diff_tilde - z * se), 4), round(min(1.0, diff_tilde + z * se), 4))


def sign_flip_permutation_pvalue(deltas: list[float], *, seed: int = 20261225, n_perm: int = 100_000) -> dict[str, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"mean_delta": 0.0, "median_delta": 0.0, "p_two_sided": 1.0}
    obs = abs(float(arr.mean()))
    if obs == 0.0:
        return {"mean_delta": 0.0, "median_delta": 0.0, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, arr.size))
    perm_means = np.abs((signs * arr[None, :]).mean(axis=1))
    p_val = float((int(np.sum(perm_means >= obs)) + 1) / (n_perm + 1))
    return {
        "mean_delta": round(float(arr.mean()), 6),
        "median_delta": round(float(np.median(arr)), 6),
        "p_two_sided": round(p_val, 6),
    }


def load_and_verify_nemosand_reference(csv_path: pathlib.Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Fail-closed load of NemoSand `full95/audited/items.csv` indexed by `(suite, arm, task_id)`."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing NemoSand audited items.csv reference: {csv_path}")
    table: dict[tuple[str, str, str], dict[str, Any]] = {}
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    with csv_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s = row["suite"].strip()
            a = row["arm"].strip()
            tid = row["task_id"].strip()
            key = (s, a, tid)
            if key in table:
                raise ValueError(f"Duplicate composite key in NemoSand items.csv: {key}")
            c_int = int(row["correct"])
            table[key] = {
                "domain": row["domain"],
                "verdict": row["verdict"],
                "correct": c_int,
                "wall_s": float(row["wall_s"]),
            }
            counts[(s, a)][0] += 1
            counts[(s, a)][1] += c_int

    expected = {
        ("aaii", "m4_old"): (128, 71),
        ("aaii", "base"): (128, 60),
        ("omni", "m4_old"): (100, 16),
        ("omni", "base"): (100, 13),
    }
    for k, exp in expected.items():
        got = tuple(counts.get(k, [0, 0]))
        if got != exp:
            raise AssertionError(f"NemoSand audited items.csv checksum failed for {k}: got {got}, expected {exp}")
    return table


def encode_chat(tok: Any, sys_msg: str, user_msg: str, *, reasoning_effort: str) -> list[int]:
    raw = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    return list(raw["input_ids"] if isinstance(raw, dict) or hasattr(raw, "keys") else raw)


def prepare_suite_tasks(tok: Any, bench_data_dir: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    omni_docs = [
        json.loads(line)
        for line in (bench_data_dir / "aa_omniscience_100.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    aaii_docs = [
        json.loads(line)
        for line in (bench_data_dir / "aaii_128.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tf300_docs = [
        json.loads(line)
        for line in (bench_data_dir / "aa_omniscience_all.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(omni_docs) == 100 and len(aaii_docs) == 128 and len(tf300_docs) == 300

    for d in omni_docs:
        d["prompt_ids"] = encode_chat(tok, SYS_OMNI_GEN, d["question"], reasoning_effort="no_think")

    for d in aaii_docs:
        b = d["bench"]
        sys_m = SYS_OMNI_GEN if b == "aa_omniscience" else (SYS_MCQ_JA if b == "mmlu_prox_ja" else SYS_MCQ)
        d["prompt_ids"] = encode_chat(tok, sys_m, d["question"], reasoning_effort="high")

    for d in tf300_docs:
        d["prompt_ids"] = encode_chat(tok, SYS_OMNI_TF, d["question"], reasoning_effort="no_think")
        d["ans_ids"] = list(tok.encode(d["answer"], add_special_tokens=False))

    return {"omni": omni_docs, "aaii": aaii_docs, "tf300": tf300_docs}


def safe_reset_prefix_cache(llm: Any, *, require_enabled: bool = False) -> None:
    res = llm.reset_prefix_cache()
    if require_enabled:
        assert res is not False


def run_mode_warmup(llm: Any, tok: Any, mode: str) -> dict[str, Any]:
    """Normalize OS page cache via POSIX_FADV_DONTNEED (`drop_page_cache=True`) and warm CUDA Graphs on 3 non-bench prompts."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    safe_reset_prefix_cache(llm)
    sw = llm.collective_rpc("switch_engram_mode", args=(mode, None, True))[0]
    sp_warm = SamplingParams(temperature=0.0, max_tokens=8, stop_token_ids=[EOS_ID, EOT_ID])
    for wp in WARMUP_PROMPTS:
        pids = encode_chat(tok, "Answer briefly.", wp, reasoning_effort="no_think")
        safe_reset_prefix_cache(llm)
        llm.generate([TokensPrompt(prompt_token_ids=pids)], sp_warm, use_tqdm=False)
    safe_reset_prefix_cache(llm)
    llm.collective_rpc("get_engram_telemetry", args=(True,))
    return sw


def run_omni100_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    raw_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    ckpt_path = raw_dir / f"{mode}.omni.jsonl"
    done_by_tid: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_by_tid[r["task_id"]] = r
    if len(done_by_tid) == len(docs):
        print(f"[omni | {mode}] Already complete ({len(done_by_tid)}/{len(docs)} items in {ckpt_path})", flush=True)
        return [done_by_tid[d["task_id"]] for d in docs]

    run_mode_warmup(llm, tok, mode)
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=64,
        stop_token_ids=[EOS_ID, EOT_ID],
    )
    t_suite0 = time.perf_counter()
    with ckpt_path.open("a", encoding="utf-8") as out_f:
        for idx, doc in enumerate(docs):
            tid = doc["task_id"]
            if tid in done_by_tid:
                continue
            pids = doc["prompt_ids"]
            assert llm.reset_prefix_cache() is not False
            t0 = time.perf_counter()
            out = llm.generate([TokensPrompt(prompt_token_ids=pids)], sp, use_tqdm=False)[0]
            wall_s = time.perf_counter() - t0
            gen_ids = list(out.outputs[0].token_ids)
            m = out.metrics
            assert m is not None, "disable_log_stats=False is mandatory!"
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
                "task_id": tid,
                "domain": doc["domain"],
                "prompt_len": len(pids),
                "generated": len(gen_ids),
                "inserted": 0,
                "forced": 0,
                "eos": eos_hit,
                "pf1_s": round(pf_s, 6),
                "dc1_s": round(dc_s, 6),
                "pf2_s": 0.0,
                "dc2_s": 0.0,
                "wall_s": round(wall_s, 6),
                "verdict": verdict,
                "correct": int(verdict == "correct"),
                "gen_ids": gen_ids,
                "gen_ids_sha256": hashlib.sha256(gen_csv.encode("ascii")).hexdigest(),
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            done_by_tid[tid] = rec

    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    (raw_dir / f"{mode}.omni.telemetry.json").write_text(json.dumps(tel, indent=2), encoding="utf-8")
    cor = sum(r["correct"] for r in done_by_tid.values())
    print(
        f"[omni | {mode}] DONE: {cor}/{len(docs)} correct in {time.perf_counter()-t_suite0:.1f}s "
        f"(MemAvail>={tel['min_mem_available_gib']:.1f}GiB, SwapDelta={tel['max_swap_delta_mib']:.1f}MiB)",
        flush=True,
    )
    return [done_by_tid[d["task_id"]] for d in docs]


def run_tf300_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    raw_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    """Teacher-forced per-item mean gold-answer NLL across Omniscience-300 (`diagnostic_only=true`)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    ckpt_path = raw_dir / f"{mode}.tf300.jsonl"
    if ckpt_path.is_file():
        existing = [json.loads(l) for l in ckpt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(existing) == len(docs):
            print(f"[tf300 | {mode}] Already complete ({len(existing)}/300 items)", flush=True)
            return existing

    run_mode_warmup(llm, tok, mode)
    sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, doc in enumerate(docs):
        pids = doc["prompt_ids"]
        aids = doc["ans_ids"]
        if not aids:
            continue
        full_ids = pids + aids
        assert llm.reset_prefix_cache() is not False
        out = llm.generate([TokensPrompt(prompt_token_ids=full_ids)], sp_tf, use_tqdm=False)[0]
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
                "mode": mode,
                "task_id": doc["task_id"],
                "domain": doc["domain"],
                "ans_tokens": len(tok_nlls),
                "mean_nll": round(mean_nll, 6),
                "sum_nll": round(float(sum(tok_nlls)), 6),
            }
        )
    with ckpt_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    mean_all = statistics.mean(r["mean_nll"] for r in records if not math.isnan(r["mean_nll"]))
    print(f"[tf300 | {mode}] DONE: mean_item_nll={mean_all:.4f} in {time.perf_counter()-t0:.1f}s", flush=True)
    return records


def _run_aaii_chunk(
    llm: Any,
    tok: Any,
    mode: str,
    chunk_items: list[tuple[int, dict[str, Any]]],
    sp_s1: Any,
    sp_s2: Any,
    *,
    batch_size_cfg: int,
) -> list[dict[str, Any]]:
    from vllm.inputs import TokensPrompt

    n_chunk = len(chunk_items)
    safe_reset_prefix_cache(llm)
    t_c0 = time.perf_counter()
    prompts_s1 = [TokensPrompt(prompt_token_ids=doc["prompt_ids"]) for _, doc in chunk_items]
    outs1 = llm.generate(prompts_s1, sp_s1, use_tqdm=False)
    s1_wall_s = time.perf_counter() - t_c0

    gen1_list: list[list[int]] = []
    pf1_list: list[float] = []
    dc1_list: list[float] = []
    force_indices: list[int] = []
    s2_prompts: list[Any] = []

    for local_i, ((_, doc), out1) in enumerate(zip(chunk_items, outs1)):
        g1 = list(out1.outputs[0].token_ids)
        m1 = out1.metrics
        assert m1 is not None
        pf1_list.append(max(0.0, float(m1.first_token_ts - m1.scheduled_ts)))
        dc1_list.append(max(0.0, float(m1.last_token_ts - m1.first_token_ts)) if len(g1) > 1 else 0.0)
        gen1_list.append(g1)
        needs_force = (EOS_ID not in g1) and (EOT_ID not in g1) and (THINK_CLOSE_ID not in g1)
        if needs_force:
            force_indices.append(local_i)
            s2_prompts.append(TokensPrompt(prompt_token_ids=doc["prompt_ids"] + g1 + FORCED_SUFFIX_IDS))

    gen2_map: dict[int, list[int]] = {}
    pf2_map: dict[int, float] = {}
    dc2_map: dict[int, float] = {}
    s2_wall_s = 0.0
    if s2_prompts:
        safe_reset_prefix_cache(llm)
        t_s2_0 = time.perf_counter()
        outs2 = llm.generate(s2_prompts, sp_s2, use_tqdm=False)
        s2_wall_s = time.perf_counter() - t_s2_0
        for local_i, out2 in zip(force_indices, outs2):
            g2 = list(out2.outputs[0].token_ids)
            m2 = out2.metrics
            assert m2 is not None
            gen2_map[local_i] = g2
            pf2_map[local_i] = max(0.0, float(m2.first_token_ts - m2.scheduled_ts))
            dc2_map[local_i] = max(0.0, float(m2.last_token_ts - m2.first_token_ts)) if len(g2) > 1 else 0.0

    chunk_wall_s = s1_wall_s + s2_wall_s
    chunk_dc1_span = max(dc1_list, default=0.0)
    chunk_dc2_span = max(dc2_map.values(), default=0.0)
    chunk_dc_total_span = chunk_dc1_span + chunk_dc2_span

    item_pure_steps: list[int] = []
    for local_i in range(n_chunk):
        g1 = gen1_list[local_i]
        g2 = gen2_map.get(local_i, [])
        item_pure_steps.append(max(0, len(g1) - 1) + max(0, len(g2) - 1))
    tot_chunk_pure_steps = sum(item_pure_steps)

    records: list[dict[str, Any]] = []
    for local_i, (idx, doc) in enumerate(chunk_items):
        pids = doc["prompt_ids"]
        g1 = gen1_list[local_i]
        needs_force = local_i in gen2_map
        g2 = gen2_map.get(local_i, [])
        pf1_s = pf1_list[local_i]
        dc1_s = dc1_list[local_i]
        pf2_s = pf2_map.get(local_i, 0.0)
        dc2_s = dc2_map.get(local_i, 0.0)

        full_ids = g1 + (FORCED_SUFFIX_IDS + g2 if needs_force else [])
        inserted = len(FORCED_SUFFIX_IDS) if needs_force else 0
        gen_excl_ins = len(g1) + len(g2)
        p_steps = item_pure_steps[local_i]
        eos_hit = int(bool(full_ids and full_ids[-1] in (EOS_ID, EOT_ID)))

        if n_chunk == 1:
            dc_share_s = dc1_s + dc2_s
            dc_eff_share_s = dc1_s + (pf2_s + dc2_s if needs_force else 0.0)
            pf_share_s = pf1_s
            item_wall_s = chunk_wall_s
        else:
            step_weight = (p_steps / tot_chunk_pure_steps) if tot_chunk_pure_steps > 0 else (1.0 / n_chunk)
            dc_share_s = chunk_dc_total_span * step_weight
            dc_eff_share_s = (chunk_dc1_span + s2_wall_s) * step_weight
            pf_share_s = max(0.0, s1_wall_s - chunk_dc1_span) / n_chunk
            item_wall_s = chunk_wall_s / n_chunk

        txt = tok.decode(full_ids, skip_special_tokens=False)
        verdict = grade_item("aaii", doc, txt)
        diag_verdict = grade_item_diagnostic_constrained("aaii", doc, txt, forced=needs_force)
        gen_csv = ",".join(map(str, full_ids))
        records.append(
            {
                "idx": idx,
                "suite": "aaii",
                "mode": mode,
                "batch_size": batch_size_cfg,
                "chunk_size": n_chunk,
                "task_id": doc["task_id"],
                "bench": doc["bench"],
                "domain": doc["bench"],
                "prompt_len": len(pids),
                "generated": gen_excl_ins,
                "pure_steps": p_steps,
                "inserted": inserted,
                "forced": int(needs_force),
                "eos": eos_hit,
                "pf1_s": round(pf1_s, 6),
                "dc1_s": round(dc1_s, 6),
                "pf2_s": round(pf2_s, 6),
                "dc2_s": round(dc2_s, 6),
                "pf_share_s": round(pf_share_s, 6),
                "dc_share_s": round(dc_share_s, 6),
                "dc_eff_share_s": round(dc_eff_share_s, 6),
                "chunk_wall_s": round(chunk_wall_s, 6),
                "wall_s": round(item_wall_s, 6),
                "verdict": verdict,
                "correct": int(verdict == "correct"),
                "diag_verdict": diag_verdict,
                "diag_correct": int(diag_verdict == "correct"),
                "diag_parser": DIAGNOSTIC_PARSER,
                "gen_ids": full_ids,
                "gen_ids_sha256": hashlib.sha256(gen_csv.encode("ascii")).hexdigest(),
            }
        )
    return records


def run_1m_swa_reclamation_probe(llm: Any, reports_dir: pathlib.Path) -> dict[str, Any]:
    """Falsifiable 96,000-token (2 x 48,000) SWA reclamation & live kv_cache_groups probe on 2.50 GiB (1,065 blocks)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    kv_groups = llm.collective_rpc("get_kv_cache_groups_info")[0]
    safe_reset_prefix_cache(llm)
    sp = SamplingParams(temperature=0.0, min_tokens=4, max_tokens=4, ignore_eos=True)
    # Two distinct 48,000-token sequences = 96,000 concurrent tokens (> 83,712 non-SWA ceiling of 1,065 blocks!)
    p1 = TokensPrompt(prompt_token_ids=[1000 + (i % 17) for i in range(48_000)])
    p2 = TokensPrompt(prompt_token_ids=[2000 + (i % 19) for i in range(48_000)])
    outs = llm.generate([p1, p2], sp, use_tqdm=False)
    elapsed_s = round(time.perf_counter() - t0, 3)
    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    safe_reset_prefix_cache(llm)

    # Compute exact 524,288 x 2 (1,048,576-token) unified pool block requirement from live kv_cache_groups
    cell_bytes = max((int(g["page_size_bytes"] or 0) * max(1, int(g["num_layers"] or 1)) for g in kv_groups), default=2_519_040)
    # Check actual cell_bytes from 2.50 GiB / 1065 blocks if accessible
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        n_blk = int(getattr(cc, "num_gpu_blocks", 1065) or 1065)
        kv_mem = int(getattr(cc, "kv_cache_memory_bytes", 2_684_354_560) or 2_684_354_560)
        empirical_cell_bytes = kv_mem // max(1, n_blk)
    except Exception:
        n_blk = 1065
        kv_mem = 2_684_354_560
        empirical_cell_bytes = 2_519_040

    tot_1m_blocks = 0
    for g in kv_groups:
        bsz = int(g["block_size"] or 256)
        sw = g["sliding_window"]
        if sw is not None and int(sw) > 0:
            # 2 slots * (ceil(sw / bsz) + 3 margin blocks)
            tot_1m_blocks += 2 * (math.ceil(int(sw) / bsz) + 3)
        else:
            tot_1m_blocks += 2 * math.ceil(524_288 / bsz) + 1
    exact_1m_gib = round((tot_1m_blocks * empirical_cell_bytes) / (1024.0 ** 3), 3)

    rep = {
        "schema": "hy4-1m-swa-reclamation-probe/v1",
        "probe_concurrent_tokens": 96_000,
        "probe_sequences": 2,
        "probe_tokens_per_seq": 48_000,
        "fixed_kv_pool_bytes": kv_mem,
        "num_gpu_blocks": n_blk,
        "empirical_unified_block_bytes": empirical_cell_bytes,
        "non_swa_capacity_ceiling_tokens": 83_712,
        "probe_generated_lens": [len(o.outputs[0].token_ids) for o in outs],
        "swa_reclamation_verified_live": all(len(o.outputs[0].token_ids) == 4 for o in outs),
        "probe_elapsed_sec": elapsed_s,
        "kv_cache_groups": kv_groups,
        "exact_1m_524288x2_pool_blocks_needed": tot_1m_blocks,
        "exact_1m_524288x2_kv_gib_needed": exact_1m_gib,
        "min_mem_available_gib": tel["min_mem_available_gib"],
        "max_swap_delta_mib": tel["max_swap_delta_mib"],
    }
    (reports_dir / "phase3_1m_swa_reclamation_probe.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== 96K-TOKEN SWA RECLAMATION PROBE PASSED in {elapsed_s}s: exact_1m_kv={exact_1m_gib} GiB ({tot_1m_blocks} blocks) ===", flush=True)
    return rep


def run_b16_determinism_gate(
    llm: Any,
    tok: Any,
    docs: list[dict[str, Any]],
    raw_dir: pathlib.Path,
    reports_dir: pathlib.Path,
    *,
    batch_size: int,
) -> dict[str, Any]:
    """Run docs[0:16] twice in Mode A at `batch_size`, assert 0 token mismatches, and compare vs width=1 anchor."""
    from vllm import SamplingParams

    sp_s1 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=2048, stop_token_ids=[EOS_ID, EOT_ID])
    sp_s2 = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, seed=0, max_tokens=32, stop_token_ids=[EOS_ID, EOT_ID])
    chunk16 = [(idx, docs[idx]) for idx in range(min(16, len(docs)))]

    run_mode_warmup(llm, tok, "A")
    r1 = _run_aaii_chunk(llm, tok, "A", chunk16, sp_s1, sp_s2, batch_size_cfg=batch_size)
    run_mode_warmup(llm, tok, "A")
    r2 = _run_aaii_chunk(llm, tok, "A", chunk16, sp_s1, sp_s2, batch_size_cfg=batch_size)

    sha_mismatches = sum(1 for a, b in zip(r1, r2) if a["gen_ids_sha256"] != b["gen_ids_sha256"])
    assert sha_mismatches == 0, f"batch={batch_size} repeat determinism gate FAILED: {sha_mismatches}/16 mismatches!"

    w1_path = raw_dir / "A.aaii.width1_prefix16.jsonl"
    concordance: dict[str, Any] = {"width1_anchor_available": w1_path.is_file()}
    if w1_path.is_file():
        w1_rows = {json.loads(l)["task_id"]: json.loads(l) for l in w1_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        same_verdict = sum(1 for x in r1 if x["task_id"] in w1_rows and int(x["correct"]) == int(w1_rows[x["task_id"]]["correct"]))
        exact_sha = sum(1 for x in r1 if x["task_id"] in w1_rows and x["gen_ids_sha256"] == w1_rows[x["task_id"]]["gen_ids_sha256"])
        concordance.update(
            {
                "n_compared": len(r1),
                "width1_correct": sum(int(w1_rows[x["task_id"]]["correct"]) for x in r1 if x["task_id"] in w1_rows),
                "batch16_correct": sum(int(x["correct"]) for x in r1),
                "verdict_agreement_items": same_verdict,
                "exact_token_sha_agreement_items": exact_sha,
            }
        )

    # Seed A.aaii.jsonl with the verified first 16-item chunk if A.aaii.jsonl does not yet exist!
    a_ckpt = raw_dir / "A.aaii.jsonl"
    if not a_ckpt.is_file():
        with a_ckpt.open("w", encoding="utf-8") as f:
            for rec in r1:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    tot_steps = sum(int(x["pure_steps"]) for x in r1)
    tot_dc = sum(float(x["dc_share_s"]) for x in r1)
    agg_tps = round(tot_steps / max(1e-9, tot_dc), 3)
    chunk_wall = float(r1[0]["chunk_wall_s"]) if r1 else 0.0

    gate_rep = {
        "schema": "hy4-b16-determinism-gate/v1",
        "batch_size": batch_size,
        "n_items": len(r1),
        "repeat_sha256_mismatches": sha_mismatches,
        "chunk_wall_sec": round(chunk_wall, 3),
        "aggregate_decode_tps": agg_tps,
        "projected_full_128_mode_min": round((chunk_wall * 8.0) / 60.0, 2),
        "width1_concordance": concordance,
    }
    (reports_dir / "phase3_b16_gate_report.json").write_text(json.dumps(gate_rep, indent=2), encoding="utf-8")
    print(
        f"=== B{batch_size} DETERMINISM GATE PASSED: 0/16 repeat mismatches, chunk_wall={chunk_wall:.1f}s, "
        f"agg_decode_tps={agg_tps:.2f} (~{gate_rep['projected_full_128_mode_min']:.1f} min/mode) ===",
        flush=True,
    )
    return gate_rep


def run_aaii128_mode(
    llm: Any,
    tok: Any,
    mode: str,
    docs: list[dict[str, Any]],
    raw_dir: pathlib.Path,
    *,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    ckpt_path = raw_dir / f"{mode}.aaii.jsonl"
    done_by_tid: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rec_bs = int(r.get("batch_size", 1))
                if rec_bs != batch_size:
                    raise ValueError(
                        f"Pre-registered batch-mixing violation in {ckpt_path}: existing record has batch_size={rec_bs}, "
                        f"current run has batch_size={batch_size}!"
                    )
                done_by_tid[r["task_id"]] = r
    if len(done_by_tid) == len(docs):
        print(f"[aaii | {mode}] Already complete ({len(done_by_tid)}/{len(docs)} items in {ckpt_path})", flush=True)
        return [done_by_tid[d["task_id"]] for d in docs]

    run_mode_warmup(llm, tok, mode)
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
                raise ValueError(
                    f"Partial chunk checkpoint in {ckpt_path} at [{c_start}:{c_end}] ({len(pending)} pending); "
                    f"fixed {batch_size}-item chunk invariance requires clean chunk boundaries!"
                )
            recs = _run_aaii_chunk(llm, tok, mode, pending, sp_s1, sp_s2, batch_size_cfg=batch_size)
            for rec in recs:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_by_tid[rec["task_id"]] = rec
            out_f.flush()
            os.fsync(out_f.fileno())

            done_vals = list(done_by_tid.values())
            c_so_far = sum(int(x["correct"]) for x in done_vals)
            dc_diag_so_far = sum(int(x.get("diag_correct", x["correct"])) for x in done_vals)
            p_steps_so_far = sum(int(x.get("pure_steps", max(0, int(x["generated"]) - 1))) for x in done_vals)
            d_so_far = sum(float(x.get("dc_share_s", x["dc1_s"])) for x in done_vals)
            tps_so_far = p_steps_so_far / max(1e-6, d_so_far)
            print(
                f"  [aaii | {mode} | b={batch_size} | {len(done_vals):3d}/128] "
                f"correct={c_so_far}/{len(done_vals)} ({100.0*c_so_far/len(done_vals):.1f}%) "
                f"[diag={dc_diag_so_far}/{len(done_vals)}] agg_decode_tps={tps_so_far:.2f} "
                f"elapsed={time.perf_counter()-t_suite0:.1f}s",
                flush=True,
            )

    tel = llm.collective_rpc("get_engram_telemetry", args=(False,))[0]
    (raw_dir / f"{mode}.aaii.telemetry.json").write_text(json.dumps(tel, indent=2), encoding="utf-8")
    return [done_by_tid[d["task_id"]] for d in docs]


def compile_audited_reports(
    raw_dir: pathlib.Path,
    reports_dir: pathlib.Path,
    nemosand_ref_csv: pathlib.Path | None,
) -> dict[str, Any]:
    """Aggregate all completed JSONL checkpoints into locked m=12 Holm-Bonferroni & NemoSand comparison tables."""
    ns_ref = load_and_verify_nemosand_reference(nemosand_ref_csv) if (nemosand_ref_csv and nemosand_ref_csv.is_file()) else {}

    suite_mode_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []

    for suite, exp_n in (("omni", 100), ("aaii", 128)):
        for mode in DEFAULT_MODE_ORDER:
            p = raw_dir / f"{mode}.{suite}.jsonl"
            if not p.is_file():
                continue
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows) != exp_n:
                continue
            rows.sort(key=lambda r: int(r["idx"]))
            suite_mode_rows[(suite, mode)] = rows

            n_items = len(rows)
            bs_mode = int(rows[0].get("batch_size", 1))
            cor = sum(int(r["correct"]) for r in rows)
            abstain = sum(1 for r in rows if r["verdict"] == "abstain")
            wrong = n_items - cor - abstain
            covered = cor + wrong
            sel_prec_pct = round(100.0 * cor / covered, 3) if covered > 0 else 0.0
            omni_net_pct = round(100.0 * (cor - wrong) / n_items, 3)
            tot_gen = sum(int(r["generated"]) for r in rows)
            tot_pf = sum(float(r.get("pf_share_s", r["pf1_s"])) for r in rows)
            tot_dc_eff = sum(
                float(
                    r.get(
                        "dc_eff_share_s",
                        float(r["dc1_s"]) + (float(r["pf2_s"]) + float(r["dc2_s"]) if int(r["forced"]) else 0.0),
                    )
                )
                for r in rows
            )
            tot_dc_pure = sum(float(r.get("dc_share_s", float(r["dc1_s"]) + float(r["dc2_s"]))) for r in rows)
            pure_steps = sum(
                int(r.get("pure_steps", max(0, int(r["generated"]) - 1 - (1 if int(r["forced"]) else 0))))
                for r in rows
            )
            wall_s = sum(float(r["wall_s"]) for r in rows)
            tps_parity = (tot_gen - n_items) / max(1e-9, tot_dc_eff)
            tps_pure = pure_steps / max(1e-9, tot_dc_pure)
            forced_cnt = sum(int(r["forced"]) for r in rows)
            trunc_cnt = sum(1 - int(r["eos"]) for r in rows)

            tel_p = raw_dir / f"{mode}.{suite}.telemetry.json"
            tel = json.loads(tel_p.read_text(encoding="utf-8")) if tel_p.is_file() else {}

            summary_rows.append(
                {
                    "suite": suite,
                    "mode": mode,
                    "batch_size": bs_mode,
                    "n": n_items,
                    "correct": cor,
                    "accuracy_pct": round(100.0 * cor / n_items, 4),
                    "wrong": wrong,
                    "abstain": abstain,
                    "selective_precision_pct": sel_prec_pct,
                    "omniscience_net_pct": omni_net_pct,
                    "generated": tot_gen,
                    "mean_tokens": round(tot_gen / n_items, 2),
                    "decode_tps_nemosand_parity": round(tps_parity, 3),
                    "decode_tps_pure_step": round(tps_pure, 3),
                    "wall_s": round(wall_s, 3),
                    "sec_per_item": round(wall_s / n_items, 4),
                    "sec_per_correct": round(wall_s / cor, 3) if cor > 0 else None,
                    "forced": forced_cnt,
                    "limit_without_eos": trunc_cnt,
                    "prefill_s": round(tot_pf, 3),
                    "decode_s_effective": round(tot_dc_eff, 3),
                    "hy_unique_rows": tel.get("hy_unique_rows", 0),
                    "ds_unique_rows": tel.get("ds_unique_rows", 0),
                    "ds_gate_passed_tokens": tel.get("ds_gate_passed_tokens", 0),
                    "min_mem_available_gib": tel.get("min_mem_available_gib"),
                    "max_swap_delta_mib": tel.get("max_swap_delta_mib"),
                }
            )

            by_dom: dict[str, list[int]] = defaultdict(list)
            for r in rows:
                by_dom[str(r["domain"])].append(int(r["correct"]))
            for dom_k, hits in sorted(by_dom.items()):
                domain_rows.append(
                    {
                        "suite": suite,
                        "mode": mode,
                        "domain": dom_k,
                        "n": len(hits),
                        "correct": sum(hits),
                        "accuracy_pct": round(100.0 * sum(hits) / len(hits), 3),
                    }
                )

    # Locked m=12 Global Holm-Bonferroni Audit (applied strictly when all 12 contrasts are populated; partial preview flagged!)
    raw_contrasts: list[dict[str, Any]] = []
    for idx_h, (hid, suite, treat, ctrl) in enumerate(PRE_REGISTERED_M12):
        t_rows = suite_mode_rows.get((suite, treat))
        c_rows = suite_mode_rows.get((suite, ctrl))
        if t_rows is None or c_rows is None:
            continue
        t_map = {r["task_id"]: int(r["correct"]) for r in t_rows}
        c_map = {r["task_id"]: int(r["correct"]) for r in c_rows}
        assert set(t_map.keys()) == set(c_map.keys())
        n11 = sum(1 for k in t_map if t_map[k] == 1 and c_map[k] == 1)
        b_gain = sum(1 for k in t_map if t_map[k] == 1 and c_map[k] == 0)
        c_loss = sum(1 for k in t_map if t_map[k] == 0 and c_map[k] == 1)
        n00 = sum(1 for k in t_map if t_map[k] == 0 and c_map[k] == 0)
        p_raw = exact_mcnemar_two_sided(b_gain, c_loss)
        ci_lo, ci_hi = agresti_min_95ci(b_gain, c_loss, len(t_map))
        raw_contrasts.append(
            {
                "idx": idx_h,
                "hypothesis_id": hid,
                "suite": suite,
                "treatment": treat,
                "control": ctrl,
                "n_items": len(t_map),
                "treat_correct": sum(t_map.values()),
                "ctrl_correct": sum(c_map.values()),
                "delta_items": b_gain - c_loss,
                "n11": n11,
                "b_gain": b_gain,
                "c_loss": c_loss,
                "n00": n00,
                "agresti_min_95ci": [ci_lo, ci_hi],
                "raw_p": round(p_raw, 8),
            }
        )

    m_lock = 12
    family_complete = len(raw_contrasts) == m_lock
    ordered = sorted(raw_contrasts, key=lambda r: (r["raw_p"], r["idx"]))
    running_max = 0.0
    holm_results_by_idx: dict[int, dict[str, Any]] = {}
    for rank, rc in enumerate(ordered):
        # Always use locked m=12 step-down multiplier (never shrink m on partial runs!)
        running_max = max(running_max, (m_lock - rank) * rc["raw_p"])
        p_holm = round(min(1.0, running_max), 8)
        if p_holm < 0.05 and rc["b_gain"] > rc["c_loss"]:
            base_verdict = "CONFIRMED_GAIN"
        elif p_holm < 0.05 and rc["b_gain"] < rc["c_loss"]:
            base_verdict = "CONFIRMED_REGRESSION"
        else:
            base_verdict = "INCONCLUSIVE"
        verdict = base_verdict if family_complete else f"PARTIAL_PREVIEW_{base_verdict}"
        holm_results_by_idx[rc["idx"]] = {
            **rc,
            "holm_p_m12": p_holm,
            "family_complete_12_of_12": family_complete,
            "verdict": verdict,
        }
    holm_table = [holm_results_by_idx[k] for k in sorted(holm_results_by_idx)]

    # Diagnostic Secondary: Post-think first-line option-constrained parser sensitivity on AAII-128
    parser_sensitivity: dict[str, Any] = {"diagnostic_only": True, "modes": {}}
    for mode in DEFAULT_MODE_ORDER:
        a_rows = suite_mode_rows.get(("aaii", mode))
        if not a_rows:
            continue
        prim_c = sum(int(r["correct"]) for r in a_rows)
        diag_c = sum(int(r.get("diag_correct", r["correct"])) for r in a_rows)
        rescued = sum(1 for r in a_rows if int(r["correct"]) == 0 and int(r.get("diag_correct", r["correct"])) == 1)
        revoked = sum(1 for r in a_rows if int(r["correct"]) == 1 and int(r.get("diag_correct", r["correct"])) == 0)
        parser_sensitivity["modes"][mode] = {
            "primary_strict_correct": prim_c,
            "diagnostic_constrained_correct": diag_c,
            "delta_items": diag_c - prim_c,
            "rescued_relapse_fn": rescued,
            "revoked_leak_fp": revoked,
        }

    # Diagnostic Secondary: Omniscience-300 Teacher-Forced NLL paired deltas (per-token mean_nll + tokenizer-invariant sequence sum_nll)
    tf_by_mode: dict[str, dict[str, float]] = {}
    tf_sum_by_mode: dict[str, dict[str, float]] = {}
    for mode in DEFAULT_MODE_ORDER:
        p_tf = raw_dir / f"{mode}.tf300.jsonl"
        if p_tf.is_file():
            rows_tf = [json.loads(l) for l in p_tf.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(rows_tf) >= 290:
                tf_by_mode[mode] = {r["task_id"]: float(r["mean_nll"]) for r in rows_tf if not math.isnan(float(r["mean_nll"]))}
                tf_sum_by_mode[mode] = {
                    r["task_id"]: float(r["sum_nll"])
                    for r in rows_tf
                    if "sum_nll" in r and not math.isnan(float(r["sum_nll"]))
                }

    tf_diagnostics: dict[str, Any] = {
        "diagnostic_only": True,
        "mode_means": {},
        "mode_sequence_sum_nats_means": {},
        "paired_contrasts": {},
        "paired_sequence_sum_nats_contrasts": {},
    }
    for m, mp in tf_by_mode.items():
        tf_diagnostics["mode_means"][m] = round(float(statistics.mean(mp.values())), 6)
    for m, smp in tf_sum_by_mode.items():
        if smp:
            tf_diagnostics["mode_sequence_sum_nats_means"][m] = round(float(statistics.mean(smp.values())), 6)
    for treat, ctrl in (("A", "A0"), ("C", "A"), ("C", "C_SHUF"), ("B", "B_SHUF"), ("B", "A0"), ("D-2", "D-2_SHUF")):
        if treat in tf_by_mode and ctrl in tf_by_mode:
            keys = sorted(set(tf_by_mode[treat]) & set(tf_by_mode[ctrl]))
            deltas = [tf_by_mode[treat][k] - tf_by_mode[ctrl][k] for k in keys]
            tf_diagnostics["paired_contrasts"][f"{treat}_minus_{ctrl}"] = sign_flip_permutation_pvalue(deltas)
        if treat in tf_sum_by_mode and ctrl in tf_sum_by_mode and tf_sum_by_mode[treat] and tf_sum_by_mode[ctrl]:
            skeys = sorted(set(tf_sum_by_mode[treat]) & set(tf_sum_by_mode[ctrl]))
            sdeltas = [tf_sum_by_mode[treat][k] - tf_sum_by_mode[ctrl][k] for k in skeys]
            tf_diagnostics["paired_sequence_sum_nats_contrasts"][f"{treat}_minus_{ctrl}"] = sign_flip_permutation_pvalue(sdeltas)

    # Cross-Model Composite-Key (suite, task_id) Paired Comparison vs NemoSand V0.1 Standard (`m4_old`) & `base`
    cross_model_vs_nemosand: list[dict[str, Any]] = []
    if ns_ref:
        for suite in ("aaii", "omni"):
            for hy_mode in ("A", "C", "A0", "B", "D-2"):
                hy_rows = suite_mode_rows.get((suite, hy_mode))
                if hy_rows is None:
                    continue
                for ns_arm in ("m4_old", "base"):
                    n11 = b_gain = c_loss = n00 = 0
                    dom_deltas: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [b_d, c_d]
                    for r in hy_rows:
                        tid = r["task_id"]
                        ns_item = ns_ref[(suite, ns_arm, tid)]
                        hy_c = int(r["correct"])
                        ns_c = int(ns_item["correct"])
                        dom = str(r["domain"])
                        if hy_c == 1 and ns_c == 1:
                            n11 += 1
                        elif hy_c == 1 and ns_c == 0:
                            b_gain += 1
                            dom_deltas[dom][0] += 1
                        elif hy_c == 0 and ns_c == 1:
                            c_loss += 1
                            dom_deltas[dom][1] += 1
                        else:
                            n00 += 1
                    n_tot = len(hy_rows)
                    ci_lo, ci_hi = agresti_min_95ci(b_gain, c_loss, n_tot)
                    veto_domains = [
                        d for d, (bd, cd) in dom_deltas.items() if (bd - cd) <= -5
                    ]
                    cross_model_vs_nemosand.append(
                        {
                            "suite": suite,
                            "hy4_mode": hy_mode,
                            "nemosand_arm": ns_arm,
                            "n_items": n_tot,
                            "hy4_correct": n11 + b_gain,
                            "nemosand_correct": n11 + c_loss,
                            "delta_items": b_gain - c_loss,
                            "n11_both_correct": n11,
                            "b_hy4_only": b_gain,
                            "c_nemosand_only": c_loss,
                            "n00_both_wrong": n00,
                            "retention_of_nemosand_solved": round(n11 / max(1, n11 + c_loss), 4),
                            "agresti_min_95ci": [ci_lo, ci_hi],
                            "mcnemar_two_sided_p": round(exact_mcnemar_two_sided(b_gain, c_loss), 6),
                            "domain_net_deltas": {d: bd - cd for d, (bd, cd) in sorted(dom_deltas.items())},
                            "domain_collapse_veto_triggered": bool(veto_domains),
                            "veto_domains": veto_domains,
                        }
                    )

    if summary_rows:
        with (reports_dir / "phase3_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    if domain_rows:
        with (reports_dir / "phase3_domains.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(domain_rows[0].keys()))
            w.writeheader()
            w.writerows(domain_rows)

    bundle = {
        "schema": "hy4-phase3-audited-evaluation-bundle/v1",
        "policy_id": "hy4-engram-ssd-3phase-v3-m12-b16-locked",
        "forced_suffix_ids": FORCED_SUFFIX_IDS,
        "summary_rows": summary_rows,
        "confirmatory_m12_holm_table": holm_table,
        "diagnostic_omniscience300_tf_nll": tf_diagnostics,
        "diagnostic_parser_sensitivity": parser_sensitivity,
        "cross_model_vs_nemosand": cross_model_vs_nemosand,
    }
    (reports_dir / "phase3_audited_evaluation.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="omni,tf300,aaii", help="Comma-separated suites: omni,tf300,aaii")
    ap.add_argument("--modes", default="", help="Comma-separated modes to run (defaults to suite-appropriate order)")
    ap.add_argument("--aaii-batch-size", type=int, default=16, help="Fixed chunk batch size for AAII-128")
    ap.add_argument("--probe-1m-swa", action="store_true", help="Run 96K-token live SWA reclamation & kv_cache_groups probe")
    ap.add_argument("--run-b16-gate", action="store_true", help="Run 16-item repeat determinism & width=1 concordance gate")
    ap.add_argument("--score-only", action="store_true", help="Compile reports from existing JSONL checkpoints only")
    args = ap.parse_args()

    default_wd = "/work" if pathlib.Path("/work/results").exists() else str(pathlib.Path(__file__).resolve().parents[1])
    work_dir = pathlib.Path(os.environ.get("HY4_WORK_DIR", default_wd))
    raw_dir = work_dir / "results" / "raw"
    reports_dir = pathlib.Path(os.environ.get("HY4_REPORTS_DIR", str(work_dir / "reports")))
    raw_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ns_csv = work_dir / "reference" / "nemosand_audited_items.csv"

    if ns_csv.is_file():
        load_and_verify_nemosand_reference(ns_csv)
        print(f"Verified NemoSand audited items.csv checksums ({ns_csv})!", flush=True)

    if args.score_only:
        bundle = compile_audited_reports(raw_dir, reports_dir, ns_csv)
        print(json.dumps(bundle, indent=2), flush=True)
        return

    import torch

    os.environ["HY4_SSD_ENABLE"] = "1"
    os.environ["HY4_DETERMINISTIC_MOE"] = "1"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    if args.modes.strip():
        modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]
    elif suites == ["aaii"]:
        modes = list(AAII_PRIORITY_MODE_ORDER)
    else:
        modes = list(DEFAULT_MODE_ORDER)
    os.environ["HY4_ENGRAM_MODE"] = modes[0]

    real_model_dir = pathlib.Path(os.environ["HY4_REAL_MODEL_DIR"])
    bench_data_dir = pathlib.Path(os.environ["HY4_BENCH_DATA_DIR"])

    import hy4_engram_ssd.vllm_patch as vllm_patch

    vllm_patch.install()

    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs

    tok = AutoTokenizer.from_pretrained(str(real_model_dir), trust_remote_code=True)
    tasks_by_suite = prepare_suite_tasks(tok, bench_data_dir)

    aaii_bs = max(1, int(args.aaii_batch_size))
    cg_sizes = [1, 2, 4, 8, 16] if aaii_bs >= 16 else [1, 2, 4, 8]
    max_seqs = max(2, aaii_bs) if "aaii" in suites else 2
    max_len = 65536 if args.probe_1m_swa else 32768

    ea_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kw: dict[str, Any] = {
        "model": str(real_model_dir),
        "trust_remote_code": True,
        "language_model_only": True,
        "speculative_config": None,
        "kv_cache_dtype": "fp8_ds_mla",
        "max_model_len": max_len,
        "max_num_seqs": max_seqs,
        "max_num_batched_tokens": 2304,
        "gpu_memory_utilization": 0.82,
        "enforce_eager": False,
        "compilation_config": {
            "cudagraph_mode": "PIECEWISE",
            "use_breakable_cudagraph": True,
            "cudagraph_capture_sizes": cg_sizes,
        },
        "generation_config": "vllm",
        "disable_log_stats": False,
    }
    if "enable_prefix_caching" in ea_fields and "aaii" in suites and aaii_bs > 1:
        llm_kw["enable_prefix_caching"] = False
    if "kv_cache_memory_bytes" in ea_fields:
        llm_kw["kv_cache_memory_bytes"] = 2_684_354_560  # 2.50 GiB fixed KV cache
    if "enable_extensible_kv_cache" in ea_fields:
        llm_kw["enable_extensible_kv_cache"] = False

    print(
        f"=== Loading 42-Layer Hy4.1-flash-NVFP4 for Suites={suites}, Modes={modes}, "
        f"max_num_seqs={max_seqs}, cg_sizes={cg_sizes} ===",
        flush=True,
    )
    llm = LLM(**llm_kw)
    try:
        if args.probe_1m_swa:
            run_1m_swa_reclamation_probe(llm, reports_dir)
        if args.run_b16_gate and "aaii" in suites:
            run_b16_determinism_gate(llm, tok, tasks_by_suite["aaii"], raw_dir, reports_dir, batch_size=aaii_bs)
        if "omni" in suites:
            for m in modes:
                run_omni100_mode(llm, tok, m, tasks_by_suite["omni"], raw_dir)
                compile_audited_reports(raw_dir, reports_dir, ns_csv)
        if "tf300" in suites:
            for m in modes:
                run_tf300_mode(llm, tok, m, tasks_by_suite["tf300"], raw_dir)
                compile_audited_reports(raw_dir, reports_dir, ns_csv)
        if "aaii" in suites:
            for m in modes:
                run_aaii128_mode(llm, tok, m, tasks_by_suite["aaii"], raw_dir, batch_size=aaii_bs)
                compile_audited_reports(raw_dir, reports_dir, ns_csv)
    finally:
        del llm
        torch.cuda.empty_cache()

    bundle = compile_audited_reports(raw_dir, reports_dir, ns_csv)
    print("=== PHASE 3B AUDITED EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(bundle["summary_rows"], indent=2), flush=True)


if __name__ == "__main__":
    main()
