"""Offline deterministic unit tests for RFC-3629 UTF-8 causal bridge, D-2 saturation-credit alternation,
SplitMix64 bucket permutation, Williams 6x6 carryover balance, and locked m=12 Holm-Bonferroni audit.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from hy4_engram_ssd.utf8_bridge import (
    HY4_PAD_TOKEN_ID,
    CausalRequestBridgeState,
    compute_ds_engram_row_ids,
    extract_valid_utf8_suffix,
    is_complete_utf8_end,
    shuffle_in_bucket,
)
import phase3_audited_eval as eval_mod
from phase3_williams_io_bench import WILLIAMS_MODES, build_williams_6x6


def test_rfc3629_utf8_suffix_extraction_and_mid_window_orphan_rejection() -> None:
    full_ja = "東京タワー".encode("utf-8")
    suf, ok = extract_valid_utf8_suffix(full_ja)
    assert ok is True and suf == full_ja

    # Incomplete trailing 3-byte kanji must fail closed so U+FFFD (ID 4341) is never synthesized
    inc_ja = full_ja[:-1]
    suf_inc, ok_inc = extract_valid_utf8_suffix(inc_ja)
    assert ok_inc is False and suf_inc == b""
    assert is_complete_utf8_end(inc_ja) is False

    # Orphan leading continuation byte followed by valid UTF-8 must extract ONLY the contiguous valid suffix
    with_leading_orphan = b"\x80\xbf" + "漢字A".encode("utf-8")
    suf_clean, ok_clean = extract_valid_utf8_suffix(with_leading_orphan)
    assert ok_clean is True and suf_clean == "漢字A".encode("utf-8")

    # Overlong 2-byte ASCII (0xC0 0xAF) and UTF-16 surrogate (0xED 0xA0 0x80) must be rejected as boundaries
    overlong_prefix = b"\xc0\xafOK"
    suf_ov, ok_ov = extract_valid_utf8_suffix(overlong_prefix)
    assert ok_ov is True and suf_ov == b"OK"

    surrogate_end = b"OK\xed\xa0\x80"
    suf_sur, ok_sur = extract_valid_utf8_suffix(surrogate_end)
    assert ok_sur is False and suf_sur == b""


def test_splitmix64_shuffle_in_bucket_bounds_and_determinism() -> None:
    offset = 10_000_000
    prime = 2_473_171
    seen = set()
    for r in range(offset, offset + 256):
        s1 = shuffle_in_bucket(r, offset, prime, seed=1337, slot=0, col=3)
        s2 = shuffle_in_bucket(r, offset, prime, seed=1337, slot=0, col=3)
        s_diff = shuffle_in_bucket(r, offset, prime, seed=42, slot=0, col=3)
        assert s1 == s2
        assert offset <= s1 < offset + prime
        assert offset <= s_diff < offset + prime
        seen.add(s1)
    assert len(seen) >= 250


def test_compute_ds_engram_row_ids_control_and_dead_invariants() -> None:
    tmap = [0, 11, 22, 33, -1, 55]
    mult = [3, 5, 7, 11]
    offs = [i * 1000 for i in range(24)]
    primes = [997] * 24

    # Dead current token -> all -1
    assert compute_ds_engram_row_ids(
        [1, 2, 4],
        token_map=tmap,
        pad_mapped=0,
        multipliers=mult,
        head_offsets=offs,
        head_primes=primes,
    ) == [-1] * 24

    # Valid sequence -> deterministic in-bucket IDs; shuffled differs
    true_r = compute_ds_engram_row_ids(
        [1, 2, 3, 5],
        token_map=tmap,
        pad_mapped=0,
        multipliers=mult,
        head_offsets=offs,
        head_primes=primes,
        shuffled=False,
    )
    shuf_r = compute_ds_engram_row_ids(
        [1, 2, 3, 5],
        token_map=tmap,
        pad_mapped=0,
        multipliers=mult,
        head_offsets=offs,
        head_primes=primes,
        shuffled=True,
        shuffle_seed=1337,
    )
    assert all(offs[c] <= true_r[c] < offs[c] + primes[c] for c in range(24))
    assert all(offs[c] <= shuf_r[c] < offs[c] + primes[c] for c in range(24))
    assert true_r != shuf_r


def test_d2_saturation_credit_alternation_and_swa_rollback() -> None:
    # Token 10 = first 2 bytes of 'あ' (\xe3\x81), Token 11 = last byte (\x82), Token 20 = 'A', Token 120029 = <think:opensource>
    pieces = {10: b"\xe3\x81", 11: b"\x82", 20: b"A", 21: b"B", 120029: b""}
    decode_piece = lambda tid: pieces.get(tid, b"")
    is_control = lambda tid: tid >= 120000 or tid == HY4_PAD_TOKEN_ID
    donor_enc = lambda raw: [len(raw), raw[-1]]

    seq = [120029, 10, 11, 20, 21]
    st_full = CausalRequestBridgeState(req_id="r1", generation_id=1, prompt_token_ids=seq)
    out_full = [
        st_full.step_at_position(
            p,
            t,
            decode_piece=decode_piece,
            is_control=is_control,
            donor_encode_utf8=donor_enc,
            need_donor_in_all_positions=False,
        )
        for p, t in enumerate(seq)
    ]
    # Pos 0: <think:opensource> -> control: hy=1, ds=0, dead=True
    assert out_full[0][:3] == (1, 0, True)
    # Pos 1: incomplete UTF-8 \xe3\x81 -> withheld, falls back to Hy4 (hy=1, ds=0, dead=True), hy_lead=1
    assert out_full[1][:3] == (1, 0, True)
    assert st_full.incomplete_utf8_withheld == 1
    # Pos 2: completes 'あ' -> hy_lead==1 triggers DS immediately (hy=0, ds=1, dead=False)
    assert out_full[2][:3] == (0, 1, False)
    # Pos 3 & 4: normal ASCII tokens alternate Hy4 (skips donor FFI -> dead=True) -> DS (runs donor FFI -> dead=False)
    assert out_full[3][:3] == (1, 0, True)
    assert out_full[4][:3] == (0, 1, False)

    # Simulate SWA rollback / preemption back to pos=2 and verify exact bit-identical replay
    replay_2 = st_full.step_at_position(
        2,
        seq[2],
        decode_piece=decode_piece,
        is_control=is_control,
        donor_encode_utf8=donor_enc,
        need_donor_in_all_positions=False,
    )
    assert replay_2 == out_full[2]

    # Simulate prefix-cache fast-forward starting cold at pos=4
    st_skip = CausalRequestBridgeState(req_id="r2", generation_id=1, prompt_token_ids=seq)
    ff_4 = st_skip.step_at_position(
        4,
        seq[4],
        decode_piece=decode_piece,
        is_control=is_control,
        donor_encode_utf8=donor_enc,
        need_donor_in_all_positions=False,
    )
    assert ff_4 == out_full[4]


def test_final_option_line_after_explanation() -> None:
    extract = eval_mod.extract_mcq_letter_5tier
    assert extract("説明文です。\nB", "ABCD") == "B"
    assert extract("候補（C）を除外。\r\n\r\n Ｂ \r\n", "ABCD") == "B"
    assert extract("The calculation gives 0.85.\n\nD", "ABCD") == "D"
    assert extract("Reasoning.\nE", "ABCD") == ""
    assert extract("Reasoning.\nB\nStill unsure.", "ABCD") == ""
    assert extract("Reasoning.\nA\nB", "ABCD") == ""
    assert extract("Reasoning.\nB or C", "ABCD") == ""
    assert extract(r"\boxed{A}" + "\nB", "ABCD") == "A"

    doc = {"bench": "mmlu_prox_ja", "answer": "B"}
    grade = eval_mod.grade_item_diagnostic_constrained
    reply = "</think:opensource>説明中の（C）を除外。\n\nB<｜hy_end:opensource｜>"
    assert grade("aaii", doc, reply, forced=False) == "correct"
    assert grade("aaii", doc, "説明文です。\nB", forced=False) == "incorrect"
    assert grade("aaii", doc, "</think>Final Answer: B\nChecking again.\nC", forced=True) == "correct"
    assert grade("aaii", doc, "</think>説明文です。\nJ", forced=False) == "incorrect"


def test_fail_closed_cot_grading_and_locked_m12_contract() -> None:
    # Unclosed CoT MUST score incorrect under require_think_close=True even if option letter appears in CoT
    unclosed = "<think:opensource>Maybe the answer is C, let me double check..."
    assert eval_mod.extract_mcq_letter(unclosed, "ABCD", require_think_close=True) == ""
    assert (
        eval_mod.grade_selective_factual_answer(unclosed, "Bern", require_think_close=True)["strict_verdict"]
        == "incorrect"
    )

    closed = "<think:opensource>Reasoning...</think:opensource>\nFinal Answer: C"
    assert eval_mod.extract_mcq_letter(closed, "ABCD", require_think_close=True) == "C"

    # Verify locked evaluation_policy.json matches FORCED_SUFFIX_IDS and m=12 hypotheses
    pol = json.loads((ROOT / "contracts" / "evaluation_policy.json").read_text(encoding="utf-8"))
    assert pol["policy_id"] == "hy4-engram-ssd-3phase-v3-m12-b16-locked"
    params = pol["statistics"]["params"]
    assert params["family_size_m"] == 12
    assert params["aaii_batch_size"] == 16
    assert params["aaii_enable_prefix_caching"] is False
    assert params["forced_suffix_ids"] == eval_mod.FORCED_SUFFIX_IDS == [120030, 198, 16435, 6144, 25]
    assert len(params["atomic_hypothesis_family_m12"]) == len(eval_mod.PRE_REGISTERED_M12) == 12

    # Diagnostic constrained parser rescues forced post-answer CoT relapse ("I" overwrite on 4-choice GPQA)
    gpqa_doc = {
        "bench": "gpqa_diamond",
        "question": "Which statement holds?\nA. First\nB. Second\nC. Third\nD. Fourth",
        "answer": "C",
    }
    relapse_txt = "<think:opensource>work</think:opensource>\nFinal Answer: C\n\nNeed ensure final option. Let's verify I checked A."
    assert eval_mod.infer_mcq_valid_letters(gpqa_doc["question"], "gpqa_diamond") == "ABCD"
    assert eval_mod.grade_item_diagnostic_constrained("aaii", gpqa_doc, relapse_txt, forced=True) == "correct"

    # Double </think:opensource> preserves first non-empty answer in diagnostic constrained parser
    omni_doc = {"bench": "aa_omniscience", "question": "Flag?", "answer": "/p"}
    dbl_think = "<think:opensource>work</think:opensource>\nFinal Answer: /p\n</think:opensource>ABSTAIN\n\nI need answer"
    assert eval_mod.grade_item_diagnostic_constrained("aaii", omni_doc, dbl_think, forced=True) == "correct"

    # 5-Tier anti-hijack MCQ extractor edge cases
    assert eval_mod.extract_mcq_letter_5tier("The correct answer is B. Note that I verified this.", "ABCD") == "B"
    assert eval_mod.extract_mcq_letter_5tier("B. Vitamin A", "ABCD") == "B"
    assert eval_mod.extract_mcq_letter_5tier("Therefore, \\boxed{D} is right, unlike A.", "ABCD") == "D"
    assert eval_mod.extract_mcq_letter_5tier("正解はCです。（DNAの複製による）", "ABCD") == "C"
    assert eval_mod.extract_mcq_letter_5tier("Based on the text, cannot determine.", "ABCD") == ""

    # Exact two-sided McNemar symmetry, boundary checks, and Agresti-Min [-1, 1] clamping
    assert eval_mod.exact_mcnemar_two_sided(0, 0) == 1.0
    assert eval_mod.exact_mcnemar_two_sided(4, 4) == 1.0
    assert eval_mod.exact_mcnemar_two_sided(5, 0) == 0.0625
    assert eval_mod.exact_mcnemar_two_sided(6, 0) == 0.03125
    lo_ext, hi_ext = eval_mod.agresti_min_95ci(32, 0, 32)
    assert -1.0 <= lo_ext <= hi_ext <= 1.0


def test_williams_6x6_latin_square_and_carryover_balance() -> None:
    mat = build_williams_6x6()
    assert len(mat) == 6 and all(len(row) == 6 for row in mat)
    pairs = [(mat[r][c], mat[r][c + 1]) for r in range(6) for c in range(5)]
    assert len(pairs) == 30 and len(set(pairs)) == 30
    assert {u for u, _ in pairs} == set(WILLIAMS_MODES)
