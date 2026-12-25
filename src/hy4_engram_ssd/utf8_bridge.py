"""Audited causal cross-tokenizer UTF-8 suffix bridge and Mode D-2 saturation-credit alternation.

Incorporates all fixes from NemoSand 8daeed4 and multi-tokenizer boundary audits:
  1. Contiguous RFC-3629 valid UTF-8 suffix extraction (`extract_valid_utf8_suffix`) — rejects not only
     incomplete trailing bytes, but also mid-window orphan/overlong/surrogate bytes so `llama_tokenize`
     never synthesizes replacement token `U+FFFD` (`ID 4341`).
  2. All Hy4.1 `added_tokens` (`tid >= 120000`, including `<think:opensource>` 120029 and
     `</think:opensource>` 120030 which have `"special": false` in `tokenizer.json`!) act as donor
     control boundaries (`ds_dead=True`), while non-pad control tokens keep `hy_sel=1` in Mode D-2.
  3. Saturation-credit Mode D-2 alternation (`hy_lead` in `{0, 1}`): incomplete mid-UTF-8 byte tokens
     always fall back to native Hy4 (`hy_sel=1, ds_sel=0`, zero odd-step Engram blackout) and accumulate
     `hy_lead = 1` so DS fires immediately when the multi-byte character completes; normal tokens alternate
     1:1 (`0 -> 1 -> 0 -> 1`), skipping donor FFI calls on `ds_sel=0` steps in Mode D-2.
  4. Absolute-position checkpoint synchronization (`step_at_position(pos, token_id, history_ids)`) —
     immune to vLLM Prefix Caching (`pos > cursor`), SWA bounded replay / Preemption (`pos < cursor`),
     and 2-stage budget-forced continuation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

DEAD_TOKEN = -1
MASK64 = 0xFFFFFFFFFFFFFFFF
HY4_PAD_TOKEN_ID = 120002


def _utf8_seq_len_and_valid(buf: bytes, start: int, end: int) -> bool:
    """Return True iff `buf[start:end]` is a single strictly valid RFC-3629 UTF-8 scalar value."""
    length = end - start
    b0 = buf[start]
    if length == 1:
        return b0 < 0x80
    if length == 2:
        if not (0xC2 <= b0 <= 0xDF):
            return False
        return 0x80 <= buf[start + 1] <= 0xBF
    if length == 3:
        b1, b2 = buf[start + 1], buf[start + 2]
        if not (0x80 <= b2 <= 0xBF):
            return False
        if b0 == 0xE0:
            return 0xA0 <= b1 <= 0xBF
        if 0xE1 <= b0 <= 0xEC or 0xEE <= b0 <= 0xEF:
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xED:
            return 0x80 <= b1 <= 0x9F  # Exclude UTF-16 surrogates U+D800..U+DFFF
        return False
    if length == 4:
        b1, b2, b3 = buf[start + 1], buf[start + 2], buf[start + 3]
        if not (0x80 <= b2 <= 0xBF and 0x80 <= b3 <= 0xBF):
            return False
        if b0 == 0xF0:
            return 0x90 <= b1 <= 0xBF
        if 0xF1 <= b0 <= 0xF3:
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xF4:
            return 0x80 <= b1 <= 0x8F  # Max U+10FFFF
        return False
    return False


def extract_valid_utf8_suffix(raw: bytes) -> tuple[bytes, bool]:
    """Scan backward from the end of `raw` to extract the longest contiguous RFC-3629 valid UTF-8 suffix.

    Returns:
        `(valid_suffix, ends_on_complete_utf8)`
        If `raw` is empty or ends on an incomplete/invalid UTF-8 sequence, returns `(b"", False)`.
    """
    n = len(raw)
    if n == 0:
        return b"", False

    end = n
    valid_start = n
    while end > 0:
        i = end - 1
        cont = 0
        while i > 0 and cont < 3 and (raw[i] & 0xC0) == 0x80:
            i -= 1
            cont += 1
        if (raw[i] & 0xC0) == 0x80:
            # 4+ orphan continuation bytes or leading orphan continuation byte
            break
        b0 = raw[i]
        exp_len = 1 if b0 < 0x80 else (2 if 0xC2 <= b0 <= 0xDF else (3 if 0xE0 <= b0 <= 0xEF else (4 if 0xF0 <= b0 <= 0xF4 else 0)))
        if exp_len == 0 or (end - i) != exp_len or not _utf8_seq_len_and_valid(raw, i, end):
            break
        valid_start = i
        end = i

    if valid_start == n:
        return b"", False
    return raw[valid_start:], True


def is_complete_utf8_end(raw: bytes) -> bool:
    """Return True iff `raw` ends on a complete valid RFC-3629 UTF-8 codepoint."""
    _, ok = extract_valid_utf8_suffix(raw)
    return ok


def shuffle_in_bucket(
    row_id: int,
    offset: int,
    prime: int,
    seed: int = 1337,
    slot: int = 0,
    col: int = 0,
) -> int:
    if prime <= 0:
        raise ValueError("prime bucket size must be positive")
    r = (row_id - offset) & MASK64
    salt = ((seed & MASK64) * 64 + slot * 24 + col + 1) & MASK64
    x = (r + (0x9E3779B97F4A7C15 * salt)) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    x = (x ^ (x >> 31)) & MASK64
    return int(offset + (x % prime))


def compute_ds_engram_row_ids(
    donor_token_ids: Sequence[int],
    *,
    token_map: Sequence[int],
    pad_mapped: int,
    multipliers: Sequence[int],
    head_offsets: Sequence[int],
    head_primes: Sequence[int],
    ngram_size: int = 4,
    heads_per_ngram: int = 8,
    dead_current: bool = False,
    shuffled: bool = False,
    shuffle_seed: int = 1337,
    slot: int = 0,
) -> list[int]:
    """Audited DeepSeek-V4.1 rolling 24-head 4-gram hash; returns all -1 when current token is dead."""
    n_cols = (ngram_size - 1) * heads_per_ngram
    if dead_current or len(donor_token_ids) == 0:
        return [-1] * n_cols

    def canonical_id(tid: int) -> int:
        if tid < 0 or tid >= len(token_map):
            return DEAD_TOKEN
        return int(token_map[tid])

    n_ds = len(donor_token_ids)
    c0 = canonical_id(donor_token_ids[n_ds - 1])
    if c0 == DEAD_TOKEN:
        return [-1] * n_cols

    toks = [0] * ngram_size
    toks[0] = c0
    blocked = False
    for shift in range(1, ngram_size):
        idx = n_ds - 1 - shift
        c = DEAD_TOKEN if idx < 0 else canonical_id(donor_token_ids[idx])
        blocked = blocked or (c == DEAD_TOKEN)
        toks[shift] = pad_mapped if blocked else c

    out_rows = [0] * n_cols
    rolling = (toks[0] * (multipliers[0] & MASK64)) & MASK64
    for order in range(1, ngram_size):
        term = (toks[order] * (multipliers[order] & MASK64)) & MASK64
        rolling = (rolling ^ term) & MASK64
        for h in range(heads_per_ngram):
            col = (order - 1) * heads_per_ngram + h
            prime = int(head_primes[col])
            offset = int(head_offsets[col])
            rid = int((rolling % prime) + offset)
            if shuffled:
                rid = shuffle_in_bucket(rid, offset, prime, seed=shuffle_seed, slot=slot, col=col)
            out_rows[col] = rid
    return out_rows


@dataclass
class CausalRequestBridgeState:
    """Absolute-position-synchronized per-request causal bridge state."""

    req_id: str
    generation_id: int
    window_tokens: int = 24
    max_debt: int = 1
    prompt_token_ids: list[int] = field(default_factory=list)
    token_history: list[int] = field(default_factory=list)
    hy_lead_before: list[int] = field(default_factory=list)
    last_ctrl_before: list[int] = field(default_factory=list)
    cursor: int = 0
    hy_lead: int = 0
    last_ctrl_pos: int = -1
    incomplete_utf8_withheld: int = 0

    def _window_bytes_at(self, pos: int, decode_piece: Callable[[int], bytes]) -> bytes:
        start = max(self.last_ctrl_pos + 1, pos - self.window_tokens + 1, 0)
        if start > pos:
            return b""
        return b"".join(decode_piece(self.token_history[k]) for k in range(start, pos + 1))

    def _advance_one(
        self,
        pos: int,
        token_id: int,
        *,
        decode_piece: Callable[[int], bytes],
        is_control: Callable[[int], bool],
        donor_encode_utf8: Callable[[bytes], Sequence[int]] | None,
        need_donor_tokens: bool,
        use_char_completion_parity: bool,
    ) -> tuple[int, int, bool, list[int]]:
        """Advance `cursor` from `pos` to `pos + 1` and return `(hy_sel, ds_sel, ds_dead, donor_ids)`."""
        if len(self.token_history) == pos:
            self.token_history.append(token_id)
            self.hy_lead_before.append(self.hy_lead)
            self.last_ctrl_before.append(self.last_ctrl_pos)
        else:
            self.token_history[pos] = token_id
            self.hy_lead_before[pos] = self.hy_lead
            self.last_ctrl_before[pos] = self.last_ctrl_pos
        self.cursor = pos + 1

        if token_id == HY4_PAD_TOKEN_ID or token_id < 0:
            self.last_ctrl_pos = pos
            return 0, 0, True, []

        if is_control(token_id):
            # Reset donor text window; preserve native Hy4 Engram on non-pad special tokens (<think:opensource>, etc.)
            self.last_ctrl_pos = pos
            return 1, 0, True, []

        raw = self._window_bytes_at(pos, decode_piece)
        valid_suffix, complete = extract_valid_utf8_suffix(raw)
        if not complete:
            self.incomplete_utf8_withheld += 1
            if use_char_completion_parity:
                self.hy_lead = min(self.max_debt, self.hy_lead + 1)
                return 1, 0, True, []
            hy_sel = 1 if (pos % 2 == 0) else 0
            return hy_sel, 1 - hy_sel, True, []

        if use_char_completion_parity:
            d2_wants_ds = self.hy_lead > 0
        else:
            d2_wants_ds = (pos % 2) == 1

        donor_ids: list[int] = []
        if need_donor_tokens and donor_encode_utf8 is not None:
            donor_ids = list(donor_encode_utf8(valid_suffix))
            if len(donor_ids) > 4:
                donor_ids = donor_ids[-4:]

        if d2_wants_ds:
            if need_donor_tokens and len(donor_ids) == 0:
                # Donor encoded empty -> fall back cleanly to native Hy4 without blackout
                return 1, 0, True, []
            if use_char_completion_parity:
                self.hy_lead -= 1
            return 0, 1, (len(donor_ids) == 0), donor_ids

        if use_char_completion_parity:
            self.hy_lead = 1
        return 1, 0, (len(donor_ids) == 0), donor_ids

    def step_at_position(
        self,
        pos: int,
        token_id: int,
        *,
        decode_piece: Callable[[int], bytes],
        is_control: Callable[[int], bool],
        donor_encode_utf8: Callable[[bytes], Sequence[int]],
        need_donor_in_all_positions: bool = True,
        use_char_completion_parity: bool = True,
        fallback_history_ids: Sequence[int] | None = None,
    ) -> tuple[int, int, bool, list[int]]:
        """Synchronize to exact 0-based sequence position `pos` and evaluate `token_id`."""
        if pos < self.cursor:
            # O(1) rollback on Preemption / SWA bounded replay / speculative draft rejection!
            if 0 <= pos < len(self.hy_lead_before):
                self.hy_lead = self.hy_lead_before[pos]
                self.last_ctrl_pos = self.last_ctrl_before[pos]
                self.cursor = pos
            else:
                self.hy_lead = 0
                self.last_ctrl_pos = -1
                self.cursor = 0
                self.token_history.clear()
                self.hy_lead_before.clear()
                self.last_ctrl_before.clear()

        if pos > self.cursor:
            # Fast-forward skipped Prefix-Cache tokens without FFI calls!
            src_hist = fallback_history_ids if fallback_history_ids is not None else self.prompt_token_ids
            for skip_p in range(self.cursor, pos):
                skip_tid = int(src_hist[skip_p]) if skip_p < len(src_hist) else HY4_PAD_TOKEN_ID
                self._advance_one(
                    skip_p,
                    skip_tid,
                    decode_piece=decode_piece,
                    is_control=is_control,
                    donor_encode_utf8=None,
                    need_donor_tokens=False,
                    use_char_completion_parity=use_char_completion_parity,
                )

        # Evaluate target position `pos`; in D-2 (`need_donor_in_all_positions=False`),
        # we only need donor FFI tokenization when `hy_lead > 0` (50% FFI cost reduction!).
        wants_ds_now = (self.hy_lead > 0) if use_char_completion_parity else ((pos % 2) == 1)
        need_donor = need_donor_in_all_positions or wants_ds_now
        return self._advance_one(
            pos,
            token_id,
            decode_piece=decode_piece,
            is_control=is_control,
            donor_encode_utf8=donor_encode_utf8,
            need_donor_tokens=need_donor,
            use_char_completion_parity=use_char_completion_parity,
        )

    def step_token(
        self,
        token_id: int,
        *,
        decode_piece: Callable[[int], bytes],
        is_control: Callable[[int], bool],
        donor_encode_utf8: Callable[[bytes], Sequence[int]],
        use_char_completion_parity: bool = True,
    ) -> tuple[int, int, bool, list[int]]:
        """Sequential helper advancing at `pos = self.cursor`."""
        return self.step_at_position(
            self.cursor,
            token_id,
            decode_piece=decode_piece,
            is_control=is_control,
            donor_encode_utf8=donor_encode_utf8,
            need_donor_in_all_positions=True,
            use_char_completion_parity=use_char_completion_parity,
        )
