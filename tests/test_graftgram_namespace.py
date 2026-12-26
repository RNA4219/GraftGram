"""Public namespace and version smoke tests for GraftGram."""

from __future__ import annotations

import json
import graftgram
from graftgram.cli import main as cli_main


def test_graftgram_public_exports(capsys) -> None:
    assert graftgram.__version__ == "1.1.0"
    assert graftgram.is_complete_utf8_end(b"GraftGram")
    assert not graftgram.is_complete_utf8_end("接ぎ木".encode("utf-8")[:-1])
    shuffled_a = graftgram.shuffle_in_bucket(1_000_123, 1_000_000, 1_000_003, seed=42)
    shuffled_b = graftgram.shuffle_in_bucket(1_000_123, 1_000_000, 1_000_003, seed=42)
    assert 1_000_000 <= shuffled_a < 2_000_003
    assert shuffled_a == shuffled_b
    assert shuffled_a != 1_000_123

    assert cli_main(["utf8-bridge", "--text", "接ぎ木", "--truncate-bytes", "1"]) == 0
    out_br = json.loads(capsys.readouterr().out)
    assert out_br["donor_withheld"] is True
    assert out_br["valid_utf8_suffix"] == ""

    assert cli_main(["utf8-bridge", "--text", "接ぎ木"]) == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["donor_withheld"] is False
    assert out_ok["valid_utf8_suffix"] == "接ぎ木"

    assert cli_main(["audit-results"]) == 0
    out_au = json.loads(capsys.readouterr().out)
    assert out_au["family_complete_12_of_12"] is True
    assert out_au["mode_A_aaii_correct"] == 73
    assert out_au["mode_A0_aaii_correct"] == 66
    assert out_au["max_swap_delta_mib"] == 0.0
