"""Offline deterministic unit tests for GraftGram Phase 4 2-slot DS1214 metadata,
unified per-layer Engram provider matrix, recovery ratio math, and preregistration contract.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hy4_engram_ssd.utf8_bridge import compute_ds_engram_row_ids, shuffle_in_bucket


def test_ds1214_two_slot_metadata_physical_bounds_and_distinct_hashes() -> None:
    pytest.importorskip("torch")
    from hy4_engram_ssd.ds_adapter import DS1214HashMetadata

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        tmap = np.arange(128, dtype=np.int32)
        tmap_path = tdir / "token_map.bin"
        tmap.tofile(str(tmap_path))

        prms0 = [16_000_057 + i * 2 for i in range(24)]
        prms1 = [16_000_477 + i * 2 for i in range(24)]
        offs0 = [sum(prms0[:i]) for i in range(24)]
        slot0_total = sum(prms0)
        offs1 = [slot0_total + sum(prms1[:i]) for i in range(24)]
        meta_obj = {
            "engram_pad_mapped_id": 2,
            "ple_layers": [1, 14],
            "layer_multipliers_u64": [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ],
            "head_offsets": offs0 + offs1,
            "head_vocab_sizes": prms0 + prms1,
        }
        meta_path = tdir / "meta.json"
        meta_path.write_text(json.dumps(meta_obj), encoding="utf-8")

        meta = DS1214HashMetadata.load(meta_path, tmap_path)
        assert meta.num_slots == 2
        assert len(meta.all_head_offsets or []) == 48
        assert len(meta.all_head_primes or []) == 48
        b0 = meta.slot_bounds(0)
        b1 = meta.slot_bounds(1)
        assert b0 == (0, slot0_total)
        assert b1 == (slot0_total, slot0_total + sum(prms1))

        r0 = meta.row_ids_from_donor_tokens([10, 20, 30, 40], dead=False, slot=0)
        r1 = meta.row_ids_from_donor_tokens([10, 20, 30, 40], dead=False, slot=1)
        assert len(r0) == 24 and len(r1) == 24
        assert r0 != r1
        assert all(offs0[c] <= r0[c] < offs0[c] + prms0[c] for c in range(24))
        assert all(offs1[c] <= r1[c] < offs1[c] + prms1[c] for c in range(24))

        # Slot-salted SplitMix64 shuffle preserves each slot's exact prime bucket boundaries
        for c in range(24):
            s0 = shuffle_in_bucket(r0[c], offs0[c], prms0[c], seed=1337, slot=0, col=c)
            s1 = shuffle_in_bucket(r1[c], offs1[c], prms1[c], seed=1337, slot=1, col=c)
            assert offs0[c] <= s0 < offs0[c] + prms0[c]
            assert offs1[c] <= s1 < offs1[c] + prms1[c]


def test_phase4_provider_mode_matrix_completeness() -> None:
    pytest.importorskip("torch")
    from hy4_engram_ssd.vllm_patch import (
        MODE_SPECS,
        PROV_DISABLED,
        PROV_DS1,
        PROV_DS14,
        PROV_NATIVE,
        VALID_ENGRAM_MODES,
        _prov_ds_slot,
        _prov_has_ds,
        _prov_has_hy,
        _prov_is_shuf,
    )

    required_modes = {
        "A0", "A1", "A4", "B1", "B1_SHUF",
        "L1", "L11", "L21", "L31",
        "R1", "R11", "R21", "R31",
        "R1_SHUF", "R11_SHUF", "R21_SHUF", "R31_SHUF",
        "F1", "F2", "F3", "F4", "F5",
        "F1_SHUF", "F2_SHUF", "F3_SHUF",
        "F1_SHARED", "F4_SHARED", "F4_SHARED_SHUF",
        "B2_NATIVE", "B2_NATIVE_SHUF", "B2_ALIGNED", "B2_ALIGNED_SHUF",
        "C4", "C4_SHUF",
    }
    assert required_modes <= VALID_ENGRAM_MODES

    # Verify exact single-layer replacement & leave-one-out pairings
    assert MODE_SPECS["R1"]["layers"] == {1: PROV_DS1, 11: PROV_NATIVE, 21: PROV_NATIVE, 31: PROV_NATIVE}
    assert MODE_SPECS["L1"]["layers"] == {1: PROV_DISABLED, 11: PROV_NATIVE, 21: PROV_NATIVE, 31: PROV_NATIVE}
    assert MODE_SPECS["R11"]["layers"] == {1: PROV_NATIVE, 11: PROV_DS14, 21: PROV_NATIVE, 31: PROV_NATIVE}
    assert MODE_SPECS["L11"]["layers"] == {1: PROV_NATIVE, 11: PROV_DISABLED, 21: PROV_NATIVE, 31: PROV_NATIVE}
    assert MODE_SPECS["R21"]["layers"] == {1: PROV_NATIVE, 11: PROV_NATIVE, 21: PROV_DS14, 31: PROV_NATIVE}
    assert MODE_SPECS["L21"]["layers"] == {1: PROV_NATIVE, 11: PROV_NATIVE, 21: PROV_DISABLED, 31: PROV_NATIVE}
    assert MODE_SPECS["R31"]["layers"] == {1: PROV_NATIVE, 11: PROV_NATIVE, 21: PROV_NATIVE, 31: PROV_DS14}
    assert MODE_SPECS["L31"]["layers"] == {1: PROV_NATIVE, 11: PROV_NATIVE, 21: PROV_NATIVE, 31: PROV_DISABLED}

    # Verify F1..F5 full replacement table routing
    assert MODE_SPECS["F1"]["layers"] == {1: PROV_DS1, 11: PROV_DS14, 21: PROV_DS14, 31: PROV_DS14}
    assert MODE_SPECS["F2"]["layers"] == {1: PROV_DS1, 11: PROV_DS1, 21: PROV_DS14, 31: PROV_DS14}
    assert MODE_SPECS["F3"]["layers"] == {1: PROV_DS1, 11: PROV_DS14, 21: PROV_DS1, 31: PROV_DS14}
    assert MODE_SPECS["F4"]["layers"] == {1: PROV_DS1, 11: PROV_DS1, 21: PROV_DS1, 31: PROV_DS1}
    assert MODE_SPECS["F5"]["layers"] == {1: PROV_DS14, 11: PROV_DS14, 21: PROV_DS14, 31: PROV_DS14}

    # Verify B2_NATIVE injects at Hy Layer 1 (D1) and Hy Layer 14 (D14) with all Native layers OFF
    b2n = MODE_SPECS["B2_NATIVE"]["layers"]
    assert b2n[1] == PROV_DS1 and b2n[14] == PROV_DS14
    assert all(not _prov_has_hy(p) for p in b2n.values())

    # Verify shuffle controls never modify Native layers
    for m_base, m_shuf in (("R1", "R1_SHUF"), ("R11", "R11_SHUF"), ("R21", "R21_SHUF"), ("R31", "R31_SHUF")):
        for l0, p_base in MODE_SPECS[m_base]["layers"].items():
            p_shuf = MODE_SPECS[m_shuf]["layers"][l0]
            if _prov_has_hy(p_base) and not _prov_has_ds(p_base):
                assert p_shuf == PROV_NATIVE
            else:
                assert _prov_is_shuf(p_shuf) and _prov_ds_slot(p_shuf) == _prov_ds_slot(p_base)


def test_adapter_rich_stats_and_alpha_zero_exact_noop() -> None:
    torch = pytest.importorskip("torch")
    from hy4_engram_ssd.ds_adapter import Hy4DS1214Adapter

    stub = Hy4DS1214Adapter.create_deterministic_test_stub(device=torch.device("cpu"), alpha=0.05, tau=0.01)
    assert stub.is_stub is True
    h_pre = torch.randn((6, 4, 3072), dtype=torch.bfloat16)
    rows = torch.randn((6, 6144), dtype=torch.float32)
    live = torch.tensor([False, True, True, True, False, True], dtype=torch.bool)
    delta, st = stub.compute_delta(h_pre, rows, live)
    assert st["ds_live_tokens"] == 4
    assert st["nan_inf_count"] == 0
    assert len(st["per_stream_gate_passed"]) == 4
    if delta is not None:
        assert delta.shape == (6, 4, 3072) and delta.dtype == torch.bfloat16
        assert st["delta_rms_sq_sum"] > 0.0

    stub_zero = Hy4DS1214Adapter.create_deterministic_test_stub(device=torch.device("cpu"), alpha=0.0, tau=0.01)
    delta0, st0 = stub_zero.compute_delta(h_pre, rows, live)
    assert delta0 is None
    assert st0["ds_residual_updates"] == 0


def test_phase4_preregistration_json_integrity() -> None:
    p = ROOT / "reports" / "phase4" / "preregistration.json"
    assert p.is_file()
    prereg = json.loads(p.read_text(encoding="utf-8"))
    assert prereg["phase3_preservation_contract"]["overwrite_phase3_outputs"] is False
    assert prereg["phase3_preservation_contract"]["push_to_github"] is False
    assert len(prereg["statistics"]["confirmatory_family_m16"]) == 16
    assert "F1" in prereg["experimental_modes"]
    assert "B2_NATIVE" in prereg["experimental_modes"]

    # Pure-Python 2-slot row-id & bucket isolation check
    tmap = list(range(64))
    r0 = compute_ds_engram_row_ids(
        [5, 6, 7, 8],
        token_map=tmap,
        pad_mapped=2,
        multipliers=[76632096046245, 4839876093313, 35959672319349, 73987337458391],
        head_offsets=[i * 1000 for i in range(24)],
        head_primes=[997] * 24,
        slot=0,
    )
    r1 = compute_ds_engram_row_ids(
        [5, 6, 7, 8],
        token_map=tmap,
        pad_mapped=2,
        multipliers=[67716810739261, 51510806800915, 30921347202721, 82619226485591],
        head_offsets=[100_000 + i * 1000 for i in range(24)],
        head_primes=[991] * 24,
        slot=1,
    )
    assert r0 != r1
    assert max(r0) < 24_000 and min(r1) >= 100_000
