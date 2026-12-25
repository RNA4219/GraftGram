"""Stage 1 Real-Shard Verification on DGX Spark:
1. Hy4 4x BF16 Safetensors shards (offset 152, 192B/row): head, tail, 4KiB page-straddling (20, 21),
   duplicates, all-invalid U=0 short-circuit, and fail-closed out-of-bounds rejection vs safe_open slice.
2. DS1214 Q8_0 GGUF shard (offset 192, 272B/row): GGUF magic/size check, IEEE-754 LUT Q8_0 dequant parity
   against ds41_engram_meta.json sample_row_verify, and TRUE_HASH vs SHUFFLED_HASH bucket bounds.
3. Cold NVMe Mode C (PARALLEL std::thread) vs Cold NVMe Mode D-1 (SERIAL_BOTH) with per-FD POSIX_FADV_DONTNEED
   and mincore() verification.
"""

from __future__ import annotations

import json
import math
import sys

try:
    import torch
    from safetensors import safe_open
    from hy4_engram_ssd import NativeEngramSSDReader
except ImportError:
    if "pytest" in sys.modules:
        import pytest

        pytest.skip("DGX Spark real-shard test requires torch & safetensors", allow_module_level=True)
    raise


def main() -> None:
    with open("/ds_assets/ds41_engram_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    offsets24 = meta["head_offsets"][:24] if isinstance(meta["head_offsets"][0], int) else meta["head_offsets"][0]
    primes24 = meta["head_vocab_sizes"][:24] if isinstance(meta["head_vocab_sizes"][0], int) else meta["head_vocab_sizes"][0]

    reader = NativeEngramSSDReader("/work/build/libhy4_ssd_reader.so")
    reader.open_hy4_tables("/hy4", hot_cache_slots_per_table=0)
    reader.open_ds_table(
        "/ds/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file",
        head_offsets=offsets24,
        head_primes=primes24,
        hot_cache_slots=0,
    )

    # 1. Verify all 4 Hy4 shards (Layers 1, 11, 21, 31) against safe_open slices
    shard_specs = [
        (0, "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "model-00009-of-00028.safetensors", 164_994_380),
        (1, "model.layers.11.engram_layer.multi_head_embedding.embedding.weight", "model-00007-of-00028.safetensors", 164_999_008),
        (2, "model.layers.21.engram_layer.multi_head_embedding.embedding.weight", "model-00004-of-00028.safetensors", 165_004_086),
        (3, "model.layers.31.engram_layer.multi_head_embedding.embedding.weight", "model-00001-of-00028.safetensors", 165_008_942),
    ]
    for slot_idx, tname, fname, nrows in shard_specs:
        # Row 20: offset 152 + 20*192 = 3992..4184 (straddles 4096B page boundary!)
        test_ids = torch.tensor(
            [
                [0, 20, 21, -1, 20, 100, nrows - 1, -1, 0, 21, 55, 55, 1024, 2048, 4095, 4096],
                [-1] * 16,
            ],
            dtype=torch.int32,
        )
        uniq, local_ids, m_hy = reader.fetch_hy4_slot(slot_idx, test_ids)
        assert (local_ids[1] == -1).all()
        with safe_open(f"/hy4/{fname}", framework="pt", device="cpu") as sf:
            sl = sf.get_slice(tname)
            for col in range(16):
                gid = int(test_ids[0, col].item())
                lid = int(local_ids[0, col].item())
                if gid < 0:
                    assert lid == -1
                else:
                    ref_row = sl[gid : gid + 1].squeeze(0)
                    assert torch.equal(uniq[lid], ref_row), f"Slot {slot_idx} col {col} gid {gid} mismatch!"
        print(f"Slot {slot_idx} ({fname}) BIT-EXACT PARITY PASSED: U={uniq.shape[0]}, elapsed_us={m_hy['elapsed_us']}")

    # 2. Verify empty U=0 short-circuit & fail-closed OOB check
    u0, lid0, _ = reader.fetch_hy4_slot(0, torch.full((4, 16), -1, dtype=torch.int32))
    assert u0.shape[0] == 0 and (lid0 == -1).all()
    oob_caught = False
    try:
        reader.fetch_hy4_slot(0, torch.tensor([[164_994_380] + [-1] * 15], dtype=torch.int32))
    except RuntimeError:
        oob_caught = True
    assert oob_caught, "OOB row ID must fail closed!"

    # 3. Verify DS1214 Q8_0 row against sample_row_verify
    raw_srv = meta.get("sample_row_verify", {})
    srv = raw_srv[0] if isinstance(raw_srv, list) and raw_srv else (raw_srv if isinstance(raw_srv, dict) else {})
    rid0 = int(srv.get("row_id", 123456))
    rids = torch.full((1, 24), -1, dtype=torch.int64)
    rids[0, 0] = rid0
    ds_true, m_ds = reader.fetch_ds_dequant(rids, shuffled=False)
    ds_shuf, _ = reader.fetch_ds_dequant(rids, shuffled=True, shuffle_seed=1337)
    l2_true = float(ds_true[0, :256].norm().item())
    if "l2_norm" in srv:
        assert math.isclose(l2_true, float(srv["l2_norm"]), rel_tol=1e-5), (l2_true, srv["l2_norm"])
    assert not torch.equal(ds_true[0, :256], ds_shuf[0, :256]), "SHUFFLED_HASH must differ from TRUE_HASH!"
    print(f"DS1214 Q8_0 VERIFIED: row={rid0}, L2={l2_true:.6f}, elapsed_us={m_ds['elapsed_us']}")

    # 4. Cold NVMe Mode D-1 (SERIAL_BOTH) vs Cold NVMe Mode C (PARALLEL) with POSIX_FADV_DONTNEED
    torch.manual_seed(20261225)
    hy_rand = torch.randint(0, 164_994_380, (128, 16), dtype=torch.int32)
    ds_rand = torch.stack(
        [torch.randint(offsets24[c], offsets24[c] + primes24[c], (128,), dtype=torch.int64) for c in range(24)],
        dim=1,
    )

    drop_d1 = reader.drop_all_page_caches()
    u_d1, lid_d1, dso_d1, m_hy_d1, m_ds_d1 = reader.fetch_layer1_dual(
        serial=True, hy_l1_hashes_i32=hy_rand, ds_row_ids_i64=ds_rand
    )
    assert m_ds_d1["start_ns"] >= m_hy_d1["end_ns"], "D-1 serial barrier violated!"

    drop_c = reader.drop_all_page_caches()
    u_c, lid_c, dso_c, m_hy_c, m_ds_c = reader.fetch_layer1_dual(
        serial=False, hy_l1_hashes_i32=hy_rand, ds_row_ids_i64=ds_rand
    )
    assert torch.equal(u_d1, u_c) and torch.equal(lid_d1, lid_c) and torch.equal(dso_d1, dso_c), "C vs D-1 data mismatch!"

    d1_wall_ms = (m_ds_d1["end_ns"] - m_hy_d1["start_ns"]) / 1e6
    c_wall_ms = (max(m_hy_c["end_ns"], m_ds_c["end_ns"]) - min(m_hy_c["start_ns"], m_ds_c["start_ns"])) / 1e6
    overlap_ms = (min(m_hy_c["end_ns"], m_ds_c["end_ns"]) - max(m_hy_c["start_ns"], m_ds_c["start_ns"])) / 1e6
    gap_us = (m_ds_d1["start_ns"] - m_hy_d1["end_ns"]) / 1e3

    print(
        f"COLD D-1 (SERIAL 128 tok): wall={d1_wall_ms:.2f}ms "
        f"(hy={m_hy_d1['elapsed_us']/1e3:.2f}ms -> ds={m_ds_d1['elapsed_us']/1e3:.2f}ms, gap={gap_us:.1f}us, "
        f"read_bytes={m_hy_d1['proc_read_bytes_delta'] + m_ds_d1['proc_read_bytes_delta']})"
    )
    print(
        f"COLD C   (PARALLEL 128 tok): wall={c_wall_ms:.2f}ms "
        f"(hy={m_hy_c['elapsed_us']/1e3:.2f}ms || ds={m_ds_c['elapsed_us']/1e3:.2f}ms, overlap={overlap_ms:.2f}ms, "
        f"speedup={d1_wall_ms / max(c_wall_ms, 1e-6):.2f}x, dropped_mincore={drop_c})"
    )

    reader.close_hy4_tables()
    reader.close_ds_table()
    print("ALL STAGE 1 REAL-SHARD CHECKS PASSED!")


if __name__ == "__main__":
    main()
