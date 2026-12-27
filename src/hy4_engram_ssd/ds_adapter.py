"""Hy4.1 raw ByteLevel BPE decoder, DeepSeek-V4.1 vocab-only C++ tokenizer bridge,
and 4-stream dynamic iHC M4-Sparse Engram adapter runtime.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import pathlib
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .utf8_bridge import compute_ds_engram_row_ids

FLT_EPSILON = 1.1920929e-7


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class Hy4RawByteVocab:
    """O(1) raw UTF-8 byte-piece table built directly from Hy4.1 `tokenizer.json`.

    Crucial invariant (multi-stream RMS audit):
    Base ByteLevel BPE tokens span `0..119999`, while `added_tokens` span `120000..120831`.
    Twelve structural added tokens (including `<think:opensource>` 120029 and `</think:opensource>` 120030)
    carry `"special": false` in `tokenizer.json`. ALL `added_tokens` (`tid >= base_vocab_size`) MUST be
    classified as donor control boundaries so structural markup never leaks into DS1214 4-gram hashes.
    """

    def __init__(self, tokenizer_json_path: str | pathlib.Path) -> None:
        raw = json.loads(pathlib.Path(tokenizer_json_path).read_text(encoding="utf-8"))
        u2b = {ch: b for b, ch in _gpt2_bytes_to_unicode().items()}

        vocab: dict[str, int] = raw["model"]["vocab"]
        self.base_vocab_size = len(vocab)
        added = raw.get("added_tokens") or []
        max_id = max(
            max(vocab.values(), default=0),
            max((int(a["id"]) for a in added), default=0),
        )
        pieces: list[bytes] = [b""] * (max_id + 1)
        control_ids: set[int] = set()

        for tok_str, tid in vocab.items():
            tid_i = int(tid)
            try:
                pieces[tid_i] = bytes(u2b[ch] for ch in tok_str)
            except KeyError:
                pieces[tid_i] = tok_str.encode("utf-8")

        for item in added:
            tid = int(item["id"])
            is_special = bool(item.get("special", False))
            if is_special or tid >= self.base_vocab_size:
                control_ids.add(tid)
                pieces[tid] = b""
            else:
                content = str(item.get("content") or "")
                pieces[tid] = content.encode("utf-8")

        # Mark any unpopulated IDs >= base_vocab_size as control boundaries as well
        for tid in range(self.base_vocab_size, len(pieces)):
            control_ids.add(tid)
            pieces[tid] = b""

        self.pieces = pieces
        self.control_ids = frozenset(control_ids)
        self.vocab_size = len(pieces)

    def decode_piece(self, token_id: int) -> bytes:
        if 0 <= token_id < self.vocab_size:
            return self.pieces[token_id]
        return b""

    def is_control(self, token_id: int) -> bool:
        return (
            token_id < 0
            or token_id >= self.base_vocab_size
            or token_id >= self.vocab_size
            or token_id in self.control_ids
        )


class DSVocabTokenizer:
    """NUL-safe ctypes binding to `libds_vocab_bridge.so` (`llama_tokenize` vocab_only, ~8 us/call)."""

    def __init__(self, so_path: str | pathlib.Path, donor_gguf_path: str | pathlib.Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        lib.ds_vocab_open.argtypes = [ctypes.c_char_p]
        lib.ds_vocab_open.restype = ctypes.c_int
        lib.ds_vocab_close.argtypes = []
        lib.ds_vocab_close.restype = None
        lib.ds_vocab_n_tokens.argtypes = []
        lib.ds_vocab_n_tokens.restype = ctypes.c_int
        lib.ds_vocab_token_to_piece.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        lib.ds_vocab_token_to_piece.restype = ctypes.c_int
        lib.ds_vocab_tokenize.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.ds_vocab_tokenize.restype = ctypes.c_int

        rc = lib.ds_vocab_open(str(donor_gguf_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"ds_vocab_open failed on {donor_gguf_path}: rc={rc}")
        self._lib = lib
        self._buf_cap = 256
        self._buf = (ctypes.c_int32 * self._buf_cap)()

    @property
    def n_tokens(self) -> int:
        return int(self._lib.ds_vocab_n_tokens())

    def token_to_piece(self, token_id: int) -> bytes:
        cap = 256
        buf = (ctypes.c_uint8 * cap)()
        n = int(self._lib.ds_vocab_token_to_piece(int(token_id), buf, cap))
        if n <= 0:
            return b""
        if n > cap:
            cap = n + 8
            buf = (ctypes.c_uint8 * cap)()
            n = int(self._lib.ds_vocab_token_to_piece(int(token_id), buf, cap))
            if n <= 0:
                return b""
        return bytes(buf[:n])

    def encode_utf8(self, raw: bytes) -> list[int]:
        raw_len = len(raw)
        if raw_len == 0:
            return []
        raw_arr = (ctypes.c_uint8 * raw_len).from_buffer_copy(raw)
        n = int(self._lib.ds_vocab_tokenize(raw_arr, raw_len, self._buf, self._buf_cap))
        if n < 0:
            need = -n + 16
            self._buf_cap = need
            self._buf = (ctypes.c_int32 * self._buf_cap)()
            n = int(self._lib.ds_vocab_tokenize(raw_arr, raw_len, self._buf, self._buf_cap))
        if n <= 0:
            return []
        return [int(self._buf[i]) for i in range(n)]

    def close(self) -> None:
        self._lib.ds_vocab_close()


@dataclass
class DS1214HashMetadata:
    token_map: list[int]
    pad_mapped: int
    multipliers: list[int]
    head_offsets: list[int]
    head_primes: list[int]
    slot_multipliers: tuple[list[int], ...] = ()
    slot_head_offsets: tuple[list[int], ...] = ()
    slot_head_primes: tuple[list[int], ...] = ()
    all_head_offsets: list[int] | None = None
    all_head_primes: list[int] | None = None
    ple_layers: tuple[int, ...] = (1, 14)

    @classmethod
    def load(cls, meta_json_path: str | pathlib.Path, token_map_bin_path: str | pathlib.Path) -> DS1214HashMetadata:
        meta = json.loads(pathlib.Path(meta_json_path).read_text(encoding="utf-8"))
        tmap_np = np.fromfile(str(token_map_bin_path), dtype=np.int32)
        raw_offs = meta["head_offsets"]
        raw_prms = meta["head_vocab_sizes"]
        raw_mult = meta.get("layer_multipliers_u64") or meta["layer_multipliers"]

        if isinstance(raw_offs[0], list):
            slot_offs = tuple([int(x) for x in grp] for grp in raw_offs)
        elif len(raw_offs) >= 48:
            slot_offs = (
                [int(x) for x in raw_offs[:24]],
                [int(x) for x in raw_offs[24:48]],
            )
        else:
            slot_offs = ([int(x) for x in raw_offs[:24]],)

        if isinstance(raw_prms[0], list):
            slot_prms = tuple([int(x) for x in grp] for grp in raw_prms)
        elif len(raw_prms) >= 48:
            slot_prms = (
                [int(x) for x in raw_prms[:24]],
                [int(x) for x in raw_prms[24:48]],
            )
        else:
            slot_prms = ([int(x) for x in raw_prms[:24]],)

        if isinstance(raw_mult[0], list):
            slot_mults = tuple([int(x) for x in grp] for grp in raw_mult)
        elif len(raw_mult) >= 8:
            slot_mults = (
                [int(x) for x in raw_mult[:4]],
                [int(x) for x in raw_mult[4:8]],
            )
        else:
            slot_mults = ([int(x) for x in raw_mult[:4]],)

        if len(slot_offs) >= 2:
            if len(slot_prms) < 2 or len(slot_mults) < 2:
                raise ValueError("Incomplete 2-slot DS1214 hash metadata in ds41_engram_meta.json")
            if slot_mults[0] == slot_mults[1]:
                raise ValueError("DS1214 slot 0 and slot 1 multipliers must be distinct!")
            slot0_end = slot_offs[0][-1] + slot_prms[0][-1]
            if slot_offs[1][0] != slot0_end:
                raise ValueError(
                    f"DS1214 physical table boundary mismatch: slot1 start {slot_offs[1][0]} != slot0 end {slot0_end}"
                )

        all_offs = [x for grp in slot_offs for x in grp]
        all_prms = [x for grp in slot_prms for x in grp]
        ple = tuple(int(x) for x in meta.get("ple_layers", [1, 14]))
        return cls(
            token_map=tmap_np.tolist(),
            pad_mapped=int(meta["engram_pad_mapped_id"]),
            multipliers=list(slot_mults[0]),
            head_offsets=list(slot_offs[0]),
            head_primes=list(slot_prms[0]),
            slot_multipliers=slot_mults,
            slot_head_offsets=slot_offs,
            slot_head_primes=slot_prms,
            all_head_offsets=all_offs,
            all_head_primes=all_prms,
            ple_layers=ple,
        )

    @property
    def num_slots(self) -> int:
        return len(self.slot_head_offsets) if self.slot_head_offsets else 1

    def slot_bounds(self, slot: int) -> tuple[int, int]:
        offs = self.slot_head_offsets[slot] if self.slot_head_offsets else self.head_offsets
        prms = self.slot_head_primes[slot] if self.slot_head_primes else self.head_primes
        return int(offs[0]), int(offs[-1] + prms[-1])

    def row_ids_from_donor_tokens(self, donor_ids: list[int], *, dead: bool, slot: int = 0) -> list[int]:
        if slot < 0 or slot >= self.num_slots:
            raise ValueError(f"Requested DS1214 slot={slot}, but metadata has num_slots={self.num_slots}")
        mult = self.slot_multipliers[slot] if self.slot_multipliers else self.multipliers
        offs = self.slot_head_offsets[slot] if self.slot_head_offsets else self.head_offsets
        prms = self.slot_head_primes[slot] if self.slot_head_primes else self.head_primes
        return compute_ds_engram_row_ids(
            donor_ids,
            token_map=self.token_map,
            pad_mapped=self.pad_mapped,
            multipliers=mult,
            head_offsets=offs,
            head_primes=prms,
            dead_current=dead,
            shuffled=False,
            slot=slot,
        )


class Hy4DS1214Adapter:
    """4-stream iHC M4-Sparse adapter projecting DS1214 `[T, 6144]` onto Hy4.1 Layer 1 `[T, 4, 3072]`.

    Numerical guarantees (unit-RMS & bias-free audit):
      - `w_kv` is held in `torch.float32` (`360 MiB` on GB10 UMA), eliminating BF16 7-bit mantissa
        conditioned-cancellation errors across the 6144-dim projection.
      - `val` is unit-RMS-normalized (`rms_norm(val, eps=FLT_EPSILON) * v_scale`) matching native
        `HYV4FlashEngramLayer` so multi-head n-gram resonance can never produce unbounded tail spikes.
      - Always queries pre-Engram Layer-1 residual `h_pre` so `C(alpha=0) == A` holds bit-for-bit
        and gate calibration `tau` is invariant across Modes B, C, D-1, and D-2.
    """

    def __init__(
        self,
        *,
        w_kv: torch.Tensor,          # [(4 + 1) * 3072, 6144] = [15360, 6144] FP32 on GPU
        w_gate: torch.Tensor,        # [4, 3072] FP32 on GPU
        stream_mask: tuple[float, float, float, float],
        alpha: float,
        tau: float,
        v_scale: float = 1.0,
        unit_rms_val: bool = True,
        adapter_sha256: str = "stub",
        eps: float = FLT_EPSILON,
        is_stub: bool = False,
        donor_slot: int = 0,
        recipient_layer: int = 1,
    ) -> None:
        if w_kv.shape != (5 * 3072, 6144):
            raise ValueError(f"Expected w_kv shape (15360, 6144), got {tuple(w_kv.shape)}")
        if w_gate.shape != (4, 3072):
            raise ValueError(f"Expected w_gate shape (4, 3072), got {tuple(w_gate.shape)}")
        self.w_kv = w_kv.to(dtype=torch.float32)
        self.w_gate = w_gate.to(dtype=torch.float32)
        self.stream_mask = tuple(float(x) for x in stream_mask)
        self.stream_mask_t = torch.tensor(stream_mask, dtype=torch.float32, device=w_kv.device).view(1, 4, 1)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.v_scale = float(v_scale)
        self.unit_rms_val = bool(unit_rms_val)
        self.adapter_sha256 = adapter_sha256
        self.eps = float(eps)
        self.is_stub = bool(is_stub)
        self.donor_slot = int(donor_slot)
        self.recipient_layer = int(recipient_layer)

    @classmethod
    def from_dir(
        cls,
        adapter_dir: str | pathlib.Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        alpha_override: float | None = None,
    ) -> Hy4DS1214Adapter:
        del dtype  # Always keep w_kv in FP32 (360 MiB) per Task #5 numerical audit
        adir = pathlib.Path(adapter_dir)
        cfg = json.loads((adir / "hy4_adapter_config.json").read_text(encoding="utf-8"))
        kv_file = cfg.get("kv_filename", "adapter_hy4_slot0_kv_f16.bin")
        gt_file = cfg.get("gate_filename", "adapter_hy4_slot0_gate_f32.bin")
        kv_bytes = (adir / kv_file).read_bytes()
        gt_bytes = (adir / gt_file).read_bytes()
        comb_sha = hashlib.sha256(kv_bytes + gt_bytes).hexdigest()
        if cfg.get("weights_sha256") and cfg["weights_sha256"] != comb_sha:
            raise ValueError(f"Adapter SHA-256 mismatch: expected {cfg['weights_sha256']}, got {comb_sha}")
        kv_np = np.frombuffer(kv_bytes, dtype=np.float16).reshape(5 * 3072, 6144).copy()
        gt_np = np.frombuffer(gt_bytes, dtype=np.float32).reshape(4, 3072).copy()
        sm = tuple(float(x) for x in cfg["stream_mask"])
        if len(sm) != 4:
            raise ValueError(f"Hy4.1 requires 4-element stream_mask, got {sm}")
        alpha = float(cfg["alpha"]) if alpha_override is None else float(alpha_override)
        tau = float(cfg["tau"])
        v_scale = float(cfg.get("v_scale", 1.0))
        unit_rms_val = bool(cfg.get("unit_rms_val", True))
        eps = float(cfg.get("eps", FLT_EPSILON))
        donor_slot = int(cfg.get("donor_slot", 0))
        recipient_layer = int(cfg.get("layer_index_0based", 1))
        return cls(
            w_kv=torch.from_numpy(kv_np).to(device=device, dtype=torch.float32),
            w_gate=torch.from_numpy(gt_np).to(device=device, dtype=torch.float32),
            stream_mask=(sm[0], sm[1], sm[2], sm[3]),
            alpha=alpha,
            tau=tau,
            v_scale=v_scale,
            unit_rms_val=unit_rms_val,
            adapter_sha256=comb_sha,
            eps=eps,
            is_stub=False,
            donor_slot=donor_slot,
            recipient_layer=recipient_layer,
        )

    @classmethod
    def create_deterministic_test_stub(
        cls,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        alpha: float = 0.05,
        tau: float = 0.05,
    ) -> Hy4DS1214Adapter:
        """Deterministic small-norm FP32 adapter stub for Stage 4/5/6 pipeline equivalence checks."""
        del dtype
        gen = torch.Generator(device="cpu").manual_seed(20261225)
        w_kv = (torch.randn((5 * 3072, 6144), generator=gen, dtype=torch.float32) * 0.002).to(
            device=device, dtype=torch.float32
        )
        w_gate = torch.full((4, 3072), 0.8, dtype=torch.float32, device=device)
        return cls(
            w_kv=w_kv,
            w_gate=w_gate,
            stream_mask=(0.25, 0.25, 0.25, 0.25),
            alpha=alpha,
            tau=tau,
            v_scale=0.25,
            unit_rms_val=True,
            adapter_sha256="deterministic-test-stub-20261225",
            eps=FLT_EPSILON,
            is_stub=True,
        )

    def compute_delta(
        self,
        h_pre_sel: torch.Tensor,         # [T_sel, 4, 3072] BF16 on CUDA
        ds_rows_f32_cpu: torch.Tensor,   # [T_sel, 6144] FP32 on CPU
        ds_live_mask_cpu: torch.Tensor,  # [T_sel] bool on CPU
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Compute residual delta `[T_sel, 4, 3072]`. Returns `(None, stats)` when `alpha == 0` or 0 live."""
        t_sel = int(h_pre_sel.shape[0])
        live_count = int(ds_live_mask_cpu.sum().item()) if t_sel > 0 else 0
        base_stats: dict[str, Any] = {
            "n_tokens": t_sel,
            "ds_live_tokens": live_count,
            "ds_gate_passed_tokens": 0,
            "ds_residual_updates": 0,
            "raw_gate_sum": 0.0,
            "raw_gate_sq_sum": 0.0,
            "raw_gate_max": 0.0,
            "eff_gate_sum": 0.0,
            "eff_gate_sq_sum": 0.0,
            "eff_gate_max": 0.0,
            "per_stream_gate_passed": [0, 0, 0, 0],
            "per_stream_delta_sq_sum": [0.0, 0.0, 0.0, 0.0],
            "pre_rms_sq_sum": 0.0,
            "delta_rms_sq_sum": 0.0,
            "post_rms_sq_sum": 0.0,
            "cos_pre_post_sum": float(t_sel),
            "nan_inf_count": 0,
        }
        if t_sel > 0:
            q_f0 = h_pre_sel.float()
            base_stats["pre_rms_sq_sum"] = float(q_f0.pow(2).mean(dim=(1, 2)).sum().item())
            base_stats["post_rms_sq_sum"] = base_stats["pre_rms_sq_sum"]
            base_stats["nan_inf_count"] = int((~torch.isfinite(q_f0)).sum().item())
        if t_sel == 0 or live_count == 0 or self.alpha == 0.0:
            return None, base_stats

        dev = h_pre_sel.device
        out_dtype = h_pre_sel.dtype
        rows_gpu = ds_rows_f32_cpu.to(device=dev, dtype=torch.float32, non_blocking=True)
        live_1d = ds_live_mask_cpu.to(device=dev, non_blocking=True)
        live_gpu = live_1d.view(t_sel, 1, 1)

        kv = F.linear(rows_gpu, self.w_kv).view(t_sel, 5, 3072)
        keys = kv[:, :4, :]  # [T_sel, 4, 3072] FP32
        val = kv[:, 4, :]    # [T_sel, 3072] FP32
        if self.unit_rms_val:
            val = val * torch.rsqrt(val.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.v_scale

        # RMSNorm keys and h_pre query per stream in FP32
        k_norm = keys * torch.rsqrt(keys.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        q_float = h_pre_sel.float()
        q_norm = q_float * torch.rsqrt(q_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        dot = (q_norm * self.w_gate.unsqueeze(0) * k_norm).sum(dim=-1) / (3072.0 ** 0.5)
        mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
        sign = torch.where(dot < 0.0, -torch.ones_like(dot), torch.ones_like(dot))
        raw_gate = torch.sigmoid(sign * mag)  # [T_sel, 4]

        # Hard-thresholded M4-Sparse sentinel gate + post-sigmoid stream mask
        eff_gate = F.relu(raw_gate - self.tau).unsqueeze(-1) * self.stream_mask_t  # [T_sel, 4, 1]
        eff_gate = torch.where(live_gpu, eff_gate, torch.zeros_like(eff_gate))

        raw_live = raw_gate[live_1d]
        eff_live = eff_gate.squeeze(-1)[live_1d]
        base_stats["raw_gate_sum"] = float(raw_live.sum().item())
        base_stats["raw_gate_sq_sum"] = float(raw_live.pow(2).sum().item())
        base_stats["raw_gate_max"] = float(raw_live.max().item()) if raw_live.numel() > 0 else 0.0
        base_stats["eff_gate_sum"] = float(eff_live.sum().item())
        base_stats["eff_gate_sq_sum"] = float(eff_live.pow(2).sum().item())
        base_stats["eff_gate_max"] = float(eff_live.max().item()) if eff_live.numel() > 0 else 0.0
        base_stats["per_stream_gate_passed"] = [
            int((eff_live[:, s] > 0.0).sum().item()) for s in range(4)
        ]

        gate_active_tok = eff_gate.max(dim=1).values.squeeze(-1) > 0.0
        passed = int(gate_active_tok.sum().item())
        if passed == 0:
            return None, base_stats

        delta = (self.alpha * eff_gate * val.unsqueeze(1)).to(dtype=out_dtype)
        delta_f = delta.float()
        post_f = (h_pre_sel + delta).float()
        base_stats["ds_gate_passed_tokens"] = passed
        base_stats["ds_residual_updates"] = passed
        base_stats["delta_rms_sq_sum"] = float(delta_f.pow(2).mean(dim=(1, 2)).sum().item())
        base_stats["post_rms_sq_sum"] = float(post_f.pow(2).mean(dim=(1, 2)).sum().item())
        base_stats["per_stream_delta_sq_sum"] = [
            float(delta_f[:, s, :].pow(2).mean(dim=-1).sum().item()) for s in range(4)
        ]
        q_flat = q_float.flatten(1)
        p_flat = post_f.flatten(1)
        cos_tok = (q_flat * p_flat).sum(dim=-1) / (
            q_flat.norm(dim=-1).clamp_min(1e-12) * p_flat.norm(dim=-1).clamp_min(1e-12)
        )
        base_stats["cos_pre_post_sum"] = float(cos_tok.sum().item())
        base_stats["nan_inf_count"] += int((~torch.isfinite(delta_f)).sum().item())
        return delta, base_stats
