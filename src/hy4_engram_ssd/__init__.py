"""Hy4.1 Flash NVFP4 & DS1214 Engram SSD Offload Runtime Package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .utf8_bridge import (
    CausalRequestBridgeState,
    compute_ds_engram_row_ids,
    extract_valid_utf8_suffix,
    is_complete_utf8_end,
    shuffle_in_bucket,
)

if TYPE_CHECKING:
    from .native_reader import FetchMetricsDict, NativeEngramSSDReader


def __getattr__(name: str) -> Any:
    if name in ("FetchMetricsDict", "NativeEngramSSDReader"):
        from . import native_reader

        return getattr(native_reader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CausalRequestBridgeState",
    "FetchMetricsDict",
    "NativeEngramSSDReader",
    "compute_ds_engram_row_ids",
    "extract_valid_utf8_suffix",
    "is_complete_utf8_end",
    "shuffle_in_bucket",
]
