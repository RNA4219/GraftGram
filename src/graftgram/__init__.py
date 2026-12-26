"""GraftGram: Pluggable, Cross-Model Grafted, and Dual-Mounted Conditional Engrams over SSD mmap."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hy4_engram_ssd import (
    CausalRequestBridgeState,
    compute_ds_engram_row_ids,
    extract_valid_utf8_suffix,
    is_complete_utf8_end,
    shuffle_in_bucket,
)

if TYPE_CHECKING:
    from hy4_engram_ssd import FetchMetricsDict, NativeEngramSSDReader

__version__ = "1.1.0"


def __getattr__(name: str) -> Any:
    if name in ("FetchMetricsDict", "NativeEngramSSDReader"):
        import hy4_engram_ssd

        return getattr(hy4_engram_ssd, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "CausalRequestBridgeState",
    "FetchMetricsDict",
    "NativeEngramSSDReader",
    "compute_ds_engram_row_ids",
    "extract_valid_utf8_suffix",
    "is_complete_utf8_end",
    "shuffle_in_bucket",
]
