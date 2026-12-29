"""hf-stats core: all fetching, caching and analysis of Hugging Face Hub data."""

__version__ = "0.1.0"

from .errors import (  # noqa: E402
    Gated,
    HFStatsError,
    InvalidRef,
    MissingExtra,
    NoHistory,
    NotFound,
    RateLimited,
    Unavailable,
)
from .stats import HFStats  # noqa: E402

__all__ = ["HFStats", "HFStatsError", "Gated", "InvalidRef", "MissingExtra", "NoHistory",
           "NotFound", "RateLimited", "Unavailable", "__version__"]
