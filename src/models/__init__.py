"""RUL model architectures, LightGBM baseline, and loss/metric utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.models.architectures import CNNBiGRURUL
from src.models.losses import (
    NASAAsymmetricLoss,
    RMSELoss,
    build_loss,
    compute_rul_metrics,
    mae_score,
    nasa_asymmetric_score,
    rmse_score,
)

if TYPE_CHECKING:
    from src.models.baseline import LightGBMBaseline, summarize_windows

__all__ = [
    "CNNBiGRURUL",
    "LightGBMBaseline",
    "NASAAsymmetricLoss",
    "RMSELoss",
    "build_loss",
    "compute_rul_metrics",
    "mae_score",
    "nasa_asymmetric_score",
    "rmse_score",
    "summarize_windows",
]


def __getattr__(name: str) -> Any:
    """Lazy-load baseline symbols so `python -m src.models.baseline` avoids runpy warnings."""
    if name in {"LightGBMBaseline", "summarize_windows"}:
        from src.models import baseline

        return getattr(baseline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
