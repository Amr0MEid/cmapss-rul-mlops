"""NASA C-MAPSS RUL evaluation metrics and numerically stable PyTorch loss modules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_metric_arrays(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert target and prediction sequences into finite 1D float64 arrays."""
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}."
        )
    if true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not (np.all(np.isfinite(true_arr)) and np.all(np.isfinite(pred_arr))):
        raise ValueError("Non-finite values (NaN or Inf) found in metric inputs.")
    return true_arr, pred_arr


def nasa_asymmetric_score(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    early_factor: float = 13.0,
    late_factor: float = 10.0,
    reduction: str = "sum",
) -> float:
    """Compute the official NASA C-MAPSS asymmetric PHM08 score.

    With ``d = y_pred - y_true``:
    - early prediction (``d < 0``): ``exp(-d / early_factor) - 1``
    - late prediction (``d >= 0``): ``exp(d / late_factor) - 1``
    """
    if early_factor <= 0 or late_factor <= 0:
        raise ValueError("early_factor and late_factor must be > 0.")
    if reduction not in {"sum", "mean"}:
        raise ValueError(f"reduction must be 'sum' or 'mean', got '{reduction}'.")

    true_arr, pred_arr = _prepare_metric_arrays(y_true, y_pred)
    diff = pred_arr - true_arr
    exponent = np.where(diff < 0.0, -diff / early_factor, diff / late_factor)
    exponent = np.clip(exponent, 0.0, 50.0)
    scores = np.expm1(exponent)
    return float(np.sum(scores) if reduction == "sum" else np.mean(scores))


def rmse_score(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    true_arr, pred_arr = _prepare_metric_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean(np.square(pred_arr - true_arr))))


def mae_score(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> float:
    """Compute Mean Absolute Error (MAE)."""
    true_arr, pred_arr = _prepare_metric_arrays(y_true, y_pred)
    return float(np.mean(np.abs(pred_arr - true_arr)))


def compute_rul_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute RMSE, MAE, and official NASA Asymmetric Score (summed)."""
    return {
        "rmse": rmse_score(y_true, y_pred),
        "mae": mae_score(y_true, y_pred),
        "nasa_score": nasa_asymmetric_score(y_true, y_pred, reduction="sum"),
    }


def _flatten_pair(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten predictions and targets to 1D tensors with matching dtype and device."""
    if y_pred.numel() != y_true.numel():
        raise ValueError(
            f"Element count mismatch between y_pred ({y_pred.numel()}) "
            f"and y_true ({y_true.numel()})."
        )
    pred_flat = y_pred.reshape(-1)
    true_flat = y_true.reshape(-1).to(dtype=pred_flat.dtype, device=pred_flat.device)
    return pred_flat, true_flat


class NASAAsymmetricLoss(nn.Module):
    """Numerically stable differentiable NASA C-MAPSS asymmetric scoring loss.

    Uses exponential penalty up to ``max_exponent`` and a C1-continuous linear tangent
    continuation beyond ``max_exponent`` so gradients remain finite and non-zero.
    """

    def __init__(
        self,
        early_factor: float = 13.0,
        late_factor: float = 10.0,
        max_exponent: float = 10.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if early_factor <= 0 or late_factor <= 0:
            raise ValueError("early_factor and late_factor must be > 0.")
        if max_exponent <= 0:
            raise ValueError(f"max_exponent must be > 0, got {max_exponent}.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Invalid reduction '{reduction}'.")

        self.early_factor = float(early_factor)
        self.late_factor = float(late_factor)
        self.max_exponent = float(max_exponent)
        self.reduction = reduction
        self._boundary_slope = math.exp(self.max_exponent)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute stabilized asymmetric loss for predictions and targets."""
        pred_flat, true_flat = _flatten_pair(y_pred, y_true)
        diff = pred_flat - true_flat
        exponent = torch.where(
            diff < 0.0,
            -diff / self.early_factor,
            diff / self.late_factor,
        )
        clamped = torch.clamp(exponent, min=0.0, max=self.max_exponent)
        excess = torch.relu(exponent - self.max_exponent)
        losses = torch.expm1(clamped) + self._boundary_slope * excess

        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses


class RMSELoss(nn.Module):
    """Differentiable Root Mean Squared Error loss with epsilon stabilization."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        self.eps = float(eps)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute sqrt(MSE + eps) to avoid NaN gradients when MSE == 0."""
        pred_flat, true_flat = _flatten_pair(y_pred, y_true)
        return torch.sqrt(F.mse_loss(pred_flat, true_flat, reduction="mean") + self.eps)


def build_loss(cfg: dict[str, Any] | str) -> nn.Module:
    """Construct a PyTorch loss module from a config dict or loss name string."""
    if isinstance(cfg, str):
        loss_cfg: dict[str, Any] = {"type": cfg}
    elif isinstance(cfg, dict):
        loss_cfg = cfg["loss"] if isinstance(cfg.get("loss"), dict) else cfg
    else:
        raise TypeError(f"Expected dict or str for build_loss, got {type(cfg).__name__}.")

    loss_type = str(
        loss_cfg.get("type", loss_cfg.get("loss_function", "nasa_asymmetric"))
    ).lower()

    if loss_type in {"nasa_asymmetric", "asymmetric_rul"}:
        return NASAAsymmetricLoss(
            early_factor=float(loss_cfg.get("early_factor", 13.0)),
            late_factor=float(loss_cfg.get("late_factor", 10.0)),
            max_exponent=float(loss_cfg.get("max_exponent", 10.0)),
            reduction=str(loss_cfg.get("reduction", "mean")),
        )
    if loss_type == "huber":
        return nn.HuberLoss(
            delta=float(loss_cfg.get("huber_delta", 1.0)),
            reduction=str(loss_cfg.get("reduction", "mean")),
        )
    if loss_type == "rmse":
        return RMSELoss(eps=float(loss_cfg.get("eps", 1e-8)))

    raise ValueError(
        f"Unsupported loss type '{loss_type}'. Expected one of: "
        "'nasa_asymmetric', 'huber', 'rmse'."
    )
