"""Neural network architectures for C-MAPSS RUL sequence regression."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


class CNNBiGRURUL(nn.Module):
    """1D-CNN + Bidirectional GRU regressor with Monte Carlo Dropout uncertainty."""

    def __init__(
        self,
        num_features: int = 21,
        conv_channels: Sequence[int] = (64, 64),
        kernel_size: int = 3,
        gru_hidden_size: int = 64,
        gru_num_layers: int = 2,
        head_hidden_size: int = 64,
        dropout: float = 0.2,
        mc_dropout_samples: int = 30,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features must be >= 1, got {num_features}.")
        if not conv_channels or any(c < 1 for c in conv_channels):
            raise ValueError(f"conv_channels must contain positive integers, got {conv_channels}.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
        if gru_hidden_size < 1 or gru_num_layers < 1 or head_hidden_size < 1:
            raise ValueError("GRU and head dimensions must be >= 1.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        if mc_dropout_samples < 1:
            raise ValueError(f"mc_dropout_samples must be >= 1, got {mc_dropout_samples}.")

        self.num_features = int(num_features)
        self.conv_channels = [int(c) for c in conv_channels]
        self.kernel_size = int(kernel_size)
        self.gru_hidden_size = int(gru_hidden_size)
        self.gru_num_layers = int(gru_num_layers)
        self.head_hidden_size = int(head_hidden_size)
        self.dropout = float(dropout)
        self.mc_dropout_samples = int(mc_dropout_samples)

        conv_layers: list[nn.Module] = []
        in_channels = self.num_features
        padding = self.kernel_size // 2
        for out_channels in self.conv_channels:
            conv_layers.extend(
                [
                    nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=self.kernel_size,
                        padding=padding,
                        bias=False,
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.Dropout(p=self.dropout),
                ]
            )
            in_channels = out_channels
        self.conv_blocks = nn.Sequential(*conv_layers)

        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=self.gru_hidden_size,
            num_layers=self.gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout if self.gru_num_layers > 1 else 0.0,
        )

        # Concatenate final time step and temporal mean pooling across bidirectional GRU outputs.
        pooled_dim = 4 * self.gru_hidden_size
        self.head = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(pooled_dim, self.head_hidden_size),
            nn.ReLU(),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.head_hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass on (batch, window_size, num_features) and return (batch,)."""
        conv_in = x.transpose(1, 2)
        conv_out = self.conv_blocks(conv_in).transpose(1, 2)
        gru_out, _ = self.gru(conv_out)
        last_step = gru_out[:, -1, :]
        mean_pool = gru_out.mean(dim=1)
        pooled = torch.cat((last_step, mean_pool), dim=-1)
        return self.head(pooled).squeeze(-1)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        n_samples: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate predictive mean and epistemic std via Monte Carlo Dropout.

        Keeps BatchNorm and GRU layers in eval mode while enabling Dropout layers.
        """
        samples = self.mc_dropout_samples if n_samples is None else int(n_samples)
        if samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {samples}.")

        was_training = self.training
        try:
            self.eval()
            for module in self.modules():
                if isinstance(module, _DROPOUT_TYPES):
                    module.train(True)

            preds = torch.stack([self.forward(x) for _ in range(samples)], dim=0)
            mean_pred = preds.mean(dim=0)
            if samples > 1:
                std_pred = preds.std(dim=0, unbiased=False)
            else:
                std_pred = torch.zeros_like(mean_pred)
            return mean_pred, std_pred
        finally:
            self.train(was_training)

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        num_features: int | None = None,
    ) -> CNNBiGRURUL:
        """Instantiate CNNBiGRURUL from a train_config dictionary."""
        model_cfg = config.get("model", {})
        features_cfg = config.get("features", {})
        resolved_features = (
            num_features
            if num_features is not None
            else len(features_cfg.get("sensor_columns", [])) or 21
        )
        return cls(
            num_features=resolved_features,
            conv_channels=model_cfg.get("conv_channels", (64, 64)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            gru_hidden_size=int(model_cfg.get("gru_hidden_size", 64)),
            gru_num_layers=int(model_cfg.get("gru_num_layers", 2)),
            head_hidden_size=int(model_cfg.get("head_hidden_size", 64)),
            dropout=float(model_cfg.get("dropout", 0.2)),
            mc_dropout_samples=int(model_cfg.get("mc_dropout_samples", 30)),
        )
