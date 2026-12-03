"""Offline unit tests for RUL losses, CNNBiGRURUL uncertainty, and LightGBM baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.features.windowing import load_train_config
from src.models import (
    CNNBiGRURUL,
    LightGBMBaseline,
    NASAAsymmetricLoss,
    RMSELoss,
    build_loss,
    nasa_asymmetric_score,
    rmse_score,
    summarize_windows,
)


def test_nasa_asymmetric_loss_penalizes_late_more_and_has_finite_gradients() -> None:
    """Late predictions must incur higher loss than early ones with finite gradients."""
    y_true = torch.tensor([50.0, 50.0])
    y_early = torch.tensor([30.0, 30.0])  # d = -20
    y_late = torch.tensor([70.0, 70.0])   # d = +20

    loss_fn = NASAAsymmetricLoss()
    early_loss = loss_fn(y_early, y_true)
    late_loss = loss_fn(y_late, y_true)
    assert late_loss.item() > early_loss.item()

    np_early = nasa_asymmetric_score([50.0, 50.0], [30.0, 30.0])
    np_late = nasa_asymmetric_score([50.0, 50.0], [70.0, 70.0])
    assert np_late > np_early

    # Verify finite, non-zero gradients even for extreme late outliers (+1000 cycles).
    pred_param = torch.tensor([30.0, 70.0, 1050.0], requires_grad=True)
    target = torch.tensor([50.0, 50.0, 50.0])
    loss = loss_fn(pred_param, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert pred_param.grad is not None
    assert torch.all(torch.isfinite(pred_param.grad))
    assert torch.all(pred_param.grad != 0.0)


def test_rmse_loss_and_build_loss_factory() -> None:
    """RMSELoss matches numpy rmse_score, stays finite at zero error, and factory resolves cfgs."""
    y_true = torch.tensor([10.0, 20.0, 30.0])
    y_pred = torch.tensor([12.0, 18.0, 33.0], requires_grad=True)

    rmse_loss_fn = RMSELoss()
    val = rmse_loss_fn(y_pred, y_true)
    expected = rmse_score([10.0, 20.0, 30.0], [12.0, 18.0, 33.0])
    assert val.item() == pytest.approx(expected, rel=1e-5)

    # Zero error must still yield finite gradient thanks to eps stabilization.
    zero_pred = torch.tensor([10.0, 20.0], requires_grad=True)
    zero_true = torch.tensor([10.0, 20.0])
    zero_loss = rmse_loss_fn(zero_pred, zero_true)
    zero_loss.backward()
    assert zero_pred.grad is not None
    assert torch.all(torch.isfinite(zero_pred.grad))

    assert isinstance(build_loss("nasa_asymmetric"), NASAAsymmetricLoss)
    assert isinstance(build_loss("huber"), nn.HuberLoss)
    assert isinstance(build_loss("rmse"), RMSELoss)
    assert isinstance(build_loss(load_train_config()), NASAAsymmetricLoss)


def test_cnn_bigru_forward_shape_and_mc_dropout_uncertainty() -> None:
    """CNNBiGRURUL produces (batch,) outputs and non-zero MC Dropout std with eval BatchNorm."""
    torch.manual_seed(42)
    model = CNNBiGRURUL.from_config(load_train_config(), num_features=21)

    x_batch = torch.randn(8, 30, 21)
    y_batch = model(x_batch)
    assert y_batch.shape == (8,)
    assert torch.all(torch.isfinite(y_batch))

    # Backward pass check
    target = torch.full((8,), 50.0)
    loss = build_loss("nasa_asymmetric")(y_batch, target)
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad))

    # MC Dropout works even for batch_size == 1 because BatchNorm1d stays in eval mode.
    model.train(True)
    x_single = torch.randn(1, 30, 21)
    mean_pred, std_pred = model.predict_with_uncertainty(x_single, n_samples=20)
    assert model.training is True
    assert mean_pred.shape == (1,)
    assert std_pred.shape == (1,)
    assert torch.all(torch.isfinite(mean_pred))
    assert torch.all(torch.isfinite(std_pred))
    assert float(std_pred.item()) > 0.0


def test_lightgbm_baseline_fit_predict_and_save_load(tmp_path: Path) -> None:
    """LightGBMBaseline summarizes windows, fits, predicts, and round-trips via save/load."""
    rng = np.random.default_rng(42)
    n_train, n_val, window_size, num_features = 80, 20, 15, 6
    x_train = rng.normal(0.0, 1.0, size=(n_train, window_size, num_features)).astype(np.float32)
    x_val = rng.normal(0.0, 1.0, size=(n_val, window_size, num_features)).astype(np.float32)

    # Synthetic linear RUL relationship with the last step and window mean
    y_train = np.clip(
        60.0 - 10.0 * x_train[:, -1, 0] + 5.0 * x_train[:, :, 1].mean(axis=1),
        0.0,
        125.0,
    ).astype(np.float32)
    y_val = np.clip(
        60.0 - 10.0 * x_val[:, -1, 0] + 5.0 * x_val[:, :, 1].mean(axis=1),
        0.0,
        125.0,
    ).astype(np.float32)

    tab_train = summarize_windows(x_train)
    assert tab_train.shape == (n_train, 6 * num_features)
    assert np.all(np.isfinite(tab_train))

    baseline = LightGBMBaseline(
        params={
            "n_estimators": 30,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_child_samples": 5,
            "early_stopping_rounds": 10,
        }
    )
    baseline.fit(x_train, y_train, x_val=x_val, y_val=y_val)

    preds = baseline.predict(x_val, clip_max=125.0)
    assert preds.shape == (n_val,)
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 0.0) & (preds <= 125.0))

    metrics = baseline.evaluate(x_val, y_val, clip_max=125.0)
    assert set(metrics.keys()) == {"rmse", "mae", "nasa_score"}
    assert all(np.isfinite(v) for v in metrics.values())

    saved_path = baseline.save(tmp_path / "models" / "lgb_baseline.joblib")
    loaded = LightGBMBaseline.load(saved_path)
    loaded_preds = loaded.predict(x_val, clip_max=125.0)
    assert np.allclose(preds, loaded_preds)
