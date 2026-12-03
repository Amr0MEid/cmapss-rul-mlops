"""Offline unit tests for ONNX export, checker validation, and ORT parity."""

from __future__ import annotations

from pathlib import Path

import onnx
import torch

from src.export_onnx import export_model_to_onnx, verify_onnx_equivalence
from src.models.architectures import CNNBiGRURUL


def _make_tiny_model() -> CNNBiGRURUL:
    """Create a small deterministic CNNBiGRURUL model for offline ONNX tests."""
    torch.manual_seed(123)
    return CNNBiGRURUL(
        num_features=5,
        conv_channels=(8, 8),
        kernel_size=3,
        gru_hidden_size=8,
        gru_num_layers=2,
        head_hidden_size=8,
        dropout=0.2,
        mc_dropout_samples=5,
    ).eval()


def test_onnx_export_and_checker_validates_model(tmp_path: Path) -> None:
    """Exported ONNX artifact must pass onnx.checker.check_model cleanly."""
    model = _make_tiny_model()
    onnx_path = export_model_to_onnx(
        model=model,
        output_path=tmp_path / "tiny_model.onnx",
        window_size=12,
        num_features=5,
    )
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0

    loaded = onnx.load(str(onnx_path))
    onnx.checker.check_model(loaded, full_check=True)


def test_onnx_dynamic_batch_and_pytorch_numerical_parity(tmp_path: Path) -> None:
    """ONNX Runtime supports dynamic batch sizes and matches PyTorch within 1e-4."""
    model = _make_tiny_model()
    onnx_path = export_model_to_onnx(
        model=model,
        output_path=tmp_path / "tiny_dynamic.onnx",
        window_size=12,
        num_features=5,
    )

    results = verify_onnx_equivalence(
        model=model,
        onnx_path=onnx_path,
        window_size=12,
        num_features=5,
        batch_sizes=(1, 4, 9),
        atol=1e-4,
        rtol=1e-4,
    )
    assert results["passed"] is True
    assert results["max_abs_diff"] < 1e-4
    assert results["batches"]["1"]["shape"] == [1]
    assert results["batches"]["4"]["shape"] == [4]
    assert results["batches"]["9"]["shape"] == [9]
