"""ONNX export and ONNX Runtime numerical equivalence verification."""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.evaluate import load_checkpoint_model
from src.features.windowing import DEFAULT_TRAIN_CONFIG_PATH, load_train_config
from src.models.architectures import CNNBiGRURUL


def export_model_to_onnx(
    model: CNNBiGRURUL,
    output_path: str | Path,
    window_size: int = 30,
    num_features: int = 21,
) -> Path:
    """Export CNNBiGRURUL to ONNX with dynamic batch dimension and validate with onnx.checker."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.randn(2, window_size, num_features, dtype=torch.float32)

    try:
        batch_dim = torch.export.Dim("batch_size", min=1)
        torch.onnx.export(
            cpu_model,
            (dummy_input,),
            str(out_path),
            input_names=["input"],
            output_names=["rul"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
    except Exception:
        torch.onnx.export(
            cpu_model,
            (dummy_input,),
            str(out_path),
            input_names=["input"],
            output_names=["rul"],
            dynamic_axes={"input": {0: "batch_size"}, "rul": {0: "batch_size"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model, full_check=True)
    return out_path


def verify_onnx_equivalence(
    model: CNNBiGRURUL,
    onnx_path: str | Path,
    window_size: int = 30,
    num_features: int = 21,
    batch_sizes: Sequence[int] = (1, 4, 16),
    atol: float = 1e-4,
    rtol: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify ONNX Runtime outputs match PyTorch across dynamic batch sizes."""
    cpu_model = copy.deepcopy(model).cpu().eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    rng = np.random.default_rng(seed)
    batch_results: dict[str, dict[str, Any]] = {}
    max_abs_diff = 0.0

    for bs in batch_sizes:
        np_input = rng.normal(0.0, 1.0, size=(bs, window_size, num_features)).astype(np.float32)
        with torch.no_grad():
            pt_out = cpu_model(torch.from_numpy(np_input)).numpy()
        ort_out = np.asarray(session.run(None, {input_name: np_input})[0], dtype=np.float32)

        if pt_out.shape != (bs,) or ort_out.shape != (bs,):
            raise AssertionError(
                f"Expected shape ({bs},), got PyTorch={pt_out.shape}, ONNX={ort_out.shape}."
            )

        abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        max_abs_diff = max(max_abs_diff, abs_diff)
        is_close = bool(np.allclose(pt_out, ort_out, atol=atol, rtol=rtol))
        if not is_close:
            raise AssertionError(
                f"ONNX numerical mismatch at batch_size={bs}: "
                f"max_abs_diff={abs_diff:.6e} (atol={atol}, rtol={rtol})."
            )
        batch_results[str(bs)] = {"shape": list(ort_out.shape), "max_abs_diff": abs_diff}

    return {
        "passed": True,
        "atol": float(atol),
        "rtol": float(rtol),
        "max_abs_diff": float(max_abs_diff),
        "batches": batch_results,
    }


def export_subset_onnx(
    subset: str = "FD002",
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    artifacts_dir: str | Path | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Load saved checkpoint for subset, export ONNX, and verify numerical parity."""
    train_cfg = load_train_config(train_config_path)
    exp_cfg = train_cfg.get("experiment", {})
    train_params = train_cfg.get("training", {})

    base_artifacts = Path(
        artifacts_dir
        if artifacts_dir is not None
        else train_params.get("artifacts_dir", exp_cfg.get("artifacts_dir", "artifacts"))
    )
    subset_dir = base_artifacts / subset

    model, checkpoint = load_checkpoint_model(
        subset_dir / "best_model.pt",
        device=torch.device("cpu"),
    )
    feat_cfg = checkpoint["feature_config"]
    window_size = int(feat_cfg["window_size"])
    num_features = int(checkpoint["model_config"]["num_features"])

    onnx_path = export_model_to_onnx(
        model=model,
        output_path=subset_dir / "model.onnx",
        window_size=window_size,
        num_features=num_features,
    )
    verification = verify_onnx_equivalence(
        model=model,
        onnx_path=onnx_path,
        window_size=window_size,
        num_features=num_features,
        atol=atol,
        rtol=rtol,
    )

    report = {
        "subset": subset,
        "onnx_path": str(onnx_path),
        "file_size_bytes": int(onnx_path.stat().st_size),
        "window_size": window_size,
        "num_features": num_features,
        "verification": verification,
    }
    report_path = subset_dir / "onnx_export_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    return report


def main() -> None:
    """CLI entrypoint for exporting and verifying a trained model in ONNX format."""
    parser = argparse.ArgumentParser(description="Export CNNBiGRURUL checkpoint to ONNX.")
    parser.add_argument("--subset", type=str, default="FD002", help="Subset (e.g. FD002, FD004).")
    parser.add_argument(
        "--train-config",
        type=Path,
        default=DEFAULT_TRAIN_CONFIG_PATH,
        help="Path to train_config.yaml.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Override base artifacts directory.",
    )
    parser.add_argument("--atol", type=float, default=1e-4, help="Absolute tolerance.")
    parser.add_argument("--rtol", type=float, default=1e-4, help="Relative tolerance.")
    args = parser.parse_args()

    report = export_subset_onnx(
        subset=args.subset,
        train_config_path=args.train_config,
        artifacts_dir=args.artifacts_dir,
        atol=args.atol,
        rtol=args.rtol,
    )
    ver = report["verification"]
    print(
        f"[{args.subset}] Exported ONNX -> {report['onnx_path']} "
        f"({report['file_size_bytes']} bytes) | "
        f"passed={ver['passed']} | max_abs_diff={ver['max_abs_diff']:.6e}"
    )


if __name__ == "__main__":
    main()
