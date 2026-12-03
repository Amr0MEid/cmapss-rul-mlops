"""Evaluation and error analysis script for trained CNNBiGRURUL checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.data.validate import DEFAULT_CONFIG_PATH, load_data_config
from src.features.regime_scaler import RegimeConditionedScaler
from src.features.windowing import (
    DEFAULT_TRAIN_CONFIG_PATH,
    create_sliding_windows,
    extract_last_windows,
    load_train_config,
)
from src.models.architectures import CNNBiGRURUL
from src.models.losses import compute_rul_metrics
from src.train import resolve_device


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[CNNBiGRURUL, dict[str, Any]]:
    """Load a CNNBiGRURUL checkpoint safely with weights_only=True."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_cfg = checkpoint["model_config"]
    model = CNNBiGRURUL(**model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def _predict_deterministic(
    model: CNNBiGRURUL,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    max_rul: float = 125.0,
) -> np.ndarray:
    """Run batched deterministic forward predictions clipped to [0, max_rul]."""
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).to(device)
            out = model(batch).detach().cpu().numpy()
            preds.append(out)
    return np.clip(np.concatenate(preds, axis=0), 0.0, max_rul).astype(np.float64)


def _predict_mc_dropout(
    model: CNNBiGRURUL,
    x: np.ndarray,
    device: torch.device,
    n_samples: int,
    batch_size: int = 512,
    max_rul: float = 125.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched MC Dropout predictions returning clipped mean and epistemic std."""
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start : start + batch_size]).to(device)
        mean_t, std_t = model.predict_with_uncertainty(batch, n_samples=n_samples)
        means.append(mean_t.detach().cpu().numpy())
        stds.append(std_t.detach().cpu().numpy())

    mean_arr = np.clip(np.concatenate(means, axis=0), 0.0, max_rul).astype(np.float64)
    std_arr = np.concatenate(stds, axis=0).astype(np.float64)
    return mean_arr, std_arr


def _safe_correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute finite Pearson and Spearman correlations, returning 0.0 on constant inputs."""
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0, 0.0

    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman_res = stats.spearmanr(x, y)
    spearman = float(spearman_res.statistic)
    if not np.isfinite(pearson):
        pearson = 0.0
    if not np.isfinite(spearman):
        spearman = 0.0
    return pearson, spearman


def analyze_predictions(
    engine_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std: np.ndarray,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute early vs. late error breakdown, worst engines, and uncertainty correlation."""
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    std_arr = np.asarray(y_std, dtype=np.float64).reshape(-1)
    eng_arr = np.asarray(engine_ids, dtype=int).reshape(-1)

    if not (len(true_arr) == len(pred_arr) == len(std_arr) == len(eng_arr)):
        raise ValueError("Mismatched array lengths in analyze_predictions.")

    errors = pred_arr - true_arr
    abs_errors = np.abs(errors)
    exponents = np.clip(np.where(errors < 0.0, -errors / 13.0, errors / 10.0), 0.0, 50.0)
    penalties = np.expm1(exponents)

    def _slice_stats(mask: np.ndarray) -> dict[str, float | int]:
        count = int(np.sum(mask))
        if count == 0:
            return {
                "count": 0,
                "fraction": 0.0,
                "mae": 0.0,
                "rmse": 0.0,
                "nasa_score": 0.0,
            }
        err_slice = errors[mask]
        return {
            "count": count,
            "fraction": float(count / len(errors)),
            "mae": float(np.mean(np.abs(err_slice))),
            "rmse": float(np.sqrt(np.mean(np.square(err_slice)))),
            "nasa_score": float(np.sum(penalties[mask])),
        }

    early_mask = errors < 0.0
    late_mask = errors > 0.0
    exact_mask = errors == 0.0

    worst_order = np.argsort(-penalties, kind="mergesort")[:top_k]
    worst_engines: list[dict[str, Any]] = []
    for idx in worst_order:
        err_val = float(errors[idx])
        direction = "late" if err_val > 0 else ("early" if err_val < 0 else "exact")
        worst_engines.append(
            {
                "engine_id": int(eng_arr[idx]),
                "y_true": float(true_arr[idx]),
                "y_pred": float(pred_arr[idx]),
                "mc_std": float(std_arr[idx]),
                "error": err_val,
                "abs_error": float(abs_errors[idx]),
                "nasa_penalty": float(penalties[idx]),
                "direction": direction,
            }
        )

    pearson_r, spearman_r = _safe_correlation(std_arr, abs_errors)

    return {
        "num_engines": int(len(eng_arr)),
        "early_vs_late": {
            "early": _slice_stats(early_mask),
            "late": _slice_stats(late_mask),
            "exact": _slice_stats(exact_mask),
        },
        "uncertainty": {
            "mean_std": float(np.mean(std_arr)),
            "median_std": float(np.median(std_arr)),
            "max_std": float(np.max(std_arr)),
            "pearson_corr_with_abs_error": pearson_r,
            "spearman_corr_with_abs_error": spearman_r,
        },
        "worst_engines": worst_engines,
    }


def evaluate_subset(
    subset: str = "FD002",
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    artifacts_dir: str | Path | None = None,
    device: str | None = None,
    mc_samples: int | None = None,
) -> dict[str, Any]:
    """Evaluate trained CNNBiGRURUL checkpoint on validation and test splits."""
    data_cfg = load_data_config(data_config_path)
    train_cfg = load_train_config(train_config_path)

    exp_cfg = train_cfg.get("experiment", {})
    train_params = train_cfg.get("training", {})
    model_cfg = train_cfg.get("model", {})

    base_artifacts = Path(
        artifacts_dir
        if artifacts_dir is not None
        else train_params.get("artifacts_dir", exp_cfg.get("artifacts_dir", "artifacts"))
    )
    subset_dir = base_artifacts / subset

    device_pref = str(
        device if device is not None else train_params.get("device", exp_cfg.get("device", "auto"))
    )
    torch_device = resolve_device(device_pref)

    model, checkpoint = load_checkpoint_model(subset_dir / "best_model.pt", device=torch_device)
    scaler = RegimeConditionedScaler.load(subset_dir / "regime_scaler.joblib")

    feat_cfg = checkpoint["feature_config"]
    max_rul = float(checkpoint.get("max_rul", data_cfg["preprocessing"]["max_rul"]))
    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    tgt_col = str(feat_cfg["target_col"])
    sensor_cols = [str(c) for c in feat_cfg["sensor_columns"]]
    window_size = int(feat_cfg["window_size"])
    stride = int(feat_cfg["stride"])

    resolved_mc = int(
        mc_samples if mc_samples is not None else model_cfg.get("mc_dropout_samples", 30)
    )

    proc_dir = Path(data_cfg["paths"]["processed_dir"])
    val_df = pd.read_csv(proc_dir / f"val_{subset}.csv")
    test_df = pd.read_csv(proc_dir / f"test_{subset}.csv")

    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    x_val_win, y_val_win = create_sliding_windows(
        val_scaled,
        window_size=window_size,
        stride=stride,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
    )
    val_win_preds = _predict_deterministic(model, x_val_win, device=torch_device, max_rul=max_rul)
    val_win_metrics = compute_rul_metrics(y_val_win, val_win_preds)

    x_val_last, y_val_last = extract_last_windows(
        val_scaled,
        window_size=window_size,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
        pad_mode="edge",
    )
    val_engine_ids = np.sort(val_scaled[eng_col].unique())
    val_last_mean, val_last_std = _predict_mc_dropout(
        model,
        x_val_last,
        device=torch_device,
        n_samples=resolved_mc,
        max_rul=max_rul,
    )
    val_last_metrics = compute_rul_metrics(y_val_last, val_last_mean)
    val_analysis = analyze_predictions(val_engine_ids, y_val_last, val_last_mean, val_last_std)

    x_test, y_test = extract_last_windows(
        test_scaled,
        window_size=window_size,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
        pad_mode="edge",
    )
    test_engine_ids = np.sort(test_scaled[eng_col].unique())
    test_mean, test_std = _predict_mc_dropout(
        model,
        x_test,
        device=torch_device,
        n_samples=resolved_mc,
        max_rul=max_rul,
    )
    test_metrics = compute_rul_metrics(y_test, test_mean)
    test_analysis = analyze_predictions(test_engine_ids, y_test, test_mean, test_std)

    report: dict[str, Any] = {
        "subset": subset,
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "mc_dropout_samples": resolved_mc,
        "metrics": {
            "val_windows": val_win_metrics,
            "val_last": val_last_metrics,
            "test": test_metrics,
        },
        "error_analysis": {
            "val_last": val_analysis,
            "test": test_analysis,
        },
    }

    report_path = subset_dir / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    return report


def main() -> None:
    """CLI entrypoint for evaluating a trained C-MAPSS model."""
    parser = argparse.ArgumentParser(description="Evaluate CNNBiGRURUL checkpoint on C-MAPSS.")
    parser.add_argument("--subset", type=str, default="FD002", help="Subset (e.g. FD002, FD004).")
    parser.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to data_config.yaml.",
    )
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
    parser.add_argument("--device", type=str, default=None, help="Device override.")
    parser.add_argument("--mc-samples", type=int, default=None, help="MC Dropout samples.")
    args = parser.parse_args()

    report = evaluate_subset(
        subset=args.subset,
        data_config_path=args.data_config,
        train_config_path=args.train_config,
        artifacts_dir=args.artifacts_dir,
        device=args.device,
        mc_samples=args.mc_samples,
    )
    for split_name, m in report["metrics"].items():
        print(
            f"[{args.subset} | {split_name}] "
            f"RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, NASA_Score={m['nasa_score']:.4f}"
        )

    test_ea = report["error_analysis"]["test"]
    early = test_ea["early_vs_late"]["early"]
    late = test_ea["early_vs_late"]["late"]
    unc = test_ea["uncertainty"]
    print(
        f"[{args.subset} | test error analysis] "
        f"early={early['count']} (MAE={early['mae']:.2f}, NASA={early['nasa_score']:.1f}) | "
        f"late={late['count']} (MAE={late['mae']:.2f}, NASA={late['nasa_score']:.1f}) | "
        f"mean_std={unc['mean_std']:.3f} | "
        f"pearson_r={unc['pearson_corr_with_abs_error']:.3f}"
    )


if __name__ == "__main__":
    main()
