"""LightGBM tabular baseline over sliding-window summaries for C-MAPSS RUL."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.validate import DEFAULT_CONFIG_PATH, load_data_config
from src.features.regime_scaler import RegimeConditionedScaler
from src.features.windowing import (
    DEFAULT_TRAIN_CONFIG_PATH,
    create_sliding_windows,
    extract_last_windows,
    load_train_config,
)
from src.models.losses import compute_rul_metrics


def summarize_windows(x: np.ndarray) -> np.ndarray:
    """Convert 3D windows (N, W, F) into 2D tabular statistics (N, 6 * F).

    Extracts last step, mean, standard deviation, min, max, and OLS linear trend
    per feature across each window.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (N, W, F), got shape {arr.shape}.")

    num_windows, window_size, num_features = arr.shape
    if num_windows == 0:
        return np.empty((0, 6 * num_features), dtype=np.float32)

    last_vals = arr[:, -1, :]
    mean_vals = arr.mean(axis=1)
    std_vals = arr.std(axis=1)
    min_vals = arr.min(axis=1)
    max_vals = arr.max(axis=1)

    if window_size < 2:
        slope_vals = np.zeros_like(last_vals, dtype=np.float32)
    else:
        t = np.arange(window_size, dtype=np.float64) - (window_size - 1) / 2.0
        denom = float(np.dot(t, t))
        slope_vals = (
            np.tensordot(arr.astype(np.float64, copy=False), t, axes=([1], [0])) / denom
        ).astype(np.float32)

    return np.concatenate(
        [last_vals, mean_vals, std_vals, min_vals, max_vals, slope_vals],
        axis=1,
    ).astype(np.float32, copy=False)


class LightGBMBaseline:
    """LightGBM RUL regressor operating on summary statistics of 3D windows."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        cfg = dict(params or {})
        self.early_stopping_rounds = int(cfg.pop("early_stopping_rounds", 50))

        default_params: dict[str, Any] = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
        }
        default_params.update(cfg)
        self.params = default_params
        self.model = lgb.LGBMRegressor(**self.params)
        self.is_fitted_: bool = False

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> LightGBMBaseline:
        """Fit LightGBM on summarized window features, optionally with early stopping."""
        x_train_tab = summarize_windows(x_train)
        y_train_arr = np.asarray(y_train, dtype=np.float32).reshape(-1)

        fit_kwargs: dict[str, Any] = {}
        if x_val is not None and y_val is not None:
            x_val_tab = summarize_windows(x_val)
            y_val_arr = np.asarray(y_val, dtype=np.float32).reshape(-1)
            fit_kwargs["eval_set"] = [(x_val_tab, y_val_arr)]
            fit_kwargs["eval_metric"] = "rmse"
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]

        self.model.fit(x_train_tab, y_train_arr, **fit_kwargs)
        self.is_fitted_ = True
        return self

    def predict(
        self,
        x: np.ndarray,
        clip_min: float | None = 0.0,
        clip_max: float | None = None,
    ) -> np.ndarray:
        """Predict RUL for 3D windows with optional non-negative / max_rul clipping."""
        if not self.is_fitted_:
            raise RuntimeError("LightGBMBaseline must be fitted before calling predict.")
        x_tab = summarize_windows(x)
        preds = np.asarray(self.model.predict(x_tab), dtype=np.float32).reshape(-1)
        if clip_min is not None or clip_max is not None:
            preds = np.clip(preds, clip_min, clip_max).astype(np.float32, copy=False)
        return preds

    def evaluate(
        self,
        x: np.ndarray,
        y_true: np.ndarray,
        clip_min: float | None = 0.0,
        clip_max: float | None = None,
    ) -> dict[str, float]:
        """Predict on windows and return RMSE, MAE, and NASA Score."""
        y_pred = self.predict(x, clip_min=clip_min, clip_max=clip_max)
        return compute_rul_metrics(y_true, y_pred)

    def save(self, path: str | Path) -> Path:
        """Save fitted LightGBMBaseline to disk via joblib."""
        if not self.is_fitted_:
            raise RuntimeError("LightGBMBaseline must be fitted before saving.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> LightGBMBaseline:
        """Load a saved LightGBMBaseline artifact from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Saved LightGBMBaseline not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls) or not obj.is_fitted_:
            raise ValueError(f"Loaded object from {in_path} is not a fitted {cls.__name__}.")
        return obj


def run_baseline_benchmark(
    subset: str = "FD002",
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    save_path: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Train and evaluate LightGBMBaseline on processed C-MAPSS splits without leakage."""
    data_cfg = load_data_config(data_config_path)
    train_cfg = load_train_config(train_config_path)

    proc_dir = Path(data_cfg["paths"]["processed_dir"])
    max_rul = float(data_cfg.get("preprocessing", {}).get("max_rul", 125))
    feat_cfg = train_cfg["features"]
    seed = int(train_cfg.get("experiment", {}).get("random_seed", 42))

    train_df = pd.read_csv(proc_dir / f"train_{subset}.csv")
    val_df = pd.read_csv(proc_dir / f"val_{subset}.csv")
    test_df = pd.read_csv(proc_dir / f"test_{subset}.csv")

    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    tgt_col = str(feat_cfg["target_col"])
    op_cols = list(feat_cfg["operational_settings"])
    sensor_cols = list(feat_cfg["sensor_columns"])
    window_size = int(feat_cfg["window_size"])
    stride = int(feat_cfg["stride"])
    n_regimes = int(feat_cfg["n_regimes"])

    # Fit scaler strictly on training data to prevent validation/test leakage.
    scaler = RegimeConditionedScaler(
        n_regimes=n_regimes,
        op_cols=op_cols,
        sensor_cols=sensor_cols,
        random_state=seed,
    )
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    x_train, y_train = create_sliding_windows(
        train_scaled,
        window_size=window_size,
        stride=stride,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
    )
    x_val, y_val = create_sliding_windows(
        val_scaled,
        window_size=window_size,
        stride=stride,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
    )
    x_val_last, y_val_last = extract_last_windows(
        val_scaled,
        window_size=window_size,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
        pad_mode="edge",
    )
    x_test, y_test = extract_last_windows(
        test_scaled,
        window_size=window_size,
        feature_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
        target_col=tgt_col,
        pad_mode="edge",
    )

    baseline = LightGBMBaseline(params=train_cfg.get("baseline", {}))
    baseline.fit(x_train, y_train, x_val=x_val, y_val=y_val)

    val_window_metrics = baseline.evaluate(x_val, y_val, clip_max=max_rul)
    val_last_metrics = baseline.evaluate(x_val_last, y_val_last, clip_max=max_rul)
    test_metrics = baseline.evaluate(x_test, y_test, clip_max=max_rul)

    if save_path is not None:
        baseline.save(save_path)

    return {
        "val_windows": val_window_metrics,
        "val_last": val_last_metrics,
        "test": test_metrics,
    }


def main() -> None:
    """CLI entrypoint for benchmarking LightGBMBaseline on a C-MAPSS subset."""
    parser = argparse.ArgumentParser(description="Benchmark LightGBM baseline on C-MAPSS splits.")
    parser.add_argument("--subset", type=str, default="FD002", help="Dataset subset (e.g. FD002).")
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
        "--save-path",
        type=Path,
        default=None,
        help="Optional path to save fitted baseline model.",
    )
    args = parser.parse_args()

    results = run_baseline_benchmark(
        subset=args.subset,
        data_config_path=args.data_config,
        train_config_path=args.train_config,
        save_path=args.save_path,
    )
    for split_name, metrics in results.items():
        print(
            f"[{args.subset} | {split_name}] "
            f"RMSE={metrics['rmse']:.4f}, "
            f"MAE={metrics['mae']:.4f}, "
            f"NASA_Score={metrics['nasa_score']:.4f}"
        )


if __name__ == "__main__":
    main()
