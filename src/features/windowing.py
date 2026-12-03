"""Engine-isolated sliding-window sequence generation for C-MAPSS RUL modeling."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.features.regime_scaler import DEFAULT_SENSOR_COLS

DEFAULT_TRAIN_CONFIG_PATH = Path("configs/train_config.yaml")


def load_train_config(config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH) -> dict[str, Any]:
    """Load training configuration YAML into a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Train config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in train config {path}, got {type(config).__name__}")
    return config


def _validate_window_args(
    df: pd.DataFrame,
    window_size: int,
    feature_cols: Sequence[str] | None,
    required_meta_cols: Sequence[str],
    pad_mode: str,
) -> list[str]:
    """Validate common windowing arguments and return resolved feature column list."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")
    if pad_mode not in {"edge", "zero"}:
        raise ValueError(f"pad_mode must be 'edge' or 'zero', got '{pad_mode}'.")

    cols = list(DEFAULT_SENSOR_COLS) if feature_cols is None else list(feature_cols)
    if not cols:
        raise ValueError("feature_cols must be non-empty.")

    missing = [col for col in [*required_meta_cols, *cols] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for windowing: {missing}")

    return cols


def _left_pad_sequence(feat_arr: np.ndarray, window_size: int, pad_mode: str) -> np.ndarray:
    """Left-pad a short trajectory (T < window_size) up to window_size."""
    pad_len = window_size - feat_arr.shape[0]
    if pad_len <= 0:
        return feat_arr
    if pad_mode == "edge":
        pad_block = np.repeat(feat_arr[:1], repeats=pad_len, axis=0)
    else:
        pad_block = np.zeros((pad_len, feat_arr.shape[1]), dtype=feat_arr.dtype)
    return np.concatenate([pad_block, feat_arr], axis=0)


def create_sliding_windows(
    df: pd.DataFrame,
    window_size: int = 30,
    stride: int = 1,
    feature_cols: Sequence[str] | None = None,
    engine_col: str = "engine_id",
    cycle_col: str = "cycle",
    target_col: str = "RUL",
    pad_short_engines: bool = False,
    pad_mode: str = "edge",
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences grouped strictly by engine_id and sorted by cycle.

    Returns ``(X, y)`` with ``X`` of shape ``(num_windows, window_size, num_features)``
    and ``y`` of shape ``(num_windows,)`` containing the target RUL at the last cycle
    of each window.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")

    cols = _validate_window_args(
        df=df,
        window_size=window_size,
        feature_cols=feature_cols,
        required_meta_cols=(engine_col, cycle_col, target_col),
        pad_mode=pad_mode,
    )
    num_features = len(cols)

    if df.empty:
        return (
            np.empty((0, window_size, num_features), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    sorted_df = df.sort_values([engine_col, cycle_col], kind="mergesort")
    windows_x: list[np.ndarray] = []
    windows_y: list[np.float32] = []

    for _, group in sorted_df.groupby(engine_col, sort=True):
        feat_arr = group[cols].to_numpy(dtype=np.float32, copy=False)
        rul_arr = group[target_col].to_numpy(dtype=np.float32, copy=False)
        num_cycles = feat_arr.shape[0]

        if num_cycles >= window_size:
            for start in range(0, num_cycles - window_size + 1, stride):
                end = start + window_size
                windows_x.append(feat_arr[start:end])
                windows_y.append(rul_arr[end - 1])
        elif pad_short_engines:
            padded = _left_pad_sequence(feat_arr, window_size=window_size, pad_mode=pad_mode)
            windows_x.append(padded)
            windows_y.append(rul_arr[-1])

    if not windows_x:
        return (
            np.empty((0, window_size, num_features), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    x_out = np.stack(windows_x, axis=0).astype(np.float32, copy=False)
    y_out = np.asarray(windows_y, dtype=np.float32)
    return x_out, y_out


def extract_last_windows(
    df: pd.DataFrame,
    window_size: int = 30,
    feature_cols: Sequence[str] | None = None,
    engine_col: str = "engine_id",
    cycle_col: str = "cycle",
    target_col: str | None = "RUL",
    pad_mode: str = "edge",
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Extract the final window per engine for test-set evaluation, left-padding short engines.

    Returns ``(X, y)`` when ``target_col`` is provided, or ``X`` alone when ``target_col`` is None.
    """
    meta_cols = (
        [engine_col, cycle_col]
        if target_col is None
        else [engine_col, cycle_col, target_col]
    )
    cols = _validate_window_args(
        df=df,
        window_size=window_size,
        feature_cols=feature_cols,
        required_meta_cols=meta_cols,
        pad_mode=pad_mode,
    )
    num_features = len(cols)

    if df.empty:
        empty_x = np.empty((0, window_size, num_features), dtype=np.float32)
        if target_col is None:
            return empty_x
        return empty_x, np.empty((0,), dtype=np.float32)

    sorted_df = df.sort_values([engine_col, cycle_col], kind="mergesort")
    windows_x: list[np.ndarray] = []
    windows_y: list[np.float32] = []

    for _, group in sorted_df.groupby(engine_col, sort=True):
        feat_arr = group[cols].to_numpy(dtype=np.float32, copy=False)
        if feat_arr.shape[0] >= window_size:
            window = feat_arr[-window_size:]
        else:
            window = _left_pad_sequence(feat_arr, window_size=window_size, pad_mode=pad_mode)
        windows_x.append(window)

        if target_col is not None:
            rul_arr = group[target_col].to_numpy(dtype=np.float32, copy=False)
            windows_y.append(rul_arr[-1])

    x_out = np.stack(windows_x, axis=0).astype(np.float32, copy=False)
    if target_col is None:
        return x_out
    y_out = np.asarray(windows_y, dtype=np.float32)
    return x_out, y_out
