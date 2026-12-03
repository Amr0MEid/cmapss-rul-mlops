"""Offline unit tests for RegimeConditionedScaler and engine-isolated sliding windowing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.validate import load_data_config
from src.features import (
    RegimeConditionedScaler,
    create_sliding_windows,
    extract_last_windows,
    load_train_config,
)


def _make_multi_regime_df(
    n_rows_per_regime: int = 30,
    seed: int = 42,
    shift_val: float = 0.0,
    include_constant_sensor: bool = True,
) -> pd.DataFrame:
    """Create a synthetic multi-regime C-MAPSS-like DataFrame."""
    rng = np.random.default_rng(seed)
    regime_centers = [
        (0.0, 0.0, 100.0),
        (20.0, 0.7, 100.0),
        (42.0, 0.84, 60.0),
    ]
    rows: list[dict[str, float | int]] = []
    engine_id = 1
    cycle = 1

    for r_idx, (op1, op2, op3) in enumerate(regime_centers):
        for i in range(n_rows_per_regime):
            row: dict[str, float | int] = {
                "engine_id": engine_id,
                "cycle": cycle,
                "op_setting_1": float(op1 + rng.normal(0.0, 0.05)),
                "op_setting_2": float(op2 + rng.normal(0.0, 0.002)),
                "op_setting_3": float(op3),
            }
            for s_idx in range(1, 22):
                if include_constant_sensor and s_idx == 1:
                    row[f"sensor_{s_idx}"] = 518.67
                elif s_idx == 2:
                    # Constant within regime 0, varying in regimes 1 and 2
                    row[f"sensor_{s_idx}"] = (
                        300.0 if r_idx == 0 else float(300.0 + r_idx * 50.0 + i + shift_val)
                    )
                else:
                    row[f"sensor_{s_idx}"] = float(
                        100.0 * (r_idx + 1) + s_idx + rng.normal(0.0, 2.0) + shift_val
                    )
            rows.append(row)
            cycle += 1
        engine_id += 1
        cycle = 1

    return pd.DataFrame(rows)


def _make_identifiable_engines_df(
    engine_cycles: dict[int, int],
    num_features: int = 4,
    shuffle: bool = False,
    seed: int = 7,
) -> tuple[pd.DataFrame, list[str]]:
    """Create synthetic engines where feature_0 encodes (engine_id * 1000 + cycle)."""
    feature_cols = [f"sensor_{i}" for i in range(1, num_features + 1)]
    rows: list[dict[str, float | int]] = []
    for eng_id, total_cycles in engine_cycles.items():
        for cyc in range(1, total_cycles + 1):
            row: dict[str, float | int] = {
                "engine_id": eng_id,
                "cycle": cyc,
                "RUL": float(total_cycles - cyc),
            }
            row["sensor_1"] = float(eng_id * 1000 + cyc)
            for f_idx, col in enumerate(feature_cols[1:], start=2):
                row[col] = float(eng_id * 100 + f_idx * 10 + cyc)
            rows.append(row)

    df = pd.DataFrame(rows)
    if shuffle:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df, feature_cols


def test_sliding_window_exact_shapes_for_strides() -> None:
    """Sliding windows must match expected (N, window_size, num_features) and (N,) shapes."""
    engine_cycles = {1: 12, 2: 15, 3: 5}
    df, feature_cols = _make_identifiable_engines_df(engine_cycles, num_features=5)

    # window_size=6, stride=1: engine 1 -> 7, engine 2 -> 10, engine 3 (<6) -> 0
    x_s1, y_s1 = create_sliding_windows(
        df,
        window_size=6,
        stride=1,
        feature_cols=feature_cols,
    )
    assert x_s1.shape == (17, 6, 5)
    assert y_s1.shape == (17,)
    assert x_s1.dtype == np.float32
    assert y_s1.dtype == np.float32

    # window_size=6, stride=2: engine 1 -> len(range(0, 7, 2))=4, engine 2 -> len(range(0, 10, 2))=5
    x_s2, y_s2 = create_sliding_windows(
        df,
        window_size=6,
        stride=2,
        feature_cols=feature_cols,
    )
    assert x_s2.shape == (9, 6, 5)
    assert y_s2.shape == (9,)


def test_sliding_window_engine_isolation_and_target_alignment() -> None:
    """No window may mix rows from two engines, and y must match each window's final cycle RUL."""
    engine_cycles = {1: 10, 2: 11, 3: 9}
    df, feature_cols = _make_identifiable_engines_df(
        engine_cycles,
        num_features=3,
        shuffle=True,
    )

    window_size = 4
    x_win, y_win = create_sliding_windows(
        df,
        window_size=window_size,
        stride=1,
        feature_cols=feature_cols,
    )

    assert x_win.shape == (7 + 8 + 6, window_size, 3)
    for idx in range(x_win.shape[0]):
        encoded = x_win[idx, :, 0]
        engine_ids = np.floor(encoded / 1000.0).astype(int)
        cycles = np.round(encoded - engine_ids * 1000.0).astype(int)

        assert len(np.unique(engine_ids)) == 1
        eng_id = int(engine_ids[0])
        assert np.array_equal(cycles, np.arange(cycles[0], cycles[0] + window_size))

        expected_rul = float(engine_cycles[eng_id] - cycles[-1])
        assert y_win[idx] == pytest.approx(expected_rul)


def test_extract_last_windows_and_short_engine_left_padding() -> None:
    """Last-window extraction returns 1 window per engine and left-pads short engines."""
    engine_cycles = {1: 8, 2: 3}
    df, feature_cols = _make_identifiable_engines_df(engine_cycles, num_features=3, shuffle=True)

    x_edge, y_edge = extract_last_windows(
        df,
        window_size=5,
        feature_cols=feature_cols,
        pad_mode="edge",
    )
    assert x_edge.shape == (2, 5, 3)
    assert y_edge.shape == (2,)
    assert np.array_equal(
        x_edge[0, :, 0],
        np.array([1004, 1005, 1006, 1007, 1008], dtype=np.float32),
    )
    assert np.array_equal(
        x_edge[1, :, 0],
        np.array([2001, 2001, 2001, 2002, 2003], dtype=np.float32),
    )
    assert np.allclose(y_edge, np.array([0.0, 0.0], dtype=np.float32))

    x_zero, y_zero = extract_last_windows(
        df,
        window_size=5,
        feature_cols=feature_cols,
        pad_mode="zero",
    )
    assert np.array_equal(x_zero[1, :2, :], np.zeros((2, 3), dtype=np.float32))
    assert np.array_equal(x_zero[1, 2:, 0], np.array([2001, 2002, 2003], dtype=np.float32))
    assert np.allclose(y_zero, np.array([0.0, 0.0], dtype=np.float32))


def test_regime_scaler_leakage_free_and_constant_sensor_safe() -> None:
    """RegimeConditionedScaler fits on train only and keeps constant sensors finite."""
    train_df = _make_multi_regime_df(n_rows_per_regime=30, seed=10, shift_val=0.0)
    val_df = _make_multi_regime_df(n_rows_per_regime=15, seed=99, shift_val=100.0)

    scaler = RegimeConditionedScaler(n_regimes=3, random_state=42)
    with pytest.raises(RuntimeError):
        scaler.transform(train_df)

    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)

    sensor_cols = scaler.sensor_cols
    train_arr = train_scaled[sensor_cols].to_numpy()
    val_arr = val_scaled[sensor_cols].to_numpy()

    assert np.all(np.isfinite(train_arr))
    assert np.all(np.isfinite(val_arr))

    # Constant sensor_1 (518.67 across all rows) and regime-0-constant sensor_2 stay 0.0
    assert np.allclose(train_scaled["sensor_1"].to_numpy(), 0.0)
    assert np.allclose(val_scaled["sensor_1"].to_numpy(), 0.0)

    train_regimes = scaler.predict_regime(train_df)
    for r in range(3):
        mask = train_regimes == r
        assert np.allclose(train_scaled.loc[mask, "sensor_3"].mean(), 0.0, atol=1e-7)
        assert np.allclose(train_scaled.loc[mask, "sensor_3"].std(ddof=0), 1.0, atol=1e-7)

    # Validation set was shifted by +100.0, proving scaler did not refit on val_df
    assert val_scaled["sensor_3"].mean() > 10.0

    # Transform subset missing some regimes and empty DataFrame without errors
    single_regime_df = val_df.iloc[:5].copy()
    single_scaled = scaler.transform(single_regime_df)
    assert np.all(np.isfinite(single_scaled[sensor_cols].to_numpy()))

    empty_scaled = scaler.transform(val_df.iloc[:0])
    assert empty_scaled.empty


def test_regime_scaler_save_load_roundtrip(tmp_path: Path) -> None:
    """Saved RegimeConditionedScaler reloads identically and produces exact same outputs."""
    train_df = _make_multi_regime_df(n_rows_per_regime=20, seed=11)
    test_df = _make_multi_regime_df(n_rows_per_regime=10, seed=22, shift_val=5.0)

    scaler = RegimeConditionedScaler(n_regimes=3, random_state=42).fit(train_df)
    expected_scaled = scaler.transform(test_df)
    expected_regimes = scaler.predict_regime(test_df)

    artifact_path = scaler.save(tmp_path / "artifacts" / "regime_scaler.joblib")
    loaded = RegimeConditionedScaler.load(artifact_path)

    loaded_scaled = loaded.transform(test_df)
    loaded_regimes = loaded.predict_regime(test_df)

    assert np.array_equal(expected_regimes, loaded_regimes)
    assert np.allclose(
        expected_scaled[scaler.sensor_cols].to_numpy(),
        loaded_scaled[loaded.sensor_cols].to_numpy(),
    )


def test_train_config_aligned_with_data_config() -> None:
    """Feature parameters in train_config.yaml must align with data_config.yaml."""
    data_cfg = load_data_config()
    train_cfg = load_train_config()

    features_cfg = train_cfg["features"]
    assert features_cfg["n_regimes"] == 6
    assert features_cfg["window_size"] >= 1
    assert features_cfg["stride"] >= 1
    assert features_cfg["engine_col"] == data_cfg["columns"]["index"][0]
    assert features_cfg["cycle_col"] == data_cfg["columns"]["index"][1]
    assert features_cfg["target_col"] == data_cfg["columns"]["target"]
    assert features_cfg["operational_settings"] == data_cfg["columns"]["operational_settings"]
    assert features_cfg["sensor_columns"] == data_cfg["columns"]["sensors"]
