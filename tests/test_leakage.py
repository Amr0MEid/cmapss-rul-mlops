"""Offline unit tests for group-splitting leakage prevention and Pandera schema validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

try:
    from pandera.errors import SchemaError, SchemaErrors
except ImportError:  # pragma: no cover
    from pandera.errors import SchemaError

    SchemaErrors = SchemaError

from src.data.split import split_train_val
from src.data.validate import (
    compute_piecewise_rul,
    validate_processed_data,
    validate_raw_data,
)


def _make_synthetic_cmapss_df(
    num_engines: int = 10,
    cycles_per_engine: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a small synthetic C-MAPSS-like raw DataFrame for offline tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int]] = []
    for engine_id in range(1, num_engines + 1):
        for cycle in range(1, cycles_per_engine + 1):
            row: dict[str, float | int] = {
                "engine_id": engine_id,
                "cycle": cycle,
                "op_setting_1": float(rng.normal(0.0, 1.0)),
                "op_setting_2": float(rng.normal(0.0, 0.01)),
                "op_setting_3": 100.0,
            }
            for s_idx in range(1, 22):
                row[f"sensor_{s_idx}"] = float(rng.normal(500.0, 5.0))
            rows.append(row)
    return pd.DataFrame(rows)


def test_zero_engine_id_overlap_between_train_and_val() -> None:
    """Train and validation splits must share zero engine_id values."""
    df = _make_synthetic_cmapss_df(num_engines=12, cycles_per_engine=15)
    df_rul = compute_piecewise_rul(df, max_rul=125)

    train_df, val_df = split_train_val(df_rul, val_size=0.25, random_state=42)

    train_engines = set(train_df["engine_id"].unique())
    val_engines = set(val_df["engine_id"].unique())

    assert len(train_engines) > 0
    assert len(val_engines) > 0
    assert train_engines.isdisjoint(val_engines)


def test_all_cycles_of_engine_stay_together_in_same_split() -> None:
    """Every cycle of a given engine_id must remain intact in a single split."""
    df = _make_synthetic_cmapss_df(num_engines=10, cycles_per_engine=18)
    df_rul = compute_piecewise_rul(df, max_rul=125)

    train_df, val_df = split_train_val(df_rul, val_size=0.2, random_state=42)

    assert len(train_df) + len(val_df) == len(df_rul)

    expected_cycles_by_engine = {
        eng_id: set(group["cycle"].tolist())
        for eng_id, group in df_rul.groupby("engine_id")
    }

    for split_df in (train_df, val_df):
        for eng_id, group in split_df.groupby("engine_id"):
            assert set(group["cycle"].tolist()) == expected_cycles_by_engine[eng_id]


def test_pandera_validation_passes_on_valid_data() -> None:
    """Valid synthetic raw and processed DataFrames pass Pandera schema checks."""
    raw_df = _make_synthetic_cmapss_df(num_engines=4, cycles_per_engine=150)
    validated_raw = validate_raw_data(raw_df)
    assert validated_raw.shape == raw_df.shape

    processed_df = compute_piecewise_rul(validated_raw, max_rul=125)
    validated_processed = validate_processed_data(processed_df)
    assert validated_processed["RUL"].max() <= 125
    assert validated_processed["RUL"].min() >= 0


def test_pandera_validation_fails_on_negative_cycle() -> None:
    """Negative or zero cycle values must fail Pandera validation."""
    malformed_df = _make_synthetic_cmapss_df(num_engines=3, cycles_per_engine=5)
    malformed_df.loc[0, "cycle"] = -1

    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_data(malformed_df)


def test_pandera_validation_fails_on_missing_sensor_column() -> None:
    """Dropping a required sensor column must fail Pandera validation."""
    malformed_df = _make_synthetic_cmapss_df(num_engines=3, cycles_per_engine=5)
    malformed_df = malformed_df.drop(columns=["sensor_21"])

    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_data(malformed_df)


def test_pandera_validation_fails_on_nan_values() -> None:
    """NaN values in sensor measurements must fail Pandera validation."""
    malformed_df = _make_synthetic_cmapss_df(num_engines=3, cycles_per_engine=5)
    malformed_df.loc[2, "sensor_5"] = np.nan

    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_data(malformed_df)


def test_pandera_validation_fails_on_invalid_engine_id() -> None:
    """Non-positive engine_id must fail Pandera validation."""
    malformed_df = _make_synthetic_cmapss_df(num_engines=3, cycles_per_engine=5)
    malformed_df.loc[0, "engine_id"] = 0

    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_data(malformed_df)
