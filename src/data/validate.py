"""Schema validation, C-MAPSS loading, and piecewise-linear RUL helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - fallback for older pandera versions
    import pandera as pa


DEFAULT_CONFIG_PATH = Path("configs/data_config.yaml")


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load data configuration YAML into a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Data config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in data config {path}, got {type(config).__name__}")
    return config


def get_raw_columns(config: dict[str, Any] | None = None) -> list[str]:
    """Return ordered list of raw C-MAPSS column names from config or defaults."""
    if config is None:
        index_cols = ["engine_id", "cycle"]
        op_cols = [f"op_setting_{i}" for i in range(1, 4)]
        sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    else:
        cols_cfg = config["columns"]
        index_cols = list(cols_cfg["index"])
        op_cols = list(cols_cfg["operational_settings"])
        sensor_cols = list(cols_cfg["sensors"])

    if len(index_cols) != 2 or len(op_cols) != 3 or len(sensor_cols) != 21:
        raise ValueError(
            "Expected 2 index cols, 3 operational settings, and 21 sensors; "
            f"got {len(index_cols)}, {len(op_cols)}, {len(sensor_cols)}."
        )
    return index_cols + op_cols + sensor_cols


def _base_column_schemas(
    config: dict[str, Any] | None = None,
) -> dict[str, pa.Column]:
    """Build Pandera column definitions shared by raw and processed schemas."""
    raw_cols = get_raw_columns(config)
    engine_col, cycle_col = raw_cols[0], raw_cols[1]
    feature_cols = raw_cols[2:]

    columns: dict[str, pa.Column] = {
        engine_col: pa.Column(
            int,
            checks=[pa.Check.ge(1)],
            nullable=False,
            coerce=True,
        ),
        cycle_col: pa.Column(
            int,
            checks=[pa.Check.ge(1)],
            nullable=False,
            coerce=True,
        ),
    }
    for col in feature_cols:
        columns[col] = pa.Column(
            float,
            nullable=False,
            coerce=True,
        )
    return columns


def build_raw_schema(config: dict[str, Any] | None = None) -> pa.DataFrameSchema:
    """Create Pandera schema for raw NASA C-MAPSS data."""
    return pa.DataFrameSchema(
        columns=_base_column_schemas(config),
        strict=True,
        coerce=True,
    )


def build_processed_schema(config: dict[str, Any] | None = None) -> pa.DataFrameSchema:
    """Create Pandera schema for processed NASA C-MAPSS data with target RUL."""
    columns = _base_column_schemas(config)
    target_col = "RUL" if config is None else config["columns"].get("target", "RUL")
    max_rul = 125 if config is None else config.get("preprocessing", {}).get("max_rul")

    rul_checks = [pa.Check.ge(0)]
    if max_rul is not None:
        rul_checks.append(pa.Check.le(max_rul))

    columns[target_col] = pa.Column(
        float,
        checks=rul_checks,
        nullable=False,
        coerce=True,
    )
    return pa.DataFrameSchema(
        columns=columns,
        strict=True,
        coerce=True,
    )


def validate_raw_data(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate a raw C-MAPSS DataFrame against the raw Pandera schema."""
    schema = build_raw_schema(config)
    return schema.validate(df)


def validate_processed_data(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Validate a processed C-MAPSS DataFrame (with RUL) against the processed schema."""
    schema = build_processed_schema(config)
    return schema.validate(df)


def load_cmapss_file(
    file_path: str | Path,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Load and validate a whitespace-delimited C-MAPSS train or test text file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"C-MAPSS data file not found: {path}")

    col_names = get_raw_columns(config)
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Drop any trailing all-NaN columns created by trailing whitespace in raw files.
    df = df.dropna(axis=1, how="all")

    if df.shape[1] != len(col_names):
        raise ValueError(
            f"Expected {len(col_names)} columns in {path}, found {df.shape[1]}."
        )
    df.columns = col_names
    return validate_raw_data(df, config=config)


def load_rul_file(file_path: str | Path) -> pd.Series:
    """Load a C-MAPSS RUL ground-truth file containing one integer per test engine."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"C-MAPSS RUL file not found: {path}")
    rul_df = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    if rul_df.shape[1] != 1:
        raise ValueError(f"Expected 1 column in RUL file {path}, found {rul_df.shape[1]}.")
    return rul_df.iloc[:, 0].astype(int)


def compute_piecewise_rul(
    df: pd.DataFrame,
    max_rul: int | None = 125,
    engine_col: str = "engine_id",
    cycle_col: str = "cycle",
    target_col: str = "RUL",
) -> pd.DataFrame:
    """Compute piecewise-linear (clipped) RUL labels for run-to-failure training trajectories."""
    result = df.copy()
    max_cycles = result.groupby(engine_col)[cycle_col].transform("max")
    rul = (max_cycles - result[cycle_col]).astype(float)
    if max_rul is not None:
        rul = rul.clip(upper=float(max_rul))
    result[target_col] = rul
    return result


def compute_test_rul(
    df_test: pd.DataFrame,
    rul_values: pd.Series,
    max_rul: int | None = 125,
    engine_col: str = "engine_id",
    cycle_col: str = "cycle",
    target_col: str = "RUL",
) -> pd.DataFrame:
    """Compute piecewise-linear RUL labels for C-MAPSS test trajectories using RUL file."""
    unique_engines = sorted(df_test[engine_col].unique())
    if len(unique_engines) != len(rul_values):
        raise ValueError(
            f"Number of test engines ({len(unique_engines)}) does not match "
            f"RUL entries ({len(rul_values)})."
        )

    final_rul_map = dict(zip(unique_engines, rul_values.tolist(), strict=True))
    result = df_test.copy()
    last_observed_cycle = result.groupby(engine_col)[cycle_col].transform("max")
    end_rul = result[engine_col].map(final_rul_map)
    rul = (last_observed_cycle + end_rul - result[cycle_col]).astype(float)
    if max_rul is not None:
        rul = rul.clip(upper=float(max_rul))
    result[target_col] = rul
    return result
