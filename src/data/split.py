"""Group-aware train/validation splitting and processed dataset export."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data.download import expected_subset_files
from src.data.validate import (
    DEFAULT_CONFIG_PATH,
    compute_piecewise_rul,
    compute_test_rul,
    load_cmapss_file,
    load_data_config,
    load_rul_file,
    validate_processed_data,
)


def split_train_val(
    df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
    group_col: str = "engine_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train and validation sets grouped by engine_id."""
    if group_col not in df.columns:
        raise ValueError(f"Grouping column '{group_col}' not found in DataFrame.")

    unique_groups = df[group_col].nunique()
    if unique_groups < 2:
        raise ValueError(
            f"Need at least 2 unique '{group_col}' values to split, got {unique_groups}."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=random_state,
    )
    train_idx, val_idx = next(splitter.split(df, groups=df[group_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    overlap = set(train_df[group_col]).intersection(set(val_df[group_col]))
    if overlap:
        raise AssertionError(f"Engine leakage detected across splits: {sorted(overlap)}")

    return train_df, val_df


def prepare_and_save_splits(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, dict[str, Path]]:
    """Load raw subsets, compute clipped RUL, split train/val, and save to processed_dir."""
    config = load_data_config(config_path)
    subsets: list[str] = list(config["dataset"]["subsets"])
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    index_cols = list(config["columns"]["index"])
    engine_col, cycle_col = index_cols[0], index_cols[1]
    target_col = config["columns"].get("target", "RUL")
    max_rul = config.get("preprocessing", {}).get("max_rul", 125)

    split_cfg = config["splitting"]
    group_col = split_cfg.get("group_col", engine_col)
    val_size = float(split_cfg.get("val_size", 0.2))
    random_state = int(split_cfg.get("random_state", 42))

    saved_paths: dict[str, dict[str, Path]] = {}

    for subset in subsets:
        train_name, test_name, rul_name = expected_subset_files(subset)

        raw_train = load_cmapss_file(raw_dir / train_name, config=config)
        processed_train_all = compute_piecewise_rul(
            raw_train,
            max_rul=max_rul,
            engine_col=engine_col,
            cycle_col=cycle_col,
            target_col=target_col,
        )
        processed_train_all = validate_processed_data(processed_train_all, config=config)

        train_df, val_df = split_train_val(
            processed_train_all,
            val_size=val_size,
            random_state=random_state,
            group_col=group_col,
        )

        raw_test = load_cmapss_file(raw_dir / test_name, config=config)
        rul_series = load_rul_file(raw_dir / rul_name)
        test_df = compute_test_rul(
            raw_test,
            rul_values=rul_series,
            max_rul=max_rul,
            engine_col=engine_col,
            cycle_col=cycle_col,
            target_col=target_col,
        )
        test_df = validate_processed_data(test_df, config=config)

        train_out = processed_dir / f"train_{subset}.csv"
        val_out = processed_dir / f"val_{subset}.csv"
        test_out = processed_dir / f"test_{subset}.csv"

        train_df.to_csv(train_out, index=False)
        val_df.to_csv(val_out, index=False)
        test_df.to_csv(test_out, index=False)

        saved_paths[subset] = {
            "train": train_out,
            "val": val_out,
            "test": test_out,
        }

    return saved_paths


def main() -> None:
    """CLI entrypoint for splitting and saving processed C-MAPSS datasets."""
    parser = argparse.ArgumentParser(description="Create group-aware train/val/test splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to data configuration YAML.",
    )
    args = parser.parse_args()
    saved = prepare_and_save_splits(config_path=args.config)
    for subset, paths in saved.items():
        print(
            f"[{subset}] Saved train={paths['train']}, val={paths['val']}, test={paths['test']}"
        )


if __name__ == "__main__":
    main()
