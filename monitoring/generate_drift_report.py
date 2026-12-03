"""Evidently data & prediction drift report generator for C-MAPSS RUL pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

from src.data.validate import DEFAULT_CONFIG_PATH, load_data_config
from src.features.regime_scaler import RegimeConditionedScaler
from src.features.windowing import DEFAULT_TRAIN_CONFIG_PATH, load_train_config

DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_REPORTS_DIR = Path("monitoring/reports")

DRIFT_SHIFT_SENSORS = (
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_12",
    "sensor_15",
    "sensor_20",
    "sensor_21",
)


def generate_synthetic_drift_sample(
    subset: str = "FD002",
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    output_path: str | Path | None = None,
    max_rows: int = 1500,
    seed: int = 42,
) -> Path:
    """Create a synthetic drifted batch by shifting operating settings and key sensors."""
    data_cfg = load_data_config(data_config_path)
    proc_dir = Path(data_cfg["paths"]["processed_dir"])
    drift_dir = Path(data_cfg["paths"]["drift_samples_dir"])
    val_path = proc_dir / f"val_{subset}.csv"
    if not val_path.exists():
        raise FileNotFoundError(
            f"Validation file not found at {val_path}. Run 'python -m src.data.split' first."
        )

    val_df = pd.read_csv(val_path)
    eng_col = str(data_cfg["columns"]["index"][0])
    cyc_col = str(data_cfg["columns"]["index"][1])

    # Keep complete engine trajectories up to max_rows so sliding-window inference works cleanly.
    selected_chunks: list[pd.DataFrame] = []
    running_rows = 0
    for _, group in val_df.sort_values([eng_col, cyc_col]).groupby(eng_col, sort=True):
        if running_rows > 0 and running_rows + len(group) > max_rows:
            break
        selected_chunks.append(group)
        running_rows += len(group)

    drifted = pd.concat(selected_chunks, axis=0, ignore_index=True)
    if "RUL" in drifted.columns:
        drifted = drifted.drop(columns=["RUL"])

    rng = np.random.default_rng(seed)
    drifted["op_setting_1"] = drifted["op_setting_1"] + 3.5 + rng.normal(0.0, 0.2, len(drifted))
    drifted["op_setting_2"] = drifted["op_setting_2"] + 0.08 + rng.normal(0.0, 0.005, len(drifted))

    for col in DRIFT_SHIFT_SENSORS:
        if col in drifted.columns:
            col_std = float(val_df[col].std())
            shift = 2.0 * col_std if col_std > 1e-6 else 1.0
            noise = rng.normal(0.0, 0.25 * max(col_std, 1e-3), len(drifted))
            drifted[col] = drifted[col] + shift + noise

    out_path = Path(output_path) if output_path is not None else drift_dir / f"{subset}_drifted.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drifted.to_csv(out_path, index=False)
    return out_path


def _sample_complete_engines(
    df: pd.DataFrame,
    engine_col: str,
    cycle_col: str,
    max_rows: int,
) -> pd.DataFrame:
    """Select complete engine trajectories up to approximately max_rows."""
    if len(df) <= max_rows or engine_col not in df.columns:
        return df.copy()

    chunks: list[pd.DataFrame] = []
    total = 0
    for _, group in df.sort_values([engine_col, cycle_col]).groupby(engine_col, sort=True):
        if total > 0 and total + len(group) > max_rows:
            break
        chunks.append(group)
        total += len(group)
    return pd.concat(chunks, axis=0, ignore_index=True)


def _attach_onnx_predictions(
    df: pd.DataFrame,
    subset: str,
    artifacts_dir: str | Path,
    train_cfg: dict[str, Any],
    max_rul: float,
) -> pd.DataFrame:
    """Attach ONNX predicted_rul to window-end rows when not already present."""
    if "predicted_rul" in df.columns:
        return df.copy()

    subset_dir = Path(artifacts_dir) / subset
    onnx_path = subset_dir / "model.onnx"
    scaler_path = subset_dir / "regime_scaler.joblib"
    if not (onnx_path.exists() and scaler_path.exists()):
        return df.copy()

    feat_cfg = train_cfg["features"]
    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    sensor_cols = [str(c) for c in feat_cfg["sensor_columns"]]
    window_size = int(feat_cfg["window_size"])

    scaler = RegimeConditionedScaler.load(scaler_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    df_scaled = scaler.transform(df.sort_values([eng_col, cyc_col]).reset_index(drop=True))
    window_arrays: list[np.ndarray] = []

    for _, group in df_scaled.groupby(eng_col, sort=True):
        if len(group) < window_size:
            continue
        feats = group[sensor_cols].to_numpy(dtype=np.float32, copy=False)
        for start in range(0, len(group) - window_size + 1):
            window_arrays.append(feats[start : start + window_size])

    if not window_arrays:
        return df.copy()

    x_all = np.stack(window_arrays, axis=0).astype(np.float32, copy=False)
    preds: list[np.ndarray] = []
    for start in range(0, len(x_all), 512):
        batch = x_all[start : start + 512]
        out = np.asarray(session.run(None, {input_name: batch})[0], dtype=np.float64).reshape(-1)
        preds.append(out)

    # Return original unscaled feature rows aligned to predicted_rul for meaningful feature drift.
    raw_sorted = df.sort_values([eng_col, cyc_col]).reset_index(drop=True)
    raw_aligned_parts: list[pd.DataFrame] = []
    for _, group in raw_sorted.groupby(eng_col, sort=True):
        if len(group) >= window_size:
            raw_aligned_parts.append(group.iloc[window_size - 1 :])

    result = pd.concat(raw_aligned_parts, axis=0, ignore_index=True)
    result["predicted_rul"] = np.clip(np.concatenate(preds, axis=0), 0.0, max_rul)
    return result


def _parse_evidently_snapshot(snapshot_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract drift flags, counts, and prediction drift stats from an Evidently v0.7 snapshot."""
    drifted_columns: list[str] = []
    drifted_count: int | None = None
    drifted_share: float | None = None
    drift_share_threshold = 0.5
    prediction_drift_detected = False
    prediction_drift_score: float | None = None

    for metric in snapshot_dict.get("metrics", []):
        cfg = metric.get("config", {})
        m_type = str(cfg.get("type", ""))
        val = metric.get("value")

        if m_type.endswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = int(round(float(val.get("count", 0.0))))
            drifted_share = float(val.get("share", 0.0))
            drift_share_threshold = float(cfg.get("drift_share", 0.5))
        elif m_type.endswith("ValueDrift"):
            col = str(cfg.get("column", ""))
            method = str(cfg.get("method", ""))
            threshold = float(cfg.get("threshold", 0.05))
            if val is None:
                continue
            score = float(val)
            is_p_value = "p_value" in method.lower() or "pvalue" in method.lower()
            is_drifted = (score < threshold) if is_p_value else (score >= threshold)

            if col == "predicted_rul":
                prediction_drift_detected = is_drifted
                prediction_drift_score = score
            elif is_drifted and col not in drifted_columns:
                drifted_columns.append(col)

    if drifted_count is None:
        drifted_count = len(drifted_columns)
    if drifted_share is None:
        drifted_share = 0.0

    return {
        "dataset_drift_detected": bool(drifted_share >= drift_share_threshold),
        "drifted_columns_count": int(drifted_count),
        "share_of_drifted_columns": float(drifted_share),
        "drifted_columns": drifted_columns,
        "prediction_drift_detected": bool(prediction_drift_detected),
        "prediction_drift_score": prediction_drift_score,
    }


def _build_synthetic_ci_pair(
    op_cols: list[str],
    sensor_cols: list[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic reference and drifted batches when data/ is absent (e.g. CI)."""
    rng = np.random.default_rng(seed)
    regimes = [
        (0.0, 0.0, 100.0),
        (20.0, 0.70, 100.0),
        (42.0, 0.84, 60.0),
        (25.0, 0.62, 60.0),
        (10.0, 0.25, 100.0),
        (35.0, 0.84, 100.0),
    ]

    def _make_batch(n_rows: int, drifted: bool) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for idx in range(n_rows):
            op1, op2, op3 = regimes[idx % len(regimes)]
            rul = float(rng.uniform(15.0, 125.0))
            if drifted:
                op1 += 3.5
                op2 += 0.08
                rul = float(np.clip(rul - 25.0, 0.0, 125.0))
            row: dict[str, float] = {
                op_cols[0]: float(op1 + rng.normal(0.0, 0.1)),
                op_cols[1]: float(op2 + rng.normal(0.0, 0.003)),
                op_cols[2]: float(op3),
            }
            for s_idx, s_col in enumerate(sensor_cols, start=1):
                val = 500.0 + s_idx * 10.0 + float(rng.normal(0.0, 1.5))
                if drifted and s_col in DRIFT_SHIFT_SENSORS:
                    val += 3.5
                row[s_col] = val
            row["predicted_rul"] = rul
            rows.append(row)
        return pd.DataFrame(rows)

    return _make_batch(600, drifted=False), _make_batch(400, drifted=True)


def generate_drift_report(
    subset: str = "FD002",
    current_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    max_ref_rows: int = 3000,
    synthetic_if_missing: bool = False,
) -> dict[str, Any]:
    """Run Evidently Data + Prediction Drift comparison and export HTML + JSON summary."""
    data_cfg = load_data_config(data_config_path)
    train_cfg = load_train_config(train_config_path)

    proc_dir = Path(data_cfg["paths"]["processed_dir"])
    drift_dir = Path(data_cfg["paths"]["drift_samples_dir"])
    max_rul = float(data_cfg.get("preprocessing", {}).get("max_rul", 125.0))

    feat_cfg = train_cfg["features"]
    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    op_cols = [str(c) for c in feat_cfg["operational_settings"]]
    sensor_cols = [str(c) for c in feat_cfg["sensor_columns"]]

    ref_path = proc_dir / f"train_{subset}.csv"
    if not ref_path.exists():
        if not synthetic_if_missing:
            raise FileNotFoundError(
                f"Reference training split not found: {ref_path}. "
                "Run 'python -m src.data.split' first."
            )
        ref_eval, cur_eval = _build_synthetic_ci_pair(op_cols, sensor_cols)
        feature_cols = [*op_cols, *sensor_cols]
        include_pred_drift = True
        resolved_current = Path("synthetic_ci_current")
        data_source = "synthetic_ci_fallback"
    else:
        data_source = "real_splits"
        if current_path is not None:
            resolved_current = Path(current_path)
        else:
            prod_logs = Path(artifacts_dir) / subset / "production_logs.csv"
            if prod_logs.exists() and len(pd.read_csv(prod_logs)) >= 30:
                resolved_current = prod_logs
            else:
                resolved_current = drift_dir / f"{subset}_drifted.csv"
                if not resolved_current.exists():
                    generate_synthetic_drift_sample(
                        subset=subset,
                        data_config_path=data_config_path,
                        output_path=resolved_current,
                    )

        if not resolved_current.exists():
            raise FileNotFoundError(
                f"Current production/drift file not found: {resolved_current}"
            )

        ref_raw = _sample_complete_engines(
            pd.read_csv(ref_path),
            engine_col=eng_col,
            cycle_col=cyc_col,
            max_rows=max_ref_rows,
        )
        cur_raw = pd.read_csv(resolved_current)

        ref_with_preds = _attach_onnx_predictions(
            ref_raw,
            subset=subset,
            artifacts_dir=artifacts_dir,
            train_cfg=train_cfg,
            max_rul=max_rul,
        )
        cur_with_preds = _attach_onnx_predictions(
            cur_raw,
            subset=subset,
            artifacts_dir=artifacts_dir,
            train_cfg=train_cfg,
            max_rul=max_rul,
        )

        feature_cols = [
            c
            for c in [*op_cols, *sensor_cols]
            if c in ref_with_preds.columns and c in cur_with_preds.columns
        ]
        include_pred_drift = (
            "predicted_rul" in ref_with_preds.columns
            and "predicted_rul" in cur_with_preds.columns
        )
        monitor_cols = [*feature_cols, "predicted_rul"] if include_pred_drift else feature_cols

        ref_eval = ref_with_preds[monitor_cols].reset_index(drop=True)
        cur_eval = cur_with_preds[monitor_cols].reset_index(drop=True)

    metrics_list: list[Any] = [DataDriftPreset(columns=feature_cols)]
    if include_pred_drift:
        metrics_list.append(ValueDrift(column="predicted_rul"))

    report = Report(metrics_list)
    snapshot = report.run(cur_eval, ref_eval)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"drift_report_{subset}.html"
    snapshot.save_html(str(html_path))

    parsed = _parse_evidently_snapshot(snapshot.dict())
    summary: dict[str, Any] = {
        "subset": subset,
        "data_source": data_source,
        "reference_path": str(ref_path) if data_source == "real_splits" else "synthetic_ci_ref",
        "current_path": str(resolved_current),
        "reference_rows": int(len(ref_eval)),
        "current_rows": int(len(cur_eval)),
        "monitored_features": len(feature_cols),
        "includes_prediction_drift": include_pred_drift,
        "report_html_path": str(html_path),
        **parsed,
    }

    summary_path = out_dir / f"drift_summary_{subset}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    return summary


def main() -> None:
    """CLI entrypoint for generating Evidently data and prediction drift reports."""
    parser = argparse.ArgumentParser(description="Generate Evidently drift report for C-MAPSS.")
    parser.add_argument("--subset", type=str, default="FD002", help="Dataset subset (e.g. FD002).")
    parser.add_argument(
        "--current-path",
        type=Path,
        default=None,
        help="Optional CSV path for current/production data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for generated HTML/JSON drift reports.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory containing trained artifacts.",
    )
    parser.add_argument(
        "--max-ref-rows",
        type=int,
        default=3000,
        help="Maximum reference rows to keep HTML reports fast and lightweight.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic drifted batch in data/drift_samples/ and evaluate it.",
    )
    parser.add_argument(
        "--synthetic-if-missing",
        action="store_true",
        help="Fall back to synthetic reference/current batches when data/ is unavailable (CI).",
    )
    args = parser.parse_args()

    resolved_current = args.current_path
    if args.generate_sample:
        sample_path = generate_synthetic_drift_sample(subset=args.subset)
        if resolved_current is None:
            resolved_current = sample_path

    summary = generate_drift_report(
        subset=args.subset,
        current_path=resolved_current,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        max_ref_rows=args.max_ref_rows,
        synthetic_if_missing=args.synthetic_if_missing,
    )
    print(
        f"[{args.subset}] Drift Report -> {summary['report_html_path']} | "
        f"dataset_drift={summary['dataset_drift_detected']} | "
        f"drifted_cols={summary['drifted_columns_count']}/{summary['monitored_features']} "
        f"({summary['share_of_drifted_columns']:.1%}) | "
        f"prediction_drift={summary['prediction_drift_detected']} "
        f"(score={summary['prediction_drift_score']})"
    )


if __name__ == "__main__":
    main()
