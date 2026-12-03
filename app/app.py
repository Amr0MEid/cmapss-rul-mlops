"""Gradio inference application for NASA C-MAPSS turbofan RUL prediction."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import onnxruntime as ort
import pandas as pd
from matplotlib.figure import Figure

from src.data.validate import DEFAULT_CONFIG_PATH, load_cmapss_file, load_data_config
from src.features.regime_scaler import RegimeConditionedScaler
from src.features.windowing import (
    DEFAULT_TRAIN_CONFIG_PATH,
    extract_last_windows,
    load_train_config,
)

SUPPORTED_SUBSETS = ("FD002", "FD004")
DEFAULT_ARTIFACTS_DIR = Path(os.environ.get("CMAPSS_ARTIFACTS_DIR", "artifacts"))
DEFAULT_DATA_DIR = Path("data/processed")
MAINTENANCE_THRESHOLD_CYCLES = 25.0

_BUNDLE_CACHE: dict[tuple[str, str], tuple[ort.InferenceSession, RegimeConditionedScaler]] = {}


def load_serving_bundle(
    subset: str = "FD002",
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[ort.InferenceSession, RegimeConditionedScaler]:
    """Load and cache ONNX Runtime session and fitted RegimeConditionedScaler for a subset."""
    base_dir = Path(artifacts_dir)
    subset_dir = base_dir / subset
    cache_key = (str(base_dir.resolve()), subset)
    if cache_key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[cache_key]

    onnx_path = subset_dir / "model.onnx"
    scaler_path = subset_dir / "regime_scaler.joblib"
    missing = [str(p) for p in (onnx_path, scaler_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing serving artifacts for {subset}: {', '.join(missing)}. "
            f"Run 'python -m src.train --subset {subset}' and "
            f"'python -m src.export_onnx --subset {subset}' first."
        )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    scaler = RegimeConditionedScaler.load(scaler_path)
    _BUNDLE_CACHE[cache_key] = (session, scaler)
    return session, scaler


def parse_trajectory_upload(
    file_path: str | Path,
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> pd.DataFrame:
    """Parse an uploaded CSV (with headers) or raw whitespace-delimited C-MAPSS TXT file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Uploaded file not found: {path}")

    data_cfg = load_data_config(data_config_path)
    if path.suffix.lower() == ".txt":
        return load_cmapss_file(path, config=data_cfg)

    df = pd.read_csv(path)
    required = (
        list(data_cfg["columns"]["index"])
        + list(data_cfg["columns"]["operational_settings"])
        + list(data_cfg["columns"]["sensors"])
    )
    if all(col in df.columns for col in required):
        return df

    # Fallback if user uploaded a headerless C-MAPSS text file with a .csv extension.
    return load_cmapss_file(path, config=data_cfg)


def build_sample_trajectory(
    subset: str = "FD002",
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """Load a real processed sample engine or build a synthetic fallback trajectory."""
    test_csv = Path(data_dir) / f"test_{subset}.csv"
    if test_csv.exists():
        df = pd.read_csv(test_csv)
        counts = df.groupby("engine_id")["cycle"].count()
        eligible = counts[counts >= 50]
        selected_id = int(eligible.index[0] if not eligible.empty else counts.idxmax())
        return df[df["engine_id"] == selected_id].sort_values("cycle").reset_index(drop=True)

    rng = np.random.default_rng(42)
    regimes = [
        (0.0, 0.0, 100.0),
        (20.0, 0.70, 100.0),
        (42.0, 0.84, 60.0),
        (25.0, 0.62, 60.0),
        (10.0, 0.25, 100.0),
        (35.0, 0.84, 100.0),
    ]
    rows: list[dict[str, float | int]] = []
    num_cycles = 60
    for cycle in range(1, num_cycles + 1):
        op1, op2, op3 = regimes[(cycle - 1) % len(regimes)]
        degradation = cycle / float(num_cycles)
        row: dict[str, float | int] = {
            "engine_id": 1,
            "cycle": cycle,
            "op_setting_1": float(op1 + rng.normal(0.0, 0.01)),
            "op_setting_2": float(op2 + rng.normal(0.0, 0.001)),
            "op_setting_3": float(op3),
        }
        for s_idx in range(1, 22):
            base = 500.0 + s_idx * 15.0 + op1 * 0.8
            drift = degradation * (12.0 if s_idx in {2, 3, 4, 11, 12, 15, 20, 21} else 1.5)
            row[f"sensor_{s_idx}"] = float(base + drift + rng.normal(0.0, 0.5))
        rows.append(row)
    return pd.DataFrame(rows)


def _build_engine_windows(
    engine_scaled: pd.DataFrame,
    window_size: int,
    sensor_cols: list[str],
    engine_col: str,
    cycle_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding windows for a single sorted engine trajectory without requiring RUL."""
    num_rows = len(engine_scaled)
    if num_rows == 0:
        raise ValueError("Engine trajectory contains zero rows.")

    cycles = engine_scaled[cycle_col].to_numpy(dtype=int)
    if num_rows < window_size:
        x_win = extract_last_windows(
            engine_scaled,
            window_size=window_size,
            feature_cols=sensor_cols,
            engine_col=engine_col,
            cycle_col=cycle_col,
            target_col=None,
            pad_mode="edge",
        )
        return np.asarray(x_win, dtype=np.float32), cycles[-1:]

    feat_arr = engine_scaled[sensor_cols].to_numpy(dtype=np.float32, copy=False)
    windows = [
        feat_arr[start : start + window_size]
        for start in range(0, num_rows - window_size + 1)
    ]
    x_out = np.stack(windows, axis=0).astype(np.float32, copy=False)
    eval_cycles = cycles[window_size - 1 :]
    return x_out, eval_cycles


def log_production_inference(
    subset: str,
    engine_df: pd.DataFrame,
    predicted_ruls: np.ndarray,
    eval_cycles: np.ndarray,
    cycle_col: str = "cycle",
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Append the latest evaluated cycle features and predicted RUL to production_logs.csv."""
    latest_cycle = int(eval_cycles[-1])
    latest_pred = float(predicted_ruls[-1])
    matched = engine_df[engine_df[cycle_col] == latest_cycle]
    latest_row = matched.iloc[-1].to_dict() if not matched.empty else engine_df.iloc[-1].to_dict()

    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "subset": subset,
    }
    for key, val in latest_row.items():
        if key != "RUL":
            record[key] = val
    record["predicted_rul"] = latest_pred

    log_path = Path(artifacts_dir) / subset / "production_logs.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    pd.DataFrame([record]).to_csv(log_path, mode="a", header=write_header, index=False)
    return log_path


def build_degradation_plot(
    cycles: np.ndarray,
    predicted_ruls: np.ndarray,
    engine_id: int,
    subset: str,
    true_ruls: np.ndarray | None = None,
) -> Figure:
    """Create a headless Matplotlib degradation curve figure."""
    fig = Figure(figsize=(8.5, 4.5), dpi=120)
    ax = fig.add_subplot(111)

    ax.plot(
        cycles,
        predicted_ruls,
        color="#1f77b4",
        linewidth=2.2,
        marker="o" if len(cycles) <= 25 else None,
        label="Predicted RUL (ONNX)",
    )
    if true_ruls is not None:
        ax.plot(
            cycles,
            true_ruls,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
            label="Ground-Truth RUL",
        )

    ax.axhline(
        MAINTENANCE_THRESHOLD_CYCLES,
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        label=f"Maintenance Threshold ({int(MAINTENANCE_THRESHOLD_CYCLES)} cycles)",
    )
    ax.set_title(f"{subset} Engine #{engine_id} — Predicted Remaining Useful Life Curve")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def run_rul_inference(
    df: pd.DataFrame,
    subset: str = "FD002",
    engine_id: int | None = None,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    log_inference: bool = True,
) -> tuple[float, str, Figure]:
    """Run ONNX RUL inference on one engine trajectory and return (final_rul, summary, plot)."""
    if subset not in SUPPORTED_SUBSETS:
        raise ValueError(f"Unsupported subset '{subset}'. Choose from {SUPPORTED_SUBSETS}.")

    data_cfg = load_data_config(data_config_path)
    train_cfg = load_train_config(train_config_path)
    feat_cfg = train_cfg["features"]

    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    tgt_col = str(feat_cfg["target_col"])
    op_cols = [str(c) for c in feat_cfg["operational_settings"]]
    sensor_cols = [str(c) for c in feat_cfg["sensor_columns"]]
    window_size = int(feat_cfg["window_size"])
    max_rul = float(data_cfg.get("preprocessing", {}).get("max_rul", 125.0))

    required_cols = [eng_col, cyc_col, *op_cols, *sensor_cols]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input data missing required columns: {missing}")

    if df.empty:
        raise ValueError("Input trajectory DataFrame is empty.")

    available_engines = sorted(int(e) for e in df[eng_col].unique())
    selected_engine = available_engines[0] if engine_id is None else int(engine_id)
    if selected_engine not in available_engines:
        raise ValueError(
            f"Requested engine_id={selected_engine} not found. "
            f"Available engines: {available_engines[:10]}"
        )

    engine_df = df[df[eng_col] == selected_engine].sort_values(cyc_col).reset_index(drop=True)
    numeric_vals = engine_df[op_cols + sensor_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(numeric_vals)):
        raise ValueError("Input trajectory contains NaN or Inf sensor/operational values.")

    session, scaler = load_serving_bundle(subset=subset, artifacts_dir=artifacts_dir)
    engine_scaled = scaler.transform(engine_df)
    x_win, eval_cycles = _build_engine_windows(
        engine_scaled,
        window_size=window_size,
        sensor_cols=sensor_cols,
        engine_col=eng_col,
        cycle_col=cyc_col,
    )

    input_name = session.get_inputs()[0].name
    raw_preds = np.asarray(session.run(None, {input_name: x_win})[0], dtype=np.float64).reshape(-1)
    predicted_ruls = np.clip(raw_preds, 0.0, max_rul)

    true_ruls: np.ndarray | None = None
    if tgt_col in engine_df.columns:
        cycle_to_rul = dict(zip(engine_df[cyc_col].astype(int), engine_df[tgt_col], strict=True))
        true_ruls = np.asarray([cycle_to_rul[int(c)] for c in eval_cycles], dtype=np.float64)

    log_path_note = "disabled"
    if log_inference:
        saved_log = log_production_inference(
            subset=subset,
            engine_df=engine_df,
            predicted_ruls=predicted_ruls,
            eval_cycles=eval_cycles,
            cycle_col=cyc_col,
            artifacts_dir=artifacts_dir,
        )
        log_path_note = f"`{saved_log}`"

    final_rul = float(predicted_ruls[-1])
    if final_rul <= MAINTENANCE_THRESHOLD_CYCLES:
        health_status = "CRITICAL — Schedule Immediate Maintenance"
    elif final_rul <= 60.0:
        health_status = "WARNING — Monitor Closely"
    else:
        health_status = "HEALTHY — Normal Operation"

    summary_lines = [
        f"### Inference Summary ({subset}, Engine #{selected_engine})",
        f"- **Health Status:** {health_status}",
        f"- **Final Predicted RUL (Cycle {int(eval_cycles[-1])}):** `{final_rul:.2f}` cycles",
        f"- **Observed Cycles:** `{len(engine_df)}` "
        f"(Evaluated windows: `{len(predicted_ruls)}` with `window_size={window_size}`)",
    ]
    if true_ruls is not None:
        summary_lines.append(f"- **Ground-Truth Final RUL:** `{float(true_ruls[-1]):.2f}` cycles")
    summary_lines.append(f"- **Production Log:** {log_path_note}")

    fig = build_degradation_plot(
        cycles=eval_cycles,
        predicted_ruls=predicted_ruls,
        engine_id=selected_engine,
        subset=subset,
        true_ruls=true_ruls,
    )
    return final_rul, "\n".join(summary_lines), fig


def _ui_predict_uploaded(
    file_obj: Any,
    subset: str,
    engine_id_input: float | None,
) -> tuple[float | None, str, Figure | None]:
    """Gradio callback for uploaded CSV/TXT files."""
    if file_obj is None:
        return None, "**Error:** Please upload a C-MAPSS CSV or TXT file first.", None
    file_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
    try:
        df = parse_trajectory_upload(file_path)
        eng_id = None if engine_id_input is None else int(engine_id_input)
        rul_val, summary_md, fig = run_rul_inference(df, subset=subset, engine_id=eng_id)
        return round(rul_val, 2), summary_md, fig
    except Exception as exc:
        return None, f"**Inference Error:** {exc}", None


def _ui_predict_sample(subset: str) -> tuple[float | None, str, Figure | None]:
    """Gradio callback for built-in sample trajectory."""
    try:
        sample_df = build_sample_trajectory(subset=subset)
        rul_val, summary_md, fig = run_rul_inference(sample_df, subset=subset)
        return round(rul_val, 2), summary_md, fig
    except Exception as exc:
        return None, f"**Sample Inference Error:** {exc}", None


def create_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    with gr.Blocks(title="NASA C-MAPSS Turbofan RUL Predictor") as demo:
        gr.Markdown(
            "# NASA C-MAPSS Turbofan Engine RUL Predictor\n"
            "Upload a C-MAPSS engine trajectory (`.csv` or `.txt`) or run a sample engine "
            "to predict Remaining Useful Life (RUL) via ONNX Runtime with regime-conditioned "
            "sensor normalization."
        )

        with gr.Row():
            subset_dropdown = gr.Dropdown(
                choices=list(SUPPORTED_SUBSETS),
                value="FD002",
                label="Dataset Subset / Model",
            )
            engine_id_box = gr.Number(
                value=None,
                precision=0,
                label="Engine ID (optional, defaults to first engine in file)",
            )

        file_input = gr.File(
            label="Upload Engine Trajectory (.csv or .txt)",
            file_types=[".csv", ".txt"],
        )

        with gr.Row():
            predict_btn = gr.Button("Predict Uploaded Trajectory", variant="primary")
            sample_btn = gr.Button("Run Sample Engine", variant="secondary")

        with gr.Row():
            rul_output = gr.Number(label="Predicted Final RUL (cycles)", precision=2)

        summary_output = gr.Markdown(label="Inference Details")
        plot_output = gr.Plot(label="RUL Degradation Curve")

        predict_btn.click(
            fn=_ui_predict_uploaded,
            inputs=[file_input, subset_dropdown, engine_id_box],
            outputs=[rul_output, summary_output, plot_output],
        )
        sample_btn.click(
            fn=_ui_predict_sample,
            inputs=[subset_dropdown],
            outputs=[rul_output, summary_output, plot_output],
        )

    return demo


def main() -> None:
    """Launch the Gradio application server."""
    demo = create_app()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
