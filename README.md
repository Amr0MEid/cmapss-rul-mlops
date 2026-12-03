# Turbofan Engine Remaining Useful Life (RUL) MLOps Pipeline (NASA C-MAPSS)

An end-to-end MLOps pipeline for predicting the Remaining Useful Life (RUL) of aircraft turbofan engines on the multi-regime **NASA C-MAPSS** subsets (`FD002` and `FD004`), featuring leakage-free validation, regime-conditioned normalization, LightGBM and 1D-CNN + BiGRU models with Monte Carlo Dropout uncertainty, ONNX Runtime serving, a containerized Gradio UI, Evidently AI drift monitoring, and GitHub Actions CI/CD.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw NASA C-MAPSS (FD002 / FD004)"] --> B["Pandera Validation & Engine-Grouped Split"]
    B --> C["RegimeConditionedScaler (KMeans k=6 + Per-Regime StandardScaler)"]
    C --> D["Engine-Isolated Sliding Windows (30 x 21)"]
    D --> E["LightGBM Baseline & 1D-CNN + BiGRU (MC Dropout)"]
    E --> F["MLflow / W&B Tracking & Eval Error Analysis"]
    E --> G["ONNX Export + ORT Numerical Parity Check"]
    G --> H["Gradio UI + Docker (Port 7860)"]
    H --> I["Production Logs -> Evidently Data & Prediction Drift Report"]
```

---

## Problem Statement & NASA C-MAPSS Challenges

The **FD002** and **FD004** subsets are the hardest C-MAPSS benchmarks because engines operate across **6 distinct flight regimes** (`op_setting_1` altitude, `op_setting_2` Mach number, `op_setting_3` throttle resolver angle):
- **Regime Masking:** Raw sensor readings jump sharply between flight conditions, hiding gradual degradation unless each sensor is standardized relative to its operating regime.
- **Piecewise-Linear RUL Target:** Early healthy cycles show minimal wear, so ground-truth RUL is capped at `max_rul = 125` cycles.
- **Asymmetric Safety Penalty (PHM08 Score):** Late over-predictions ($d = \hat{y} - y \ge 0$, predicting an engine has more life left than it actually does) are penalized exponentially more severely than early predictions ($d < 0$):
  $$S(d) = \begin{cases} \exp(-d / 13) - 1, & d < 0 \\ \exp(d / 10) - 1, & d \ge 0 \end{cases}$$

---

## Repository Structure

```text
cmapss-rul-mlops/
├── .github/workflows/
│   ├── ci_tests.yml               # Ruff + offline pytest CI on push / PR
│   └── drift_monitor.yml          # Weekly + manual Evidently drift report job
├── app/
│   ├── app.py                     # Gradio UI + ONNX Runtime inference + logging
│   └── Dockerfile                 # Lightweight CPU production container (port 7860)
├── configs/
│   ├── data_config.yaml           # Dataset subsets, schema columns, max_rul, split settings
│   └── train_config.yaml          # Feature, optimizer, loss, tracking, baseline, and model config
├── monitoring/
│   └── generate_drift_report.py   # Evidently AI data & prediction drift CLI + HTML/JSON output
├── notebooks/
│   ├── 01_eda_fd002.ipynb         # FD002 exploratory analysis & regime visualizations
│   └── 02_colab_training.ipynb    # Lightweight Colab Pro GPU training & export runner
├── src/
│   ├── data/
│   │   ├── download.py            # C-MAPSS archive downloader with mirror fallback
│   │   ├── validate.py            # Pandera schemas & piecewise RUL computation
│   │   └── split.py               # GroupShuffleSplit by engine_id (zero leakage)
│   ├── features/
│   │   ├── regime_scaler.py       # KMeans (k=6) + per-regime StandardScaler with safe clamping
│   │   └── windowing.py           # Engine-isolated sliding windows & padded last-window helper
│   ├── models/
│   │   ├── architectures.py       # CNNBiGRURUL + MC Dropout uncertainty estimation
│   │   ├── baseline.py            # LightGBMBaseline over window summary statistics
│   │   └── losses.py              # NASA Asymmetric Score, RMSE/MAE, stabilized PyTorch losses
│   ├── evaluate.py                # Validation/test evaluation, MC Dropout & error analysis JSON
│   ├── export_onnx.py             # Dynamic-batch ONNX export + onnx.checker + ORT parity check
│   └── train.py                   # PyTorch training loop, scheduler, early stopping, MLflow/W&B
├── tests/
│   ├── test_leakage.py            # Zero engine overlap & Pandera validation tests
│   ├── test_models.py             # Asymmetric loss, CNNBiGRURUL, and LightGBM unit tests
│   ├── test_onnx_inference.py     # Offline ONNX checker & dynamic-batch parity tests
│   └── test_windowing.py          # Sliding window isolation & RegimeConditionedScaler tests
├── pyproject.toml
└── README.md
```

---

## Setup & Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev,tracking,app,monitoring]"
```

> **Note:** On Windows/Linux, `pandas>=2.1.0,<3.0` is pinned in `pyproject.toml` for compatibility with `evidently>=0.6.0`.

---

## Data Ingestion & Leakage-Free Pipeline

1. **Download or place raw C-MAPSS files** (`train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt`, `train_FD004.txt`, `test_FD004.txt`, `RUL_FD004.txt`) into `data/raw/`:
   ```bash
   python -m src.data.download
   ```
2. **Validate schemas & split by `engine_id`** (`GroupShuffleSplit`, `val_size=0.2`, `max_rul=125`):
   ```bash
   python -m src.data.split
   ```
3. **Feature Engineering Guarantees:**
   - `RegimeConditionedScaler` fits `KMeans(n_clusters=6)` on standardized `op_setting_1–3` and per-regime `StandardScaler` on `sensor_1–21` **strictly on the training split**, clamping zero/near-zero variance sensors so constant channels never emit `NaN` or `Inf`.
   - `create_sliding_windows` sorts by `[engine_id, cycle]` and groups strictly by `engine_id` so windows never cross engine boundaries.

---

## Models & Benchmark Results

### Modeling Approaches
- **Tabular Baseline (`LightGBMBaseline`):** Summarizes each `(30, 21)` window into 126 statistical features (`last`, `mean`, `std`, `min`, `max`, OLS `slope` per sensor) and trains `LGBMRegressor` with validation early stopping.
- **Deep Sequence Model (`CNNBiGRURUL`):** Two `Conv1d + BatchNorm1d + ReLU + Dropout` blocks followed by a 2-layer bidirectional `GRU`, concatenated last-step + mean pooling, and an MLP regression head trained with a stabilized $C^1$-continuous `NASAAsymmetricLoss`. Supports Monte Carlo Dropout (`predict_with_uncertainty`) keeping `BatchNorm1d` in eval mode.

### Verified Metrics on `FD002`

| Model | Split | RMSE | MAE | NASA Score | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **LightGBM Baseline** | `val_windows` | 15.7508 | 11.5809 | 56,399.43 | 208 train / 52 val engines |
| **LightGBM Baseline** | `val_last` | 5.4492 | 5.1917 | 36.70 | Last window per val engine |
| **LightGBM Baseline** | `test` | **13.7177** | **9.8745** | **801.96** | 259 test engines |
| **CNN+BiGRU (2-epoch CPU smoke test)** | `test` | 16.5147 | 12.8051 | 925.04 | Quick local pipeline check (`--epochs 2`) |
| **CNN+BiGRU (Full 50-epoch GPU)** | `test` | *Pending Colab Pro run* | *Pending* | *Pending* | Update after running `02_colab_training.ipynb` |

Run the LightGBM benchmark directly:
```bash
python -m src.models.baseline --subset FD002
```

---

## Colab Pro GPU Training, Evaluation & ONNX Export

For full 50-epoch GPU training on `FD002` and `FD004`, open [notebooks/02_colab_training.ipynb](notebooks/02_colab_training.ipynb) in Google Colab Pro (or via VS Code Colab kernel), or run the CLI pipeline directly:

```bash
python -m src.train --subset FD002 --device cuda
python -m src.evaluate --subset FD002 --device cuda
python -m src.export_onnx --subset FD002
```

- **Artifacts saved to `artifacts/<subset>/`:** `best_model.pt`, `regime_scaler.joblib`, `train_summary.json`, `eval_report.json` (early vs. late breakdown, worst engines, MC Dropout `std` vs. `|error|` correlation), `model.onnx`, and `onnx_export_report.json`.
- **Experiment Tracking:** Defaults to local SQLite MLflow (`sqlite:///mlflow.db`) with optional W&B support (`--tracking wandb`), falling back gracefully if offline.
- **ONNX Parity Verified (`FD002`):** `onnx.checker.check_model` passed and ONNX Runtime matched PyTorch across dynamic batch sizes within `max_abs_diff = 2.29e-5` (`atol=1e-4, rtol=1e-4`).

---

## Gradio App & Docker Deployment (Hugging Face Spaces)

Launch the interactive Gradio predictor locally (default port `7860`):
```bash
python -m app.app
```
- Supports uploading `.csv` or headerless C-MAPSS `.txt` trajectories as well as a standalone **Run Sample Engine** button.
- Displays Predicted Final RUL, maintenance status (`HEALTHY` / `WARNING` / `CRITICAL`), an interactive degradation curve plot, and appends inference rows to `artifacts/<subset>/production_logs.csv`.

Build and run the production Docker container:
```bash
docker build -f app/Dockerfile -t cmapss-rul-app .
docker run -p 7860:7860 cmapss-rul-app
```

---

## Drift Monitoring (Evidently AI)

Compare training reference distributions against production logs (or a generated drifted batch in `data/drift_samples/`) to produce interactive HTML and JSON drift summaries:

```bash
python -m monitoring.generate_drift_report --subset FD002 --generate-sample
```
- Outputs `monitoring/reports/drift_report_FD002.html` and `monitoring/reports/drift_summary_FD002.json`.
- Pass `--synthetic-if-missing` when running in stateless CI environments without local `data/` files.

---

## Testing & CI/CD

All unit tests run completely offline using synthetic DataFrames and small test fixtures:

```bash
ruff check src tests app monitoring notebooks
pytest tests/ -v
```

- [.github/workflows/ci_tests.yml](.github/workflows/ci_tests.yml): Runs Ruff and all pytest unit tests on every push and PR to `main`/`master`.
- [.github/workflows/drift_monitor.yml](.github/workflows/drift_monitor.yml): Runs weekly (and on manual `workflow_dispatch`) to generate and upload Evidently drift report artifacts.
