"""Training pipeline for CNNBiGRURUL on NASA C-MAPSS sliding windows."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.validate import DEFAULT_CONFIG_PATH, load_data_config
from src.features.regime_scaler import RegimeConditionedScaler
from src.features.windowing import (
    DEFAULT_TRAIN_CONFIG_PATH,
    create_sliding_windows,
    load_train_config,
)
from src.models.architectures import CNNBiGRURUL
from src.models.losses import build_loss, compute_rul_metrics


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve requested device string ('auto', 'cpu', 'cuda') into a torch.device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across random, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _ExperimentTracker:
    """Lightweight experiment logger supporting MLflow, optional W&B, or no-op."""

    def __init__(
        self,
        backend: str,
        experiment_name: str,
        run_name: str,
        tracking_cfg: dict[str, Any],
        params: dict[str, Any],
    ) -> None:
        self.backend = backend.lower()
        self._mlflow: Any = None
        self._wandb_run: Any = None
        self._active = False

        if self.backend == "none":
            return

        if self.backend == "mlflow":
            try:
                import mlflow

                uri = str(tracking_cfg.get("mlflow_tracking_uri", "sqlite:///mlflow.db"))
                if "://" not in uri and not uri.startswith("sqlite:"):
                    uri = Path(uri).resolve().as_uri()
                mlflow.set_tracking_uri(uri)
                mlflow.set_experiment(experiment_name)
                mlflow.start_run(run_name=run_name)
                mlflow.log_params(params)
                self._mlflow = mlflow
                self._active = True
            except Exception as exc:
                print(f"[tracking] MLflow unavailable, continuing without MLflow logging: {exc}")
                self._active = False
        elif self.backend == "wandb":
            try:
                import wandb

                self._wandb_run = wandb.init(
                    project=str(tracking_cfg.get("wandb_project", experiment_name)),
                    name=run_name,
                    config=params,
                    mode=str(tracking_cfg.get("wandb_mode", "offline")),
                )
                self._active = True
            except Exception as exc:
                print(f"[tracking] W&B unavailable, continuing without W&B logging: {exc}")
                self._active = False
        else:
            print(f"[tracking] Unknown backend '{backend}', skipping experiment tracking.")

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log scalar metrics for an epoch without crashing training on logger errors."""
        if not self._active:
            return
        try:
            if self.backend == "mlflow" and self._mlflow is not None:
                self._mlflow.log_metrics(metrics, step=step)
            elif self.backend == "wandb" and self._wandb_run is not None:
                self._wandb_run.log(metrics, step=step)
        except Exception as exc:
            print(f"[tracking] Metric logging skipped at step {step}: {exc}")

    def close(self) -> None:
        """Close the active experiment tracking run."""
        if not self._active:
            return
        try:
            if self.backend == "mlflow" and self._mlflow is not None:
                self._mlflow.end_run()
            elif self.backend == "wandb" and self._wandb_run is not None:
                self._wandb_run.finish()
        except Exception as exc:
            print(f"[tracking] Failed closing run cleanly: {exc}")
        finally:
            self._active = False


def _evaluate_loader(
    model: CNNBiGRURUL,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    max_rul: float,
) -> tuple[float, dict[str, float]]:
    """Run validation pass and return mean loss plus clipped RUL metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            bs = batch_x.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds_all.append(preds.detach().cpu().numpy())
            targets_all.append(batch_y.detach().cpu().numpy())

    mean_loss = total_loss / max(total_samples, 1)
    y_pred = np.clip(np.concatenate(preds_all, axis=0), 0.0, max_rul)
    y_true = np.concatenate(targets_all, axis=0)
    return mean_loss, compute_rul_metrics(y_true, y_pred)


def train_model(
    subset: str = "FD002",
    data_config_path: str | Path = DEFAULT_CONFIG_PATH,
    train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    device: str | None = None,
    artifacts_dir: str | Path | None = None,
    tracking_backend: str | None = None,
) -> dict[str, Any]:
    """Train CNNBiGRURUL on processed C-MAPSS splits and persist best artifacts."""
    data_cfg = load_data_config(data_config_path)
    train_cfg = load_train_config(train_config_path)

    exp_cfg = train_cfg.get("experiment", {})
    feat_cfg = train_cfg["features"]
    train_params = train_cfg["training"]
    tracking_cfg = train_cfg.get("tracking", {})

    seed = int(exp_cfg.get("random_seed", 42))
    set_global_seed(seed)

    resolved_epochs = int(epochs if epochs is not None else train_params.get("epochs", 50))
    resolved_batch_size = int(
        batch_size if batch_size is not None else train_params.get("batch_size", 64)
    )
    resolved_lr = float(
        learning_rate if learning_rate is not None else train_params.get("learning_rate", 1e-3)
    )
    weight_decay = float(train_params.get("weight_decay", 1e-4))
    grad_clip = float(train_params.get("gradient_clip_norm", 1.0))
    patience = int(train_params.get("early_stopping_patience", 10))
    sched_factor = float(train_params.get("lr_scheduler_factor", 0.5))
    sched_patience = int(train_params.get("lr_scheduler_patience", 4))
    min_lr = float(train_params.get("min_learning_rate", 1e-5))

    device_pref = str(
        device if device is not None else train_params.get("device", exp_cfg.get("device", "auto"))
    )
    torch_device = resolve_device(device_pref)

    base_artifacts = Path(
        artifacts_dir
        if artifacts_dir is not None
        else train_params.get("artifacts_dir", exp_cfg.get("artifacts_dir", "artifacts"))
    )
    subset_dir = base_artifacts / subset
    subset_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = Path(data_cfg["paths"]["processed_dir"])
    max_rul = float(data_cfg.get("preprocessing", {}).get("max_rul", 125.0))

    eng_col = str(feat_cfg["engine_col"])
    cyc_col = str(feat_cfg["cycle_col"])
    tgt_col = str(feat_cfg["target_col"])
    op_cols = [str(c) for c in feat_cfg["operational_settings"]]
    sensor_cols = [str(c) for c in feat_cfg["sensor_columns"]]
    window_size = int(feat_cfg["window_size"])
    stride = int(feat_cfg["stride"])
    n_regimes = int(feat_cfg["n_regimes"])

    train_df = pd.read_csv(proc_dir / f"train_{subset}.csv")
    val_df = pd.read_csv(proc_dir / f"val_{subset}.csv")

    # Fit RegimeConditionedScaler strictly on training data to avoid leakage.
    scaler = RegimeConditionedScaler(
        n_regimes=n_regimes,
        op_cols=op_cols,
        sensor_cols=sensor_cols,
        random_state=seed,
    )
    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)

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

    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError(
            f"Empty sliding windows for subset {subset}: "
            f"train={len(x_train)}, val={len(x_val)}."
        )

    drop_last = len(x_train) > resolved_batch_size and (len(x_train) % resolved_batch_size == 1)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=resolved_batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=max(resolved_batch_size, 256),
        shuffle=False,
    )

    model = CNNBiGRURUL.from_config(train_cfg, num_features=len(sensor_cols)).to(torch_device)
    criterion = build_loss(train_cfg).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=resolved_lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=sched_factor,
        patience=sched_patience,
        min_lr=min_lr,
    )

    if tracking_backend is not None:
        resolved_backend = tracking_backend
    elif not bool(tracking_cfg.get("enabled", True)):
        resolved_backend = "none"
    else:
        resolved_backend = str(tracking_cfg.get("backend", "mlflow"))

    tracker = _ExperimentTracker(
        backend=resolved_backend,
        experiment_name=str(exp_cfg.get("name", "cmapss-rul")),
        run_name=f"{subset}-cnn-bigru",
        tracking_cfg=tracking_cfg,
        params={
            "subset": subset,
            "epochs": resolved_epochs,
            "batch_size": resolved_batch_size,
            "learning_rate": resolved_lr,
            "weight_decay": weight_decay,
            "window_size": window_size,
            "stride": stride,
            "n_regimes": n_regimes,
            "loss_type": str(train_cfg.get("loss", {}).get("type", "nasa_asymmetric")),
            "gru_hidden_size": int(model.gru_hidden_size),
            "gru_num_layers": int(model.gru_num_layers),
            "dropout": float(model.dropout),
            "device": str(torch_device),
            "train_windows": int(len(x_train)),
            "val_windows": int(len(x_val)),
        },
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float | int]] = []

    try:
        for epoch in range(1, resolved_epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(torch_device)
                batch_y = batch_y.to(torch_device)

                optimizer.zero_grad(set_to_none=True)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

                bs = batch_x.size(0)
                running_loss += float(loss.item()) * bs
                seen += bs

            train_loss = running_loss / max(seen, 1)
            val_loss, val_metrics = _evaluate_loader(
                model,
                val_loader,
                criterion,
                torch_device,
                max_rul=max_rul,
            )
            scheduler.step(val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])

            epoch_record: dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_rmse": float(val_metrics["rmse"]),
                "val_mae": float(val_metrics["mae"]),
                "val_nasa_score": float(val_metrics["nasa_score"]),
                "lr": current_lr,
            }
            history.append(epoch_record)
            tracker.log_metrics(
                {k: float(v) for k, v in epoch_record.items() if k != "epoch"},
                step=epoch,
            )

            print(
                f"[{subset}] Epoch {epoch:02d}/{resolved_epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_RMSE={val_metrics['rmse']:.4f} | val_MAE={val_metrics['mae']:.4f} | "
                f"val_NASA={val_metrics['nasa_score']:.2f} | lr={current_lr:.6f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_epoch = epoch
                best_val_metrics = {k: float(v) for k, v in val_metrics.items()}
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"[{subset}] Early stopping triggered at epoch {epoch}.")
                    break

        if best_state_dict is None:
            raise RuntimeError("Training completed without producing a valid checkpoint.")

        scaler_path = scaler.save(subset_dir / "regime_scaler.joblib")
        checkpoint_path = subset_dir / "best_model.pt"
        checkpoint_payload: dict[str, Any] = {
            "subset": str(subset),
            "model_state_dict": best_state_dict,
            "model_config": {
                "num_features": int(model.num_features),
                "conv_channels": [int(c) for c in model.conv_channels],
                "kernel_size": int(model.kernel_size),
                "gru_hidden_size": int(model.gru_hidden_size),
                "gru_num_layers": int(model.gru_num_layers),
                "head_hidden_size": int(model.head_hidden_size),
                "dropout": float(model.dropout),
                "mc_dropout_samples": int(model.mc_dropout_samples),
            },
            "feature_config": {
                "n_regimes": int(n_regimes),
                "window_size": int(window_size),
                "stride": int(stride),
                "engine_col": str(eng_col),
                "cycle_col": str(cyc_col),
                "target_col": str(tgt_col),
                "operational_settings": list(op_cols),
                "sensor_columns": list(sensor_cols),
            },
            "max_rul": float(max_rul),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "best_val_metrics": best_val_metrics,
        }
        torch.save(checkpoint_payload, checkpoint_path)

        summary: dict[str, Any] = {
            "subset": subset,
            "device": str(torch_device),
            "train_windows": int(len(x_train)),
            "val_windows": int(len(x_val)),
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "best_val_metrics": best_val_metrics,
            "checkpoint_path": str(checkpoint_path),
            "scaler_path": str(scaler_path),
            "history": history,
        }
        summary_path = subset_dir / "train_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)

        tracker.log_metrics(
            {
                "best_val_loss": float(best_val_loss),
                "best_val_rmse": float(best_val_metrics["rmse"]),
                "best_val_mae": float(best_val_metrics["mae"]),
                "best_val_nasa_score": float(best_val_metrics["nasa_score"]),
            },
            step=best_epoch,
        )
        return summary
    finally:
        tracker.close()


def main() -> None:
    """CLI entrypoint for training CNNBiGRURUL."""
    parser = argparse.ArgumentParser(description="Train CNNBiGRURUL on C-MAPSS splits.")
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
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('auto', 'cpu', or 'cuda').",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Override base artifacts output directory.",
    )
    parser.add_argument(
        "--tracking",
        type=str,
        default=None,
        help="Override tracking backend ('mlflow', 'wandb', 'none').",
    )
    args = parser.parse_args()

    summary = train_model(
        subset=args.subset,
        data_config_path=args.data_config,
        train_config_path=args.train_config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        artifacts_dir=args.artifacts_dir,
        tracking_backend=args.tracking,
    )
    print(
        f"[{args.subset}] Saved artifacts to {Path(summary['checkpoint_path']).parent} | "
        f"best_epoch={summary['best_epoch']} | "
        f"best_val_RMSE={summary['best_val_metrics']['rmse']:.4f} | "
        f"best_val_NASA={summary['best_val_metrics']['nasa_score']:.2f}"
    )


if __name__ == "__main__":
    main()
