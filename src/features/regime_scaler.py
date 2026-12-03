"""Regime-conditioned feature scaling for multi-operating-regime C-MAPSS data."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DEFAULT_OP_COLS: tuple[str, ...] = ("op_setting_1", "op_setting_2", "op_setting_3")
DEFAULT_SENSOR_COLS: tuple[str, ...] = tuple(f"sensor_{i}" for i in range(1, 22))


def _clamp_scaler(scaler: StandardScaler, eps: float) -> StandardScaler:
    """Prevent near-zero or non-finite scales from causing numerical blow-ups."""
    if scaler.scale_ is not None:
        mask = (scaler.scale_ < eps) | ~np.isfinite(scaler.scale_)
        if np.any(mask):
            scaler.scale_[mask] = 1.0
            if hasattr(scaler, "var_") and scaler.var_ is not None:
                scaler.var_[mask] = 0.0
    return scaler


class RegimeConditionedScaler:
    """Cluster operational settings into regimes and apply per-regime sensor scaling."""

    def __init__(
        self,
        n_regimes: int = 6,
        op_cols: Sequence[str] = DEFAULT_OP_COLS,
        sensor_cols: Sequence[str] = DEFAULT_SENSOR_COLS,
        random_state: int = 42,
        eps: float = 1e-8,
    ) -> None:
        if n_regimes < 1:
            raise ValueError(f"n_regimes must be >= 1, got {n_regimes}.")
        if not op_cols:
            raise ValueError("op_cols must be non-empty.")
        if not sensor_cols:
            raise ValueError("sensor_cols must be non-empty.")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}.")

        self.n_regimes = n_regimes
        self.op_cols = list(op_cols)
        self.sensor_cols = list(sensor_cols)
        self.random_state = random_state
        self.eps = eps

        self.op_scaler_: StandardScaler | None = None
        self.kmeans_: KMeans | None = None
        self.global_scaler_: StandardScaler | None = None
        self.regime_scalers_: dict[int, StandardScaler] = {}
        self.is_fitted_: bool = False

    def _validate_columns(self, df: pd.DataFrame, cols: Sequence[str]) -> None:
        """Ensure all required columns are present in the DataFrame."""
        missing = [col for col in cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _extract_finite_array(self, df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
        """Extract float64 NumPy array for given columns and verify all values are finite."""
        arr = df[list(cols)].to_numpy(dtype=np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values (NaN or Inf) found in columns: {list(cols)}")
        return arr

    def _check_is_fitted(self) -> None:
        """Raise RuntimeError if the scaler has not been fitted yet."""
        if not self.is_fitted_ or self.op_scaler_ is None or self.kmeans_ is None:
            raise RuntimeError("RegimeConditionedScaler must be fitted before calling this method.")

    def fit(self, df: pd.DataFrame) -> RegimeConditionedScaler:
        """Fit operational-regime KMeans and per-regime sensor StandardScalers on training data."""
        required_cols = self.op_cols + self.sensor_cols
        self._validate_columns(df, required_cols)

        if len(df) < self.n_regimes:
            raise ValueError(
                f"Need at least {self.n_regimes} rows to fit {self.n_regimes} regimes, "
                f"got {len(df)}."
            )

        op_values = self._extract_finite_array(df, self.op_cols)
        sensor_values = self._extract_finite_array(df, self.sensor_cols)

        self.op_scaler_ = _clamp_scaler(StandardScaler().fit(op_values), self.eps)
        op_scaled = self.op_scaler_.transform(op_values)

        self.kmeans_ = KMeans(
            n_clusters=self.n_regimes,
            random_state=self.random_state,
            n_init=10,
        ).fit(op_scaled)

        self.global_scaler_ = _clamp_scaler(StandardScaler().fit(sensor_values), self.eps)
        regimes = self.kmeans_.labels_

        self.regime_scalers_ = {}
        for r in range(self.n_regimes):
            mask = regimes == r
            if np.any(mask):
                scaler = StandardScaler().fit(sensor_values[mask])
                self.regime_scalers_[r] = _clamp_scaler(scaler, self.eps)
            else:
                self.regime_scalers_[r] = copy.deepcopy(self.global_scaler_)

        self.is_fitted_ = True
        return self

    def predict_regime(self, df: pd.DataFrame) -> np.ndarray:
        """Predict operating regime cluster labels from operational settings."""
        self._check_is_fitted()
        self._validate_columns(df, self.op_cols)

        if len(df) == 0:
            return np.empty((0,), dtype=np.int32)

        assert self.op_scaler_ is not None and self.kmeans_ is not None
        op_values = self._extract_finite_array(df, self.op_cols)
        op_scaled = self.op_scaler_.transform(op_values)
        return self.kmeans_.predict(op_scaled)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale sensor columns using the per-regime scalers learned during fit."""
        self._check_is_fitted()
        required_cols = self.op_cols + self.sensor_cols
        self._validate_columns(df, required_cols)

        out = df.copy()
        if len(out) == 0:
            for col in self.sensor_cols:
                out[col] = out[col].astype(np.float64)
            return out

        sensor_values = self._extract_finite_array(out, self.sensor_cols)
        regimes = self.predict_regime(out)

        scaled = np.empty_like(sensor_values, dtype=np.float64)
        for r in range(self.n_regimes):
            mask = regimes == r
            if np.any(mask):
                scaled[mask] = self.regime_scalers_[r].transform(sensor_values[mask])

        if not np.all(np.isfinite(scaled)):
            raise ValueError("Scaled sensor output contains non-finite values.")

        for idx, col in enumerate(self.sensor_cols):
            out[col] = scaled[:, idx]

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on df and return regime-normalized copy of df."""
        return self.fit(df).transform(df)

    def save(self, path: str | Path) -> Path:
        """Persist fitted RegimeConditionedScaler to disk with joblib."""
        self._check_is_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> RegimeConditionedScaler:
        """Load a previously saved RegimeConditionedScaler from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Saved RegimeConditionedScaler not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls) or not obj.is_fitted_:
            raise ValueError(f"Loaded object from {in_path} is not a fitted {cls.__name__}.")
        return obj
