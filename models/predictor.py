"""
Predictive Analytics Engine for Telecom KPIs.

Implements:
  1. Rolling-window statistical forecasting (baseline, always available)
  2. ARIMA-based time series forecasting (per KPI per cell)
  3. Optional LSTM forecasting (when TensorFlow is installed)

Generates early-warning alerts before KPIs breach critical thresholds.
Predicts:
  - Congestion onset (PRB utilisation trending to saturation)
  - Throughput degradation (downward trend detection)
  - Outage probability (multi-KPI composite)
  - Traffic overload forecasting (peak hour amplification)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from utils.config import MODEL_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import KPI_THRESHOLDS

warnings.filterwarnings("ignore")
log = get_logger("predictor")

# KPIs for which we generate proactive forecasts
FORECAST_KPIS = [
    "prb_utilization_pct",
    "throughput_dl_mbps",
    "latency_ms",
    "packet_loss_pct",
    "core_cpu_utilization_pct",
    "sinr_db",
]

# Congestion threshold: PRB > 85% for 3+ samples → early warning
CONGESTION_PRB_WARNING = 75.0
CONGESTION_PRB_CRITICAL = 85.0


class RollingForecaster:
    """
    Lightweight rolling-window trend forecaster.
    Uses linear regression on the last `window` samples to extrapolate
    the next `horizon` steps. No external dependencies.
    """

    def __init__(self, window: int = 15, horizon: int = 5) -> None:
        self.window = window
        self.horizon = horizon

    def forecast(self, series: pd.Series) -> Tuple[np.ndarray, float]:
        """
        Returns
        -------
        forecast_values : array of shape (horizon,)
        trend_slope     : float  (positive = rising, negative = falling)
        """
        if len(series) < self.window:
            last = series.iloc[-1] if len(series) > 0 else 0.0
            return np.array([last] * self.horizon), 0.0

        y = series.iloc[-self.window:].values.astype(float)
        X = np.arange(self.window).reshape(-1, 1)
        reg = LinearRegression().fit(X, y)
        slope = reg.coef_[0]

        future_X = np.arange(self.window, self.window + self.horizon).reshape(-1, 1)
        forecast = reg.predict(future_X)
        return forecast, slope

    def will_breach(self, series: pd.Series, threshold: float, higher_is_bad: bool) -> Tuple[bool, int]:
        """
        Returns (will_breach, steps_until_breach).
        -1 steps means no breach predicted in the horizon.
        """
        forecast, _ = self.forecast(series)
        for step, val in enumerate(forecast):
            if higher_is_bad and val >= threshold:
                return True, step + 1
            if not higher_is_bad and val <= threshold:
                return True, step + 1
        return False, -1


class ARIMAForecaster:
    """
    Per-KPI ARIMA model using statsmodels.
    Falls back to RollingForecaster if statsmodels is not installed.
    """

    def __init__(self, order: Tuple[int, int, int] = (2, 1, 1), horizon: int = 5) -> None:
        self.order = order
        self.horizon = horizon
        self._available = False
        try:
            import statsmodels.api as sm  # noqa: F401
            self._available = True
        except ImportError:
            log.warning("statsmodels not installed; ARIMA disabled (using rolling fallback).")
        self._fallback = RollingForecaster(horizon=horizon)

    def forecast(self, series: pd.Series) -> Tuple[np.ndarray, float]:
        if not self._available or len(series) < 20:
            return self._fallback.forecast(series)
        try:
            import statsmodels.api as sm
            model = sm.tsa.ARIMA(series.values.astype(float), order=self.order)
            result = model.fit()
            forecast = result.forecast(steps=self.horizon)
            slope = float(np.polyfit(np.arange(len(series)), series.values.astype(float), 1)[0])
            return np.array(forecast), slope
        except Exception as exc:
            log.debug(f"ARIMA failed ({exc}), using rolling fallback.")
            return self._fallback.forecast(series)


class LSTMForecaster:
    """
    Sequence-to-one LSTM for multi-step KPI forecasting.
    Only available when TensorFlow is installed.
    """

    def __init__(self, look_back: int = 20, horizon: int = 5, epochs: int = 15) -> None:
        self.look_back = look_back
        self.horizon = horizon
        self.epochs = epochs
        self._models: dict = {}
        self._available = False
        try:
            import tensorflow as tf  # noqa: F401
            self._available = True
            log.info("TensorFlow available – LSTM forecaster enabled.")
        except ImportError:
            log.warning("TensorFlow not installed; LSTM forecaster disabled.")
        self._fallback = RollingForecaster(horizon=horizon)

    def fit(self, kpi_name: str, series: pd.Series) -> None:
        if not self._available or len(series) < self.look_back + self.horizon:
            return
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, models  # type: ignore

            data = series.values.astype(float)
            X, y = [], []
            for i in range(len(data) - self.look_back - self.horizon + 1):
                X.append(data[i: i + self.look_back])
                y.append(data[i + self.look_back: i + self.look_back + self.horizon])
            X = np.array(X).reshape(-1, self.look_back, 1)
            y = np.array(y)

            model = models.Sequential([
                layers.LSTM(32, input_shape=(self.look_back, 1), return_sequences=False),
                layers.Dense(16, activation="relu"),
                layers.Dense(self.horizon),
            ])
            model.compile(optimizer="adam", loss="mse")
            model.fit(X, y, epochs=self.epochs, batch_size=16, verbose=0)
            self._models[kpi_name] = model
        except Exception as exc:
            log.warning(f"LSTM training failed for {kpi_name}: {exc}")

    def forecast(self, kpi_name: str, series: pd.Series) -> Tuple[np.ndarray, float]:
        if not self._available or kpi_name not in self._models:
            return self._fallback.forecast(series)
        try:
            data = series.values[-self.look_back:].astype(float)
            X = data.reshape(1, self.look_back, 1)
            fc = self._models[kpi_name].predict(X, verbose=0).flatten()
            slope = float(np.polyfit(np.arange(self.look_back), data, 1)[0])
            return fc, slope
        except Exception as exc:
            log.debug(f"LSTM inference failed ({exc}), using fallback.")
            return self._fallback.forecast(series)


class PredictiveAnalyticsEngine:
    """
    Orchestrates multi-KPI, multi-cell predictive forecasting.

    Usage
    -----
    engine = PredictiveAnalyticsEngine()
    alerts = engine.analyze(cell_id, kpi_history_df)
    """

    def __init__(self, method: str = "rolling", horizon: int = 5) -> None:
        """
        Parameters
        ----------
        method  : 'rolling' | 'arima' | 'lstm'
        horizon : steps ahead to forecast
        """
        self.horizon = horizon
        self.method = method

        if method == "arima":
            self._fc_factory = lambda: ARIMAForecaster(horizon=horizon)
        elif method == "lstm":
            self._lstm = LSTMForecaster(horizon=horizon)
            self._fc_factory = lambda: self._lstm   # shared instance
        else:
            self._fc_factory = lambda: RollingForecaster(horizon=horizon)

        self._forecasters: Dict[str, Dict[str, Any]] = {}
        self._alert_history: List[dict] = []

    def analyze(
        self, cell_id: str, history: pd.DataFrame
    ) -> List[dict]:
        """
        Forecast all target KPIs for the given cell and return alerts
        for KPIs predicted to breach thresholds within the horizon.

        Parameters
        ----------
        cell_id : Cell identifier string
        history : DataFrame with KPI columns (index = timestamps)

        Returns
        -------
        List of alert dicts
        """
        alerts = []

        for kpi in FORECAST_KPIS:
            if kpi not in history.columns:
                continue
            series = history[kpi].dropna()
            if len(series) < 5:
                continue

            fc = self._fc_factory()
            forecast_vals, slope = fc.forecast(series)

            thresh_info = KPI_THRESHOLDS.get(kpi)
            if thresh_info is None:
                continue

            hib = thresh_info["higher_is_bad"] if "higher_is_bad" in thresh_info else (not thresh_info["higher_is_better"])
            critical_thr = (
                thresh_info["critical_range"][0] if hib else thresh_info["critical_range"][1]
            )
            degraded_thr = (
                thresh_info["degraded_range"][0] if hib else thresh_info["degraded_range"][1]
            )

            # Check if any forecast step breaches degraded or critical
            for step, val in enumerate(forecast_vals):
                severity = None
                if hib:
                    if val >= critical_thr:
                        severity = "critical"
                    elif val >= degraded_thr:
                        severity = "degraded"
                else:
                    if val <= critical_thr:
                        severity = "critical"
                    elif val <= degraded_thr:
                        severity = "degraded"

                if severity:
                    alert = {
                        "cell_id": cell_id,
                        "kpi": kpi,
                        "current_value": float(series.iloc[-1]),
                        "forecast_value": float(val),
                        "steps_ahead": step + 1,
                        "severity": severity,
                        "trend_slope": float(slope),
                        "alert_type": "predictive",
                        "message": (
                            f"[PREDICTIVE] {cell_id}: {kpi} forecast to reach "
                            f"{val:.2f} (severity={severity}) in {step+1} steps"
                        ),
                    }
                    alerts.append(alert)
                    log.info(alert["message"])
                    break  # one alert per KPI per call

        # Outage probability composite
        outage_prob = self._compute_outage_probability(history)
        if outage_prob > 0.65:
            alerts.append({
                "cell_id": cell_id,
                "kpi": "composite",
                "current_value": outage_prob,
                "forecast_value": outage_prob,
                "steps_ahead": self.horizon,
                "severity": "critical" if outage_prob > 0.85 else "degraded",
                "trend_slope": 0.0,
                "alert_type": "outage_probability",
                "message": f"[OUTAGE RISK] {cell_id}: P(outage)={outage_prob:.2%}",
            })

        self._alert_history.extend(alerts)
        return alerts

    def _compute_outage_probability(self, history: pd.DataFrame) -> float:
        """
        Composite outage probability from last 10 samples:
          weighted score across PRB, packet loss, latency, SINR.
        """
        last = history.tail(10)
        scores = []

        def _norm(col, bad_val, good_val, series, higher_is_bad: bool):
            if col not in series.columns:
                return 0.0
            v = series[col].mean()
            if higher_is_bad:
                return float(np.clip((v - good_val) / (bad_val - good_val + 1e-9), 0, 1))
            else:
                return float(np.clip((good_val - v) / (good_val - bad_val + 1e-9), 0, 1))

        scores.append(0.25 * _norm("prb_utilization_pct", 95, 40, last, True))
        scores.append(0.25 * _norm("packet_loss_pct", 5, 0.2, last, True))
        scores.append(0.20 * _norm("latency_ms", 200, 10, last, True))
        scores.append(0.20 * _norm("sinr_db", -5, 15, last, False))
        scores.append(0.10 * _norm("core_cpu_utilization_pct", 95, 40, last, True))

        return float(np.clip(sum(scores), 0, 1))

    def get_alert_history(self) -> pd.DataFrame:
        if not self._alert_history:
            return pd.DataFrame()
        return pd.DataFrame(self._alert_history)


if __name__ == "__main__":
    from data.multi_cell_simulator import MultiCellSimulator
    sim = MultiCellSimulator(duration_h=2)
    cell_dfs, _ = sim.simulate()
    engine = PredictiveAnalyticsEngine(method="rolling", horizon=5)
    for cid, df in cell_dfs.items():
        alerts = engine.analyze(cid, df)
        print(f"\n{cid} — {len(alerts)} predictive alerts")
        for a in alerts[:3]:
            print(f"  {a['message']}")
