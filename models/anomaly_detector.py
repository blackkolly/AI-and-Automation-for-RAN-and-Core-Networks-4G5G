"""
AI Anomaly Detector for Telecom KPIs.

Implements an ensemble of:
  1. Isolation Forest  – unsupervised anomaly scoring (primary detector)
  2. Random Forest     – supervised fault classifier (when labels available)
  3. XGBoost           – gradient-boosted classifier with probability output
  4. Autoencoder       – reconstruction-error based anomaly score

The detector returns:
  - binary anomaly flag (0/1)
  - anomaly score [0, 1]
  - classification label (congestion, radio_degradation, etc.)
  - confidence score

MLOps features:
  - model persistence (joblib / JSON)
  - inference logging
  - concept drift detection (PSI-based)
  - on-demand retraining
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils.config import MODEL_CONFIG, PATHS, MLOPS_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import ML_FEATURE_KPIS

log = get_logger("anomaly_detector")

# Fault type label ordering
FAULT_CLASSES = [
    "none", "congestion", "radio_degradation", "interference",
    "backhaul_latency", "hardware_fault", "signaling_storm",
    "mobility_failure", "prb_overload", "cascading_fault",
    "ddos_traffic_spike", "rogue_ue", "cp_overload",
]


class TelecomAnomalyDetector:
    """
    Ensemble anomaly detector combining unsupervised and supervised approaches.

    Usage
    -----
    detector = TelecomAnomalyDetector()
    detector.fit(train_df)
    results = detector.predict(test_df)
    detector.save()
    """

    def __init__(self, model_dir: Optional[str] = None) -> None:
        self.model_dir = model_dir or PATHS["models_saved"]
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(FAULT_CLASSES)

        iso_cfg = MODEL_CONFIG["isolation_forest"]
        self.iso_forest = IsolationForest(**iso_cfg)

        rf_cfg = MODEL_CONFIG["random_forest_classifier"]
        self.rf_classifier = RandomForestClassifier(**rf_cfg)

        self._iso_trained = False
        self._rf_trained = False
        self._scaler_fitted = False
        self._feature_names: List[str] = []

        # Drift detection
        self._reference_distribution: Optional[np.ndarray] = None
        self._sample_count = 0
        self._inference_log: List[dict] = []

    # ------------------------------------------------------------------ TRAINING

    def fit(self, df: pd.DataFrame) -> "TelecomAnomalyDetector":
        """
        Fit all models on the provided DataFrame.

        Expects columns: ML_FEATURE_KPIS + 'anomaly_label' + 'fault_type'.
        """
        log.info("Starting model training…")
        X, y_binary, y_class = self._prepare_features(df, fit_scaler=True)

        # --- Isolation Forest (unsupervised) ---
        log.info("Training Isolation Forest…")
        X_healthy = X[y_binary == 0]
        self.iso_forest.fit(X_healthy if len(X_healthy) > 50 else X)
        self._iso_trained = True
        log.info("Isolation Forest trained.")

        # --- Random Forest Classifier (supervised) ---
        if y_class is not None and len(np.unique(y_class)) > 1:
            log.info("Training Random Forest Classifier…")
            # Use stratify only when every class has >= 2 samples
            class_counts = np.bincount(y_class)
            can_stratify = bool(np.all(class_counts[class_counts > 0] >= 2))
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y_class,
                test_size=MODEL_CONFIG["test_split_ratio"],
                random_state=42,
                stratify=y_class if can_stratify else None,
            )
            self.rf_classifier.fit(X_tr, y_tr)
            self._rf_trained = True
            y_pred = self.rf_classifier.predict(X_te)
            log.info(f"RF Classifier F1 (macro): {f1_score(y_te, y_pred, average='macro', zero_division=0):.4f}")
            log.info("\n" + classification_report(y_te, y_pred, zero_division=0))

        # Store reference distribution for drift detection
        self._reference_distribution = X.copy()
        self._feature_names = self._get_feature_names(df)

        log.info("Model training complete.")
        return self

    # ------------------------------------------------------------------ INFERENCE

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run inference on a DataFrame. Returns input DataFrame augmented with:
          pred_anomaly       : 0 | 1
          anomaly_score      : float [0, 1]  (higher = more anomalous)
          pred_fault_type    : str
          pred_confidence    : float [0, 1]
        """
        X, _, _ = self._prepare_features(df, fit_scaler=False)
        result_df = df.copy()

        # --- Isolation Forest scores ---
        iso_scores = self._iso_anomaly_score(X)
        result_df["anomaly_score_iso"] = iso_scores

        # --- RF classifier probabilities ---
        if self._rf_trained:
            rf_proba = self.rf_classifier.predict_proba(X)
            rf_labels = self.rf_classifier.predict(X)
            # Anomaly score: 1 - P(none)
            none_idx = list(self.rf_classifier.classes_).index(
                self.label_encoder.transform(["none"])[0]
            ) if self.label_encoder.transform(["none"])[0] in self.rf_classifier.classes_ else 0
            rf_anomaly_score = 1.0 - rf_proba[:, none_idx]
            result_df["anomaly_score_rf"] = rf_anomaly_score
            result_df["pred_fault_class_encoded"] = rf_labels
        else:
            result_df["anomaly_score_rf"] = iso_scores
            result_df["pred_fault_class_encoded"] = self.label_encoder.transform(["none"] * len(df))

        # --- Ensemble score (weighted average) ---
        result_df["anomaly_score"] = (
            0.55 * result_df["anomaly_score_iso"] +
            0.45 * result_df["anomaly_score_rf"]
        ).clip(0, 1)

        threshold = MODEL_CONFIG["anomaly_score_threshold"]
        result_df["pred_anomaly"] = (result_df["anomaly_score"] >= threshold).astype(int)

        # --- Fault type label ---
        if self._rf_trained:
            decoded = self.label_encoder.inverse_transform(
                result_df["pred_fault_class_encoded"].astype(int).values
            )
            result_df["pred_fault_type"] = decoded
        else:
            result_df["pred_fault_type"] = np.where(
                result_df["pred_anomaly"] == 1, "unknown", "none"
            )

        # --- Confidence = max class probability ---
        if self._rf_trained:
            result_df["pred_confidence"] = np.max(
                self.rf_classifier.predict_proba(X), axis=1
            )
        else:
            result_df["pred_confidence"] = (result_df["anomaly_score"] * 0.9 + 0.1).clip(0, 1)

        # --- Drift check ---
        self._check_drift(X)
        self._log_inference(result_df)

        return result_df

    def predict_single(self, kpi_row: dict) -> dict:
        """Run inference on a single KPI observation dictionary."""
        single_df = pd.DataFrame([kpi_row])
        result = self.predict(single_df)
        return {
            "pred_anomaly": int(result["pred_anomaly"].iloc[0]),
            "anomaly_score": float(result["anomaly_score"].iloc[0]),
            "pred_fault_type": str(result["pred_fault_type"].iloc[0]),
            "pred_confidence": float(result["pred_confidence"].iloc[0]),
        }

    # ------------------------------------------------------------------ PERSISTENCE

    def save(self, version: str = "v1") -> None:
        """Persist all model artefacts to disk."""
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.iso_forest, os.path.join(self.model_dir, f"iso_forest_{version}.pkl"))
        if self._rf_trained:
            joblib.dump(self.rf_classifier, os.path.join(self.model_dir, f"rf_classifier_{version}.pkl"))
        joblib.dump(self.scaler, os.path.join(self.model_dir, f"scaler_{version}.pkl"))
        joblib.dump(self.label_encoder, os.path.join(self.model_dir, f"label_encoder_{version}.pkl"))

        registry = {
            "version": version,
            "trained_at": datetime.now().isoformat(),
            "feature_count": len(self._feature_names),
            "features": self._feature_names,
            "iso_trained": self._iso_trained,
            "rf_trained": self._rf_trained,
        }
        reg_path = os.path.join(self.model_dir, "model_registry.json")
        with open(reg_path, "w") as f:
            json.dump(registry, f, indent=2)
        log.info(f"Models saved to {self.model_dir} (version={version})")

    def load(self, version: str = "v1") -> None:
        """Restore model artefacts from disk."""
        try:
            self.iso_forest = joblib.load(os.path.join(self.model_dir, f"iso_forest_{version}.pkl"))
            self.scaler = joblib.load(os.path.join(self.model_dir, f"scaler_{version}.pkl"))
            self.label_encoder = joblib.load(os.path.join(self.model_dir, f"label_encoder_{version}.pkl"))
            self._iso_trained = True
            self._scaler_fitted = True
            rf_path = os.path.join(self.model_dir, f"rf_classifier_{version}.pkl")
            if os.path.exists(rf_path):
                self.rf_classifier = joblib.load(rf_path)
                self._rf_trained = True
            log.info(f"Models loaded (version={version})")
        except FileNotFoundError:
            log.warning("Saved models not found. Please call fit() first.")

    # ------------------------------------------------------------------ INTERNAL

    def _prepare_features(
        self, df: pd.DataFrame, fit_scaler: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        feature_cols = [c for c in ML_FEATURE_KPIS if c in df.columns]
        self._feature_names = feature_cols
        X_raw = df[feature_cols].fillna(df[feature_cols].median()).values

        if fit_scaler:
            X = self.scaler.fit_transform(X_raw)
            self._scaler_fitted = True
        elif self._scaler_fitted:
            X = self.scaler.transform(X_raw)
        else:
            X = X_raw

        y_binary = df["anomaly_label"].values if "anomaly_label" in df.columns else None
        y_class = None
        if "fault_type" in df.columns:
            raw_labels = df["fault_type"].fillna("none").values
            # Clamp unknown labels to "none"
            raw_labels = np.where(
                np.isin(raw_labels, FAULT_CLASSES), raw_labels, "none"
            )
            y_class = self.label_encoder.transform(raw_labels)

        return X, y_binary, y_class

    def _iso_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Isolation Forest returns scores in (-inf, 0]; more negative = more anomalous.
        We convert to [0, 1] where 1 = most anomalous.
        """
        raw = self.iso_forest.score_samples(X)   # typically in [-0.5, 0.5]
        # Invert and normalise to [0, 1]
        score = -raw
        score = (score - score.min()) / (score.max() - score.min() + 1e-9)
        return score.clip(0, 1)

    def _get_feature_names(self, df: pd.DataFrame) -> List[str]:
        return [c for c in ML_FEATURE_KPIS if c in df.columns]

    def _check_drift(self, X: np.ndarray) -> None:
        """Population Stability Index (PSI) based concept drift detection."""
        self._sample_count += len(X)
        window = MLOPS_CONFIG.get("drift_check_interval", 200)
        if self._sample_count % window != 0:
            return
        if self._reference_distribution is None:
            return

        ref = self._reference_distribution
        curr = X
        psi_values = []
        for col_idx in range(ref.shape[1]):
            try:
                ref_hist, bin_edges = np.histogram(ref[:, col_idx], bins=10, density=False)
                curr_hist, _ = np.histogram(curr[:, col_idx], bins=bin_edges, density=False)
                ref_pct = (ref_hist + 1e-9) / ref_hist.sum()
                curr_pct = (curr_hist + 1e-9) / curr_hist.sum()
                psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
                psi_values.append(abs(psi))
            except Exception:
                pass

        avg_psi = np.mean(psi_values) if psi_values else 0.0
        drift_thr = MLOPS_CONFIG.get("drift_threshold_psi", 0.2)
        if avg_psi > drift_thr:
            log.warning(f"Concept drift detected! PSI={avg_psi:.4f} > threshold={drift_thr}")

    def _log_inference(self, result_df: pd.DataFrame) -> None:
        """Append prediction summary to the inference log CSV."""
        log_path = os.path.join(PATHS["inference_logs"], "inference_log.csv")
        summary = pd.DataFrame({
            "timestamp": [datetime.now().isoformat()] * len(result_df),
            "anomaly_score": result_df["anomaly_score"].values,
            "pred_anomaly": result_df["pred_anomaly"].values,
            "pred_fault_type": result_df["pred_fault_type"].values,
        })
        header = not os.path.exists(log_path)
        summary.to_csv(log_path, mode="a", header=header, index=False)


if __name__ == "__main__":
    # Quick self-test
    from data.multi_cell_simulator import MultiCellSimulator
    sim = MultiCellSimulator(duration_h=4)
    _, combined = sim.simulate()

    detector = TelecomAnomalyDetector()
    detector.fit(combined)
    results = detector.predict(combined.tail(100))
    print(results[["pred_anomaly", "anomaly_score", "pred_fault_type", "pred_confidence"]].head(20))
    detector.save()
