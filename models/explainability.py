"""
Explainable AI (XAI) Module for Telecom Anomaly Detection.

Provides:
  1. Feature Importance (RF / XGBoost intrinsic)
  2. SHAP TreeExplainer values (when shap is installed)
  3. KPI contribution breakdown for individual predictions
  4. Anomaly reasoning narrative generator

Used by the dashboard to explain WHY a fault was detected and
WHICH KPIs contributed most — essential for operator trust (XAI).

References:
  - Lundberg & Lee (2017) – SHAP unified framework
  - 3GPP TS 28.312 – AI/ML management
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.logger import get_logger
from utils.telecom_thresholds import KPI_THRESHOLDS, ML_FEATURE_KPIS

log = get_logger("explainability")


class FeatureImportanceExplainer:
    """
    Extracts and ranks feature importances from a trained tree-based model
    (Random Forest / XGBoost) and maps them back to KPI names.
    """

    def __init__(self, model, feature_names: List[str]) -> None:
        self.model = model
        self.feature_names = feature_names
        self._importance_df: Optional[pd.DataFrame] = None

    def compute(self) -> pd.DataFrame:
        """Return DataFrame with columns [feature, importance, rank, unit]."""
        if not hasattr(self.model, "feature_importances_"):
            log.warning("Model has no feature_importances_ attribute.")
            return pd.DataFrame()

        importances = self.model.feature_importances_
        df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
        })
        df["unit"] = df["feature"].map(
            lambda k: KPI_THRESHOLDS.get(k, {}).get("unit", "")
        )
        df["description"] = df["feature"].map(
            lambda k: KPI_THRESHOLDS.get(k, {}).get("description", k)
        )
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        self._importance_df = df
        return df

    def top_features(self, n: int = 10) -> pd.DataFrame:
        if self._importance_df is None:
            self.compute()
        return self._importance_df.head(n)

    def plot_dict(self, n: int = 10) -> dict:
        """Return {feature: importance} dict for dashboard charting."""
        top = self.top_features(n)
        return dict(zip(top["feature"], top["importance"]))


class SHAPExplainer:
    """
    SHAP-based per-prediction explanation.
    Uses TreeExplainer for tree models (fast) or KernelExplainer fallback.
    Gracefully degrades if shap is not installed.
    """

    def __init__(self, model, X_background: np.ndarray, feature_names: List[str]) -> None:
        self.model = model
        self.feature_names = feature_names
        self._explainer = None
        self._available = False

        try:
            import shap
            if hasattr(model, "predict_proba"):
                try:
                    self._explainer = shap.TreeExplainer(model)
                    self._available = True
                    log.info("SHAP TreeExplainer initialised.")
                except Exception:
                    # Fallback: KernelExplainer on a subsample
                    bg_sample = X_background[:min(100, len(X_background))]
                    self._explainer = shap.KernelExplainer(
                        model.predict_proba, bg_sample
                    )
                    self._available = True
                    log.info("SHAP KernelExplainer initialised (slower).")
        except ImportError:
            log.warning("shap not installed; SHAP explanations disabled.")

    def explain(self, X_row: np.ndarray) -> Optional[pd.DataFrame]:
        """
        Compute SHAP values for a single prediction row.

        Returns DataFrame with columns [feature, shap_value, abs_shap, rank].
        Returns None if SHAP is not available.
        """
        if not self._available:
            return None
        try:
            import shap
            shap_values = self._explainer.shap_values(X_row.reshape(1, -1))
            # For multi-class, sum absolute values across classes
            if isinstance(shap_values, list):
                abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0).flatten()
                # Use class 1 (anomaly) SHAP if binary
                if len(shap_values) == 2:
                    raw_vals = shap_values[1].flatten()
                else:
                    raw_vals = np.mean(shap_values, axis=0).flatten()
            else:
                raw_vals = shap_values.flatten()
                abs_vals = np.abs(raw_vals)

            df = pd.DataFrame({
                "feature": self.feature_names,
                "shap_value": raw_vals,
                "abs_shap": abs_vals,
            })
            df["unit"] = df["feature"].map(
                lambda k: KPI_THRESHOLDS.get(k, {}).get("unit", "")
            )
            df = df.sort_values("abs_shap", ascending=False).reset_index(drop=True)
            df["rank"] = df.index + 1
            return df
        except Exception as exc:
            log.warning(f"SHAP explain failed: {exc}")
            return None

    def is_available(self) -> bool:
        return self._available


class KPIContributionAnalyzer:
    """
    Fallback explainer when SHAP is not available.
    Computes KPI contribution to the anomaly score using:
      - Deviation from healthy baseline (z-score)
      - KPI weight from fault detection config
      - Direction (higher vs lower is worse)

    Always available — pure NumPy/Pandas, no external dependencies.
    """

    def __init__(self, feature_names: List[str], healthy_stats: pd.DataFrame) -> None:
        """
        Parameters
        ----------
        feature_names : KPI columns
        healthy_stats : DataFrame with index=kpi, columns=['mean','std']
        """
        self.feature_names = feature_names
        self.healthy_stats = healthy_stats

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "KPIContributionAnalyzer":
        """Build from the healthy portion of a KPI DataFrame."""
        feature_cols = [c for c in ML_FEATURE_KPIS if c in df.columns]
        healthy = df[df.get("anomaly_label", pd.Series(0, index=df.index)) == 0]
        if len(healthy) == 0:
            healthy = df
        stats = healthy[feature_cols].agg(["mean", "std"]).T
        stats["std"] = stats["std"].replace(0, 1.0)  # avoid divide-by-zero
        return cls(feature_cols, stats)

    def explain(self, kpi_snapshot: dict) -> pd.DataFrame:
        """
        Return contribution DataFrame for one KPI snapshot.
        contribution = |z_score| * direction_weight
        """
        rows = []
        for kpi in self.feature_names:
            val = kpi_snapshot.get(kpi)
            if val is None or kpi not in self.healthy_stats.index:
                continue
            mu = self.healthy_stats.loc[kpi, "mean"]
            sigma = self.healthy_stats.loc[kpi, "std"]
            z = (val - mu) / sigma
            thresh = KPI_THRESHOLDS.get(kpi, {})
            hib = thresh.get("higher_is_better", True)
            # Contribution: large positive z for bad-high KPI, large negative for bad-low
            if hib:
                contribution = max(-z, 0)   # bad = much lower than healthy mean
            else:
                contribution = max(z, 0)    # bad = much higher than healthy mean

            rows.append({
                "feature": kpi,
                "value": val,
                "healthy_mean": mu,
                "z_score": z,
                "contribution": contribution,
                "unit": thresh.get("unit", ""),
                "description": thresh.get("description", kpi),
            })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values("contribution", ascending=False).reset_index(drop=True)
        # Normalise contributions to [0, 1]
        max_c = df["contribution"].max()
        if max_c > 0:
            df["contribution_norm"] = df["contribution"] / max_c
        else:
            df["contribution_norm"] = 0.0
        df["rank"] = df.index + 1
        return df


class AnomalyNarrativeGenerator:
    """
    Generates human-readable explanations for anomaly detections.
    Produces operator-facing text suitable for NOC dashboards.
    """

    def generate(
        self,
        cell_id: str,
        kpi_contributions: pd.DataFrame,
        root_causes: List[dict],
        anomaly_score: float,
        severity: str,
    ) -> str:
        """
        Build a natural-language anomaly narrative.

        Returns a multi-line string explanation.
        """
        top_kpis = kpi_contributions.head(3) if len(kpi_contributions) >= 3 else kpi_contributions
        top_cause = root_causes[0] if root_causes else None

        lines = [
            f"=== Anomaly Explanation for {cell_id} ===",
            f"Severity: {severity.upper()}  |  Anomaly Score: {anomaly_score:.2%}",
            "",
            "Top Contributing KPIs:",
        ]

        for _, row in top_kpis.iterrows():
            direction = "↑ elevated" if row.get("z_score", 0) > 0 else "↓ depressed"
            lines.append(
                f"  [{int(row['rank'])}] {row['feature']:35s} = {row['value']:8.2f} {row['unit']:6s} "
                f"({direction}, z={row.get('z_score', 0):.1f}σ from healthy mean)"
            )

        lines.append("")
        if top_cause:
            lines += [
                "Most Probable Root Cause:",
                f"  Cause:       {top_cause['cause']}",
                f"  Confidence:  {top_cause['confidence']:.1%}",
                f"  Description: {top_cause['description']}",
                f"  3GPP Ref:    {top_cause.get('3gpp_ref', 'N/A')}",
                "",
                "Evidence:",
            ]
            for ev in top_cause.get("evidence", [])[:4]:
                lines.append(f"  {ev}")

        lines += [
            "",
            f"Recommended Action: {top_cause['remediation_category'] if top_cause else 'investigate'}",
        ]

        return "\n".join(lines)


class XAIOrchestrator:
    """
    Unified XAI entry point used by the dashboard and closed-loop controller.
    Wraps FeatureImportanceExplainer, SHAPExplainer, KPIContributionAnalyzer,
    and AnomalyNarrativeGenerator into one API.
    """

    def __init__(
        self,
        model,
        feature_names: List[str],
        X_background: np.ndarray,
        healthy_df: pd.DataFrame,
    ) -> None:
        self.fi_explainer = FeatureImportanceExplainer(model, feature_names)
        self.shap_explainer = SHAPExplainer(model, X_background, feature_names)
        self.kpi_analyzer = KPIContributionAnalyzer.from_dataframe(healthy_df)
        self.narrative_gen = AnomalyNarrativeGenerator()
        self.feature_names = feature_names

    def explain_prediction(
        self,
        kpi_snapshot: dict,
        root_causes: List[dict],
        anomaly_score: float,
        severity: str,
        cell_id: str,
        X_row: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Full XAI explanation for one prediction.

        Returns dict with:
          feature_importance : DataFrame
          shap_values        : DataFrame or None
          kpi_contributions  : DataFrame
          narrative          : str
        """
        # Feature importance (global, same for every prediction)
        fi_df = self.fi_explainer.compute()

        # SHAP (local) – preferred
        shap_df = None
        if X_row is not None and self.shap_explainer.is_available():
            shap_df = self.shap_explainer.explain(X_row)

        # KPI contribution (always available)
        contrib_df = self.kpi_analyzer.explain(kpi_snapshot)

        # Use SHAP if available, else KPI contribution for narrative
        explanation_df = shap_df if shap_df is not None else contrib_df

        narrative = self.narrative_gen.generate(
            cell_id, contrib_df, root_causes, anomaly_score, severity
        )

        return {
            "feature_importance": fi_df,
            "shap_values": shap_df,
            "kpi_contributions": contrib_df,
            "narrative": narrative,
            "explanation_method": "SHAP" if shap_df is not None else "KPI Contribution",
        }


if __name__ == "__main__":
    from data.multi_cell_simulator import MultiCellSimulator
    from models.anomaly_detector import TelecomAnomalyDetector
    from models.root_cause_model import RootCauseAnalyzer

    sim = MultiCellSimulator(duration_h=4)
    _, combined = sim.simulate()

    detector = TelecomAnomalyDetector()
    detector.fit(combined)

    rca = RootCauseAnalyzer()
    rca.train(combined)

    healthy_df = combined[combined["anomaly_label"] == 0]
    feature_cols = detector._feature_names

    X_background = detector.scaler.transform(
        healthy_df[feature_cols].fillna(healthy_df[feature_cols].median()).head(200).values
    )
    orchestrator = XAIOrchestrator(
        model=detector.rf_classifier if detector._rf_trained else detector.iso_forest,
        feature_names=feature_cols,
        X_background=X_background,
        healthy_df=healthy_df,
    )

    # Explain an anomalous sample
    anomaly_sample = combined[combined["anomaly_label"] == 1].iloc[0]
    kpi_snap = anomaly_sample.to_dict()
    causes = rca.analyze("Cell_001", kpi_snap, anomaly_score=0.80)
    X_row = detector.scaler.transform(
        np.array([[kpi_snap.get(f, 0.0) for f in feature_cols]])
    )[0]

    explanation = orchestrator.explain_prediction(
        kpi_snap, causes, 0.80, "critical", "Cell_001", X_row
    )
    print(explanation["narrative"])
    print("\nTop 5 Feature Importances:")
    print(explanation["feature_importance"].head(5)[["rank", "feature", "importance", "unit"]])
