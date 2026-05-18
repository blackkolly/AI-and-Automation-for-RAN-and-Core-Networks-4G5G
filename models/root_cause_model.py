"""
AI-Assisted Root Cause Analysis (RCA) Engine.

Implements a multi-stage RCA pipeline:
  Stage 1: Rule-based KPI pattern matching (deterministic, fast)
  Stage 2: Random Forest RCA classifier (trained on labelled fault data)
  Stage 3: Bayesian evidence aggregation (confidence scoring)

Outputs a ranked list of probable root causes with:
  - cause name
  - confidence score
  - impacted KPIs
  - recommended remediation category
  - evidence summary

Aligned with ITU-T M.3100 fault management model and 3GPP SON self-healing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.config import CELL_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import KPI_THRESHOLDS, ML_FEATURE_KPIS

log = get_logger("root_cause_model")


# ---------------------------------------------------------------------------
# Root cause catalogue with KPI evidence signatures
# ---------------------------------------------------------------------------

ROOT_CAUSE_SIGNATURES: Dict[str, dict] = {
    "congestion": {
        "description": "High PRB utilisation causing resource starvation",
        "primary_kpis": ["prb_utilization_pct", "throughput_dl_mbps", "latency_ms"],
        "secondary_kpis": ["call_drop_rate", "session_setup_delay_ms", "qoe_score"],
        "rules": {
            "prb_utilization_pct": (">=", 80.0),
            "throughput_dl_mbps": ("<=", 30.0),
        },
        "remediation_category": "congestion",
        "3gpp_ref": "3GPP TS 28.312 Clause 8.1",
    },
    "radio_degradation": {
        "description": "Weak RSRP / SINR indicating coverage or antenna issue",
        "primary_kpis": ["rsrp_dbm", "sinr_db", "cqi"],
        "secondary_kpis": ["throughput_dl_mbps", "spectral_efficiency_bps_hz", "radio_retransmission_rate"],
        "rules": {
            "rsrp_dbm": ("<=", -100.0),
            "sinr_db": ("<=", 2.0),
        },
        "remediation_category": "radio_degradation",
        "3gpp_ref": "3GPP TS 36.214",
    },
    "interference": {
        "description": "Inter-cell interference degrading link quality",
        "primary_kpis": ["rsrq_db", "sinr_db", "radio_retransmission_rate"],
        "secondary_kpis": ["cqi", "throughput_dl_mbps"],
        "rules": {
            "rsrq_db": ("<=", -14.0),
            "sinr_db": ("<=", 4.0),
            "radio_retransmission_rate": (">=", 12.0),
        },
        "remediation_category": "interference",
        "3gpp_ref": "3GPP TS 36.213 Clause 7.2",
    },
    "backhaul_latency": {
        "description": "Transport / backhaul link delay causing E2E latency elevation",
        "primary_kpis": ["latency_ms", "jitter_ms", "packet_loss_pct"],
        "secondary_kpis": ["session_setup_delay_ms", "throughput_dl_mbps"],
        "rules": {
            "latency_ms": (">=", 50.0),
            "jitter_ms": (">=", 12.0),
        },
        "remediation_category": "backhaul_latency",
        "3gpp_ref": "ITU-T Y.1541",
    },
    "hardware_fault": {
        "description": "Physical equipment degradation or failure",
        "primary_kpis": ["throughput_dl_mbps", "packet_loss_pct", "bearer_failure_rate"],
        "secondary_kpis": ["call_drop_rate", "sla_violation_rate", "core_cpu_utilization_pct"],
        "rules": {
            "bearer_failure_rate": (">=", 6.0),
            "packet_loss_pct": (">=", 3.0),
        },
        "remediation_category": "hardware_fault",
        "3gpp_ref": "3GPP TS 32.111",
    },
    "signaling_storm": {
        "description": "Control-plane flooding causing core overload",
        "primary_kpis": ["signaling_load_msgs_s", "core_cpu_utilization_pct", "session_setup_delay_ms"],
        "secondary_kpis": ["bearer_failure_rate", "call_drop_rate"],
        "rules": {
            "signaling_load_msgs_s": (">=", 800.0),
            "core_cpu_utilization_pct": (">=", 80.0),
        },
        "remediation_category": "signaling_storm",
        "3gpp_ref": "3GPP TS 29.002",
    },
    "mobility_failure": {
        "description": "Handover process failure causing call drops",
        "primary_kpis": ["handover_success_rate", "call_drop_rate"],
        "secondary_kpis": ["radio_retransmission_rate", "latency_ms"],
        "rules": {
            "handover_success_rate": ("<=", 90.0),
            "call_drop_rate": (">=", 2.0),
        },
        "remediation_category": "mobility_failure",
        "3gpp_ref": "3GPP TS 36.331",
    },
    "prb_overload": {
        "description": "Scheduler saturation with extreme PRB demand",
        "primary_kpis": ["prb_utilization_pct", "throughput_dl_mbps"],
        "secondary_kpis": ["latency_ms", "call_drop_rate"],
        "rules": {
            "prb_utilization_pct": (">=", 90.0),
        },
        "remediation_category": "prb_overload",
        "3gpp_ref": "3GPP TS 36.321",
    },
    "qoe_degradation": {
        "description": "Multi-service quality degradation without single-KPI root cause",
        "primary_kpis": ["qoe_score", "voip_mos", "video_buffering_pct"],
        "secondary_kpis": ["sla_violation_rate", "packet_loss_pct"],
        "rules": {
            "qoe_score": ("<=", 4.0),
            "voip_mos": ("<=", 3.0),
        },
        "remediation_category": "qoe_degradation",
        "3gpp_ref": "GSMA IR.42",
    },
    "cascading_fault": {
        "description": "Multi-cell fault originating from a neighbour cell cascade",
        "primary_kpis": ["throughput_dl_mbps", "latency_ms", "packet_loss_pct"],
        "secondary_kpis": ["sla_violation_rate", "call_drop_rate"],
        "rules": {},  # detected via cross-cell correlation, not single-cell rules
        "remediation_category": "cascading_fault",
        "3gpp_ref": "3GPP TS 28.541",
    },
}


def _eval_rule(value: float, operator: str, threshold: float) -> bool:
    ops = {">=": value >= threshold, "<=": value <= threshold,
           ">": value > threshold, "<": value < threshold, "==": value == threshold}
    return ops.get(operator, False)


class RuleBasedRCA:
    """
    Stage 1: Fast rule-matching against KPI signatures.
    Returns a score [0, 1] for each root cause based on how many
    of its rule conditions are satisfied.
    """

    def score(self, kpi_snapshot: dict) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for cause, sig in ROOT_CAUSE_SIGNATURES.items():
            rules = sig["rules"]
            if not rules:
                scores[cause] = 0.05   # small prior for cascade
                continue
            matched = sum(
                1 for kpi, (op, thr) in rules.items()
                if kpi in kpi_snapshot and _eval_rule(kpi_snapshot[kpi], op, thr)
            )
            scores[cause] = matched / len(rules)
        return scores


class MLRCAClassifier:
    """
    Stage 2: Random Forest classifier trained to predict root cause
    from the full KPI feature vector. Falls back to rule scores if
    not trained yet.
    """

    def __init__(self) -> None:
        self._trained = False
        try:
            from sklearn.ensemble import RandomForestClassifier
            self._clf = RandomForestClassifier(
                n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
            )
        except ImportError:
            self._clf = None

    def fit(self, df: pd.DataFrame) -> None:
        if self._clf is None:
            return
        feature_cols = [c for c in ML_FEATURE_KPIS if c in df.columns]
        if "fault_type" not in df.columns or len(df) < 50:
            log.warning("RCA classifier: insufficient training data.")
            return

        X = df[feature_cols].fillna(df[feature_cols].median()).values
        y = df["fault_type"].fillna("none").values

        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import train_test_split

        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        self._label_encoder = le

        class_counts = np.bincount(y_enc)
        can_stratify = bool(np.all(class_counts[class_counts > 0] >= 2))
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y_enc, test_size=0.2, random_state=42,
            stratify=y_enc if can_stratify else None,
        )
        self._clf.fit(X_tr, y_tr)
        self._feature_cols = feature_cols
        self._trained = True
        log.info("RCA ML classifier trained.")

    def predict_proba_dict(self, kpi_snapshot: dict) -> Dict[str, float]:
        if not self._trained:
            return {}
        feature_cols = self._feature_cols
        row = np.array([[kpi_snapshot.get(c, 0.0) for c in feature_cols]])
        proba = self._clf.predict_proba(row)[0]
        classes = self._label_encoder.inverse_transform(self._clf.classes_)
        return dict(zip(classes, proba))


class RootCauseAnalyzer:
    """
    Full RCA pipeline combining rule-based and ML approaches.

    Usage
    -----
    rca = RootCauseAnalyzer()
    rca.train(df)
    causes = rca.analyze(cell_id, kpi_snapshot, neighbor_kpis)
    """

    def __init__(self) -> None:
        self._rule_rca = RuleBasedRCA()
        self._ml_rca = MLRCAClassifier()
        self._history: List[dict] = []

    def train(self, df: pd.DataFrame) -> None:
        self._ml_rca.fit(df)

    def analyze(
        self,
        cell_id: str,
        kpi_snapshot: dict,
        neighbor_snapshots: Optional[Dict[str, dict]] = None,
        anomaly_score: float = 0.5,
    ) -> List[dict]:
        """
        Run full RCA and return ranked list of probable root causes.

        Parameters
        ----------
        cell_id           : Target cell
        kpi_snapshot      : {kpi_name: value} for most recent sample
        neighbor_snapshots: {neighbor_cell_id: {kpi_name: value}}
        anomaly_score     : Anomaly score from anomaly detector

        Returns
        -------
        List of cause dicts sorted by confidence descending
        """
        # Stage 1: Rule scores
        rule_scores = self._rule_rca.score(kpi_snapshot)

        # Stage 2: ML scores
        ml_scores = self._ml_rca.predict_proba_dict(kpi_snapshot)

        # Stage 3: Bayesian aggregation
        combined = {}
        for cause in ROOT_CAUSE_SIGNATURES:
            r_score = rule_scores.get(cause, 0.0)
            m_score = ml_scores.get(cause, 0.0)
            # Weighted combination; ML takes precedence when trained
            if ml_scores:
                combined[cause] = 0.40 * r_score + 0.60 * m_score
            else:
                combined[cause] = r_score

        # Boost cascade score if multiple neighbors also anomalous
        if neighbor_snapshots:
            nbr_anomaly_fraction = sum(
                1 for nbr_kpis in neighbor_snapshots.values()
                if nbr_kpis.get("prb_utilization_pct", 0) > 80
                   or nbr_kpis.get("packet_loss_pct", 0) > 2
            ) / max(len(neighbor_snapshots), 1)
            combined["cascading_fault"] = max(
                combined.get("cascading_fault", 0), nbr_anomaly_fraction * 0.7
            )

        # Scale by overall anomaly score
        combined = {k: v * (0.5 + 0.5 * anomaly_score) for k, v in combined.items()}

        # Build result list
        results = []
        for cause, conf in sorted(combined.items(), key=lambda x: x[1], reverse=True):
            sig = ROOT_CAUSE_SIGNATURES[cause]
            impacted_kpis = [
                k for k in sig["primary_kpis"] if k in kpi_snapshot
            ]
            results.append({
                "cause": cause,
                "confidence": float(min(conf, 1.0)),
                "description": sig["description"],
                "primary_kpis": sig["primary_kpis"],
                "impacted_kpis": impacted_kpis,
                "remediation_category": sig["remediation_category"],
                "3gpp_ref": sig["3gpp_ref"],
                "cell_id": cell_id,
                "evidence": self._build_evidence(kpi_snapshot, sig),
            })

        top_results = [r for r in results if r["confidence"] > 0.05][:5]

        self._history.append({
            "cell_id": cell_id,
            "top_cause": top_results[0]["cause"] if top_results else "unknown",
            "confidence": top_results[0]["confidence"] if top_results else 0.0,
        })

        return top_results

    def _build_evidence(self, kpi_snapshot: dict, sig: dict) -> List[str]:
        evidence = []
        for kpi, (op, thr) in sig["rules"].items():
            val = kpi_snapshot.get(kpi)
            if val is None:
                continue
            unit = KPI_THRESHOLDS.get(kpi, {}).get("unit", "")
            fired = _eval_rule(val, op, thr)
            status = "TRIGGERED" if fired else "OK"
            evidence.append(f"[{status}] {kpi}={val:.2f}{unit} (rule: {op}{thr})")
        return evidence

    def get_history(self) -> pd.DataFrame:
        if not self._history:
            return pd.DataFrame()
        return pd.DataFrame(self._history)


if __name__ == "__main__":
    from data.multi_cell_simulator import MultiCellSimulator
    sim = MultiCellSimulator(duration_h=2)
    cell_dfs, combined = sim.simulate()

    rca = RootCauseAnalyzer()
    rca.train(combined)

    cell = "Cell_001"
    sample = cell_dfs[cell].iloc[-1].to_dict()
    causes = rca.analyze("Cell_001", sample, anomaly_score=0.75)

    print(f"\nRCA for {cell} — Top causes:")
    for c in causes:
        print(f"  [{c['confidence']:.2%}] {c['cause']:25s} | {c['description']}")
        for ev in c["evidence"]:
            print(f"      {ev}")
