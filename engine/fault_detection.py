"""
Fault Detection Engine.

Continuously monitors KPI streams, evaluates anomaly scores from the ML layer,
and classifies the network state for each cell.

Pipeline per KPI sample:
  1. Compute weighted health score from KPI thresholds
  2. Run AI anomaly scorer
  3. Check consecutive violation counter
  4. Classify: Healthy | Degraded | Critical
  5. Assign severity: Minor | Major | Critical
  6. Generate fault event record
  7. Trigger remediation callback (if enabled)

Aligned with O-RAN WG2 Near-RT RIC O1/A1 interface concepts.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.config import FAULT_DETECTION_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import KPI_THRESHOLDS, normalize_kpi, get_kpi_state

log = get_logger("fault_detection")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class FaultEvent:
    """Represents a detected fault / network state transition."""

    SEVERITY_LEVELS = ["Minor", "Major", "Critical"]
    NETWORK_STATES = ["Healthy", "Degraded", "Critical"]

    def __init__(
        self,
        cell_id: str,
        timestamp: datetime,
        network_state: str,
        severity: str,
        anomaly_score: float,
        health_score: float,
        kpi_snapshot: dict,
        impacted_kpis: List[str],
        fault_type: str = "unknown",
        confidence: float = 0.0,
    ) -> None:
        self.cell_id = cell_id
        self.timestamp = timestamp
        self.network_state = network_state
        self.severity = severity
        self.anomaly_score = anomaly_score
        self.health_score = health_score
        self.kpi_snapshot = kpi_snapshot
        self.impacted_kpis = impacted_kpis
        self.fault_type = fault_type
        self.confidence = confidence
        self.event_id = f"{cell_id}_{timestamp.strftime('%Y%m%d%H%M%S')}"

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "cell_id": self.cell_id,
            "timestamp": self.timestamp.isoformat(),
            "network_state": self.network_state,
            "severity": self.severity,
            "anomaly_score": round(self.anomaly_score, 4),
            "health_score": round(self.health_score, 4),
            "fault_type": self.fault_type,
            "confidence": round(self.confidence, 4),
            "impacted_kpis": self.impacted_kpis,
        }

    def __repr__(self) -> str:
        return (
            f"FaultEvent({self.cell_id} | {self.network_state} | {self.severity} | "
            f"score={self.anomaly_score:.3f} | {self.fault_type})"
        )


# ---------------------------------------------------------------------------
# Cell-level monitor
# ---------------------------------------------------------------------------

class CellMonitor:
    """
    Per-cell sliding-window monitor.
    Tracks consecutive violations and maintains recent KPI history.
    """

    def __init__(self, cell_id: str, window: int = 20) -> None:
        self.cell_id = cell_id
        self.window = window
        self._kpi_buffer: deque = deque(maxlen=window)
        self._score_buffer: deque = deque(maxlen=window)
        self._violation_count: int = 0
        self._consecutive_violations: int = 0
        self.current_state: str = "Healthy"
        self.current_severity: str = "Minor"

    def push(self, kpi_row: dict, anomaly_score: float) -> None:
        self._kpi_buffer.append(kpi_row)
        self._score_buffer.append(anomaly_score)
        thr = FAULT_DETECTION_CONFIG["min_anomaly_score_alert"]
        if anomaly_score >= thr:
            self._consecutive_violations += 1
            self._violation_count += 1
        else:
            self._consecutive_violations = 0

    def get_kpi_history(self) -> pd.DataFrame:
        if not self._kpi_buffer:
            return pd.DataFrame()
        return pd.DataFrame(list(self._kpi_buffer))

    def rolling_score(self) -> float:
        if not self._score_buffer:
            return 0.0
        return float(np.mean(list(self._score_buffer)[-5:]))

    @property
    def consecutive_violations(self) -> int:
        return self._consecutive_violations

    @property
    def violation_count(self) -> int:
        return self._violation_count


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class FaultDetectionEngine:
    """
    Central fault detection orchestrator.

    Usage
    -----
    engine = FaultDetectionEngine()
    engine.set_remediation_callback(my_callback)

    # Per sample:
    event = engine.process_sample(cell_id, kpi_row, ai_result)

    # Batch:
    events = engine.process_batch(cell_id, kpi_df, predictions_df)
    """

    def __init__(self) -> None:
        self._monitors: Dict[str, CellMonitor] = {}
        self._fault_log: List[FaultEvent] = []
        self._remediation_callback: Optional[Callable] = None
        self._alert_count = 0

        self._health_thresholds = FAULT_DETECTION_CONFIG["health_state_thresholds"]
        self._kpi_weights = FAULT_DETECTION_CONFIG["kpi_weights"]
        self._consec_trigger = FAULT_DETECTION_CONFIG["consecutive_violations_alert"]

    def set_remediation_callback(self, fn: Callable[[FaultEvent], None]) -> None:
        """Register a callback that receives FaultEvent when a fault is detected."""
        self._remediation_callback = fn

    # ------------------------------------------------------------------ BATCH

    def process_batch(
        self, cell_id: str, kpi_df: pd.DataFrame, predictions_df: pd.DataFrame
    ) -> List[FaultEvent]:
        """
        Process an entire KPI DataFrame with pre-computed AI predictions.
        Returns list of FaultEvents generated.
        """
        events = []
        for i in range(len(kpi_df)):
            kpi_row = kpi_df.iloc[i].to_dict()
            pred_row = predictions_df.iloc[i].to_dict() if i < len(predictions_df) else {}
            ts = kpi_df.index[i] if hasattr(kpi_df.index[i], "isoformat") else datetime.now()
            event = self._process_one(cell_id, kpi_row, pred_row, ts)
            if event:
                events.append(event)
        return events

    # ------------------------------------------------------------------ SINGLE SAMPLE

    def process_sample(
        self,
        cell_id: str,
        kpi_row: dict,
        ai_result: dict,
        timestamp: Optional[datetime] = None,
    ) -> Optional[FaultEvent]:
        """
        Process one KPI sample for a cell. Returns FaultEvent if fault detected.
        """
        ts = timestamp or datetime.now()
        return self._process_one(cell_id, kpi_row, ai_result, ts)

    # ------------------------------------------------------------------ QUERY

    def get_fault_log(self) -> pd.DataFrame:
        if not self._fault_log:
            return pd.DataFrame()
        return pd.DataFrame([e.to_dict() for e in self._fault_log])

    def get_current_states(self) -> Dict[str, dict]:
        """Return current network state snapshot for all cells."""
        states = {}
        for cid, mon in self._monitors.items():
            states[cid] = {
                "cell_id": cid,
                "state": mon.current_state,
                "severity": mon.current_severity,
                "rolling_score": mon.rolling_score(),
                "consecutive_violations": mon.consecutive_violations,
                "total_violations": mon.violation_count,
            }
        return states

    def get_alert_count(self) -> int:
        return self._alert_count

    # ------------------------------------------------------------------ INTERNAL

    def _get_monitor(self, cell_id: str) -> CellMonitor:
        if cell_id not in self._monitors:
            self._monitors[cell_id] = CellMonitor(cell_id)
        return self._monitors[cell_id]

    def _process_one(
        self,
        cell_id: str,
        kpi_row: dict,
        ai_result: dict,
        ts: datetime,
    ) -> Optional[FaultEvent]:
        monitor = self._get_monitor(cell_id)

        # --- Stage 1: Weighted KPI health score ---
        health_score = self._compute_health_score(kpi_row)

        # --- Stage 2: AI anomaly score ---
        ai_score = float(ai_result.get("anomaly_score", 0.0))
        pred_anomaly = int(ai_result.get("pred_anomaly", 0))
        fault_type = str(ai_result.get("pred_fault_type", "none"))
        confidence = float(ai_result.get("pred_confidence", 0.0))

        # --- Stage 3: Composite score (health + AI) ---
        composite = 0.45 * health_score + 0.55 * ai_score
        monitor.push(kpi_row, composite)

        # --- Stage 4: Network state classification ---
        state, severity = self._classify_state(composite, monitor.consecutive_violations)
        monitor.current_state = state
        monitor.current_severity = severity

        # --- Stage 5: Generate event if non-healthy ---
        if state != "Healthy" and monitor.consecutive_violations >= self._consec_trigger:
            impacted = self._find_impacted_kpis(kpi_row)
            event = FaultEvent(
                cell_id=cell_id,
                timestamp=ts,
                network_state=state,
                severity=severity,
                anomaly_score=composite,
                health_score=health_score,
                kpi_snapshot=kpi_row,
                impacted_kpis=impacted,
                fault_type=fault_type,
                confidence=confidence,
            )
            self._fault_log.append(event)
            self._alert_count += 1
            log.info(f"FAULT DETECTED: {event}")

            if self._remediation_callback:
                try:
                    self._remediation_callback(event)
                except Exception as exc:
                    log.error(f"Remediation callback error: {exc}")

            return event

        return None

    def _compute_health_score(self, kpi_row: dict) -> float:
        """
        Weighted sum of normalised KPI degradation scores.
        Returns [0, 1] where 1 = completely degraded.
        """
        total_weight = 0.0
        weighted_score = 0.0
        for kpi, weight in self._kpi_weights.items():
            if kpi not in kpi_row:
                continue
            val = kpi_row[kpi]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            degradation = normalize_kpi(kpi, float(val))
            weighted_score += weight * degradation
            total_weight += weight

        if total_weight == 0:
            return 0.0
        return float(weighted_score / total_weight)

    def _classify_state(
        self, composite_score: float, consecutive: int
    ) -> tuple:
        """
        Returns (network_state, severity) based on composite score
        and consecutive violation count.
        """
        healthy_max = self._health_thresholds["healthy_max"]
        degraded_max = self._health_thresholds["degraded_max"]

        if composite_score <= healthy_max:
            return "Healthy", "Minor"
        elif composite_score <= degraded_max:
            if consecutive >= 5:
                return "Degraded", "Major"
            return "Degraded", "Minor"
        else:
            if consecutive >= 5:
                return "Critical", "Critical"
            return "Critical", "Major"

    def _find_impacted_kpis(self, kpi_row: dict) -> List[str]:
        """Return list of KPIs currently in degraded or critical state."""
        impacted = []
        for kpi in self._kpi_weights:
            if kpi not in kpi_row:
                continue
            state = get_kpi_state(kpi, float(kpi_row[kpi]))
            if state in ("degraded", "critical"):
                impacted.append(kpi)
        return impacted


if __name__ == "__main__":
    from data.multi_cell_simulator import MultiCellSimulator
    from models.anomaly_detector import TelecomAnomalyDetector

    sim = MultiCellSimulator(duration_h=4)
    cell_dfs, combined = sim.simulate()

    detector = TelecomAnomalyDetector()
    detector.fit(combined)

    engine = FaultDetectionEngine()

    for cid, df in cell_dfs.items():
        predictions = detector.predict(df)
        events = engine.process_batch(cid, df, predictions)
        print(f"\n{cid}: {len(events)} fault events")
        for ev in events[:3]:
            print(f"  {ev}")

    print("\nCurrent Network States:")
    for cid, state in engine.get_current_states().items():
        print(f"  {cid}: {state['state']} / {state['severity']} (score={state['rolling_score']:.3f})")
