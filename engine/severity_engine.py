"""
Severity Classification Engine.

Classifies detected faults into severity tiers using:
  - Composite anomaly score magnitude
  - Number of impacted KPIs
  - Service impact assessment (VoIP MOS, QoE, SLA)
  - Consecutive violation duration
  - Neighbor cell cross-correlation

Severity levels (aligned with ITU-T M.3100):
  Minor    – performance degradation, SLA not yet breached
  Major    – significant degradation, SLA at risk
  Critical – outage-level, SLA breached, immediate action required

Output: SeverityReport per fault event
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from utils.config import FAULT_DETECTION_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import KPI_THRESHOLDS, get_kpi_state

log = get_logger("severity_engine")


# ---------------------------------------------------------------------------
# Severity report data class
# ---------------------------------------------------------------------------

@dataclass
class SeverityReport:
    event_id: str
    cell_id: str
    timestamp: datetime
    severity_level: str          # Minor | Major | Critical
    severity_score: float        # 0–1 composite
    anomaly_score: float
    health_score: float
    impacted_kpi_count: int
    critical_kpis: List[str]
    service_impact: dict         # {service: impact_level}
    neighbor_impact: bool
    recommended_priority: int    # 1 = highest
    escalate: bool
    summary: str

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "cell_id": self.cell_id,
            "timestamp": self.timestamp.isoformat(),
            "severity_level": self.severity_level,
            "severity_score": round(self.severity_score, 4),
            "impacted_kpi_count": self.impacted_kpi_count,
            "critical_kpis": self.critical_kpis,
            "service_impact": self.service_impact,
            "neighbor_impact": self.neighbor_impact,
            "recommended_priority": self.recommended_priority,
            "escalate": self.escalate,
            "summary": self.summary,
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class SeverityEngine:
    """
    Assigns a structured severity report to each fault event.

    Usage
    -----
    engine = SeverityEngine()
    report = engine.evaluate(fault_event, neighbor_states)
    """

    # Service KPIs and their criticality weight
    SERVICE_KPIS = {
        "voip_mos":              ("VoIP",      0.30),
        "video_buffering_pct":   ("Video",     0.25),
        "qoe_score":             ("QoE",       0.25),
        "sla_violation_rate":    ("SLA",       0.20),
    }

    def evaluate(
        self,
        fault_event,                           # FaultEvent from fault_detection
        neighbor_states: Optional[Dict[str, str]] = None,  # {cell_id: state}
    ) -> SeverityReport:
        """
        Build a SeverityReport from a FaultEvent.
        """
        kpi_snap = fault_event.kpi_snapshot
        anomaly_score = fault_event.anomaly_score
        health_score = fault_event.health_score

        # --- Critical KPI count ---
        critical_kpis = [
            kpi for kpi in KPI_THRESHOLDS
            if kpi in kpi_snap and get_kpi_state(kpi, float(kpi_snap[kpi])) == "critical"
        ]
        degraded_kpis = [
            kpi for kpi in KPI_THRESHOLDS
            if kpi in kpi_snap and get_kpi_state(kpi, float(kpi_snap[kpi])) == "degraded"
        ]
        impacted_count = len(critical_kpis) + len(degraded_kpis)

        # --- Service impact assessment ---
        service_impact = {}
        service_score = 0.0
        for kpi, (service, weight) in self.SERVICE_KPIS.items():
            if kpi not in kpi_snap:
                continue
            state = get_kpi_state(kpi, float(kpi_snap[kpi]))
            service_impact[service] = state
            if state == "critical":
                service_score += weight * 1.0
            elif state == "degraded":
                service_score += weight * 0.5

        # --- Neighbour impact ---
        neighbor_impact = False
        if neighbor_states:
            degraded_neighbors = sum(
                1 for s in neighbor_states.values() if s in ("Degraded", "Critical")
            )
            neighbor_impact = degraded_neighbors >= 2

        # --- Composite severity score ---
        sev_score = (
            0.35 * anomaly_score
            + 0.25 * health_score
            + 0.20 * min(impacted_count / 10, 1.0)
            + 0.15 * service_score
            + 0.05 * (1.0 if neighbor_impact else 0.0)
        )

        # --- Classify ---
        if sev_score >= 0.70 or len(critical_kpis) >= 4 or service_score >= 0.60:
            severity_level = "Critical"
            priority = 1
            escalate = True
        elif sev_score >= 0.45 or len(critical_kpis) >= 2 or service_score >= 0.35:
            severity_level = "Major"
            priority = 2
            escalate = False
        else:
            severity_level = "Minor"
            priority = 3
            escalate = False

        # --- Summary ---
        summary = (
            f"{severity_level} fault on {fault_event.cell_id}: "
            f"type={fault_event.fault_type}, score={sev_score:.2f}, "
            f"critical_kpis={len(critical_kpis)}, service_impact={service_impact}"
        )
        log.info(f"[SEVERITY] {summary}")

        return SeverityReport(
            event_id=fault_event.event_id,
            cell_id=fault_event.cell_id,
            timestamp=fault_event.timestamp,
            severity_level=severity_level,
            severity_score=float(sev_score),
            anomaly_score=float(anomaly_score),
            health_score=float(health_score),
            impacted_kpi_count=impacted_count,
            critical_kpis=critical_kpis,
            service_impact=service_impact,
            neighbor_impact=neighbor_impact,
            recommended_priority=priority,
            escalate=escalate,
            summary=summary,
        )

    def batch_evaluate(
        self,
        fault_events: list,
        neighbor_states: Optional[Dict[str, str]] = None,
    ) -> List[SeverityReport]:
        return [self.evaluate(ev, neighbor_states) for ev in fault_events]
