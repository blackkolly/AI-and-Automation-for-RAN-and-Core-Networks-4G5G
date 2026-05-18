"""
Closed-Loop Auto-Remediation Engine.

Implements the SON self-healing action engine aligned with:
  - 3GPP TS 32.541 (Self-Healing use case)
  - O-RAN WG2 A1 Policy interface
  - ETSI ZSM closed-loop automation

Lifecycle per fault:
  1. Receive FaultEvent + SeverityReport
  2. Look up root cause → action mapping
  3. Select best remediation action
  4. Apply simulated corrective action (modifies KPI recovery trajectory)
  5. Log action with timestamp + expected recovery
  6. Validate recovery after N samples
  7. Record effectiveness for future learning
  8. Update action selection weights (online learning)

Cooldown mechanism prevents action storms (O-RAN WG2 policy).
"""

from __future__ import annotations

import os
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.config import REMEDIATION_CONFIG, PATHS
from utils.logger import get_logger

log = get_logger("remediation_engine")


# ---------------------------------------------------------------------------
# Remediation action record
# ---------------------------------------------------------------------------

class RemediationAction:
    """Represents one triggered remediation action."""

    STATUS_PENDING    = "Pending"
    STATUS_APPLIED    = "Applied"
    STATUS_SUCCESS    = "Success"
    STATUS_FAILED     = "Failed"
    STATUS_PARTIAL    = "Partial"

    def __init__(
        self,
        action_id: str,
        cell_id: str,
        fault_type: str,
        severity: str,
        expected_effectiveness: float,
        recovery_boost: float,
    ) -> None:
        self.action_id = action_id
        self.cell_id = cell_id
        self.fault_type = fault_type
        self.severity = severity
        self.expected_effectiveness = expected_effectiveness
        self.recovery_boost = recovery_boost
        self.triggered_at = datetime.now()
        self.validated_at: Optional[datetime] = None
        self.status = self.STATUS_PENDING
        self.pre_action_score: float = 0.0
        self.post_action_score: float = 0.0
        self.actual_improvement: float = 0.0
        self.action_number = 0

    def to_dict(self) -> dict:
        return {
            "action_id": self.action_id,
            "cell_id": self.cell_id,
            "fault_type": self.fault_type,
            "severity": self.severity,
            "expected_effectiveness": round(self.expected_effectiveness, 3),
            "recovery_boost": round(self.recovery_boost, 3),
            "triggered_at": self.triggered_at.isoformat(),
            "validated_at": self.validated_at.isoformat() if self.validated_at else None,
            "status": self.status,
            "pre_action_score": round(self.pre_action_score, 4),
            "post_action_score": round(self.post_action_score, 4),
            "actual_improvement": round(self.actual_improvement, 4),
        }

    def __repr__(self) -> str:
        return (
            f"RemediationAction({self.action_id} on {self.cell_id} | "
            f"{self.fault_type} | {self.severity} | {self.status})"
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class RemediationEngine:
    """
    Selects and applies self-healing actions for detected network faults.

    Implements a multi-armed bandit-style action selection with
    UCB1 (Upper Confidence Bound) for online learning of action effectiveness.
    """

    def __init__(self) -> None:
        self._cfg = REMEDIATION_CONFIG
        self._actions_cfg = self._cfg["actions"]
        self._rc_map = self._cfg["root_cause_action_map"]
        self._enabled = self._cfg["auto_remediation_enabled"]
        self._cooldown_s = self._cfg["cooldown_seconds"]
        self._max_attempts = self._cfg["max_attempts_per_fault"]

        # Cooldown tracker: {cell_id: last_action_time}
        self._last_action: Dict[str, datetime] = {}

        # Attempt counter: {cell_id: count since last recovery}
        self._attempt_counter: Dict[str, int] = defaultdict(int)

        # Action history log
        self._history: List[RemediationAction] = []

        # Online learning: UCB1 per (root_cause, action) pair
        # _ucb_counts[cause][action] = number of times tried
        # _ucb_rewards[cause][action] = cumulative effectiveness score
        self._ucb_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._ucb_rewards: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._total_trials: int = 0

        # Pending validation queue: list of (action, pre_score, validation_deadline)
        self._pending_validations: List[Tuple[RemediationAction, float, datetime]] = []

    # ------------------------------------------------------------------ PUBLIC

    def handle_fault(
        self,
        fault_event,                  # FaultEvent
        severity_report,              # SeverityReport
        root_causes: List[dict],      # from RootCauseAnalyzer
    ) -> Optional[RemediationAction]:
        """
        Main entry point: decide whether to act and which action to apply.
        Returns the triggered RemediationAction or None if skipped.
        """
        if not self._enabled:
            return None

        cell_id = fault_event.cell_id

        # --- Cooldown check ---
        if not self._cooldown_ok(cell_id):
            log.debug(f"[{cell_id}] Remediation in cooldown – skipping.")
            return None

        # --- Max attempts check ---
        if self._attempt_counter[cell_id] >= self._max_attempts:
            log.warning(f"[{cell_id}] Max remediation attempts reached. Escalating.")
            self._attempt_counter[cell_id] = 0  # reset for next fault cycle
            return None

        # --- Select root cause ---
        top_cause = root_causes[0]["cause"] if root_causes else "unknown"
        cause_conf = root_causes[0]["confidence"] if root_causes else 0.5

        # --- Select best action ---
        action_id = self._select_action(top_cause, severity_report.severity_level)
        if not action_id:
            log.warning(f"[{cell_id}] No action found for cause={top_cause}")
            return None

        action_cfg = self._actions_cfg.get(action_id, {})
        action = RemediationAction(
            action_id=action_id,
            cell_id=cell_id,
            fault_type=top_cause,
            severity=severity_report.severity_level,
            expected_effectiveness=action_cfg.get("effectiveness", 0.5),
            recovery_boost=action_cfg.get("recovery_boost", 0.15),
        )
        action.pre_action_score = fault_event.anomaly_score
        action.action_number = self._attempt_counter[cell_id] + 1
        action.status = RemediationAction.STATUS_APPLIED
        self._attempt_counter[cell_id] += 1

        # Record cooldown
        self._last_action[cell_id] = datetime.now()

        # Schedule recovery validation
        validation_deadline = datetime.now() + timedelta(
            seconds=action_cfg.get("duration_s", 120)
        )
        self._pending_validations.append((action, action.pre_action_score, validation_deadline))

        # Append to history
        self._history.append(action)

        log.info(
            f"[REMEDIATION] {cell_id}: '{action_id}' applied "
            f"(cause={top_cause}, severity={severity_report.severity_level}, "
            f"effectiveness={action.expected_effectiveness:.0%})"
        )

        # Log to CSV
        self._write_log(action)

        return action

    def validate_recovery(
        self, cell_id: str, current_anomaly_score: float
    ) -> List[dict]:
        """
        Check pending validations for the given cell.
        Call this each time a new KPI sample arrives for the cell.

        Returns list of completed validation result dicts.
        """
        results = []
        now = datetime.now()
        remaining = []

        for action, pre_score, deadline in self._pending_validations:
            if action.cell_id != cell_id:
                remaining.append((action, pre_score, deadline))
                continue

            if now >= deadline:
                improvement = pre_score - current_anomaly_score
                threshold = self._cfg["recovery_improvement_threshold"]
                action.post_action_score = current_anomaly_score
                action.actual_improvement = improvement
                action.validated_at = now

                if improvement >= threshold:
                    action.status = RemediationAction.STATUS_SUCCESS
                elif improvement > 0:
                    action.status = RemediationAction.STATUS_PARTIAL
                else:
                    action.status = RemediationAction.STATUS_FAILED

                # Update UCB1 reward
                norm_eff = max(0.0, min(1.0, improvement / (pre_score + 1e-9)))
                self._ucb_rewards[action.fault_type][action.action_id] += norm_eff
                self._ucb_counts[action.fault_type][action.action_id] += 1
                self._total_trials += 1

                # If success, reset attempt counter
                if action.status == RemediationAction.STATUS_SUCCESS:
                    self._attempt_counter[cell_id] = 0

                log.info(
                    f"[VALIDATION] {cell_id} '{action.action_id}': "
                    f"status={action.status}, improvement={improvement:.4f}"
                )
                results.append(action.to_dict())
            else:
                remaining.append((action, pre_score, deadline))

        self._pending_validations = remaining
        return results

    def get_history(self) -> pd.DataFrame:
        if not self._history:
            return pd.DataFrame()
        return pd.DataFrame([a.to_dict() for a in self._history])

    def get_effectiveness_summary(self) -> pd.DataFrame:
        """Return per-action success rate summary."""
        if not self._history:
            return pd.DataFrame()
        hist = self.get_history()
        completed = hist[hist["status"].isin(["Success", "Partial", "Failed"])]
        if completed.empty:
            return pd.DataFrame()
        summary = (
            completed.groupby("action_id")
            .agg(
                total=("status", "count"),
                successes=("status", lambda x: (x == "Success").sum()),
                avg_improvement=("actual_improvement", "mean"),
            )
            .reset_index()
        )
        summary["success_rate"] = summary["successes"] / summary["total"]
        return summary.sort_values("success_rate", ascending=False)

    # ------------------------------------------------------------------ PRIVATE

    def _cooldown_ok(self, cell_id: str) -> bool:
        last = self._last_action.get(cell_id)
        if last is None:
            return True
        elapsed = (datetime.now() - last).total_seconds()
        return elapsed >= self._cooldown_s

    def _select_action(self, root_cause: str, severity: str) -> Optional[str]:
        """
        UCB1 multi-armed bandit action selection.
        Falls back to severity-based override for Critical events.
        """
        # Critical severity → prefer high-impact actions
        if severity == "Critical":
            force_actions = ["emergency_cell_reset", "node_restart", "traffic_rerouting"]
            available = [a for a in force_actions if a in self._actions_cfg]
            if available:
                return available[0]

        candidates = self._rc_map.get(root_cause, self._rc_map.get("unknown", []))
        if not candidates:
            return None

        # UCB1 selection
        best_action = None
        best_score = -np.inf
        for action_id in candidates:
            count = self._ucb_counts[root_cause][action_id]
            reward = self._ucb_rewards[root_cause][action_id]
            if count == 0:
                # Unexplored → high priority (exploration)
                ucb_score = 1.0 + 2.0
            else:
                avg_reward = reward / count
                exploration = np.sqrt(2 * np.log(max(self._total_trials, 1)) / count)
                ucb_score = avg_reward + exploration

            if ucb_score > best_score:
                best_score = ucb_score
                best_action = action_id

        return best_action

    def _write_log(self, action: RemediationAction) -> None:
        log_path = os.path.join(PATHS["remediation_logs"], "remediation_log.csv")
        row = action.to_dict()
        write_header = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    from data.multi_cell_simulator import MultiCellSimulator
    from models.anomaly_detector import TelecomAnomalyDetector
    from engine.fault_detection import FaultDetectionEngine
    from engine.severity_engine import SeverityEngine
    from models.root_cause_model import RootCauseAnalyzer

    sim = MultiCellSimulator(duration_h=4)
    cell_dfs, combined = sim.simulate()

    detector = TelecomAnomalyDetector()
    detector.fit(combined)

    rca = RootCauseAnalyzer()
    rca.train(combined)

    fd_engine = FaultDetectionEngine()
    sev_engine = SeverityEngine()
    rem_engine = RemediationEngine()

    for cid, df in cell_dfs.items():
        preds = detector.predict(df)
        events = fd_engine.process_batch(cid, df, preds)
        for ev in events[:2]:
            sev_report = sev_engine.evaluate(ev)
            snap = ev.kpi_snapshot
            causes = rca.analyze(cid, snap, anomaly_score=ev.anomaly_score)
            action = rem_engine.handle_fault(ev, sev_report, causes)
            if action:
                print(f"\nAction: {action}")

    print("\n\nRemediation History:")
    print(rem_engine.get_history().to_string())
