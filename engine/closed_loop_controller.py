"""
Closed-Loop Autonomous Network Controller.

The top-level orchestrator that runs the full AI-RAN pipeline:

  DataLayer → AnomalyDetector → FaultDetectionEngine
            → SeverityEngine → RootCauseAnalyzer
            → RemediationEngine → ValidationLoop
            → Dashboard state update

Inspired by:
  - O-RAN WG2 Non-RT RIC / Near-RT RIC closed loop
  - ETSI ZSM Intent-based closed-loop automation
  - 3GPP TS 28.312 AI/ML-assisted SON
  - eTOM process framework (Assurance → Fulfillment → Remediation)

Supports two operating modes:
  - batch_mode: processes a full pre-generated DataFrame (for analysis/demo)
  - stream_mode: processes one sample at a time from StreamingSimulator
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional

import pandas as pd

from data.multi_cell_simulator import MultiCellSimulator
from data.streaming_simulator import StreamingSimulator
from engine.fault_detection import FaultDetectionEngine
from engine.severity_engine import SeverityEngine
from engine.remediation_engine import RemediationEngine
from models.anomaly_detector import TelecomAnomalyDetector
from models.root_cause_model import RootCauseAnalyzer
from models.predictor import PredictiveAnalyticsEngine
from models.explainability import XAIOrchestrator, KPIContributionAnalyzer
from utils.config import CELL_CONFIG, SIMULATION_CONFIG, MODEL_CONFIG
from utils.logger import get_logger
from utils.telecom_thresholds import ML_FEATURE_KPIS

import numpy as np

log = get_logger("closed_loop_controller")


class ClosedLoopController:
    """
    Full AI-RAN closed-loop controller.

    Usage (batch mode)
    ------------------
    controller = ClosedLoopController()
    controller.train_and_run()   # generates data, trains, runs full pipeline

    Usage (stream mode)
    -------------------
    controller = ClosedLoopController()
    controller.train()           # train on historical data
    controller.start_stream()    # begin live streaming inference
    ...
    controller.stop_stream()
    """

    def __init__(
        self,
        simulation_duration_hours: int = 24,
        stream_speed_multiplier: int = 60,
    ) -> None:
        self.sim_hours = simulation_duration_hours
        self.stream_speed = stream_speed_multiplier

        # Sub-components
        self.simulator = MultiCellSimulator(duration_h=simulation_duration_hours)
        self.detector = TelecomAnomalyDetector()
        self.fd_engine = FaultDetectionEngine()
        self.sev_engine = SeverityEngine()
        self.rem_engine = RemediationEngine()
        self.rca = RootCauseAnalyzer()
        self.predictor = PredictiveAnalyticsEngine(method="rolling", horizon=5)
        self.xai: Optional[XAIOrchestrator] = None

        # Data stores
        self.cell_dfs: Dict[str, pd.DataFrame] = {}
        self.combined_df: Optional[pd.DataFrame] = None
        self.predictions_df: Optional[pd.DataFrame] = None
        self._is_trained = False

        # Stream state
        self._streamer: Optional[StreamingSimulator] = None
        self._stream_thread: Optional[threading.Thread] = None
        self._running = False
        self._sample_buffer: List[dict] = []
        self._max_buffer = 200

        # Dashboard state (shared memory for Streamlit)
        self.dashboard_state: dict = {
            "cell_states": {},
            "fault_log": [],
            "remediation_log": [],
            "kpi_history": {},      # {cell_id: list of KPI dicts (last N)}
            "predictive_alerts": [],
            "xai_explanations": {},
            "twin_snapshots": [],
            "last_update": None,
        }
        self._state_lock = threading.Lock()

        # Optional external update callback (e.g. Streamlit rerun trigger)
        self._dashboard_callback: Optional[Callable] = None

    # ------------------------------------------------------------------ SETUP

    def set_dashboard_callback(self, fn: Callable) -> None:
        """Register a function called after each state update."""
        self._dashboard_callback = fn

    # ------------------------------------------------------------------ BATCH PIPELINE

    def train(self) -> "ClosedLoopController":
        """Generate data and train all ML models."""
        log.info("=== PHASE 1: DATA GENERATION ===")
        self.cell_dfs, self.combined_df = self.simulator.simulate()
        log.info(f"Generated {len(self.combined_df)} samples across {len(self.cell_dfs)} cells.")

        log.info("=== PHASE 2: MODEL TRAINING ===")
        self.detector.fit(self.combined_df)
        self.detector.save()
        self.rca.train(self.combined_df)

        # Build XAI orchestrator
        healthy = self.combined_df[self.combined_df["anomaly_label"] == 0]
        feature_cols = self.detector._feature_names
        X_bg = self.detector.scaler.transform(
            healthy[feature_cols].fillna(healthy[feature_cols].median()).head(200).values
        )
        self.xai = XAIOrchestrator(
            model=self.detector.rf_classifier if self.detector._rf_trained else self.detector.iso_forest,
            feature_names=feature_cols,
            X_background=X_bg,
            healthy_df=healthy,
        )

        self._is_trained = True
        log.info("Training complete.")
        return self

    def run_batch(self) -> dict:
        """
        Run the full pipeline on all generated data in batch mode.
        Returns summary statistics dict.
        """
        if not self._is_trained:
            self.train()

        log.info("=== PHASE 3: BATCH INFERENCE ===")
        all_events = []
        all_sev_reports = []
        all_actions = []
        all_pred_alerts = []

        for cell_id, df in self.cell_dfs.items():
            log.info(f"Processing {cell_id}…")

            # AI inference
            predictions = self.detector.predict(df)
            self.predictions_df = predictions

            # Fault detection
            events = self.fd_engine.process_batch(cell_id, df, predictions)
            all_events.extend(events)

            # Severity + RCA + Remediation per event
            neighbor_ids = CELL_CONFIG["neighbor_relationships"].get(cell_id, [])

            for event in events:
                # Severity
                nbr_states = {
                    n: self.fd_engine.get_current_states().get(n, {}).get("state", "Healthy")
                    for n in neighbor_ids
                }
                sev_report = self.sev_engine.evaluate(event, nbr_states)
                all_sev_reports.append(sev_report)

                # RCA
                snap = event.kpi_snapshot
                nbr_snaps = {
                    n: self.cell_dfs[n].iloc[-1].to_dict()
                    for n in neighbor_ids if n in self.cell_dfs
                }
                causes = self.rca.analyze(cell_id, snap, nbr_snaps, event.anomaly_score)

                # Remediation
                action = self.rem_engine.handle_fault(event, sev_report, causes)
                if action:
                    all_actions.append(action)

            # Predictive analytics
            pred_alerts = self.predictor.analyze(cell_id, df)
            all_pred_alerts.extend(pred_alerts)

        # Update dashboard state
        self._sync_dashboard_state(all_events, all_actions, all_pred_alerts)

        summary = {
            "total_samples": len(self.combined_df),
            "total_fault_events": len(all_events),
            "total_remediation_actions": len(all_actions),
            "predictive_alerts": len(all_pred_alerts),
            "cell_states": self.fd_engine.get_current_states(),
        }
        log.info(f"Batch complete: {summary}")
        return summary

    def train_and_run(self) -> dict:
        """Convenience: train + batch run in one call."""
        self.train()
        return self.run_batch()

    # ------------------------------------------------------------------ STREAM MODE

    def start_stream(self) -> None:
        """Start real-time streaming inference from the simulated KPI feed."""
        if not self._is_trained:
            log.warning("Controller not trained. Running train() first…")
            self.train()

        if self.combined_df is None:
            return

        self._streamer = StreamingSimulator(
            self.combined_df, speed_multiplier=self.stream_speed
        )
        self._streamer.register_callback(self._on_stream_sample)
        self._running = True
        self._streamer.start()
        log.info("Stream mode started.")

    def stop_stream(self) -> None:
        self._running = False
        if self._streamer:
            self._streamer.stop()
        log.info("Stream mode stopped.")

    def is_streaming(self) -> bool:
        return self._running and (self._streamer is not None) and self._streamer.is_running()

    # ------------------------------------------------------------------ STREAM CALLBACK

    def _on_stream_sample(self, row: dict) -> None:
        """
        Called for each streaming KPI sample.
        Runs inference, fault detection, RCA, remediation, and updates state.
        """
        cell_id = row.get("cell_id", "Cell_001")

        # Buffer KPI history per cell
        with self._state_lock:
            if cell_id not in self.dashboard_state["kpi_history"]:
                self.dashboard_state["kpi_history"][cell_id] = []
            hist = self.dashboard_state["kpi_history"][cell_id]
            hist.append(row)
            if len(hist) > self._max_buffer:
                hist.pop(0)

        # AI inference
        ai_result = self.detector.predict_single(row)

        # Fault detection
        ts_str = row.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str) if ts_str else datetime.now()
        except ValueError:
            ts = datetime.now()

        event = self.fd_engine.process_sample(cell_id, row, ai_result, timestamp=ts)

        if event:
            # Severity + RCA + Remediation
            neighbor_ids = CELL_CONFIG["neighbor_relationships"].get(cell_id, [])
            nbr_states = {
                n: self.fd_engine.get_current_states().get(n, {}).get("state", "Healthy")
                for n in neighbor_ids
            }
            sev_report = self.sev_engine.evaluate(event, nbr_states)

            nbr_snaps = {}
            for n in neighbor_ids:
                n_hist = self.dashboard_state["kpi_history"].get(n, [])
                if n_hist:
                    nbr_snaps[n] = n_hist[-1]

            causes = self.rca.analyze(cell_id, row, nbr_snaps, ai_result["anomaly_score"])
            action = self.rem_engine.handle_fault(event, sev_report, causes)

            # XAI explanation
            if self.xai:
                feature_cols = self.detector._feature_names
                try:
                    X_row = self.detector.scaler.transform(
                        np.array([[row.get(f, 0.0) for f in feature_cols]])
                    )[0]
                    explanation = self.xai.explain_prediction(
                        row, causes, ai_result["anomaly_score"],
                        sev_report.severity_level, cell_id, X_row
                    )
                    with self._state_lock:
                        self.dashboard_state["xai_explanations"][cell_id] = explanation
                except Exception as exc:
                    log.debug(f"XAI failed: {exc}")

            with self._state_lock:
                self.dashboard_state["fault_log"].append(event.to_dict())
                if len(self.dashboard_state["fault_log"]) > 100:
                    self.dashboard_state["fault_log"].pop(0)
                if action:
                    self.dashboard_state["remediation_log"].append(action.to_dict())
                    if len(self.dashboard_state["remediation_log"]) > 100:
                        self.dashboard_state["remediation_log"].pop(0)

        # Validate pending remediations
        current_score = float(ai_result.get("anomaly_score", 0.0))
        self.rem_engine.validate_recovery(cell_id, current_score)

        # Update cell states + twin snapshots
        with self._state_lock:
            self.dashboard_state["cell_states"] = self.fd_engine.get_current_states()
            self.dashboard_state["twin_snapshots"] = self.simulator.get_twin_snapshot()
            self.dashboard_state["last_update"] = datetime.now().isoformat()

        if self._dashboard_callback:
            try:
                self._dashboard_callback()
            except Exception:
                pass

    # ------------------------------------------------------------------ INTERNAL

    def _sync_dashboard_state(
        self, events: list, actions: list, pred_alerts: list
    ) -> None:
        with self._state_lock:
            self.dashboard_state["cell_states"] = self.fd_engine.get_current_states()
            self.dashboard_state["fault_log"] = [e.to_dict() for e in events[-100:]]
            self.dashboard_state["remediation_log"] = [a.to_dict() for a in actions[-100:]]
            self.dashboard_state["predictive_alerts"] = pred_alerts[-50:]
            self.dashboard_state["twin_snapshots"] = self.simulator.get_twin_snapshot()
            self.dashboard_state["last_update"] = datetime.now().isoformat()

            # Populate kpi_history for each cell
            for cell_id, df in self.cell_dfs.items():
                self.dashboard_state["kpi_history"][cell_id] = df.tail(120).to_dict(orient="records")


if __name__ == "__main__":
    log.info("Starting Closed-Loop Controller (batch demo)…")
    controller = ClosedLoopController(simulation_duration_hours=4)
    summary = controller.train_and_run()
    print("\n=== PIPELINE SUMMARY ===")
    for k, v in summary.items():
        if k != "cell_states":
            print(f"  {k}: {v}")
    print("\nCell States:")
    for cid, state in summary["cell_states"].items():
        print(f"  {cid}: {state['state']} / {state['severity']} "
              f"(rolling_score={state['rolling_score']:.3f})")
    print("\nRemediation Summary:")
    print(controller.rem_engine.get_effectiveness_summary())
