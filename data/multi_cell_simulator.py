"""
Multi-Cell Network Simulator.

Orchestrates multiple SyntheticKPIGenerators and applies:
  - Inter-cell interference propagation (neighbor KPI coupling)
  - Cascading fault propagation across the network graph
  - Mobility / handover dynamics
  - Network slicing load distribution
  - Security anomaly injection (signaling storms, DDoS-like events)
  - Digital twin state tracking

Output: Dict[cell_id → DataFrame] + combined DataFrame with all cells.
"""

from __future__ import annotations

import copy
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.synthetic_kpi_generator import SyntheticKPIGenerator
from utils.config import SIMULATION_CONFIG, CELL_CONFIG, SLICE_CONFIG
from utils.logger import get_logger

log = get_logger("multi_cell_simulator")


class DigitalTwinState:
    """
    Lightweight per-cell digital twin – tracks live state for what-if analysis
    and remediation effect simulation.
    """

    def __init__(self, cell_id: str) -> None:
        self.cell_id = cell_id
        self.current_state: str = "healthy"      # healthy | degraded | critical
        self.prb_utilization: float = 45.0
        self.tx_power_dbm: float = 43.0          # typical macro TX power
        self.antenna_tilt_deg: float = 6.0
        self.active_faults: List[str] = []
        self.remediation_history: List[dict] = []
        self.last_kpis: dict = {}

    def apply_remediation(self, action: str, effectiveness: float) -> None:
        """Simulate the KPI improvement after a remediation action."""
        self.remediation_history.append({"action": action, "effectiveness": effectiveness})
        if action == "increase_tx_power":
            self.tx_power_dbm = min(self.tx_power_dbm + 3.0, 46.0)
        elif action == "antenna_tilt_adjust":
            self.antenna_tilt_deg = max(self.antenna_tilt_deg - 2.0, 0.0)
        elif action in ("load_balancing", "congestion_control"):
            self.prb_utilization = max(self.prb_utilization - 20.0, 20.0)
        self.active_faults.clear()

    def snapshot(self) -> dict:
        return {
            "cell_id": self.cell_id,
            "state": self.current_state,
            "prb_util": self.prb_utilization,
            "tx_power": self.tx_power_dbm,
            "antenna_tilt": self.antenna_tilt_deg,
            "active_faults": list(self.active_faults),
        }


class SecurityAnomalyInjector:
    """
    Simulates telecom-specific security anomalies:
      - Signaling storms (abnormal attach/detach flood)
      - DDoS-like traffic spikes on the radio access
      - Rogue UE behavior (abnormal bearer requests)
      - Control-plane overload events
    """

    def __init__(self, rng: np.random.Generator, rate: float = 0.03) -> None:
        self.rng = rng
        self.rate = rate
        self.event_log: List[dict] = []

    def should_inject(self, t: int) -> Tuple[bool, str]:
        if self.rng.random() < self.rate:
            event_type = self.rng.choice(
                ["signaling_storm", "ddos_traffic_spike", "rogue_ue", "cp_overload"],
                p=[0.35, 0.30, 0.20, 0.15],
            )
            return True, event_type
        return False, "none"

    def apply_to_sample(self, sample: pd.Series, event_type: str) -> pd.Series:
        s = sample.copy()
        if event_type == "signaling_storm":
            s["signaling_load_msgs_s"] = min(s["signaling_load_msgs_s"] * 5 + 600, 5000)
            s["session_setup_delay_ms"] = s["session_setup_delay_ms"] * 3
            s["core_cpu_utilization_pct"] = min(s["core_cpu_utilization_pct"] + 40, 99)
            s["bearer_failure_rate"] = min(s["bearer_failure_rate"] + 8, 50)
        elif event_type == "ddos_traffic_spike":
            s["prb_utilization_pct"] = min(s["prb_utilization_pct"] + 45, 100)
            s["throughput_dl_mbps"] = max(s["throughput_dl_mbps"] - 60, 0)
            s["latency_ms"] = s["latency_ms"] + 50
            s["packet_loss_pct"] = min(s["packet_loss_pct"] + 3, 50)
        elif event_type == "rogue_ue":
            s["bearer_failure_rate"] = min(s["bearer_failure_rate"] + 5, 50)
            s["signaling_load_msgs_s"] = min(s["signaling_load_msgs_s"] + 300, 5000)
            s["call_drop_rate"] = min(s["call_drop_rate"] + 2, 20)
        elif event_type == "cp_overload":
            s["core_cpu_utilization_pct"] = min(s["core_cpu_utilization_pct"] + 35, 99)
            s["session_setup_delay_ms"] = s["session_setup_delay_ms"] * 4
            s["latency_ms"] = s["latency_ms"] + 30
        return s


class MultiCellSimulator:
    """
    Simulates a heterogeneous telecom network of N cells with:
      - Individual KPI generation per cell
      - Interference coupling (neighbor cells share SINR/RSRQ impact)
      - Cascading fault propagation
      - Mobility / handover counters
      - Security anomaly events
      - Per-cell digital twin state

    Parameters
    ----------
    cell_ids   : List of cell identifiers
    cell_types : Dict mapping cell_id → cell type string
    neighbors  : Dict mapping cell_id → list of neighbor cell_ids
    duration_h : Simulation window in hours
    interval_s : PM counter period in seconds
    seed       : Base RNG seed
    """

    def __init__(
        self,
        cell_ids: Optional[List[str]] = None,
        cell_types: Optional[dict] = None,
        neighbors: Optional[dict] = None,
        duration_h: int = 24,
        interval_s: int = 60,
        seed: int = 42,
    ) -> None:
        cfg = CELL_CONFIG
        self.cell_ids = cell_ids or cfg["cell_ids"]
        self.cell_types = cell_types or cfg["cell_types"]
        self.neighbors = neighbors or cfg["neighbor_relationships"]
        self.duration_h = duration_h
        self.interval_s = interval_s
        self.rng = np.random.default_rng(seed)

        self.anomaly_rate = SIMULATION_CONFIG["anomaly_injection_rate"]
        self.cascade_prob = SIMULATION_CONFIG["cascade_probability"]
        self.sec_rate = SIMULATION_CONFIG.get("security_anomaly_rate", 0.03)

        # Digital twin registry
        self.twins: Dict[str, DigitalTwinState] = {
            cid: DigitalTwinState(cid) for cid in self.cell_ids
        }
        self.security_injector = SecurityAnomalyInjector(self.rng, self.sec_rate)

    # ------------------------------------------------------------------ PUBLIC

    def simulate(self) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
        """
        Run simulation for all cells.

        Returns
        -------
        cell_dfs  : {cell_id: DataFrame} per-cell time series
        combined  : Concatenated DataFrame with cell_id column
        """
        log.info(f"Starting multi-cell simulation: {len(self.cell_ids)} cells, "
                 f"{self.duration_h}h, {self.interval_s}s interval")

        # 1. Generate independent KPI streams per cell
        cell_dfs: Dict[str, pd.DataFrame] = {}
        for idx, cid in enumerate(self.cell_ids):
            gen = SyntheticKPIGenerator(
                cell_id=cid,
                cell_type=self.cell_types.get(cid, "macro_4G_LTE"),
                duration_hours=self.duration_h,
                interval_seconds=self.interval_s,
                seed=42 + idx,
                anomaly_rate=self.anomaly_rate,
            )
            cell_dfs[cid] = gen.generate()

        # 2. Apply inter-cell interference coupling
        cell_dfs = self._apply_interference_coupling(cell_dfs)

        # 3. Apply cascading fault propagation
        cell_dfs = self._apply_cascading_faults(cell_dfs)

        # 4. Inject security anomalies
        cell_dfs = self._inject_security_anomalies(cell_dfs)

        # 5. Compute mobility / handover dynamics
        cell_dfs = self._apply_mobility_dynamics(cell_dfs)

        # 6. Update digital twin states from final KPIs
        self._update_digital_twins(cell_dfs)

        # 7. Combine all cells
        combined = pd.concat(list(cell_dfs.values()), axis=0).sort_index()

        log.info(f"Simulation complete. Total samples: {len(combined)}")
        return cell_dfs, combined

    def get_twin_snapshot(self) -> List[dict]:
        """Return current digital twin state for all cells."""
        return [twin.snapshot() for twin in self.twins.values()]

    def what_if_remediation(self, cell_id: str, action: str, effectiveness: float) -> dict:
        """Simulate what-if: apply a remediation action to the digital twin."""
        twin = self.twins.get(cell_id)
        if twin:
            twin.apply_remediation(action, effectiveness)
            return twin.snapshot()
        return {}

    # ------------------------------------------------------------------ PRIVATE

    def _apply_interference_coupling(
        self, cell_dfs: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        Propagate interference: if a neighbor cell has high PRB utilisation or
        low RSRQ, the serving cell experiences SINR and RSRQ degradation.
        Coupling strength ~ 0.25 (moderate inter-cell interference).
        """
        coupling = 0.25
        for cid in self.cell_ids:
            nbrs = self.neighbors.get(cid, [])
            if not nbrs:
                continue
            for nbr in nbrs:
                if nbr not in cell_dfs:
                    continue
                nbr_df = cell_dfs[nbr]
                # High neighbour PRB → more interference → lower SINR on serving cell
                interference_factor = (
                    (nbr_df["prb_utilization_pct"] - 45).clip(0) / 55.0 * coupling
                )
                cell_dfs[cid]["sinr_db"] -= interference_factor.values * 3.0
                cell_dfs[cid]["rsrq_db"] -= interference_factor.values * 1.5
                # Clip back to physical range
                cell_dfs[cid]["sinr_db"] = cell_dfs[cid]["sinr_db"].clip(-10, 30)
                cell_dfs[cid]["rsrq_db"] = cell_dfs[cid]["rsrq_db"].clip(-20, 0)
        return cell_dfs

    def _apply_cascading_faults(
        self, cell_dfs: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        When a cell enters 'critical' state (anomaly_label=1 for 3+ consecutive
        samples), there is cascade_probability of spreading a degradation event
        to each neighbor for the subsequent 5 samples.
        """
        n_steps = len(next(iter(cell_dfs.values())))
        cascade_window = 5   # samples the cascade lasts

        for cid in self.cell_ids:
            df = cell_dfs[cid]
            labels = df["anomaly_label"].values

            i = 0
            while i < n_steps - 3:
                # Detect 3+ consecutive anomaly steps
                if labels[i] == 1 and labels[i+1] == 1 and labels[i+2] == 1:
                    # Attempt cascade to each neighbor
                    for nbr in self.neighbors.get(cid, []):
                        if nbr not in cell_dfs:
                            continue
                        if self.rng.random() < self.cascade_prob:
                            end = min(i + cascade_window, n_steps)
                            # Degrade neighbor throughput and latency
                            cell_dfs[nbr].loc[
                                cell_dfs[nbr].index[i:end], "throughput_dl_mbps"
                            ] *= 0.65
                            cell_dfs[nbr].loc[
                                cell_dfs[nbr].index[i:end], "latency_ms"
                            ] *= 1.4
                            cell_dfs[nbr].loc[
                                cell_dfs[nbr].index[i:end], "packet_loss_pct"
                            ] = (cell_dfs[nbr]["packet_loss_pct"].iloc[i:end] + 0.8).clip(0, 50).values
                            # Mark cascade in the neighbor
                            cell_dfs[nbr].iloc[i:end, cell_dfs[nbr].columns.get_loc("anomaly_label")] = 1
                            if "fault_type" in cell_dfs[nbr].columns:
                                cell_dfs[nbr].iloc[
                                    i:end, cell_dfs[nbr].columns.get_loc("fault_type")
                                ] = "cascading_fault"
                            log.debug(f"Cascade: {cid} → {nbr} at step {i}")
                    i += cascade_window
                else:
                    i += 1
        return cell_dfs

    def _inject_security_anomalies(
        self, cell_dfs: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """Overlay security events on randomly selected cells."""
        for cid in self.cell_ids:
            df = cell_dfs[cid]
            for row_idx in range(len(df)):
                inject, event_type = self.security_injector.should_inject(row_idx)
                if inject:
                    row = df.iloc[row_idx]
                    updated_row = self.security_injector.apply_to_sample(row, event_type)
                    df.iloc[row_idx] = updated_row
                    if event_type != "none":
                        df.iloc[row_idx, df.columns.get_loc("anomaly_label")] = 1
                        if "fault_type" in df.columns:
                            df.iloc[row_idx, df.columns.get_loc("fault_type")] = event_type
            cell_dfs[cid] = df
        return cell_dfs

    def _apply_mobility_dynamics(
        self, cell_dfs: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        Simulate handover count and success/failure:
          - Higher traffic load → more handover attempts
          - Poor RSRP / SINR → lower handover success rate
          - Generates 'handover_attempts' and 'handover_failures' columns
        """
        for cid in self.cell_ids:
            df = cell_dfs[cid]
            n = len(df)

            base_ho_rate = 0.5  # handovers per minute per cell (typical suburban macro)
            ho_attempts = (
                base_ho_rate * df["traffic_load_factor"]
                + self.rng.normal(0, 0.1, size=n)
            ).clip(0, 10).round().astype(int)

            # RSRP quality drives HO success
            rsrp_norm = (df["rsrp_dbm"] - (-140)) / ((-44) - (-140))
            sinr_norm = (df["sinr_db"] - (-10)) / (30 - (-10))
            ho_success_prob = np.clip(0.5 * rsrp_norm + 0.5 * sinr_norm, 0.0, 1.0).values

            ho_successes = np.array([
                self.rng.binomial(int(att), p)
                for att, p in zip(ho_attempts.values, ho_success_prob)
            ])
            ho_failures = ho_attempts.values - ho_successes

            df["handover_attempts"] = ho_attempts.values
            df["handover_failures"] = ho_failures
            df["handover_success_rate"] = np.where(
                ho_attempts.values > 0,
                (ho_successes / ho_attempts.values * 100).clip(0, 100),
                df["handover_success_rate"],
            )
            cell_dfs[cid] = df
        return cell_dfs

    def _update_digital_twins(self, cell_dfs: Dict[str, pd.DataFrame]) -> None:
        """Update digital twin state from the most recent KPI sample."""
        for cid in self.cell_ids:
            df = cell_dfs[cid]
            last = df.iloc[-1]
            twin = self.twins[cid]
            twin.prb_utilization = float(last.get("prb_utilization_pct", 45.0))
            twin.last_kpis = last.to_dict()

            anomaly_count = df["anomaly_label"].tail(10).sum()
            if anomaly_count == 0:
                twin.current_state = "healthy"
            elif anomaly_count <= 4:
                twin.current_state = "degraded"
            else:
                twin.current_state = "critical"


if __name__ == "__main__":
    sim = MultiCellSimulator(duration_h=2)
    cell_dfs, combined = sim.simulate()
    print(combined[["cell_id", "prb_utilization_pct", "throughput_dl_mbps",
                     "latency_ms", "anomaly_label", "fault_type"]].tail(20))
    print(f"\nDigital Twin States:")
    for snap in sim.get_twin_snapshot():
        print(snap)
