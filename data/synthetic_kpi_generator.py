"""
Synthetic Telecom KPI Generator — Single Cell.

Produces realistic time-series KPI data for one cell following:
  - Seasonal diurnal traffic patterns (3GPP-like busy-hour curves)
  - Additive Gaussian noise modelling measurement uncertainty
  - Controlled anomaly injection (congestion, interference, hardware faults, etc.)
  - Telecom-realistic KPI interdependencies (e.g. SINR → CQI → throughput)

Output: pandas DataFrame with timestamp index and one column per KPI.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from utils.config import SIMULATION_CONFIG, CELL_CONFIG
from utils.telecom_thresholds import KPI_THRESHOLDS
from utils.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("kpi_generator")


# ---------------------------------------------------------------------------
# CONSTANTS – healthy baseline medians per KPI
# ---------------------------------------------------------------------------
_BASELINE: dict = {
    "rsrp_dbm":                  -68.0,
    "rsrq_db":                   -7.0,
    "sinr_db":                    16.0,
    "cqi":                        11.0,
    "prb_utilization_pct":        45.0,
    "throughput_dl_mbps":         85.0,
    "throughput_ul_mbps":         22.0,
    "spectral_efficiency_bps_hz": 4.5,
    "handover_success_rate":      98.5,
    "radio_retransmission_rate":  3.0,
    "latency_ms":                 12.0,
    "packet_loss_pct":            0.2,
    "jitter_ms":                  2.5,
    "session_setup_delay_ms":     300.0,
    "bearer_failure_rate":        0.5,
    "signaling_load_msgs_s":      180.0,
    "core_cpu_utilization_pct":   42.0,
    "call_drop_rate":             0.3,
    "voip_mos":                   4.2,
    "video_buffering_pct":        0.4,
    "qoe_score":                  8.1,
    "sla_violation_rate":         0.6,
}

# Noise standard deviations (realistic measurement noise)
_NOISE_STD: dict = {
    "rsrp_dbm":                  2.0,
    "rsrq_db":                   1.0,
    "sinr_db":                   1.5,
    "cqi":                       0.8,
    "prb_utilization_pct":       3.0,
    "throughput_dl_mbps":        6.0,
    "throughput_ul_mbps":        2.0,
    "spectral_efficiency_bps_hz": 0.3,
    "handover_success_rate":     0.5,
    "radio_retransmission_rate": 0.6,
    "latency_ms":                1.5,
    "packet_loss_pct":           0.05,
    "jitter_ms":                 0.3,
    "session_setup_delay_ms":    20.0,
    "bearer_failure_rate":       0.1,
    "signaling_load_msgs_s":     15.0,
    "core_cpu_utilization_pct":  3.0,
    "call_drop_rate":            0.05,
    "voip_mos":                  0.1,
    "video_buffering_pct":       0.05,
    "qoe_score":                 0.15,
    "sla_violation_rate":        0.1,
}


class AnomalyProfile:
    """Defines how different fault types shift each KPI from its baseline."""

    # Each profile: {kpi: (additive_shift, multiplicative_factor)}
    # shift applied as: new_val = (baseline + shift) * factor + noise
    PROFILES: dict = {
        "congestion": {
            "prb_utilization_pct":       (38.0,  1.0),
            "throughput_dl_mbps":        (-50.0, 1.0),
            "throughput_ul_mbps":        (-12.0, 1.0),
            "latency_ms":                (30.0,  1.0),
            "packet_loss_pct":           (1.5,   1.0),
            "jitter_ms":                 (8.0,   1.0),
            "call_drop_rate":            (1.2,   1.0),
            "qoe_score":                 (-3.0,  1.0),
            "sla_violation_rate":        (4.0,   1.0),
            "signaling_load_msgs_s":     (200.0, 1.0),
            "core_cpu_utilization_pct":  (30.0,  1.0),
            "voip_mos":                  (-1.0,  1.0),
            "video_buffering_pct":       (3.0,   1.0),
        },
        "radio_degradation": {
            "rsrp_dbm":                  (-22.0, 1.0),
            "rsrq_db":                   (-6.0,  1.0),
            "sinr_db":                   (-12.0, 1.0),
            "cqi":                       (-5.0,  1.0),
            "throughput_dl_mbps":        (-55.0, 1.0),
            "spectral_efficiency_bps_hz": (-2.5, 1.0),
            "radio_retransmission_rate": (12.0,  1.0),
            "call_drop_rate":            (1.8,   1.0),
            "voip_mos":                  (-1.3,  1.0),
            "qoe_score":                 (-3.5,  1.0),
        },
        "interference": {
            "rsrq_db":                   (-7.0,  1.0),
            "sinr_db":                   (-14.0, 1.0),
            "cqi":                       (-4.0,  1.0),
            "radio_retransmission_rate": (10.0,  1.0),
            "throughput_dl_mbps":        (-40.0, 1.0),
            "packet_loss_pct":           (1.0,   1.0),
            "voip_mos":                  (-0.8,  1.0),
        },
        "backhaul_latency": {
            "latency_ms":                (60.0,  1.0),
            "jitter_ms":                 (15.0,  1.0),
            "packet_loss_pct":           (1.2,   1.0),
            "session_setup_delay_ms":    (800.0, 1.0),
            "throughput_dl_mbps":        (-30.0, 1.0),
            "throughput_ul_mbps":        (-8.0,  1.0),
            "video_buffering_pct":       (4.0,   1.0),
            "qoe_score":                 (-2.5,  1.0),
        },
        "hardware_fault": {
            "rsrp_dbm":                  (-18.0, 1.0),
            "throughput_dl_mbps":        (-70.0, 1.0),
            "throughput_ul_mbps":        (-15.0, 1.0),
            "packet_loss_pct":           (3.0,   1.0),
            "call_drop_rate":            (3.5,   1.0),
            "bearer_failure_rate":       (8.0,   1.0),
            "core_cpu_utilization_pct":  (40.0,  1.0),
            "sla_violation_rate":        (8.0,   1.0),
            "qoe_score":                 (-5.0,  1.0),
        },
        "signaling_storm": {
            "signaling_load_msgs_s":     (700.0, 1.0),
            "session_setup_delay_ms":    (1200.0,1.0),
            "bearer_failure_rate":       (6.0,   1.0),
            "core_cpu_utilization_pct":  (38.0,  1.0),
            "latency_ms":                (25.0,  1.0),
            "call_drop_rate":            (2.0,   1.0),
        },
        "mobility_failure": {
            "handover_success_rate":     (-12.0, 1.0),
            "call_drop_rate":            (2.5,   1.0),
            "radio_retransmission_rate": (8.0,   1.0),
            "latency_ms":                (15.0,  1.0),
            "qoe_score":                 (-2.0,  1.0),
        },
        "prb_overload": {
            "prb_utilization_pct":       (45.0,  1.0),
            "throughput_dl_mbps":        (-45.0, 1.0),
            "latency_ms":                (20.0,  1.0),
            "scheduler_starvation":      (1.0,   1.0),   # virtual KPI for scoring
            "call_drop_rate":            (1.0,   1.0),
        },
    }


class SyntheticKPIGenerator:
    """
    Generates a complete time-series KPI dataset for a single cell.

    Parameters
    ----------
    cell_id          : Cell identifier string
    cell_type        : 'macro_4G_LTE' | 'macro_5G_NR' | 'small_cell_5G_NR'
    duration_hours   : Total simulation window
    interval_seconds : Sampling period (60 s = 1-min PM counters)
    seed             : RNG seed for reproducibility
    anomaly_rate     : Fraction of time steps with injected faults
    """

    def __init__(
        self,
        cell_id: str = "Cell_001",
        cell_type: str = "macro_4G_LTE",
        duration_hours: int = 24,
        interval_seconds: int = 60,
        seed: int = 42,
        anomaly_rate: float = 0.08,
    ) -> None:
        self.cell_id = cell_id
        self.cell_type = cell_type
        self.duration_hours = duration_hours
        self.interval_seconds = interval_seconds
        self.rng = np.random.default_rng(seed)
        self.anomaly_rate = anomaly_rate

        self._n_steps = int(duration_hours * 3600 / interval_seconds)
        self._timestamps = self._build_timestamps()
        self._traffic_load = self._build_traffic_profile()

        # Scale baseline slightly for different cell types
        self._baseline = dict(_BASELINE)
        if "5G" in cell_type:
            self._baseline["throughput_dl_mbps"] = 250.0
            self._baseline["throughput_ul_mbps"] = 60.0
            self._baseline["spectral_efficiency_bps_hz"] = 6.5
            self._baseline["latency_ms"] = 5.0
        if "small_cell" in cell_type:
            self._baseline["prb_utilization_pct"] = 55.0   # small cells busier
            self._baseline["rsrp_dbm"] = -55.0             # closer range

    # ------------------------------------------------------------------ PUBLIC

    def generate(self) -> pd.DataFrame:
        """Return full KPI DataFrame with anomaly label column."""
        log.info(f"[{self.cell_id}] Generating {self._n_steps} KPI samples ({self.duration_hours}h)…")

        records = []
        anomaly_labels = []
        anomaly_types = []

        for t in range(self._n_steps):
            load_factor = self._traffic_load[t]
            inject, fault_type = self._should_inject_anomaly(t)

            kpis = self._generate_sample(t, load_factor, inject, fault_type)
            records.append(kpis)
            anomaly_labels.append(1 if inject else 0)
            anomaly_types.append(fault_type if inject else "none")

        df = pd.DataFrame(records, index=self._timestamps)
        df["anomaly_label"] = anomaly_labels
        df["fault_type"] = anomaly_types
        df["cell_id"] = self.cell_id
        df["cell_type"] = self.cell_type
        df["traffic_load_factor"] = self._traffic_load

        # Clip all KPIs to physically meaningful ranges
        df = self._clip_kpis(df)

        log.info(f"[{self.cell_id}] Generation complete. Anomalies injected: {df['anomaly_label'].sum()}")
        return df

    # ------------------------------------------------------------------ PRIVATE

    def _build_timestamps(self) -> pd.DatetimeIndex:
        start = datetime(2024, 1, 15, 0, 0, 0)
        return pd.date_range(start=start, periods=self._n_steps, freq=f"{self.interval_seconds}s")

    def _build_traffic_profile(self) -> np.ndarray:
        """
        Diurnal traffic pattern: double-hump (morning peak + evening peak).
        Follows a realistic 3GPP busy-hour traffic shape.
        """
        hours = np.array([
            (self._timestamps[i].hour + self._timestamps[i].minute / 60)
            for i in range(self._n_steps)
        ])
        # Two Gaussian peaks: 09:00 and 18:00
        morning_peak = 0.6 * np.exp(-0.5 * ((hours - 9.0) / 2.5) ** 2)
        evening_peak = 0.8 * np.exp(-0.5 * ((hours - 18.5) / 2.0) ** 2)
        lunch_peak   = 0.4 * np.exp(-0.5 * ((hours - 13.0) / 1.5) ** 2)
        night_base   = 0.10
        profile = night_base + morning_peak + evening_peak + lunch_peak
        # Normalise to [0.1, 1.0]
        profile = (profile - profile.min()) / (profile.max() - profile.min())
        profile = 0.1 + 0.9 * profile
        # Add small random hourly variation
        noise = self.rng.normal(0, 0.02, size=self._n_steps)
        return np.clip(profile + noise, 0.05, 1.0)

    def _should_inject_anomaly(self, t: int) -> Tuple[bool, str]:
        warmup = SIMULATION_CONFIG.get("warmup_periods", 10)
        if t < warmup:
            return False, "none"
        if self.rng.random() < self.anomaly_rate:
            fault_type = self.rng.choice(list(AnomalyProfile.PROFILES.keys()))
            return True, fault_type
        return False, "none"

    def _generate_sample(
        self,
        t: int,
        load_factor: float,
        inject_anomaly: bool,
        fault_type: str,
    ) -> dict:
        sample = {}
        profile = AnomalyProfile.PROFILES.get(fault_type, {}) if inject_anomaly else {}

        for kpi, baseline in self._baseline.items():
            noise = self.rng.normal(0, _NOISE_STD.get(kpi, 0.5))
            # Traffic load modulation
            load_mod = self._load_modulation(kpi, load_factor)
            val = baseline + load_mod + noise

            # Apply anomaly shift
            if inject_anomaly and kpi in profile:
                shift, factor = profile[kpi]
                val = (val + shift) * factor + self.rng.normal(0, _NOISE_STD.get(kpi, 0.5))

            sample[kpi] = val

        # Enforce KPI interdependencies
        sample = self._apply_interdependencies(sample)
        return sample

    def _load_modulation(self, kpi: str, load: float) -> float:
        """
        Traffic load drives certain KPIs up (PRB, latency, signaling)
        and others down (throughput, SINR at high utilisation).
        """
        modulations = {
            "prb_utilization_pct":       30.0 * load,
            "throughput_dl_mbps":        20.0 * load,
            "throughput_ul_mbps":        5.0 * load,
            "latency_ms":                8.0 * load,
            "signaling_load_msgs_s":     100.0 * load,
            "core_cpu_utilization_pct":  20.0 * load,
            "jitter_ms":                 1.0 * load,
            "session_setup_delay_ms":    80.0 * load,
            "voip_mos":                  -0.3 * load,
            "video_buffering_pct":       0.2 * load,
            "qoe_score":                 -0.4 * load,
            "sla_violation_rate":        0.3 * load,
        }
        return modulations.get(kpi, 0.0)

    def _apply_interdependencies(self, s: dict) -> dict:
        """
        Enforce physical relationships between KPIs so the data is realistic:
          SINR → CQI correlation
          CQI + PRB → throughput
          packet_loss → QoE
        """
        # CQI tracks SINR
        sinr_norm = (s["sinr_db"] - (-10)) / (30 - (-10))  # 0-1
        s["cqi"] = float(np.clip(1 + sinr_norm * 14 + self.rng.normal(0, 0.5), 1, 15))

        # Spectral efficiency follows CQI
        s["spectral_efficiency_bps_hz"] = float(
            np.clip(0.5 + s["cqi"] * 0.55 + self.rng.normal(0, 0.2), 0.1, 8.0)
        )

        # Throughput is limited by PRB and spectral efficiency
        prb_avail = max(1.0, 100.0 - s["prb_utilization_pct"]) / 100.0
        s["throughput_dl_mbps"] = float(
            np.clip(s["throughput_dl_mbps"] * prb_avail, 0.1, 1200)
        )

        # VoIP MOS from latency + packet loss (E-Model approximation)
        latency_penalty = min(s["latency_ms"] / 200, 1.0) * 1.5
        loss_penalty = min(s["packet_loss_pct"] / 5, 1.0) * 2.0
        s["voip_mos"] = float(np.clip(4.5 - latency_penalty - loss_penalty, 1.0, 5.0))

        # Composite QoE
        norm_throughput = min(s["throughput_dl_mbps"] / 100, 1.0)
        norm_latency    = 1.0 - min(s["latency_ms"] / 200, 1.0)
        norm_loss       = 1.0 - min(s["packet_loss_pct"] / 5, 1.0)
        norm_mos        = (s["voip_mos"] - 1) / 4
        s["qoe_score"]  = float(
            np.clip(10 * (0.35*norm_throughput + 0.25*norm_latency + 0.25*norm_loss + 0.15*norm_mos), 0, 10)
        )

        # SLA violation rate
        s["sla_violation_rate"] = float(
            np.clip(
                (1 - norm_throughput) * 3 + (1 - norm_latency) * 2 + (1 - norm_loss) * 2,
                0, 20
            )
        )
        return s

    def _clip_kpis(self, df: pd.DataFrame) -> pd.DataFrame:
        clips = {
            "rsrp_dbm":                  (-140, -44),
            "rsrq_db":                   (-20, 0),
            "sinr_db":                   (-10, 30),
            "cqi":                       (1, 15),
            "prb_utilization_pct":       (0, 100),
            "throughput_dl_mbps":        (0, 1200),
            "throughput_ul_mbps":        (0, 400),
            "spectral_efficiency_bps_hz":(0, 8),
            "handover_success_rate":     (0, 100),
            "radio_retransmission_rate": (0, 50),
            "latency_ms":                (1, 1000),
            "packet_loss_pct":           (0, 50),
            "jitter_ms":                 (0, 200),
            "session_setup_delay_ms":    (50, 10000),
            "bearer_failure_rate":       (0, 100),
            "signaling_load_msgs_s":     (0, 5000),
            "core_cpu_utilization_pct":  (0, 100),
            "call_drop_rate":            (0, 20),
            "voip_mos":                  (1, 5),
            "video_buffering_pct":       (0, 100),
            "qoe_score":                 (0, 10),
            "sla_violation_rate":        (0, 100),
        }
        for col, (lo, hi) in clips.items():
            if col in df.columns:
                df[col] = df[col].clip(lo, hi)
        return df


if __name__ == "__main__":
    gen = SyntheticKPIGenerator(cell_id="Cell_001", cell_type="macro_5G_NR", duration_hours=2)
    df = gen.generate()
    print(df.head(10).to_string())
    print(f"\nShape: {df.shape}")
    print(f"Anomalies: {df['anomaly_label'].sum()}/{len(df)}")
