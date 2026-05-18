"""
Telecom KPI thresholds aligned with 3GPP standards, O-RAN KPI definitions,
and real-world operator benchmarks.

References:
  - 3GPP TS 36.214  (LTE physical layer measurements)
  - 3GPP TS 38.215  (NR physical layer measurements)
  - 3GPP TS 28.552  (5G performance measurements)
  - ITU-T Y.1541    (network performance objectives)
  - GSMA IR.42      (VoLTE QoE)

Each KPI entry contains:
  healthy_range  : (min, max) – normal operating window
  degraded_range : (min, max) – watch / yellow zone
  critical_range : (min, max) – alarm / red zone
  unit           : measurement unit string
  higher_is_better: bool
"""

KPI_THRESHOLDS: dict = {

    # ------------------------------------------------------------------ RAN KPIs
    "rsrp_dbm": {
        "healthy_range": (-80, -44),      # Excellent to good coverage
        "degraded_range": (-100, -80),    # Fair – noticeable degradation
        "critical_range": (-140, -100),   # Poor – coverage hole / edge cell
        "unit": "dBm",
        "higher_is_better": True,
        "description": "Reference Signal Received Power – primary 4G/5G coverage metric",
    },
    "rsrq_db": {
        "healthy_range": (-10, 0),        # Good quality
        "degraded_range": (-15, -10),     # Fair – mild interference
        "critical_range": (-20, -15),     # Poor – heavy interference
        "unit": "dB",
        "higher_is_better": True,
        "description": "Reference Signal Received Quality – accounts for interference",
    },
    "sinr_db": {
        "healthy_range": (10, 30),        # Strong signal dominance
        "degraded_range": (0, 10),        # Moderate interference
        "critical_range": (-10, 0),       # Heavy interference / overlap
        "unit": "dB",
        "higher_is_better": True,
        "description": "Signal-to-Interference-plus-Noise Ratio – spectral efficiency driver",
    },
    "cqi": {
        "healthy_range": (10, 15),        # Highest MCS / 64-QAM, 256-QAM
        "degraded_range": (6, 10),        # Mid MCS
        "critical_range": (0, 6),         # Low MCS / QPSK forced
        "unit": "index",
        "higher_is_better": True,
        "description": "Channel Quality Indicator – UE feedback driving MCS selection",
    },
    "prb_utilization_pct": {
        "healthy_range": (0, 70),
        "degraded_range": (70, 85),
        "critical_range": (85, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Physical Resource Block utilisation – key congestion indicator",
    },
    "throughput_dl_mbps": {
        "healthy_range": (50, 1000),      # operator-dependent; 100+ Mbps 5G typical
        "degraded_range": (10, 50),
        "critical_range": (0, 10),
        "unit": "Mbps",
        "higher_is_better": True,
        "description": "Downlink user-plane throughput",
    },
    "throughput_ul_mbps": {
        "healthy_range": (10, 200),
        "degraded_range": (2, 10),
        "critical_range": (0, 2),
        "unit": "Mbps",
        "higher_is_better": True,
        "description": "Uplink user-plane throughput",
    },
    "spectral_efficiency_bps_hz": {
        "healthy_range": (3.0, 8.0),      # bits/s/Hz; 5G target ~7
        "degraded_range": (1.5, 3.0),
        "critical_range": (0.0, 1.5),
        "unit": "bps/Hz",
        "higher_is_better": True,
        "description": "Spectral efficiency – capacity per Hz of spectrum",
    },
    "handover_success_rate": {
        "healthy_range": (97, 100),
        "degraded_range": (90, 97),
        "critical_range": (0, 90),
        "unit": "%",
        "higher_is_better": True,
        "description": "X2/Xn handover success rate – mobility KPI",
    },
    "radio_retransmission_rate": {
        "healthy_range": (0, 5),
        "degraded_range": (5, 15),
        "critical_range": (15, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "HARQ retransmission rate – link quality indicator",
    },

    # ------------------------------------------------------------------ Core KPIs
    "latency_ms": {
        "healthy_range": (1, 20),         # 5G URLLC target: 1 ms
        "degraded_range": (20, 50),
        "critical_range": (50, 1000),
        "unit": "ms",
        "higher_is_better": False,
        "description": "Round-trip latency (UE to PDN gateway)",
    },
    "packet_loss_pct": {
        "healthy_range": (0, 0.5),
        "degraded_range": (0.5, 2.0),
        "critical_range": (2.0, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Packet loss rate – transport and radio layer combined",
    },
    "jitter_ms": {
        "healthy_range": (0, 5),
        "degraded_range": (5, 20),
        "critical_range": (20, 200),
        "unit": "ms",
        "higher_is_better": False,
        "description": "Packet delay variation – critical for VoIP and video",
    },
    "session_setup_delay_ms": {
        "healthy_range": (100, 500),
        "degraded_range": (500, 1500),
        "critical_range": (1500, 10000),
        "unit": "ms",
        "higher_is_better": False,
        "description": "PDU/EPS bearer setup delay – E2E session establishment",
    },
    "bearer_failure_rate": {
        "healthy_range": (0, 1),
        "degraded_range": (1, 5),
        "critical_range": (5, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "EPS/PDU bearer establishment failure rate",
    },
    "signaling_load_msgs_s": {
        "healthy_range": (0, 500),
        "degraded_range": (500, 1000),
        "critical_range": (1000, 10000),
        "unit": "msg/s",
        "higher_is_better": False,
        "description": "S1/NG control-plane signaling rate – storm indicator",
    },
    "core_cpu_utilization_pct": {
        "healthy_range": (0, 70),
        "degraded_range": (70, 85),
        "critical_range": (85, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Core network node CPU utilisation (AMF/MME/UPF/SMF)",
    },

    # ------------------------------------------------------------------ Service KPIs
    "call_drop_rate": {
        "healthy_range": (0, 0.5),
        "degraded_range": (0.5, 2.0),
        "critical_range": (2.0, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Radio resource control abnormal release / call drops",
    },
    "voip_mos": {
        "healthy_range": (4.0, 5.0),      # MOS 4+ = excellent
        "degraded_range": (3.0, 4.0),     # MOS 3-4 = acceptable
        "critical_range": (1.0, 3.0),     # MOS <3 = unacceptable
        "unit": "MOS",
        "higher_is_better": True,
        "description": "Estimated VoIP Mean Opinion Score (ITU-T P.800)",
    },
    "video_buffering_pct": {
        "healthy_range": (0, 1),
        "degraded_range": (1, 5),
        "critical_range": (5, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Video stall / rebuffering ratio",
    },
    "qoe_score": {
        "healthy_range": (7, 10),         # 0-10 composite QoE
        "degraded_range": (4, 7),
        "critical_range": (0, 4),
        "unit": "score",
        "higher_is_better": True,
        "description": "Composite Quality of Experience score (weighted service KPIs)",
    },
    "sla_violation_rate": {
        "healthy_range": (0, 1),
        "degraded_range": (1, 5),
        "critical_range": (5, 100),
        "unit": "%",
        "higher_is_better": False,
        "description": "Percentage of time SLA commitments are breached",
    },
}


def get_kpi_state(kpi_name: str, value: float) -> str:
    """
    Returns 'healthy', 'degraded', or 'critical' for a given KPI value.
    Falls back to 'unknown' if the KPI is not in the thresholds dictionary.
    """
    if kpi_name not in KPI_THRESHOLDS:
        return "unknown"

    thresh = KPI_THRESHOLDS[kpi_name]
    hib = thresh["higher_is_better"]

    lo_h, hi_h = thresh["healthy_range"]
    lo_c, hi_c = thresh["critical_range"]

    if lo_h <= value <= hi_h:
        return "healthy"
    elif lo_c <= value <= hi_c:
        return "critical"
    else:
        return "degraded"


def normalize_kpi(kpi_name: str, value: float) -> float:
    """
    Normalise a KPI to [0, 1] where 1.0 = worst (maximum fault contribution).
    Used by the weighted health scoring engine.
    """
    if kpi_name not in KPI_THRESHOLDS:
        return 0.0

    thresh = KPI_THRESHOLDS[kpi_name]
    hib = thresh["higher_is_better"]
    lo_c, hi_c = thresh["critical_range"]
    lo_h, hi_h = thresh["healthy_range"]

    if hib:
        # Higher is better → worst is lowest value (critical low)
        full_range = hi_h - lo_c
        if full_range == 0:
            return 0.0
        normalised = (hi_h - value) / full_range
    else:
        # Lower is better → worst is highest value (critical high)
        full_range = hi_c - lo_h
        if full_range == 0:
            return 0.0
        normalised = (value - lo_h) / full_range

    return float(max(0.0, min(1.0, normalised)))


# Convenience list of all feature KPI names used in the ML pipeline
ML_FEATURE_KPIS = [
    "rsrp_dbm", "rsrq_db", "sinr_db", "cqi",
    "prb_utilization_pct", "throughput_dl_mbps", "throughput_ul_mbps",
    "spectral_efficiency_bps_hz", "handover_success_rate", "radio_retransmission_rate",
    "latency_ms", "packet_loss_pct", "jitter_ms",
    "session_setup_delay_ms", "bearer_failure_rate",
    "signaling_load_msgs_s", "core_cpu_utilization_pct",
    "call_drop_rate", "voip_mos", "video_buffering_pct",
    "qoe_score", "sla_violation_rate",
]
