"""
AI-RAN Fault Detection & Auto-Remediation — Streamlit Dashboard.

Sections:
  [0] Sidebar — controls & configuration
  [1] Network State Panel (per-cell health cards)
  [2] KPI Monitoring (time-series per cell + KPI)
  [3] AI Anomaly Detection (scores, markers, confidence)
  [4] Root Cause Analysis
  [5] Auto-Remediation Panel
  [6] Network Topology Visualisation
  [7] Explainable AI (feature importance, SHAP, KPI contribution)
  [8] Predictive Analytics Alerts
  [9] Digital Twin Snapshots
  [10] Raw Data & Export

Run:
    cd ai_ran_fault_detection
    streamlit run dashboard/app.py
"""

import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import time
import json
import threading
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

from utils.config import DASHBOARD_CONFIG, CELL_CONFIG, SIMULATION_CONFIG
from dashboard.charts import (
    kpi_timeseries, anomaly_score_chart, feature_importance_chart,
    kpi_contribution_waterfall, network_state_gauge, root_cause_chart,
    remediation_timeline, shap_waterfall, cell_state_metrics,
    traffic_heatmap, multi_kpi_overview, state_color,
)
from dashboard.topology_view import RanTopologyGraph

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-RAN NOC Platform",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# World-class CSS — Deep Space NOC Design System
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ═══════════════════════════════════════════════════════════
   ROOT VARIABLES & BASE
═══════════════════════════════════════════════════════════ */
:root {
    --bg-space:       #070B14;
    --bg-card:        rgba(255, 255, 255, 0.035);
    --bg-card-hover:  rgba(255, 255, 255, 0.06);
    --border-glass:   rgba(255, 255, 255, 0.08);
    --accent-cyan:    #00D4FF;
    --accent-purple:  #7B2FFF;
    --accent-blue:    #2979FF;
    --neon-green:     #00FF88;
    --neon-amber:     #FF8C00;
    --neon-red:       #FF3366;
    --text-primary:   #E2E8F0;
    --text-secondary: #94A3B8;
    --text-muted:     #475569;
    --glow-cyan:      0 0 20px rgba(0, 212, 255, 0.3);
    --glow-green:     0 0 20px rgba(0, 255, 136, 0.3);
    --glow-red:       0 0 20px rgba(255, 51, 102, 0.3);
    --glow-amber:     0 0 20px rgba(255, 140, 0, 0.3);
    --radius-card:    12px;
    --radius-badge:   6px;
    --transition:     all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ═══ GLOBAL BACKGROUND ═══ */
html, body, [data-testid="stApp"] {
    background: var(--bg-space) !important;
    color: var(--text-primary) !important;
}
.main, section.main {
    background: transparent !important;
}
.block-container {
    padding: 1.5rem 2.5rem 3rem !important;
    max-width: 1600px !important;
}

/* ═══ SCROLLBAR ═══ */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: var(--accent-cyan); border-radius: 3px; }

/* ═══ HIDE STREAMLIT CHROME ═══ */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ═══ SIDEBAR ═══ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1421 0%, #070B14 100%) !important;
    border-right: 1px solid var(--border-glass) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem !important;
}

/* ═══ GLASSMORPHISM CARD ═══ */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-glass);
    border-radius: var(--radius-card);
    padding: 1.25rem 1.5rem;
    transition: var(--transition);
    position: relative;
    overflow: hidden;
}
.glass-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,212,255,0.4), transparent);
}
.glass-card:hover {
    background: var(--bg-card-hover);
    border-color: rgba(0, 212, 255, 0.2);
    transform: translateY(-1px);
}

/* ═══ CELL STATE CARDS ═══ */
.cell-card {
    background: rgba(255,255,255,0.03);
    backdrop-filter: blur(20px);
    border-radius: var(--radius-card);
    padding: 1.2rem;
    border: 1px solid var(--border-glass);
    transition: var(--transition);
    position: relative;
    overflow: hidden;
}
.cell-card:hover { transform: translateY(-2px); }
.cell-card-healthy {
    border-top: 3px solid var(--neon-green);
    box-shadow: var(--glow-green);
}
.cell-card-degraded {
    border-top: 3px solid var(--neon-amber);
    box-shadow: var(--glow-amber);
}
.cell-card-critical {
    border-top: 3px solid var(--neon-red);
    box-shadow: var(--glow-red);
}
.cell-id {
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.cell-state-label {
    font-size: 1.3rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.cell-meta {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.5rem;
}
.cell-score-bar {
    height: 4px;
    border-radius: 2px;
    margin-top: 0.75rem;
    background: rgba(255,255,255,0.1);
    overflow: hidden;
}
.cell-score-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.5s ease;
}

/* ═══ METRIC CARD ═══ */
.metric-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border-glass);
    border-radius: var(--radius-card);
    padding: 1rem 1.25rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple));
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: var(--accent-cyan);
    letter-spacing: -0.03em;
    line-height: 1;
}
.metric-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.35rem;
}
.metric-delta {
    font-size: 0.8rem;
    margin-top: 0.2rem;
}

/* ═══ SECTION HEADER ═══ */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 2rem 0 1.25rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border-glass);
    position: relative;
}
.section-header::after {
    content: '';
    position: absolute;
    bottom: -1px; left: 0;
    width: 80px; height: 2px;
    background: linear-gradient(90deg, var(--accent-cyan), transparent);
}
.section-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(123,47,255,0.15));
    border: 1px solid rgba(0,212,255,0.3);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
}
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.01em;
}
.section-subtitle {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.1rem;
}

/* ═══ NOC HEADER BANNER ═══ */
.noc-header {
    background: linear-gradient(135deg,
        rgba(0,212,255,0.08) 0%,
        rgba(123,47,255,0.08) 50%,
        rgba(41,121,255,0.08) 100%);
    border: 1px solid rgba(0,212,255,0.15);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.noc-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple), var(--accent-blue));
}
.noc-title {
    font-size: 1.6rem;
    font-weight: 900;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #00D4FF 0%, #7B2FFF 60%, #2979FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.2;
}
.noc-subtitle {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
    letter-spacing: 0.04em;
}
.noc-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-right: 6px;
    margin-top: 8px;
}
.badge-cyan  { background: rgba(0,212,255,0.15); color: #00D4FF; border: 1px solid rgba(0,212,255,0.3); }
.badge-purple{ background: rgba(123,47,255,0.15); color: #A370FF; border: 1px solid rgba(123,47,255,0.3); }
.badge-blue  { background: rgba(41,121,255,0.15); color: #82B1FF; border: 1px solid rgba(41,121,255,0.3); }

/* ═══ STATUS DOT ANIMATION ═══ */
.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.dot-live {
    background: var(--neon-green);
    box-shadow: 0 0 6px var(--neon-green);
    animation: pulse-green 1.5s infinite;
}
.dot-idle { background: var(--text-muted); }
@keyframes pulse-green {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px var(--neon-green); }
    50% { opacity: 0.5; box-shadow: 0 0 14px var(--neon-green); }
}

/* ═══ ALERT CARD ═══ */
.alert-card {
    background: rgba(255,255,255,0.03);
    border-radius: 8px;
    padding: 0.65rem 1rem;
    margin: 5px 0;
    border-left: 3px solid;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.83rem;
    transition: var(--transition);
}
.alert-card:hover { background: rgba(255,255,255,0.06); }
.alert-critical { border-color: var(--neon-red); }
.alert-degraded { border-color: var(--neon-amber); }
.alert-code {
    font-family: 'Courier New', monospace;
    background: rgba(255,255,255,0.07);
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 0.78rem;
    color: var(--accent-cyan);
}

/* ═══ LOG BOX ═══ */
.log-box {
    background: #060A12;
    border: 1px solid var(--border-glass);
    border-radius: 8px;
    padding: 1rem;
    font-family: 'Courier New', monospace;
    font-size: 0.78em;
    max-height: 260px;
    overflow-y: auto;
    color: #64FFDA;
    letter-spacing: 0.02em;
    line-height: 1.7;
}

/* ═══ CAPABILITY TABLE ═══ */
.cap-table { width: 100%; border-collapse: collapse; }
.cap-table tr { border-bottom: 1px solid var(--border-glass); }
.cap-table tr:last-child { border-bottom: none; }
.cap-table td {
    padding: 0.65rem 0.75rem;
    font-size: 0.83rem;
    color: var(--text-secondary);
}
.cap-table td:first-child {
    color: var(--accent-cyan);
    font-weight: 600;
    white-space: nowrap;
    width: 200px;
}

/* ═══ STREAMLIT OVERRIDES ═══ */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: var(--radius-card) !important;
    padding: 0.85rem 1rem !important;
}
div[data-testid="metric-container"] label {
    color: var(--text-muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--accent-cyan) !important;
    font-weight: 800 !important;
    font-size: 1.6rem !important;
}
[data-testid="stTabs"] [data-testid="stTab"] {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 6px 6px 0 0 !important;
    color: var(--text-secondary) !important;
    font-size: 0.83rem !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: rgba(0,212,255,0.1) !important;
    color: var(--accent-cyan) !important;
    border-bottom: 2px solid var(--accent-cyan) !important;
}
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    transition: var(--transition) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0077CC, #2979FF) !important;
    border: none !important;
    color: #FFFFFF !important;
    text-shadow: 0 1px 3px rgba(0,0,0,0.4);
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(0,212,255,0.4) !important;
}
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border-glass) !important;
    color: var(--text-secondary) !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-glass) !important;
    border-radius: 8px !important;
}
.stSlider [data-testid="stWidgetLabel"] { color: var(--text-secondary) !important; }
div[data-baseweb="select"] {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 8px !important;
}
.stAlert {
    border-radius: 10px !important;
    border: 1px solid var(--border-glass) !important;
    background: rgba(255,255,255,0.03) !important;
}
h1, h2, h3 { color: var(--text-primary) !important; }
p, span, li { color: var(--text-secondary); }
hr { border-color: var(--border-glass) !important; }

/* ═══ SIDEBAR STYLES ═══ */
.sb-logo {
    text-align: center;
    padding: 1rem 0 1.5rem;
}
.sb-logo-text {
    font-size: 1.3rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00D4FF, #7B2FFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
}
.sb-logo-sub {
    font-size: 0.68rem;
    color: var(--text-muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 2px;
}
.sb-section-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 0.75rem 0 0.35rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "controller" not in st.session_state:
    st.session_state["controller"] = None
if "trained" not in st.session_state:
    st.session_state["trained"] = False
if "streaming" not in st.session_state:
    st.session_state["streaming"] = False
if "batch_done" not in st.session_state:
    st.session_state["batch_done"] = False
if "selected_cell" not in st.session_state:
    st.session_state["selected_cell"] = CELL_CONFIG["cell_ids"][0]
if "selected_kpi" not in st.session_state:
    st.session_state["selected_kpi"] = "prb_utilization_pct"
if "anomaly_sensitivity" not in st.session_state:
    st.session_state["anomaly_sensitivity"] = 0.5
if "show_rolling" not in st.session_state:
    st.session_state["show_rolling"] = True


# ---------------------------------------------------------------------------
# Cached controller
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_controller(sim_hours: int, speed: int):
    from engine.closed_loop_controller import ClosedLoopController
    ctrl = ClosedLoopController(simulation_duration_hours=sim_hours, stream_speed_multiplier=speed)
    return ctrl


# ---------------------------------------------------------------------------
# Helper: custom metric card HTML
# ---------------------------------------------------------------------------
def metric_card(label: str, value: str, color: str = "#00D4FF", delta: str = "") -> str:
    delta_html = f'<div class="metric-delta" style="color:{color};">{delta}</div>' if delta else ""
    return f"""
    <div class="metric-card">
        <div class="metric-value" style="color:{color};">{value}</div>
        <div class="metric-label">{label}</div>
        {delta_html}
    </div>"""


def section_header(icon: str, title: str, subtitle: str = "") -> None:
    sub = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
    <div class="section-header">
        <div class="section-icon">{icon}</div>
        <div>
            <div class="section-title">{title}</div>
            {sub}
        </div>
    </div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    # Logo block
    st.markdown("""
    <div class="sb-logo">
        <div class="sb-logo-text">📡 AI-RAN</div>
        <div class="sb-logo-sub">NOC Platform v1.0</div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sb-section-label">Simulation</div>', unsafe_allow_html=True)
    sim_hours = st.slider("Duration (hours)", 1, 48, 6, key="sim_hours")
    stream_speed = st.selectbox("Stream Speed ×", [10, 30, 60, 120, 300], index=2)

    st.markdown('<div class="sb-section-label">AI Controls</div>', unsafe_allow_html=True)
    sensitivity = st.slider("Anomaly Sensitivity", 0.1, 0.9, 0.5, 0.05, key="sensitivity")
    show_rolling = st.checkbox("Show Rolling Average", value=True, key="chk_rolling")
    model_choice = st.selectbox("Primary AI Model",
        ["Isolation Forest + RF (Ensemble)", "Isolation Forest only"])

    st.markdown('<div class="sb-section-label">Cell & KPI Filter</div>', unsafe_allow_html=True)
    cell_ids = CELL_CONFIG["cell_ids"]
    selected_cell = st.selectbox("Select Cell", cell_ids, key="sel_cell")
    kpi_options = [
        "prb_utilization_pct", "throughput_dl_mbps", "latency_ms",
        "packet_loss_pct", "sinr_db", "rsrp_dbm", "rsrq_db",
        "call_drop_rate", "voip_mos", "qoe_score", "handover_success_rate",
        "core_cpu_utilization_pct", "signaling_load_msgs_s",
    ]
    selected_kpi = st.selectbox("Select KPI", kpi_options, key="sel_kpi")

    st.markdown('<div class="sb-section-label">Pipeline</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    run_batch        = col_a.button("▶ Train", use_container_width=True, type="primary")
    stop_btn         = col_b.button("⏹ Stop", use_container_width=True)
    start_stream_btn = st.button("📡 Start Live Stream", use_container_width=True)
    export_btn       = st.button("💾 Export Logs", use_container_width=True)

    st.divider()
    is_live = st.session_state.get("streaming", False)
    dot = '<span class="status-dot dot-live"></span>' if is_live else '<span class="status-dot dot-idle"></span>'
    status_txt = "LIVE STREAMING" if is_live else "IDLE"
    st.markdown(
        f'<div style="font-size:0.72rem;color:var(--text-muted);text-align:center;">'
        f'{dot}<span style="color:{"#00FF88" if is_live else "#475569"}">{status_txt}</span></div>',
        unsafe_allow_html=True)
    st.markdown(
        f'<div style="font-size:0.68rem;color:var(--text-muted);text-align:center;margin-top:6px;">'
        f'3GPP TS 28.541 · O-RAN WG2 · ETSI ZSM</div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Controller bootstrap
# ---------------------------------------------------------------------------
controller = get_controller(sim_hours, stream_speed)
st.session_state["controller"] = controller

if run_batch:
    with st.spinner("🧠 Training AI models & running batch pipeline…"):
        summary = controller.train_and_run()
    st.session_state["trained"] = True
    st.session_state["batch_done"] = True
    st.success(
        f"✅ Pipeline complete — "
        f"Faults: **{summary.get('total_fault_events', 0)}** | "
        f"Remediations: **{summary.get('total_remediation_actions', 0)}** | "
        f"Alerts: **{summary.get('predictive_alerts', 0)}**"
    )

# Sync session state with actual controller training status (handles page refreshes)
if controller._is_trained:
    st.session_state["trained"] = True

if start_stream_btn:
    if not controller._is_trained:
        st.sidebar.error("⚠️ Run **▶ Train** first before starting the live stream.")
    elif controller.is_streaming():
        st.sidebar.info("📡 Stream is already running.")
    else:
        try:
            controller.start_stream()
            st.session_state["streaming"] = True
            st.toast("📡 Live streaming started!", icon="📡")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Stream error: {exc}")

if stop_btn and controller.is_streaming():
    controller.stop_stream()
    st.session_state["streaming"] = False
    st.toast("⏹ Stream stopped.", icon="⏹")
    st.rerun()

if export_btn and st.session_state["trained"]:
    fault_log_exp = controller.fd_engine.get_fault_log()
    rem_log_exp   = controller.rem_engine.get_history()
    if not fault_log_exp.empty:
        st.sidebar.download_button(
            "📥 Fault Log CSV", fault_log_exp.to_csv(index=False),
            "fault_log.csv", "text/csv")
    if not rem_log_exp.empty:
        st.sidebar.download_button(
            "📥 Remediation Log CSV", rem_log_exp.to_csv(index=False),
            "remediation_log.csv", "text/csv")


# ---------------------------------------------------------------------------
# HEADER BANNER
# ---------------------------------------------------------------------------
is_streaming_now = controller.is_streaming()
live_badge = (
    '<span class="status-dot dot-live"></span>'
    '<span style="font-size:0.75rem;color:#00FF88;font-weight:700;">LIVE</span>'
    if is_streaming_now else
    '<span class="status-dot dot-idle"></span>'
    '<span style="font-size:0.75rem;color:#475569;">OFFLINE</span>'
)
now_str = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

ds = controller.dashboard_state
fault_count = len(ds.get("fault_log", []))
rem_count   = len(ds.get("remediation_log", []))
alert_count = len(ds.get("predictive_alerts", []))

st.markdown(f"""
<div class="noc-header">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1rem;">
        <div>
            <h1 class="noc-title">AI-Driven Network Fault Detection<br>&amp; Auto-Remediation</h1>
            <div class="noc-subtitle">
                Telecom AI Operations Platform &nbsp;·&nbsp; Real-time KPI monitoring → AI fault detection → Autonomous self-healing
            </div>
            <div style="margin-top:0.6rem;">
                <span class="noc-badge badge-cyan">3GPP TS 28.541</span>
                <span class="noc-badge badge-purple">O-RAN WG2</span>
                <span class="noc-badge badge-blue">ETSI ZSM</span>
                <span class="noc-badge badge-cyan">ITU-T M.3100</span>
            </div>
        </div>
        <div style="text-align:right;min-width:180px;">
            <div style="font-size:0.68rem;color:var(--text-muted);letter-spacing:0.1em;text-transform:uppercase;">System Status</div>
            <div style="margin:4px 0;">{live_badge}</div>
            <div style="font-family:monospace;font-size:0.78rem;color:var(--text-muted);">{now_str}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Top-level KPI strip
hdr_cols = st.columns(5)
with hdr_cols[0]:
    st.metric("Simulation", f"{sim_hours}h")
with hdr_cols[1]:
    st.metric("Active Cells", len(cell_ids))
with hdr_cols[2]:
    st.metric("Faults Detected", fault_count)
with hdr_cols[3]:
    st.metric("Auto-Remediations", rem_count)
with hdr_cols[4]:
    st.metric("Predictive Alerts", alert_count)


# ---------------------------------------------------------------------------
# GUARD — nothing to show before training
# ---------------------------------------------------------------------------
if not st.session_state["trained"]:
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:2.5rem;margin-bottom:0.5rem;">🚀</div>
            <div style="font-size:1.1rem;font-weight:700;color:var(--text-primary);margin-bottom:0.5rem;">
                Ready to Launch
            </div>
            <div style="font-size:0.85rem;color:var(--text-secondary);line-height:1.6;">
                Click <strong style="color:var(--accent-cyan);">▶ Train</strong> in the sidebar to generate
                synthetic telecom data, train AI models, and run the full closed-loop pipeline.
                The platform will simulate 5-cell heterogeneous RAN with cascading faults and
                autonomous remediation.
            </div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:0.72rem;color:var(--accent-cyan);font-weight:700;letter-spacing:0.1em;
                        text-transform:uppercase;margin-bottom:0.75rem;">Platform Capabilities</div>
            <table class="cap-table">
                <tr><td>Data Generation</td><td>22 KPIs · 5 cells · cascading faults · diurnal patterns</td></tr>
                <tr><td>Anomaly Detection</td><td>Isolation Forest + Random Forest ensemble</td></tr>
                <tr><td>Root Cause Analysis</td><td>Rule-based + ML classifier (13 fault categories)</td></tr>
                <tr><td>Severity Engine</td><td>Composite scoring — service + KPI + neighbor impact</td></tr>
                <tr><td>Auto-Remediation</td><td>UCB1 bandit + 10 corrective actions</td></tr>
                <tr><td>Explainable AI</td><td>SHAP · Feature Importance · KPI Contribution</td></tr>
                <tr><td>Predictive Analytics</td><td>Rolling + ARIMA early-warning alerts</td></tr>
                <tr><td>Digital Twin</td><td>Live cell state mirror for what-if analysis</td></tr>
            </table>
        </div>""", unsafe_allow_html=True)
    st.stop()


# ---------------------------------------------------------------------------
# SECTION 1 — NETWORK STATE PANEL
# ---------------------------------------------------------------------------
section_header("🌐", "Network State Panel", "Per-cell health scores · severity · state machine")

cell_states = ds.get("cell_states", {})
metrics = cell_state_metrics(cell_states)

if metrics:
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        state   = m["state"]
        color   = m["color"]
        severity = m.get("severity", "Minor")
        score    = m.get("score", 0.0)
        vendor   = next(
            (CELL_CONFIG["vendor_map"].get(m["cell_id"], ""), ), ""
        )[0] if isinstance(CELL_CONFIG["vendor_map"].get(m["cell_id"]), list) else \
            CELL_CONFIG["vendor_map"].get(m["cell_id"], "")

        card_class = (
            "cell-card-healthy" if state == "Healthy"
            else "cell-card-degraded" if state == "Degraded"
            else "cell-card-critical"
        )
        icon = "●" if state == "Healthy" else "◆" if state == "Degraded" else "▲"
        score_pct = int(min(score * 100, 100))

        with col:
            st.markdown(f"""
            <div class="cell-card {card_class}">
                <div class="cell-id">{m['cell_id']}</div>
                <div class="cell-state-label" style="color:{color};">{icon} {state}</div>
                <div class="cell-meta">
                    Severity: <span style="color:{color};font-weight:600;">{severity}</span>
                    &nbsp;·&nbsp; Score: <span style="font-family:monospace;">{score:.3f}</span>
                </div>
                {f'<div class="cell-meta">Vendor: {vendor}</div>' if vendor else ''}
                <div class="cell-score-bar">
                    <div class="cell-score-fill" style="width:{score_pct}%;background:{color};
                         box-shadow:0 0 8px {color}44;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 6 — TOPOLOGY (high visual impact — kept near top)
# ---------------------------------------------------------------------------
section_header("🗺️", "RAN Network Topology",
               "Interactive cell graph · fault propagation · neighbor relationships")

topo = RanTopologyGraph()
fault_edges = []
fault_log = pd.DataFrame(ds.get("fault_log", []))
if not fault_log.empty and "cell_id" in fault_log.columns:
    critical = (
        fault_log[fault_log.get("network_state", pd.Series()) == "Critical"]["cell_id"]
        .unique().tolist()
    )
    for cid in critical:
        for nbr in CELL_CONFIG["neighbor_relationships"].get(cid, []):
            fault_edges.append((cid, nbr))

topo_fig = topo.render(cell_states, fault_propagation=fault_edges[:5])
st.plotly_chart(topo_fig, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 2 — KPI MONITORING
# ---------------------------------------------------------------------------
section_header("📊", "KPI Monitoring",
               f"Cell: {selected_cell} · KPI: {selected_kpi}")

kpi_hist = ds.get("kpi_history", {})
if selected_cell in kpi_hist and kpi_hist[selected_cell]:
    def _safe_kpi_df(d) -> pd.DataFrame:
        if not d:
            return pd.DataFrame()
        if isinstance(d, list):
            return pd.DataFrame(d)
        # dict-of-lists: align to shortest column
        min_len = min(len(v) for v in d.values())
        return pd.DataFrame({k: v[:min_len] for k, v in d.items()})

    cell_df = _safe_kpi_df(kpi_hist[selected_cell])

    if "timestamp" in cell_df.columns:
        cell_df["timestamp"] = pd.to_datetime(cell_df["timestamp"], errors="coerce")
        cell_df = cell_df.set_index("timestamp")
    elif "index" in cell_df.columns:
        cell_df = cell_df.set_index("index")

    tab1, tab2, tab3 = st.tabs(
        ["📈 Single KPI Detail", "📉 Multi-KPI Grid", "🌡️ PRB Heatmap"]
    )

    with tab1:
        if selected_kpi in cell_df.columns:
            health_score = cell_states.get(selected_cell, {}).get("rolling_score", 0.0)
            net_state    = cell_states.get(selected_cell, {}).get("state", "Healthy")
            g_col, c_col = st.columns([1, 3])
            with g_col:
                gauge_fig = network_state_gauge(health_score, net_state)
                st.plotly_chart(gauge_fig, use_container_width=True)
            with c_col:
                fig_ts = kpi_timeseries(cell_df, selected_kpi, selected_cell,
                                        show_rolling=show_rolling)
                st.plotly_chart(fig_ts, use_container_width=True)
        else:
            st.warning(f"KPI '{selected_kpi}' not found in history for {selected_cell}.")

    with tab2:
        display_kpis = [k for k in kpi_options if k in cell_df.columns][:8]
        if display_kpis:
            fig_grid = multi_kpi_overview(cell_df, display_kpis, selected_cell)
            st.plotly_chart(fig_grid, use_container_width=True)

    with tab3:
        hm_fig = traffic_heatmap(
            {cid: _safe_kpi_df(kpi_hist[cid]) for cid in kpi_hist if kpi_hist[cid]}
        )
        st.plotly_chart(hm_fig, use_container_width=True)
else:
    st.markdown("""
    <div class="glass-card" style="text-align:center;padding:2rem;">
        <div style="font-size:2rem;margin-bottom:0.5rem;">📡</div>
        <div style="color:var(--text-muted);font-size:0.88rem;">
            No KPI history available yet. Run the pipeline first.
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 3 — AI ANOMALY DETECTION
# ---------------------------------------------------------------------------
section_header("🤖", "AI Anomaly Detection",
               "Ensemble scoring · Isolation Forest + Random Forest · concept drift")

if controller.predictions_df is not None and not controller.predictions_df.empty:
    pred_df = controller.predictions_df

    if "cell_id" in pred_df.columns:
        cell_pred = pred_df[pred_df["cell_id"] == selected_cell]
    else:
        cell_pred = pred_df

    if not cell_pred.empty:
        n_healthy = int((cell_pred["pred_anomaly"] == 0).sum())
        n_anomaly = int((cell_pred["pred_anomaly"] == 1).sum())
        total     = n_healthy + n_anomaly
        anom_rate = n_anomaly / total * 100 if total > 0 else 0

        # Stats row
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Total Anomalies", n_anomaly)
        sc2.metric("Anomaly Rate", f"{anom_rate:.1f}%")
        sc3.metric("Mean Score", f"{cell_pred['anomaly_score'].mean():.3f}")
        sc4.metric("Peak Score", f"{cell_pred['anomaly_score'].max():.3f}")

        st.markdown("<br>", unsafe_allow_html=True)

        a_col1, a_col2 = st.columns(2)
        with a_col1:
            anom_fig = anomaly_score_chart(cell_pred, selected_cell)
            st.plotly_chart(anom_fig, use_container_width=True)
        with a_col2:
            pie_fig = go.Figure(go.Pie(
                labels=["Normal", "Anomaly"],
                values=[n_healthy, n_anomaly],
                hole=0.6,
                marker_colors=["#00FF88", "#FF3366"],
                marker=dict(line=dict(color="#070B14", width=3)),
                textfont=dict(size=12, color="#E2E8F0"),
            ))
            pie_fig.add_annotation(
                text=f"<b>{anom_rate:.0f}%</b><br><span style='font-size:10'>anomaly</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="#00D4FF"),
                align="center",
            )
            pie_fig.update_layout(
                title=dict(text=f"Anomaly Distribution — {selected_cell}",
                           font=dict(size=13, color="#94A3B8")),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=280,
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(font=dict(color="#94A3B8", size=11)),
            )
            st.plotly_chart(pie_fig, use_container_width=True)

        if "pred_fault_type" in cell_pred.columns:
            ft_counts = cell_pred["pred_fault_type"].value_counts().reset_index()
            ft_counts.columns = ["Fault Type", "Count"]
            ft_fig = go.Figure(go.Bar(
                x=ft_counts["Fault Type"],
                y=ft_counts["Count"],
                marker=dict(
                    color=ft_counts["Count"],
                    colorscale=[[0, "#2979FF"], [0.5, "#7B2FFF"], [1, "#00D4FF"]],
                    line=dict(color="rgba(0,0,0,0)", width=0),
                ),
                text=ft_counts["Count"],
                textposition="outside",
                textfont=dict(color="#94A3B8", size=10),
            ))
            ft_fig.update_layout(
                title=dict(text="Predicted Fault Type Distribution",
                           font=dict(size=13, color="#94A3B8")),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=250,
                margin=dict(l=30, r=10, t=40, b=65),
                xaxis=dict(tickangle=-25, tickfont=dict(size=10, color="#64748B")),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            )
            st.plotly_chart(ft_fig, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 4 — ROOT CAUSE ANALYSIS
# ---------------------------------------------------------------------------
section_header("🔍", "Root Cause Analysis",
               "Rule-based + ML RCA · 13 fault categories · 3GPP evidence")

if fault_log is not None and not fault_log.empty:
    cell_faults = (
        fault_log[fault_log["cell_id"] == selected_cell]
        if "cell_id" in fault_log.columns else fault_log
    )

    if not cell_faults.empty:
        rc1, rc2 = st.columns([2, 1])
        with rc1:
            st.markdown(
                f'<div style="font-size:0.82rem;color:var(--text-muted);margin-bottom:0.5rem;">'
                f'<span style="color:var(--accent-cyan);font-weight:700;">'
                f'{len(cell_faults)}</span> fault events detected on '
                f'<code style="color:var(--accent-cyan);">{selected_cell}</code></div>',
                unsafe_allow_html=True)
            show_cols = [c for c in ["timestamp","network_state","severity",
                                      "fault_type","anomaly_score","impacted_kpis"]
                         if c in cell_faults.columns]
            st.dataframe(cell_faults[show_cols].tail(10),
                         use_container_width=True, height=230)
        with rc2:
            sev_counts = cell_faults["severity"].value_counts() if "severity" in cell_faults.columns else pd.Series()
            if not sev_counts.empty:
                sev_colors = {"Critical": "#FF3366", "Major": "#FF8C00", "Minor": "#00D4FF"}
                sev_fig = go.Figure(go.Bar(
                    x=sev_counts.index.tolist(),
                    y=sev_counts.values.tolist(),
                    marker_color=[sev_colors.get(s, "#94A3B8") for s in sev_counts.index],
                    marker=dict(line=dict(color="rgba(0,0,0,0)", width=0)),
                ))
                sev_fig.update_layout(
                    title=dict(text="Fault Severity Mix",
                               font=dict(size=12, color="#94A3B8")),
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=220,
                    margin=dict(l=10, r=10, t=35, b=30),
                    xaxis=dict(tickfont=dict(size=10)),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                )
                st.plotly_chart(sev_fig, use_container_width=True)

        # Live RCA for latest fault
        latest = cell_faults.iloc[-1]
        kpi_snap = (
            kpi_hist.get(selected_cell, [{}])[-1]
            if kpi_hist.get(selected_cell) else {}
        )
        if kpi_snap and controller.rca:
            causes = controller.rca.analyze(
                selected_cell, kpi_snap,
                anomaly_score=float(latest.get("anomaly_score", 0.5))
            )
            if causes:
                rca_fig = root_cause_chart(causes)
                st.plotly_chart(rca_fig, use_container_width=True)

                with st.expander(
                    f"📋 Top Evidence — {causes[0]['cause'].replace('_',' ').title()}"
                ):
                    top = causes[0]
                    ecol1, ecol2 = st.columns(2)
                    ecol1.markdown(
                        f"**Description:** {top['description']}  \n"
                        f"**3GPP Reference:** `{top.get('3gpp_ref','N/A')}`  \n"
                        f"**Confidence:** `{top['confidence']:.1%}`"
                    )
                    ecol2.markdown("**KPI Evidence:**")
                    for ev in top.get("evidence", []):
                        col = "#FF3366" if "TRIGGERED" in ev else "#00FF88"
                        ecol2.markdown(
                            f'<span style="color:{col};font-size:0.8rem;font-family:monospace;">'
                            f'{ev}</span>', unsafe_allow_html=True)
    else:
        st.info(f"No fault events recorded for {selected_cell} yet.")
else:
    st.info("Run the pipeline to populate fault log.")

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 5 — AUTO-REMEDIATION PANEL
# ---------------------------------------------------------------------------
section_header("🔧", "Auto-Remediation Engine",
               "UCB1 multi-armed bandit · 10 corrective actions · online effectiveness learning")

rem_df = controller.rem_engine.get_history()
if not rem_df.empty:
    suc  = int((rem_df["status"] == "Success").sum())
    fail = int((rem_df["status"] == "Failed").sum())
    part = int((rem_df["status"] == "Partial").sum())
    pend = int(rem_df["status"].isin(["Pending", "Applied"]).sum())
    total_rem = len(rem_df)
    suc_rate = suc / total_rem * 100 if total_rem > 0 else 0

    rm1, rm2, rm3, rm4, rm5 = st.columns(5)
    rm1.metric("Total Actions", total_rem)
    rm2.metric("✅ Success", suc)
    rm3.metric("⚠️ Partial", part)
    rm4.metric("❌ Failed", fail)
    rm5.metric("Success Rate", f"{suc_rate:.0f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    r_col1, r_col2 = st.columns([3, 1])
    with r_col1:
        rem_fig = remediation_timeline(rem_df)
        st.plotly_chart(rem_fig, use_container_width=True)
    with r_col2:
        # Action mix donut
        action_counts = rem_df["action_name"].value_counts().head(6) if "action_name" in rem_df.columns else pd.Series()
        if not action_counts.empty:
            act_fig = go.Figure(go.Pie(
                labels=action_counts.index.tolist(),
                values=action_counts.values.tolist(),
                hole=0.55,
                marker=dict(
                    colors=["#00D4FF","#7B2FFF","#2979FF","#00FF88","#FF8C00","#FF3366"],
                    line=dict(color="#070B14", width=2),
                ),
                textfont=dict(size=9),
            ))
            act_fig.update_layout(
                title=dict(text="Action Mix", font=dict(size=12, color="#94A3B8")),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=250,
                margin=dict(l=0, r=0, t=35, b=0),
                legend=dict(font=dict(size=9, color="#64748B")),
                showlegend=True,
            )
            st.plotly_chart(act_fig, use_container_width=True)

    eff = controller.rem_engine.get_effectiveness_summary()
    if not eff.empty:
        with st.expander("📊 Action Effectiveness Summary", expanded=True):
            fmt = {}
            if "avg_improvement" in eff.columns:
                fmt["avg_improvement"] = "{:.4f}"
            if "success_rate" in eff.columns:
                fmt["success_rate"] = "{:.1%}"
            st.dataframe(eff.style.format(fmt), use_container_width=True, height=200)

    with st.expander("📜 Full Remediation Log"):
        st.dataframe(rem_df, use_container_width=True, height=260)
else:
    st.markdown("""
    <div class="glass-card" style="text-align:center;padding:1.5rem;">
        <div style="color:var(--text-muted);font-size:0.88rem;">
            No remediation actions triggered yet. Run the pipeline first.
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 7 — EXPLAINABLE AI
# ---------------------------------------------------------------------------
section_header("🧠", "Explainable AI (XAI)",
               "Feature importance · SHAP TreeExplainer · KPI z-score contribution · operator narrative")

xai_data = ds.get("xai_explanations", {}).get(selected_cell)

fi_tab, shap_tab, contrib_tab, narr_tab = st.tabs([
    "🏆 Feature Importance", "🔮 SHAP Values", "📉 KPI Contribution", "📝 Narrative"
])

with fi_tab:
    if xai_data and "feature_importance" in xai_data:
        fi_df = xai_data["feature_importance"]
        if isinstance(fi_df, pd.DataFrame) and not fi_df.empty:
            fi_dict = dict(zip(fi_df["feature"], fi_df["importance"]))
            fi_fig = feature_importance_chart(fi_dict, "Global Feature Importance")
            st.plotly_chart(fi_fig, use_container_width=True)
            st.dataframe(fi_df.head(10)[["rank", "feature", "importance", "unit"]],
                         use_container_width=True)
    else:
        if controller.detector._rf_trained and controller.detector._feature_names:
            from models.explainability import FeatureImportanceExplainer
            fi_exp = FeatureImportanceExplainer(
                controller.detector.rf_classifier,
                controller.detector._feature_names)
            fi_df = fi_exp.compute()
            fi_dict = dict(zip(fi_df["feature"].head(15), fi_df["importance"].head(15)))
            fi_fig = feature_importance_chart(fi_dict, "Global Feature Importance (RF Model)")
            st.plotly_chart(fi_fig, use_container_width=True)
            st.dataframe(fi_df.head(10)[["rank", "feature", "importance", "unit"]],
                         use_container_width=True)

with shap_tab:
    if xai_data and xai_data.get("shap_values") is not None:
        shap_df = xai_data["shap_values"]
        if isinstance(shap_df, pd.DataFrame) and not shap_df.empty:
            shap_fig = shap_waterfall(shap_df)
            st.plotly_chart(shap_fig, use_container_width=True)
        else:
            st.info("SHAP not available. Install `shap` for local explanations.")
    else:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:0.85rem;color:var(--text-muted);">
                SHAP values are available after streaming starts.<br>
                Install with: <code style="color:var(--accent-cyan);">pip install shap</code>
            </div>
        </div>""", unsafe_allow_html=True)

with contrib_tab:
    if xai_data and "kpi_contributions" in xai_data:
        contrib_df = xai_data["kpi_contributions"]
        if isinstance(contrib_df, pd.DataFrame) and not contrib_df.empty:
            c_fig = kpi_contribution_waterfall(contrib_df)
            st.plotly_chart(c_fig, use_container_width=True)
            show_cc = [c for c in ["rank","feature","value","healthy_mean",
                                    "z_score","contribution_norm"] if c in contrib_df.columns]
            st.dataframe(contrib_df[show_cc].head(10), use_container_width=True)
    else:
        kpi_snap = (
            kpi_hist.get(selected_cell, [{}])[-1]
            if kpi_hist.get(selected_cell) else {}
        )
        if kpi_snap and controller.combined_df is not None:
            from models.explainability import KPIContributionAnalyzer
            kpi_analyzer = KPIContributionAnalyzer.from_dataframe(controller.combined_df)
            contrib_df = kpi_analyzer.explain(kpi_snap)
            if not contrib_df.empty:
                c_fig = kpi_contribution_waterfall(contrib_df)
                st.plotly_chart(c_fig, use_container_width=True)

with narr_tab:
    if xai_data and "narrative" in xai_data:
        st.markdown(
            f'<div class="log-box">{xai_data["narrative"]}</div>',
            unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="glass-card">
            <div style="font-size:0.85rem;color:var(--text-muted);">
                Operator narrative explanations appear here when faults are detected in stream mode.
            </div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 8 — PREDICTIVE ANALYTICS
# ---------------------------------------------------------------------------
section_header("📈", "Predictive Analytics & Early Warnings",
               "Rolling-window + ARIMA forecasting · outage probability · pre-emptive alerts")

pred_alerts = ds.get("predictive_alerts", [])
if pred_alerts:
    alert_df = pd.DataFrame(pred_alerts)
    crit_alerts = alert_df[alert_df["severity"] == "critical"]
    deg_alerts  = alert_df[alert_df["severity"] == "degraded"]

    pa1, pa2, pa3 = st.columns(3)
    pa1.metric("Total Alerts", len(alert_df))
    pa2.metric("🔴 Critical", len(crit_alerts))
    pa3.metric("🟡 Degraded", len(deg_alerts))

    st.markdown("<br>", unsafe_allow_html=True)

    for _, row in alert_df.head(12).iterrows():
        is_crit = row["severity"] == "critical"
        border  = "#FF3366" if is_crit else "#FF8C00"
        icon    = "🔴" if is_crit else "🟡"
        st.markdown(f"""
        <div class="alert-card {'alert-critical' if is_crit else 'alert-degraded'}">
            <span>{icon}</span>
            <span style="color:var(--text-primary);font-weight:600;">{row.get('cell_id','?')}</span>
            <span style="color:var(--text-muted);">→</span>
            <span class="alert-code">{row.get('kpi','?')}</span>
            <span style="color:var(--text-muted);">forecast:</span>
            <span style="color:{border};font-weight:600;">{row.get('forecast_value',0):.2f}</span>
            <span style="color:var(--text-muted);">in {row.get('steps_ahead','?')} steps</span>
            <span style="margin-left:auto;color:{border};font-size:0.75rem;font-weight:700;
                         background:rgba(255,255,255,0.05);padding:1px 8px;border-radius:4px;">
                {row['severity'].upper()}</span>
        </div>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="glass-card" style="text-align:center;padding:1.5rem;">
        <div style="font-size:0.88rem;color:var(--text-muted);">
            No predictive alerts generated yet.
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 9 — DIGITAL TWIN
# ---------------------------------------------------------------------------
section_header("🔭", "Digital Twin Snapshots",
               "Live cell state mirror · TX power · antenna tilt · active fault tracking")

twin_data = ds.get("twin_snapshots", [])
if twin_data:
    twin_df = pd.DataFrame(twin_data)
    st.dataframe(twin_df, use_container_width=True, height=200)
    st.markdown(
        '<div style="font-size:0.75rem;color:var(--text-muted);margin-top:0.35rem;">'
        'Live cell state mirrored in the digital twin for what-if analysis.</div>',
        unsafe_allow_html=True)
else:
    try:
        twin_snaps = controller.simulator.get_twin_snapshot()
        if twin_snaps:
            st.dataframe(pd.DataFrame(twin_snaps), use_container_width=True, height=200)
    except Exception:
        st.markdown("""
        <div class="glass-card" style="text-align:center;padding:1.5rem;">
            <div style="font-size:0.88rem;color:var(--text-muted);">
                Digital twin snapshots will appear after pipeline execution.
            </div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 10 — FAULT LOG & EXPORT
# ---------------------------------------------------------------------------
section_header("📋", "Fault Log & Data Export",
               "Full event history · combined KPI CSV · downloadable reports")

if fault_log is not None and not fault_log.empty:
    tab_faults, tab_combined = st.tabs(["⚡ Fault Events", "🗃️ Raw KPI Data"])
    with tab_faults:
        st.dataframe(fault_log.tail(50), use_container_width=True, height=280)
    with tab_combined:
        if controller.combined_df is not None:
            st.dataframe(controller.combined_df.tail(100), use_container_width=True, height=280)
            st.download_button(
                "📥 Export Combined KPI CSV",
                controller.combined_df.to_csv(),
                "combined_kpi.csv",
                "text/csv",
            )
else:
    st.markdown("""
    <div class="glass-card" style="text-align:center;padding:1.5rem;">
        <div style="font-size:0.88rem;color:var(--text-muted);">
            Fault log will appear after pipeline execution.
        </div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# AUTO-REFRESH for stream mode
# ---------------------------------------------------------------------------
if controller.is_streaming():
    st.toast("🔴 Live streaming active…", icon="📡")
    time.sleep(DASHBOARD_CONFIG["refresh_interval_ms"] / 1000)
    st.rerun()

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
last_upd = ds.get("last_update", "N/A")
st.markdown(f"""
<div style="border-top:1px solid var(--border-glass);margin-top:3rem;padding-top:1rem;
            text-align:center;font-size:0.7rem;color:var(--text-muted);letter-spacing:0.06em;">
    AI-RAN Fault Detection &amp; Auto-Remediation Platform &nbsp;·&nbsp;
    Isolation Forest · Random Forest · UCB1 Bandit · SHAP XAI &nbsp;·&nbsp;
    3GPP TS 28.541 · O-RAN WG2 · ETSI ZSM · ITU-T M.3100
    <br><span style="color:#1E293B;margin-top:4px;display:block;">Last update: {last_upd}</span>
</div>
""", unsafe_allow_html=True)
