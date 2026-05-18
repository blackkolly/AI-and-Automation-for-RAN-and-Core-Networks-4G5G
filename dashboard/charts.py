"""
Reusable Plotly chart components for the AI-RAN dashboard.
All functions return plotly.graph_objects.Figure objects
consumed by Streamlit's st.plotly_chart().
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from utils.config import DASHBOARD_CONFIG
from utils.telecom_thresholds import KPI_THRESHOLDS

C_HEALTHY  = DASHBOARD_CONFIG["color_healthy"]
C_DEGRADED = DASHBOARD_CONFIG["color_degraded"]
C_CRITICAL = DASHBOARD_CONFIG["color_critical"]
C_ANOMALY  = DASHBOARD_CONFIG["color_anomaly_marker"]
C_UNKNOWN  = DASHBOARD_CONFIG["color_unknown"]


def state_color(state: str) -> str:
    return {
        "Healthy": C_HEALTHY,
        "Degraded": C_DEGRADED,
        "Critical": C_CRITICAL,
    }.get(state, C_UNKNOWN)


# ---------------------------------------------------------------------------
# KPI Time-Series Chart
# ---------------------------------------------------------------------------

def kpi_timeseries(
    df: pd.DataFrame,
    kpi: str,
    cell_id: str,
    anomaly_df: Optional[pd.DataFrame] = None,
    show_rolling: bool = True,
    rolling_window: int = 10,
) -> go.Figure:
    """
    Single KPI time-series with rolling average and anomaly markers.
    """
    thresh = KPI_THRESHOLDS.get(kpi, {})
    unit = thresh.get("unit", "")
    title = f"{kpi} — {cell_id} [{unit}]"

    fig = go.Figure()

    # Raw KPI line
    fig.add_trace(go.Scatter(
        x=df.index, y=df[kpi],
        mode="lines", name=kpi,
        line=dict(color="#1976D2", width=1.5),
        opacity=0.8,
    ))

    # Rolling average
    if show_rolling and len(df) >= rolling_window:
        rolling = df[kpi].rolling(window=rolling_window, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=df.index, y=rolling,
            mode="lines", name=f"Rolling avg ({rolling_window})",
            line=dict(color="#FF6F00", width=2, dash="dash"),
        ))

    # Anomaly markers
    if anomaly_df is not None and "anomaly_label" in anomaly_df.columns:
        anoms = anomaly_df[anomaly_df["anomaly_label"] == 1]
        if kpi in anoms.columns:
            fig.add_trace(go.Scatter(
                x=anoms.index, y=anoms[kpi],
                mode="markers", name="Anomaly",
                marker=dict(color=C_ANOMALY, size=8, symbol="x"),
            ))

    # Threshold bands
    if thresh:
        lo_d, hi_d = thresh.get("degraded_range", (None, None))
        lo_c, hi_c = thresh.get("critical_range", (None, None))
        hib = thresh.get("higher_is_better", True)
        all_vals = df[kpi].dropna()
        if len(all_vals) > 0:
            y_min, y_max = all_vals.min() * 0.95, all_vals.max() * 1.05

            if hib:
                # Shade areas below degraded threshold
                if lo_d is not None:
                    fig.add_hrect(y0=y_min, y1=lo_d,
                                  fillcolor="rgba(255,68,68,0.08)", line_width=0,
                                  annotation_text="Critical zone", annotation_position="right")
                if lo_c is not None and lo_d is not None:
                    fig.add_hrect(y0=lo_d, y1=lo_c,
                                  fillcolor="rgba(255,136,0,0.06)", line_width=0)
            else:
                if hi_c is not None:
                    fig.add_hrect(y0=hi_c, y1=y_max,
                                  fillcolor="rgba(255,68,68,0.08)", line_width=0,
                                  annotation_text="Critical zone", annotation_position="right")

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title=f"{kpi} ({unit})",
        template="plotly_dark",
        height=280,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Multi-KPI Overview Grid
# ---------------------------------------------------------------------------

def multi_kpi_overview(df: pd.DataFrame, kpis: List[str], cell_id: str) -> go.Figure:
    """2-column subplot grid for up to 8 KPIs."""
    n = min(len(kpis), 8)
    rows = (n + 1) // 2
    fig = make_subplots(rows=rows, cols=2,
                        subplot_titles=[f"{k} [{KPI_THRESHOLDS.get(k, {}).get('unit', '')}]"
                                        for k in kpis[:n]])
    colors = px.colors.qualitative.Plotly
    for idx, kpi in enumerate(kpis[:n]):
        r = idx // 2 + 1
        c = idx % 2 + 1
        if kpi not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(x=df.index, y=df[kpi], mode="lines",
                       line=dict(color=colors[idx % len(colors)], width=1.5),
                       name=kpi, showlegend=False),
            row=r, col=c,
        )
    fig.update_layout(
        title_text=f"KPI Overview — {cell_id}",
        template="plotly_dark",
        height=200 * rows,
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Anomaly Score Timeline
# ---------------------------------------------------------------------------

def anomaly_score_chart(predictions_df: pd.DataFrame, cell_id: str) -> go.Figure:
    """Bar + line chart of anomaly score over time with threshold line."""
    if "anomaly_score" not in predictions_df.columns:
        return go.Figure()

    threshold = 0.5
    fig = go.Figure()

    colors = [C_CRITICAL if s >= threshold else C_HEALTHY
              for s in predictions_df["anomaly_score"]]

    fig.add_trace(go.Bar(
        x=predictions_df.index,
        y=predictions_df["anomaly_score"],
        marker_color=colors,
        name="Anomaly Score",
        opacity=0.75,
    ))
    fig.add_hline(y=threshold, line_dash="dot", line_color="white",
                  annotation_text=f"Threshold ({threshold})",
                  annotation_position="top right")

    fig.update_layout(
        title=f"AI Anomaly Score — {cell_id}",
        xaxis_title="Time",
        yaxis_title="Score [0–1]",
        yaxis=dict(range=[0, 1.05]),
        template="plotly_dark",
        height=260,
        margin=dict(l=40, r=20, t=40, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# KPI Feature Importance Bar Chart
# ---------------------------------------------------------------------------

def feature_importance_chart(importance_dict: dict, title: str = "Feature Importance") -> go.Figure:
    """Horizontal bar chart of feature importances."""
    if not importance_dict:
        return go.Figure()
    sorted_items = sorted(importance_dict.items(), key=lambda x: x[1])
    features, values = zip(*sorted_items)
    fig = go.Figure(go.Bar(
        x=list(values),
        y=list(features),
        orientation="h",
        marker_color="#29B6F6",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Importance",
        template="plotly_dark",
        height=max(250, len(features) * 28),
        margin=dict(l=180, r=20, t=40, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# KPI Contribution Waterfall
# ---------------------------------------------------------------------------

def kpi_contribution_waterfall(contrib_df: pd.DataFrame) -> go.Figure:
    """Waterfall chart showing each KPI's contribution to anomaly score."""
    if contrib_df.empty:
        return go.Figure()
    top = contrib_df.head(10)
    fig = go.Figure(go.Bar(
        x=top["feature"],
        y=top["contribution_norm"],
        marker_color=[C_CRITICAL if v > 0.5 else C_DEGRADED if v > 0.2 else C_HEALTHY
                      for v in top["contribution_norm"]],
        text=[f"{v:.2f}" for v in top["contribution_norm"]],
        textposition="outside",
    ))
    fig.update_layout(
        title="KPI Contribution to Anomaly Score",
        xaxis_title="KPI",
        yaxis_title="Normalised Contribution",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=40, b=60),
    )
    return fig


# ---------------------------------------------------------------------------
# Network State Gauge
# ---------------------------------------------------------------------------

def network_state_gauge(score: float, state: str) -> go.Figure:
    """Semicircular gauge showing composite health score."""
    color = state_color(state)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": f"Network Health<br><span style='font-size:0.8em;color:{color}'>{state}</span>"},
        delta={"reference": 30},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 35], "color": "#1B5E20"},
                {"range": [35, 65], "color": "#E65100"},
                {"range": [65, 100], "color": "#B71C1C"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.8,
                "value": 65,
            },
        },
    ))
    fig.update_layout(
        template="plotly_dark",
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Root Cause Confidence Bar Chart
# ---------------------------------------------------------------------------

def root_cause_chart(causes: List[dict]) -> go.Figure:
    """Horizontal bar chart of RCA probable causes."""
    if not causes:
        return go.Figure()
    names = [c["cause"] for c in causes]
    confs = [c["confidence"] for c in causes]
    colors = [C_CRITICAL if c > 0.7 else C_DEGRADED if c > 0.4 else C_HEALTHY
              for c in confs]
    fig = go.Figure(go.Bar(
        x=confs,
        y=names,
        orientation="h",
        marker_color=colors,
        text=[f"{c:.1%}" for c in confs],
        textposition="outside",
    ))
    fig.update_layout(
        title="Root Cause Analysis — Probable Causes",
        xaxis=dict(range=[0, 1.1], title="Confidence"),
        template="plotly_dark",
        height=300,
        margin=dict(l=160, r=60, t=40, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# Remediation Status Table Chart
# ---------------------------------------------------------------------------

def remediation_timeline(rem_df: pd.DataFrame) -> go.Figure:
    """Bar chart of remediation actions over time coloured by status."""
    if rem_df.empty:
        return go.Figure()
    status_colors = {
        "Applied": "#1976D2",
        "Pending": "#9E9E9E",
        "Success": C_HEALTHY,
        "Partial": C_DEGRADED,
        "Failed": C_CRITICAL,
    }
    fig = go.Figure()
    for status, grp in rem_df.groupby("status"):
        fig.add_trace(go.Bar(
            x=grp["triggered_at"],
            y=[1] * len(grp),
            name=status,
            marker_color=status_colors.get(status, C_UNKNOWN),
            text=grp["action_id"],
            hovertemplate="%{text}<br>Cell: %{customdata}<extra></extra>",
            customdata=grp.get("cell_id", [""] * len(grp)),
        ))
    fig.update_layout(
        title="Remediation Actions Timeline",
        barmode="stack",
        xaxis_title="Time",
        yaxis=dict(visible=False),
        template="plotly_dark",
        height=250,
        margin=dict(l=20, r=20, t=40, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# SHAP Waterfall (local)
# ---------------------------------------------------------------------------

def shap_waterfall(shap_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar showing SHAP contribution per KPI."""
    if shap_df is None or shap_df.empty:
        return go.Figure()
    top = shap_df.head(12)
    colors = [C_CRITICAL if v > 0 else C_HEALTHY for v in top["shap_value"]]
    fig = go.Figure(go.Bar(
        x=top["shap_value"],
        y=top["feature"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in top["shap_value"]],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="white", line_width=1)
    fig.update_layout(
        title="SHAP Feature Contributions (Local Explanation)",
        xaxis_title="SHAP Value",
        template="plotly_dark",
        height=350,
        margin=dict(l=180, r=60, t=40, b=30),
    )
    return fig


# ---------------------------------------------------------------------------
# Cell state summary cards (returns a dict for st.metric)
# ---------------------------------------------------------------------------

def cell_state_metrics(cell_states: dict) -> List[dict]:
    """Convert cell state dict to list of metric card dicts."""
    metrics = []
    for cid, state in cell_states.items():
        metrics.append({
            "cell_id": cid,
            "state": state.get("state", "Unknown"),
            "severity": state.get("severity", "—"),
            "score": state.get("rolling_score", 0.0),
            "violations": state.get("consecutive_violations", 0),
            "color": state_color(state.get("state", "Unknown")),
        })
    return metrics


# ---------------------------------------------------------------------------
# Traffic load heatmap
# ---------------------------------------------------------------------------

def traffic_heatmap(cell_dfs: dict) -> go.Figure:
    """Heatmap of PRB utilisation across cells and time."""
    if not cell_dfs:
        return go.Figure()
    cell_ids = list(cell_dfs.keys())
    # Downsample to 100 points for display
    n = 100
    matrix = []
    time_labels = None
    for cid in cell_ids:
        df = cell_dfs[cid]
        if "prb_utilization_pct" not in df.columns:
            continue
        s = df["prb_utilization_pct"]
        if len(s) > n:
            s = s.iloc[::len(s)//n].head(n)
        matrix.append(s.values)
        if time_labels is None:
            time_labels = [str(i) for i in range(len(s))]

    if not matrix:
        return go.Figure()

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=time_labels,
        y=cell_ids,
        colorscale=[
            [0.0, C_HEALTHY],
            [0.7, C_DEGRADED],
            [1.0, C_CRITICAL],
        ],
        zmin=0, zmax=100,
        colorbar=dict(title="PRB %"),
    ))
    fig.update_layout(
        title="PRB Utilisation Heatmap — All Cells",
        xaxis_title="Time (sample index)",
        yaxis_title="Cell",
        template="plotly_dark",
        height=300,
        margin=dict(l=80, r=30, t=40, b=40),
    )
    return fig
