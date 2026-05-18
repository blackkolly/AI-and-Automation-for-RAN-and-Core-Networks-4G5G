"""
Network Topology Visualization.

Renders the multi-cell RAN topology as an interactive graph showing:
  - Cell nodes (coloured by health state)
  - Neighbor relationships (edges)
  - Fault propagation arrows
  - Traffic flow indicators
  - Vendor / frequency labels

Uses NetworkX for graph structure + Plotly Graph Objects for rendering.
PyVis is used for interactive HTML export (optional).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import networkx as nx
import plotly.graph_objects as go

from utils.config import CELL_CONFIG, DASHBOARD_CONFIG
from utils.logger import get_logger

log = get_logger("topology_view")

C_HEALTHY  = DASHBOARD_CONFIG["color_healthy"]
C_DEGRADED = DASHBOARD_CONFIG["color_degraded"]
C_CRITICAL = DASHBOARD_CONFIG["color_critical"]
C_UNKNOWN  = DASHBOARD_CONFIG["color_unknown"]


def _state_color(state: str) -> str:
    return {
        "Healthy": C_HEALTHY,
        "Degraded": C_DEGRADED,
        "Critical": C_CRITICAL,
    }.get(state, C_UNKNOWN)


class RanTopologyGraph:
    """
    Builds and renders the RAN topology using NetworkX + Plotly.

    Usage
    -----
    topo = RanTopologyGraph()
    fig = topo.render(cell_states, fault_propagation_edges)
    """

    def __init__(self) -> None:
        self.cell_ids = CELL_CONFIG["cell_ids"]
        self.cell_types = CELL_CONFIG["cell_types"]
        self.neighbors = CELL_CONFIG["neighbor_relationships"]
        self.positions = CELL_CONFIG["cell_positions"]
        self.vendors = CELL_CONFIG["vendor_map"]
        self.freq_bands = CELL_CONFIG["frequency_bands"]

        self.G = self._build_graph()

    def _build_graph(self) -> nx.Graph:
        G = nx.Graph()
        for cid in self.cell_ids:
            G.add_node(cid,
                       cell_type=self.cell_types.get(cid, "unknown"),
                       pos=self.positions.get(cid, (0.5, 0.5)),
                       vendor=self.vendors.get(cid, "?"),
                       freq=self.freq_bands.get(cid, "?"))
        # Add edges (undirected neighbor relationships)
        for cid, nbrs in self.neighbors.items():
            for nbr in nbrs:
                if not G.has_edge(cid, nbr):
                    G.add_edge(cid, nbr)
        return G

    def render(
        self,
        cell_states: Optional[Dict[str, dict]] = None,
        fault_propagation: Optional[List[tuple]] = None,  # list of (src, dst)
        title: str = "RAN Network Topology",
    ) -> go.Figure:
        """
        Render interactive topology graph.

        Parameters
        ----------
        cell_states       : {cell_id: {"state": "Healthy"|"Degraded"|"Critical", ...}}
        fault_propagation : list of (source_cell, target_cell) fault cascade edges
        """
        pos = nx.get_node_attributes(self.G, "pos")

        # Edge traces (neighbor relationships)
        edge_x, edge_y = [], []
        for u, v in self.G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            mode="lines",
            line=dict(width=1.5, color="#546E7A"),
            hoverinfo="none",
            name="Neighbor Link",
        )

        # Fault propagation edges (highlighted)
        fp_traces = []
        if fault_propagation:
            for src, dst in fault_propagation:
                if src in pos and dst in pos:
                    x0, y0 = pos[src]
                    x1, y1 = pos[dst]
                    fp_traces.append(go.Scatter(
                        x=[x0, x1], y=[y0, y1],
                        mode="lines+markers",
                        line=dict(width=3, color=C_CRITICAL, dash="dot"),
                        marker=dict(symbol="arrow", size=10,
                                    angleref="previous", color=C_CRITICAL),
                        hoverinfo="none",
                        showlegend=False,
                    ))

        # Node trace
        node_x, node_y, node_colors, node_sizes, node_text, node_hover = [], [], [], [], [], []
        for cid in self.cell_ids:
            x, y = pos.get(cid, (0.5, 0.5))
            node_x.append(x)
            node_y.append(y)

            state = "Healthy"
            score = 0.0
            severity = "—"
            if cell_states and cid in cell_states:
                state = cell_states[cid].get("state", "Healthy")
                score = cell_states[cid].get("rolling_score", 0.0)
                severity = cell_states[cid].get("severity", "—")

            color = _state_color(state)
            node_colors.append(color)

            # Node size: larger for macro cells
            size = 40 if "macro" in self.cell_types.get(cid, "") else 28
            node_sizes.append(size)
            node_text.append(cid.replace("Cell_", "C"))
            node_hover.append(
                f"<b>{cid}</b><br>"
                f"Type: {self.cell_types.get(cid, '?')}<br>"
                f"Vendor: {self.vendors.get(cid, '?')}<br>"
                f"Band: {self.freq_bands.get(cid, '?')}<br>"
                f"State: <b>{state}</b><br>"
                f"Severity: {severity}<br>"
                f"Score: {score:.3f}"
            )

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont=dict(size=11, color="white"),
            marker=dict(
                color=node_colors,
                size=node_sizes,
                line=dict(width=2, color="white"),
                opacity=0.92,
            ),
            hovertext=node_hover,
            hoverinfo="text",
            name="Cell",
        )

        # Legend traces for state colours
        legend_traces = [
            go.Scatter(x=[None], y=[None], mode="markers",
                       marker=dict(size=12, color=c), name=label)
            for label, c in [("Healthy", C_HEALTHY), ("Degraded", C_DEGRADED), ("Critical", C_CRITICAL)]
        ]

        traces = [edge_trace] + fp_traces + [node_trace] + legend_traces

        fig = go.Figure(data=traces)
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            template="plotly_dark",
            showlegend=True,
            hovermode="closest",
            height=420,
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False),
            legend=dict(
                orientation="h",
                yanchor="bottom", y=0.02,
                xanchor="right", x=1,
                bgcolor="rgba(0,0,0,0.4)",
            ),
        )
        return fig

    def export_pyvis(self, cell_states: Optional[dict] = None, output_path: str = "topology.html") -> None:
        """Export interactive topology as a standalone HTML file using PyVis."""
        try:
            from pyvis.network import Network
        except ImportError:
            log.warning("pyvis not installed; skipping HTML export.")
            return

        net = Network(height="500px", width="100%", bgcolor="#263238", font_color="white")
        for cid in self.cell_ids:
            state = (cell_states or {}).get(cid, {}).get("state", "Healthy") if cell_states else "Healthy"
            color = _state_color(state)
            net.add_node(cid, label=cid, color=color, size=25,
                         title=f"{cid} | {self.cell_types.get(cid,'?')} | {state}")
        for u, v in self.G.edges():
            net.add_edge(u, v, color="#546E7A")

        net.set_options("""{ "physics": { "enabled": true } }""")
        net.save_graph(output_path)
        log.info(f"PyVis topology exported to {output_path}")


if __name__ == "__main__":
    topo = RanTopologyGraph()
    dummy_states = {
        "Cell_001": {"state": "Healthy", "severity": "Minor", "rolling_score": 0.12},
        "Cell_002": {"state": "Degraded", "severity": "Major", "rolling_score": 0.58},
        "Cell_003": {"state": "Critical", "severity": "Critical", "rolling_score": 0.82},
        "Cell_004": {"state": "Healthy", "severity": "Minor", "rolling_score": 0.09},
        "Cell_005": {"state": "Degraded", "severity": "Minor", "rolling_score": 0.41},
    }
    fig = topo.render(dummy_states, fault_propagation=[("Cell_003", "Cell_002")])
    fig.show()
