"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import wlo_constants as C
import wlo_instance as I


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return lock_axes(fig)


def build_main(p, counts, order, n_draws: int, band: tuple[int, int], selected_rank: int):
    """Ein Balken je Lösung in der Folge der BERECHNETEN Wahrscheinlichkeit: berechnete Häufigkeit (Balken), faire Linie, punktweises
    99-%-Rauschband und die gezogenen Häufigkeiten (Punkte)."""
    z = len(p)
    ranks = np.arange(1, z + 1)
    fair = n_draws / z
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.5, z + 0.5, z + 0.5, 0.5], y=[band[0], band[0], band[1], band[1]], fill="toself", mode="lines",
                             fillcolor=C.COLOR_BAND, line=dict(width=0), hoverinfo="skip", name="99-%-Rauschband, punktweise"))
    fig.add_trace(go.Bar(x=ranks, y=np.round(p[order] * n_draws, 3), marker_color=C.COLOR_BAR, opacity=0.75, name="berechnet",
                         hovertemplate="Rang %{x}: erwartet %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0.5, z + 0.5], y=[fair, fair], mode="lines", line=dict(color=C.COLOR_FAIR, width=2, dash="dash"),
                             name="fair (N/Z)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ranks, y=counts[order], mode="markers", marker=dict(color=C.COLOR_DOT, size=5 if z <= 100 else 3),
                             name="gezogen", hovertemplate="Rang %{x}: gezogen %{y}<extra></extra>"))
    fig.add_vline(x=selected_rank, line=dict(color=C.COLOR_FAIR, width=1, dash="dot"))
    fig.update_xaxes(title_text="Lösungen, sortiert nach berechneter Wahrscheinlichkeit", range=[0.5, z + 0.5])
    fig.update_yaxes(title_text=f"Häufigkeit bei {n_draws} Ziehungen", rangemode="tozero")
    return _base(fig, 400)


def build_two_rules(p1, p2, order, label1: str, label2: str):
    """Zwei Verteilungen als Vielfache der fairen Häufigkeit, beide in der Lösungsfolge von Regel 1."""
    z = len(p1)
    ranks = np.arange(1, z + 1)
    top = float(max(p1.max(), p2.max()) * z) * 1.08
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, subplot_titles=(f"Regel 1: {label1}", f"Regel 2: {label2}"))
    for row, (p, color) in enumerate(((p1, C.COLOR_BAR), (p2, C.COLOR_BAR_2)), start=1):
        fig.add_trace(go.Bar(x=ranks, y=np.round(p[order] * z, 4), marker_color=color, showlegend=False,
                             hovertemplate="Lösung %{x}: %{y:.3f}-mal fair<extra></extra>"), row=row, col=1)
        fig.add_hline(y=1.0, line=dict(color=C.COLOR_FAIR, width=1.5, dash="dash"), row=row, col=1)
        fig.update_yaxes(title_text="mal fair", range=[0, max(top, 1.25)], row=row, col=1)
    fig.update_xaxes(title_text="Lösungen in der Folge von Regel 1", row=2, col=1)
    fig = _base(fig, 440)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    return fig


def build_histogram(values, marks):
    """Abstände der gemischten Listen (eine Stichprobe) mit Marken für Regel 1, Regel 2, die zufällige Wahl und 0."""
    counts, edges = np.histogram(values, bins=40, range=(0.0, 0.2))
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = go.Figure(go.Bar(x=np.round(centers, 4), y=counts, width=0.0048, marker_color="rgba(120,130,145,0.65)", showlegend=False,
                           hovertemplate="Abstand um %{x:.3f}: %{y} Listen<extra></extra>"))
    top = float(counts.max()) * 1.05
    for label, value, color, dash in marks:
        fig.add_trace(go.Scatter(x=[value, value], y=[0, top], mode="lines", line=dict(color=color, width=2.5, dash=dash), name=label,
                                 hovertemplate=f"{label}: {value:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Abstand zur Gleichverteilung", range=[-0.004, 0.2])
    fig.update_yaxes(title_text="Zahl der gemischten Listen", range=[0, top])
    return _base(fig, 320)


def build_groups(p, groups, group_order, selected: int):
    """Die Balken nach Symmetriegruppen gebündelt, in jeder Gruppe in fester Folge; Farbe je Gruppe."""
    z = len(p)
    fig = go.Figure()
    x = 0
    for position, g in enumerate(group_order, start=1):
        members = np.flatnonzero(groups == g)
        xs = np.arange(x, x + len(members))
        color = C.GROUP_COLORS[(position - 1) % len(C.GROUP_COLORS)]
        fig.add_trace(go.Bar(x=xs, y=np.round(p[members] * z, 4), marker_color=color, showlegend=False,
                             opacity=1.0 if position == selected else 0.55,
                             hovertemplate=f"Gruppe {position} ({len(members)} Lösungen): %{{y:.3f}}-mal fair<extra></extra>"))
        x += len(members) + 2
    fig.add_hline(y=1.0, line=dict(color=C.COLOR_FAIR, width=1.5, dash="dash"))
    fig.update_xaxes(title_text="Lösungen, nach Gruppen gebündelt (gleiche Folge für alle Regeln)", showticklabels=False, range=[-1, x - 1])
    fig.update_yaxes(title_text="mal fair", range=[0, max(float(p.max() * z) * 1.08, 1.25)])
    fig.update_layout(bargap=0.05)
    return _base(fig, 340)


def _position(node: int) -> tuple[float, float]:
    return float(node % I.COLS), float(-(node // I.COLS))


def build_network(state: int, events, next_event=None, changed_mask: int = 0, height: int = 260):
    """Das Netz in einem Zustand: Pfeile je Straße, Kreuzungen mit eingetretenem Verbot farbig, das nächste neu zu würfelnde Ereignis
    mit Ring, zuletzt neu gewürfelte Straßen hervorgehoben."""
    fig = go.Figure()
    for e, (a, b) in enumerate(I.arrows(state)):
        (xa, ya), (xb, yb) = _position(a), _position(b)
        start = (xa + 0.2 * (xb - xa), ya + 0.2 * (yb - ya))
        end = (xb - 0.2 * (xb - xa), yb - 0.2 * (yb - ya))
        changed = bool(changed_mask >> e & 1)
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=4 if changed else 2.2,
                           arrowcolor=C.COLOR_CHANGED if changed else C.COLOR_STREET)
    violated = {}
    for ev in events:
        if state & ev.mask == ev.bad:
            violated[ev.node] = ev.kind
    xs, ys, colors, texts, hovers = [], [], [], [], []
    for node in range(I.NODES):
        x, y = _position(node)
        xs.append(x)
        ys.append(y)
        kind = violated.get(node)
        colors.append(C.COLOR_SINK if kind == I.NO_EXIT else C.COLOR_SOURCE if kind == I.NO_ENTRY else C.COLOR_NODE)
        texts.append(str(node))
        hovers.append(f"Kreuzung {node}" + (f": {I.KIND_LABEL[kind]}" if kind else ""))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", marker=dict(color=colors, size=24, line=dict(color="white", width=1)),
                             text=texts, textfont=dict(color="white", size=12), hovertext=hovers, hoverinfo="text", showlegend=False))
    if next_event is not None:
        x, y = _position(events[next_event].node)
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=38, color="rgba(0,0,0,0)", symbol="circle",
                                                                             line=dict(color=C.COLOR_FAIR, width=3)),
                                 hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, range=[-0.35, 2.35])
    fig.update_yaxes(visible=False, range=[-2.35, 0.35], scaleanchor="x", constrain="domain")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)
