"""Standalone HTML5 Plotly credit-risk dashboard for CRDPD."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.crdpd_config import PlotThemeConfig
from src.core.crdpd_contracts import CrdpdVisualizationPayload


def generate_crdpd_dashboard(payload: CrdpdVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: points distribution by outcome, calibration, and IFRS 9 stages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores = payload.scores
    ev = payload.evaluation
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Scorecard points: defaulters vs non-defaulters", "Decile calibration", "IFRS 9 stages: share vs default rate"),
    )
    for label, flag, color in (("Non-default", 0, theme.teal), ("Default", 1, theme.crimson)):
        fig.add_trace(
            go.Histogram(x=scores.scorecard_points[scores.test_target == flag], name=label, histnorm="probability density", marker_color=color, opacity=0.6),
            row=1,
            col=1,
        )
    for name in scores.pd_by_model:
        sub = ev.calibration_df[ev.calibration_df["model_name"] == name]
        fig.add_trace(go.Scatter(x=sub["predicted"], y=sub["observed"], mode="lines+markers", name=name), row=1, col=2)
    fig.add_trace(go.Bar(x=[r.stage for r in ev.stage_rows], y=[r.share_pct for r in ev.stage_rows], name="Share %", marker_color=theme.navy), row=1, col=3)
    fig.add_trace(
        go.Bar(x=[r.stage for r in ev.stage_rows], y=[r.observed_default_rate_pct for r in ev.stage_rows], name="Observed default %", marker_color=theme.amber),
        row=1,
        col=3,
    )
    fig.update_layout(
        title="CRDPD: Home Credit PD Scorecard, Calibration & IFRS 9 Staging",
        barmode="overlay",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=560,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
