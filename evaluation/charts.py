"""Plotly figures for the report and the dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

_TEMPLATE = "simple_white"
_INK = "#1c1917"
_ACCENT = "#1f4e79"


def _base(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=_INK)),
        template=_TEMPLATE,
        font=dict(color=_INK, size=13),
        margin=dict(l=48, r=24, t=56, b=48),
        legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def km_figure(curves: pd.DataFrame, title: str) -> go.Figure | None:
    if curves.empty:
        return None
    fig = go.Figure()
    for label, group in curves.groupby("label", sort=False):
        fig.add_trace(
            go.Scatter(
                x=group["day"],
                y=group["still_open"],
                mode="lines",
                line=dict(shape="hv"),
                name=str(label),
                hovertemplate="%{x} days<br>%{y:.1%} still open<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_xaxes(title_text="Days since filing")
    fig.update_yaxes(title_text="Share still open", tickformat=".0%", range=[0, 1])
    return _base(fig, title)


def still_open_bars(table: pd.DataFrame, horizon: int = 365) -> go.Figure | None:
    column = f"still_open_at_{horizon}"
    if table.empty or column not in table.columns:
        return None
    fig = go.Figure(
        go.Bar(
            x=table["label"],
            y=table[column],
            marker_color=_ACCENT,
            text=[f"{value:.0%}" for value in table[column]],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1%} still open<extra></extra>",
        )
    )
    fig.update_yaxes(title_text=f"Share still open at {horizon} days", tickformat=".0%", range=[0, 1.18])
    fig.update_xaxes(title_text="")
    return _base(fig, f"Share still open at {horizon} days")


def calibration_figure(calibration: pd.DataFrame, baseline: str, horizon: int) -> go.Figure | None:
    if calibration.empty:
        return None
    subset = calibration.loc[
        (calibration["baseline"] == baseline) & (calibration["horizon_days"] == horizon)
    ]
    if subset.empty:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Predicted matches observed",
            line=dict(dash="dash", color="#78716c"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["predicted_still_open"],
            y=subset["observed_still_open"],
            mode="markers+text",
            text=subset["label"],
            textposition="top center",
            name="Groups",
            marker=dict(size=12, color=_ACCENT),
            hovertemplate="%{text}<br>predicted %{x:.1%}<br>observed %{y:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Predicted share still open", range=[-0.02, 1.02], tickformat=".0%")
    fig.update_yaxes(title_text="Observed share still open", range=[-0.02, 1.08], tickformat=".0%")
    return _base(fig, f"Calibration at {horizon} days")


def hazard_ratio_figure(ratios: pd.DataFrame, title: str) -> go.Figure | None:
    """Hazard ratios with 95% intervals on a log scale. 1 means the same pace as the reference."""

    if ratios.empty:
        return None
    ordered = ratios.sort_values("hazard_ratio")
    fig = go.Figure(
        go.Scatter(
            x=ordered["hazard_ratio"],
            y=ordered["label"],
            mode="markers",
            marker=dict(size=11, color=_ACCENT),
            error_x=dict(
                type="data",
                symmetric=False,
                array=ordered["ci_upper_95"] - ordered["hazard_ratio"],
                arrayminus=ordered["hazard_ratio"] - ordered["ci_lower_95"],
                color="#78716c",
            ),
            hovertemplate="%{y}<br>hazard ratio %{x:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_dash="dash", line_color="#78716c")
    fig.update_xaxes(type="log", title_text="Hazard ratio (log scale): above 1 = decided sooner, below 1 = later")
    fig.update_yaxes(title_text="")
    fig.update_layout(height=max(320, 48 * len(ordered) + 120))
    return _base(fig, title)
