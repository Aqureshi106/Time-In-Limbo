"""Plotly figures for the report and the dashboard."""

from __future__ import annotations

from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go

from evaluation.constants import DAYS_PER_MONTH, HORIZONS
from evaluation.outcomes import OUTCOME_LABELS

_TEMPLATE = "simple_white"
_FONT = "Inter, system-ui, Segoe UI, sans-serif"
_INK = "#16263b"
_MUTED = "#53647b"
_ACCENT = "#215da6"
_TEAL = "#007d75"
_GRID = "#e5ebf3"
_GUIDE = "#7e8fa6"
_RATE_TICKS = (0.125, 0.25, 0.5, 1, 2, 4, 8)
_CURVE_COLORS = (_ACCENT, _TEAL, "#ac4828", "#7550a5", "#926000", "#a33964", "#426b33", "#53647b")
# On a transparent chart, Plotly's own choice is faint white icons on a gray box.
TOOLBAR = dict(bgcolor="rgba(255,255,255,0.85)", color=_MUTED, activecolor=_ACCENT)


def _base(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        template=_TEMPLATE,
        title=dict(text=title, x=0.02, xanchor="left", xref="container",
                   font=dict(size=17, color=_INK, weight=600)),
        font=dict(family=_FONT, color=_INK, size=13),
        margin=dict(l=54, r=26, t=56, b=52),
        legend=dict(title_text="", font=dict(size=12, color=_MUTED)),
        hoverlabel=dict(bgcolor=_INK, bordercolor=_INK, font=dict(color="#ffffff", size=13)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,  # Lets a phone scroll the page when a swipe starts on the chart.
        modebar=TOOLBAR,
    )
    axis_style = dict(
        automargin=True, gridcolor=_GRID, linecolor=_GRID, ticks="", zeroline=False,
        tickfont=dict(color=_MUTED, size=12), title_standoff=12,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def km_figure(curves: pd.DataFrame, title: str, *, summary: pd.DataFrame | None = None) -> go.Figure | None:
    if curves.empty:
        return None
    max_month = curves["day"].max() / DAYS_PER_MONTH
    followup = summary.set_index("label").filter(like="at_risk_at_") if summary is not None else pd.DataFrame()
    fig = go.Figure(
        go.Scatter(
            x=[0, max_month],
            y=[0.5, 0.5],
            mode="lines",
            line=dict(color=_GUIDE, dash="dash", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for horizon in HORIZONS:
        month = horizon / DAYS_PER_MONTH
        if month <= max_month:
            fig.add_trace(
                go.Scatter(
                    x=[month, month],
                    y=[0, 1],
                    mode="lines",
                    line=dict(color=_GUIDE, dash="dot", width=1.2),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
    for index, (label, group) in enumerate(curves.groupby("label", sort=False)):
        color = _CURVE_COLORS[index % len(_CURVE_COLORS)]
        label = str(label)
        fig.add_trace(
            go.Scatter(
                x=group["day"] / DAYS_PER_MONTH,
                y=group["still_open"],
                mode="lines",
                line=dict(shape="hv", color=color, width=2.5),
                name=label,
                legendgroup=label,
                hovertemplate="%{x:.1f} months<br>%{y:.1%} still open<extra>%{fullData.name}</extra>",
            )
        )
        for horizon in HORIZONS:
            if group["day"].iloc[0] <= horizon <= group["day"].iloc[-1]:
                position = group["day"].searchsorted(horizon, side="right") - 1
                hover = "%{x:.0f} months<br>%{y:.1%} estimated still open"
                risk_column = f"at_risk_at_{horizon}"
                if risk_column in followup and label in followup.index:
                    count = followup.at[label, risk_column]
                    if pd.notna(count):
                        hover += f"<br>{int(count):,} under observation"
                fig.add_trace(
                    go.Scatter(
                        x=[horizon / DAYS_PER_MONTH],
                        y=[group["still_open"].iloc[position]],
                        mode="markers",
                        # Over a dot wider than 6, Plotly shows the line's tooltip. The outline makes it 9 wide.
                        marker=dict(color=color, size=6, line=dict(color=color, width=3)),
                        name=label,
                        legendgroup=label,
                        showlegend=False,
                        cliponaxis=False,
                        hovertemplate=hover + "<extra>%{fullData.name}</extra>",
                    )
                )
    fig.update_xaxes(title_text="Months since filing", tick0=0, dtick=6 if max_month >= 12 else 1,
                     rangemode="tozero")
    fig.update_yaxes(title_text="Estimated share still open", tickformat=".0%", tick0=0, dtick=0.1,
                     range=[0, 1], fixedrange=True, showgrid=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, x=0), height=475)
    figure = _base(fig, title)
    figure.update_layout(margin_b=98)
    return figure


def volume_bars(table: pd.DataFrame, title: str, *, largest_first: bool = True) -> go.Figure | None:
    """Pass `largest_first=False` for periods, so they keep the table's date order."""
    if table.empty:
        return None
    ordered = table.sort_values("n", ascending=False, kind="stable") if largest_first else table
    fig = go.Figure(
        go.Bar(
            x=ordered["n"],
            y=ordered["label"],
            orientation="h",
            marker_color=_ACCENT,
            texttemplate="%{x:,}",
            textposition="outside",
            textfont=dict(color=_INK, weight=600),
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,} proceedings<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Proceedings", range=[0, max(1, ordered["n"].max()) * 1.26], tickformat="~s",
                     showgrid=True)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(height=max(260, 40 * len(ordered) + 120), bargap=0.42)
    return _base(fig, title)


def c_index_figure(scores: pd.DataFrame, title: str) -> go.Figure | None:
    scores = scores.dropna(subset=["c_index"])
    if scores.empty:
        return None
    fig = go.Figure(
        go.Scatter(
            x=scores["c_index"],
            y=scores["label"],
            mode="markers+text",
            marker=dict(size=12, color=_ACCENT),
            texttemplate="%{x:.1%}",
            textposition="top center",
            cliponaxis=False,
            hovertemplate="%{y}<br>Ranking score %{x:.1%}<br>C-index %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color=_GUIDE, line_width=1.5)
    fig.update_xaxes(title_text="Ranking score", range=[0, 1], dtick=0.25, tickformat=".0%",
                     showgrid=True)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(height=max(265, 40 * len(scores) + 125))
    return _base(fig, title)


def calibration_figure(calibration: pd.DataFrame, baseline: str, horizon: int) -> go.Figure | None:
    if calibration.empty:
        return None
    subset = calibration.loc[
        (calibration["baseline"] == baseline) & (calibration["horizon_days"] == horizon)
    ]
    if subset.empty:
        return None
    fig = go.Figure()
    for column, label, color in (
        ("predicted_still_open", "Estimate from earlier cases", _ACCENT),
        ("observed_still_open", "What later records showed", _TEAL),
    ):
        fig.add_trace(
            go.Bar(
                x=subset[column], y=subset["label"], orientation="h",
                name=label, marker_color=color, customdata=subset["n_evaluable"],
                texttemplate="%{x:.1%}", textposition="auto",
                hovertemplate=(
                    "%{y}<br>" + label + " · %{x:.1%}<br>%{customdata:,} later cases checked<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title_text="Share still open", range=[0, 1], tickformat=".0%", tick0=0, dtick=0.2)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(barmode="group", height=max(370, 80 * len(subset) + 148),
                      legend=dict(orientation="h", yanchor="top", y=-0.22, x=0))
    figure = _base(fig, f"Cases still open after {horizon / DAYS_PER_MONTH:g} months")
    figure.update_layout(margin_b=108)
    return figure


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
                color=_GUIDE,
            ),
            hovertemplate="%{y}<br>Decision rate %{x:.2f}× the comparison rate<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_dash="dash", line_color=_GUIDE, line_width=1.5)
    fig.update_xaxes(type="log", tickvals=_RATE_TICKS, ticktext=[f"{rate}×" for rate in _RATE_TICKS],
                     title_text="Relative decision rate")
    fig.update_yaxes(title_text="")
    fig.update_layout(height=max(320, 48 * len(ordered) + 120))
    return _base(fig, title)


def period_ratio_figure(periods: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for column, label, color, symbol in (
        ("first_year", "First year", _ACCENT, "circle"),
        ("after_first_year", "After the first year", _TEAL, "diamond"),
    ):
        shown = periods.loc[periods[column].gt(0)]
        fig.add_trace(
            go.Scatter(
                x=shown[column],
                y=shown["label"],
                mode="markers",
                name=label,
                marker=dict(size=11, color=color, symbol=symbol),
                hovertemplate="%{y}<br>Decision rate %{x:.2f}× the comparison rate<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_vline(x=1, line_dash="dash", line_color=_GUIDE, line_width=1.5)
    fig.update_xaxes(type="log", tickvals=_RATE_TICKS, ticktext=[f"{rate}×" for rate in _RATE_TICKS],
                     title_text="Relative decision rate", showgrid=True)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(height=max(320, 38 * len(periods) + 150),
                      legend=dict(orientation="h", yanchor="top", y=-0.25, x=0))
    figure = _base(fig, "Decision rates over time")
    figure.update_layout(margin_b=80)
    return figure


# Fixed category order. Dark fills retain contrast for the percentage labels.
_OUTCOME_COLORS = (_ACCENT, "#744ca1", _TEAL, "#9d4c22", "#a44265", _MUTED)
_LABEL_MIN_SHARE = 0.08


def outcome_bars(shares: pd.DataFrame, order) -> go.Figure | None:
    """One stacked bar per court, split by how its completed proceedings ended."""

    if shares.empty:
        return None
    courts = list(dict.fromkeys(shares["label"]))
    fig = go.Figure()
    for color, outcome in zip(_OUTCOME_COLORS, order):
        part = shares.loc[shares["outcome"] == outcome].set_index("label").reindex(courts)
        if part["n"].isna().all():
            continue
        fig.add_trace(
            go.Bar(
                y=courts,
                x=part["share"],
                name=OUTCOME_LABELS.get(outcome, outcome),
                orientation="h",
                marker=dict(color=color, line=dict(color="#ffffff", width=1.5)),
                customdata=part["n"],
                text=[f"{v:.0%}" if pd.notna(v) and v >= _LABEL_MIN_SHARE else "" for v in part["share"]],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#ffffff", weight=600),
                hovertemplate="%{y}<br>%{fullData.name}<br>%{x:.1%} of closed cases (%{customdata:,})<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        height=220 + 56 * len(courts),
        bargap=0.36,
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="left", x=0, traceorder="normal"),
    )
    fig.update_xaxes(title_text="Share of closed cases", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title_text="", autorange="reversed")
    figure = _base(fig, "How cases closed by court")
    figure.update_layout(margin_b=146)
    return figure


def context_bars(title: str, series: dict[str, dict], *, whole: bool = False) -> go.Figure:
    """Each row is a label mapped to (share, plain-language detail)."""
    fig = go.Figure()
    labels = list(dict.fromkeys(k for rows in series.values() for k in rows))
    legend = len(series) > 1
    for color, (name, rows) in zip((_ACCENT, "#77a6cf"), series.items()):
        numbers = [rows[k][0] if k in rows else None for k in labels]
        formatted = [
            "" if x is None else "<0.1%" if 0 < x < 0.001 else f"{x:.0%}" if whole else f"{x:.1%}"
            for x in numbers
        ]
        fig.add_bar(
            x=numbers, y=labels, name=name, orientation="h", text=formatted,
            marker_color=color, texttemplate="%{text}",
            textposition="outside", textfont=dict(color=_INK, weight=600, size=13), cliponaxis=False,
            customdata=[rows[k][1] if k in rows else "" for k in labels],
            hovertemplate="<b>%{fullData.name}</b><br>%{y}<br>%{text} · %{customdata}<extra></extra>",
        )
    _base(fig, title)
    fig.update_layout(
        height=max(285, len(labels) * (69 if legend else 52) + (148 if legend else 106)),
        margin=dict(l=10, r=60, b=38, t=60), showlegend=legend, barmode="group",
        legend=dict(orientation="h", x=0, y=-0.12, yanchor="top", font=dict(color=_INK, size=12)),
        bargap=0.28, bargroupgap=0.1,
    )
    fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=labels,
                     ticktext=["<br>".join(wrap(k, width=17)) for k in labels])
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=True, nticks=5)
    return fig


def workload_scatter(rows: list[dict], selected: str, label: str) -> go.Figure:
    """Compare the recorded workload with elapsed time since appointment."""
    fig = go.Figure()
    for focus in (False, True):
        points = [r for r in rows if (r["judge"] == selected) == focus]
        if not points:
            continue
        fig.add_scatter(
            x=[r["years"] for r in points], y=[r["volume"] for r in points], mode="markers",
            customdata=[[r["judge"], r["start"], r["last"]] for r in points],
            marker=dict(size=16 if focus else 12, color=_ACCENT if focus else "#8fb4d6",
                        line=dict(color=_INK if focus else "#ffffff", width=1.3)),
            hovertemplate=("<b>%{customdata[0]}</b><br>" + label + " · %{y:,.0f}<br>"
                           "Appointed %{customdata[1]}<br>Last matched decision %{customdata[2]}"
                           "<br>%{x:.1f} years apart<extra></extra>"),
        )
    _base(fig, label)
    fig.update_layout(showlegend=False, height=375, margin=dict(l=38, r=22, t=60, b=52))
    fig.update_xaxes(title_text="Years since appointment", rangemode="tozero", showgrid=True, nticks=6)
    fig.update_yaxes(rangemode="tozero", tickformat=",d", nticks=6, showgrid=True)
    return fig


def judge_bars(rows: pd.DataFrame, outcome: str, *, share: bool) -> go.Figure:
    """Show one outcome, with every bar's count and denominator in its tooltip."""
    values = rows["share"] if share else rows["count"]
    hover = [
        f"{outcome}<br>{n:,} of {total:,} matched decisions ({n / total:.1%})"
        for n, total in zip(rows["count"], rows["decisions"])
    ]
    names = ["<br>".join(wrap(n, width=21)) for n in rows["judge"]]
    if share:
        names = [f"{name}<br>{n:,} of {total:,}" for name, n, total in
                 zip(names, rows["count"], rows["decisions"])]
    fig = go.Figure(go.Bar(
        x=values.tolist(), y=rows["judge"].tolist(), orientation="h",
        marker_color=_ACCENT, customdata=hover,
        texttemplate="%{x:.1%}" if share else "%{x:,.0f}",
        textposition="outside", textfont=dict(color=_INK, weight=600), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{customdata}<extra></extra>",
    ))
    _base(fig, "Share of matched decisions" if share else "Number of decisions")
    row_height = 56 if share else 43
    fig.update_layout(height=max(235, row_height * len(rows) + 92), margin=dict(l=12, r=59, b=30), bargap=0.42)
    fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=rows["judge"].tolist(), ticktext=names)
    fig.update_xaxes(range=[0, 1 if share else values.max() * 1.02], showgrid=True,
                     tickformat=".0%" if share else ",d", nticks=5)
    return fig


def released_outcome_bars(shares: pd.DataFrame, pending_label: str) -> go.Figure | None:
    if shares.empty:
        return None
    ordered = shares.sort_values("n", ascending=False, kind="stable")
    labels = ordered["outcome"].replace(OUTCOME_LABELS)
    fig = go.Figure(
        go.Bar(
            x=ordered["share"],
            y=labels,
            orientation="h",
            marker_color=[_MUTED if label == pending_label else _ACCENT for label in ordered["outcome"]],
            customdata=ordered["n"],
            texttemplate="%{x:.1%} · %{customdata:,}",
            textposition="outside",
            textfont=dict(color=_INK, weight=600),
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.1%} of Released proceedings<br>%{customdata:,} proceedings<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Share of cases", tickformat=".0%", tick0=0, dtick=0.25,
                     range=[0, 1], showgrid=True)
    fig.update_yaxes(autorange="reversed", automargin=True, tickvals=labels,
                     ticktext=["<br>".join(wrap(label, width=17)) for label in labels])
    fig.update_layout(height=max(300, 48 * len(ordered) + 110), bargap=0.36)
    figure = _base(fig, "Cases marked Released")
    figure.update_layout(margin_r=58)
    return figure
