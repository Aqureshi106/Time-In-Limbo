"""Streamlit pages. Each page repeats the limits statement."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.charts import calibration_figure, km_figure, still_open_bars
from evaluation.constants import DATASET_PATHS, DEFAULT_CUTOFF, DEFAULT_MIN_GROUP_SIZE, limits_statement
from evaluation.narrative import omission_sentence
from evaluation.report import _display_table, _metrics_display, build_report


def render_limits() -> None:
    st.markdown(
        (
            "<div style='border-left:4px solid #1f4e79;background:#eef3f8;"
            "padding:0.75rem 1rem;margin:0 0 1rem 0;line-height:1.45'>"
            f"{limits_statement()}</div>"
        ),
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.caption("Not legal advice. This app has no individual case lookup.")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner="Building the group-level summary…")
def _cached_report(csv_name: str, mtime_ns: int) -> dict:
    del mtime_ns
    frame = pd.read_csv(_repo_root() / csv_name)
    return build_report(frame, cutoff=DEFAULT_CUTOFF, min_group_size=DEFAULT_MIN_GROUP_SIZE)


def load_report() -> dict | None:
    st.sidebar.header("Data")
    available = {label: name for label, name in DATASET_PATHS.items() if (_repo_root() / name).exists()}
    if not available:
        st.sidebar.error("No extract found.")
        return None
    labels = list(available)
    if st.session_state.get("dataset_label") not in labels:
        st.session_state["dataset_label"] = labels[0]
    label = st.sidebar.radio(
        "Court scope",
        labels,
        index=labels.index(st.session_state["dataset_label"]),
    )
    st.session_state["dataset_label"] = label
    path = _repo_root() / available[label]
    st.sidebar.caption(
        f"Groups under {DEFAULT_MIN_GROUP_SIZE} proceedings are omitted. "
        "That floor is fixed in this app."
    )
    return _cached_report(path.name, path.stat().st_mtime_ns)


def _require_report() -> dict | None:
    render_limits()
    report = load_report()
    if report is None:
        st.error("Run `python3 data/pipeline.py` from the repo root, then reload this app.")
        render_footer()
        return None
    return report


def page_cohort() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Time in Limbo")
    st.subheader("What is in this cohort")
    excluded = report["excluded"]
    st.markdown(
        f"""
A row is one removal proceeding (`RMV`) from the team extract. The clock starts on the filing date
(`OSC_DATE`). If the proceeding has a completion date on or before the analysis date, that gap is
the duration and the proceeding counts as completed. If it is still open, the duration runs to the
analysis date and the proceeding stays in the data as censored.

The analysis date for this file is **{report['as_of']}**. Filings on or after **{report['cutoff']}**
are held out. Baselines are fit only on earlier filings and checked only on later ones.
        """
    )
    left, right = st.columns(2)
    left.metric("Proceedings analyzed", f"{report['analysis_rows']:,}")
    right.metric("Still open", f"{report['analysis_rows'] - report['train_completed'] - report['test_completed']:,}")
    st.markdown(
        f"""
- Rows in the extract: **{report['source_rows']:,}**
- Dropped because completion was before filing: **{excluded['completion_before_filing']:,}**
- Dropped because filing was after the analysis date: **{excluded['filed_after_as_of']:,}**
- Dropped as duplicate proceeding ids: **{excluded['duplicate_proceeding_id']:,}**
- Earlier filings, used to fit the baselines: **{report['train_rows']:,}**, of which **{report['train_completed']:,}** completed
- Later filings, used to check the baselines: **{report['test_rows']:,}**, of which **{report['test_completed']:,}** completed
        """
    )
    st.markdown(
        "The next pages show court and custody groups, then whether those earlier patterns "
        "still describe the later filings. Nothing here scores a person."
    )
    render_footer()


def page_groups() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Duration by group")
    note = next((item for item in report["notes"] if "365 days" in item and "detained" in item), None)
    if note:
        st.markdown(note)
    st.markdown(
        omission_sentence(report["custody_omitted"], report["court_omitted"], report["min_group_size"])
    )
    custody_curve = km_figure(report["custody_curves"], "Share still open, by custody status")
    if custody_curve is not None:
        st.plotly_chart(custody_curve)
    st.dataframe(_display_table(report["custody_table"]), hide_index=True, width="stretch")
    custody_bars = still_open_bars(report["custody_table"])
    if custody_bars is not None:
        st.plotly_chart(custody_bars)
    court_curve = km_figure(report["court_curves"], "Share still open, by court")
    if court_curve is not None:
        st.plotly_chart(court_curve)
    st.dataframe(_display_table(report["court_table"]), hide_index=True, width="stretch")
    render_footer()


def page_baselines() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Baseline check on later filings")
    st.markdown(
        """
The overall curve gives every later proceeding the same expected duration, so its C-index should
sit near 0.5. The custody and court curves are the baselines a later model has to beat. A higher
C-index means the baseline more often gave the longer time to the proceeding that lasted longer.

Absolute error uses only proceedings that already completed in the later cohort. Pending
proceedings are left out of that average, so it tilts toward shorter cases. It is reported so
that bias stays visible. It is not the primary check.

Calibration asks whether the share still open, learned from earlier filings, matches the later
filings. A proceeding is included only when it was filed early enough to be followed for the
full horizon.
        """
    )
    for note in report["notes"]:
        if note.startswith("The Kaplan-Meier"):
            continue
        st.markdown(note)
    st.dataframe(_metrics_display(report["baseline_metrics"]), hide_index=True, width="stretch")
    figure = calibration_figure(report["calibration"], "custody_status", 365)
    if figure is not None:
        st.plotly_chart(figure)
    if not report["calibration"].empty:
        show = report["calibration"].copy()
        for column in ("predicted_still_open", "observed_still_open", "abs_gap", "brier"):
            show[column] = show[column].map(lambda value: f"{value:.3f}")
        st.dataframe(show, hide_index=True, width="stretch")
    render_footer()
