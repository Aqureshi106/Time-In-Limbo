"""Streamlit pages. Each page repeats the limits statement."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.charts import calibration_figure, hazard_ratio_figure, km_figure, outcome_bars, still_open_bars
from evaluation.constants import (
    DATASET_PATHS,
    DEFAULT_CUTOFF,
    DEFAULT_MIN_GROUP_SIZE,
    MODEL_OUTPUT_DIR,
    NATIONALITY_CHART_LIMIT,
    limits_statement,
)
from evaluation.model_results import (
    find_run,
    headline_points,
    load_model_results,
    period_display,
    ratio_display,
    reference_sentence,
    scores_table,
)
from evaluation.narrative import event_rule_sentence, median_note, omission_sentence
from evaluation.outcomes import OUTCOME_ORDER
from evaluation.report import (
    OUTCOME_INTRO,
    YEAR_CAVEAT,
    _display_table,
    _metrics_display,
    build_report,
    outcome_table,
    suppressed_sentence,
    year_intro,
)
from evaluation.summarize import chart_curves


MEDIAN_NOTE = "**Reading the median and average columns.** " + median_note()


def render_limits() -> None:
    st.markdown(
        (
            "<div style='border-left:4px solid #1f4e79;background:#eef3f8;"
            "padding:0.75rem 1rem;margin:0 0 1rem 0;line-height:1.45'>"
            f"{html.escape(limits_statement())}</div>"
        ),
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.caption("Not legal advice. This app has no individual case lookup.")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@st.cache_data(max_entries=4, show_spinner="Building the group-level summary…")
def _cached_report(csv_name: str, mtime_ns: int) -> dict:
    del mtime_ns
    frame = pd.read_csv(_repo_root() / csv_name, low_memory=False)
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
        "That floor is not yet confirmed with the TA."
    )
    try:
        return _cached_report(path.name, path.stat().st_mtime_ns)
    except ValueError as exc:
        st.error(f"Could not load `{path.name}`: {exc}")
        return None


def _require_report() -> dict | None:
    render_limits()
    report = load_report()
    if report is None:
        if not any((_repo_root() / name).exists() for name in DATASET_PATHS.values()):
            st.error(
                "The wide analysis table is missing. From the repo root, run "
                "`python3 -m evaluation.provisional_table`, then reload this app."
            )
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
A row is one removal proceeding. `event` and `duration_days` come from the shared analysis table.
`event` = 1 means the proceeding was decided. `event` = 0 means it is censored: still pending, or
closed only because it changed venue or transferred. This page does not re-decide that rule.

The scope is the wide set: 26 Federal Plaza, Broadway, Varick, and Newark. Narrow would drop
Broadway and Varick, two of the three Manhattan courts.

The analysis date for this file is **{report['as_of']}**. {event_rule_sentence(report['event_rule_version'])}
Filings on or after **{report['cutoff']}**
are held out. Baselines are fit only on earlier filings and checked only on later ones.
        """
    )
    censored = report["analysis_rows"] - report["train_completed"] - report["test_completed"]
    left, right = st.columns(2)
    left.metric("Proceedings analyzed", f"{report['analysis_rows']:,}")
    right.metric("Censored", f"{censored:,}")
    st.markdown(
        f"""
- Rows in the table: **{report['source_rows']:,}**
- Dropped because completion was before filing: **{excluded['completion_before_filing']:,}**
- Dropped because filing was after the analysis date: **{excluded['filed_after_as_of']:,}**
- Dropped as duplicate proceeding ids: **{excluded['duplicate_proceeding_id']:,}**
- Dropped for an invalid event or duration: **{excluded['invalid_event'] + excluded['missing_duration'] + excluded['negative_duration']:,}**
- Earlier filings, used to fit the baselines: **{report['train_rows']:,}**, of which **{report['train_completed']:,}** were decided
- Later filings, used to check the baselines: **{report['test_rows']:,}**, of which **{report['test_completed']:,}** were decided
        """
    )
    st.markdown(
        "The next pages show court and custody groups, filings by year, how cases end at each court, "
        "nationality groups, the baseline check, and the survival "
        "model. Nationality is not a baseline input; the survival model uses it at the team's decision. "
        "Nothing here scores a person."
    )
    render_footer()


def page_groups() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Duration by group")
    note = next((item for item in report["notes"] if item.startswith("The Kaplan-Meier")), None)
    if note:
        st.markdown(note)
    st.markdown(
        omission_sentence(report["custody_omitted"], report["court_omitted"], report["min_group_size"])
    )
    st.markdown(MEDIAN_NOTE)
    custody_curve = km_figure(report["custody_curves"], "Share still open, by custody status")
    if custody_curve is not None:
        st.plotly_chart(custody_curve)
    if not report["custody_table"].empty:
        st.dataframe(_display_table(report["custody_table"]), hide_index=True, width="stretch")
    custody_bars = still_open_bars(report["custody_table"])
    if custody_bars is not None:
        st.plotly_chart(custody_bars)
    court_curve = km_figure(report["court_curves"], "Share still open, by court")
    if court_curve is not None:
        st.plotly_chart(court_curve)
    if not report["court_table"].empty:
        st.dataframe(_display_table(report["court_table"]), hide_index=True, width="stretch")
    render_footer()


def page_filing_year() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Duration by filing year")
    st.markdown("Is the wait getting longer? " + year_intro(report))
    if report["year_sentence"]:
        st.markdown(report["year_sentence"])
    st.markdown(YEAR_CAVEAT)
    figure = km_figure(report["year_curves"], "Share still open, by filing year")
    if figure is None:
        st.info("No filing year has been followed long enough to compare yet.")
    else:
        st.plotly_chart(figure)
    if not report["year_table"].empty:
        st.markdown(MEDIAN_NOTE)
        st.dataframe(_display_table(report["year_table"]), hide_index=True, width="stretch")
    render_footer()


def page_outcomes() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("How cases end, by court")
    st.markdown(OUTCOME_INTRO)
    if report["outcome_shares"].empty:
        st.info("This table has no decision codes (dec_code, other_comp, absentia), so outcomes cannot be shown.")
        render_footer()
        return
    if report["absentia_sentence"]:
        st.markdown(report["absentia_sentence"])
    note = suppressed_sentence(report["outcomes_suppressed"], report["min_group_size"])
    if note:
        st.caption(note)
    figure = outcome_bars(report["outcome_shares"], OUTCOME_ORDER)
    if figure is not None:
        st.plotly_chart(figure)
    st.dataframe(outcome_table(report["outcome_shares"]), hide_index=True, width="stretch")
    st.caption(
        "Only codes documented in the data key get their own category: X (removal order), F (failure to "
        "prosecute), C and T (change of venue, transfer). Every other judge decision, including relief "
        "granted (R) and termination (U), is grouped as other judge decision. \"Not shown\" means no cases, "
        f"or fewer than {report['min_group_size']}."
    )
    render_footer()


def page_nationality() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Nationality")
    st.markdown(
        f"""
This is a group description of how long proceedings stay open, by nationality. It is not a model
input, and it is not a claim about any person or country. Groups under {report['min_group_size']}
proceedings are omitted, and that floor is not yet confirmed with the TA.
        """
    )
    omitted = report["nationality_omitted"]
    if omitted == 0:
        st.markdown("No nationality group was omitted.")
    elif omitted == 1:
        st.markdown("1 nationality group was omitted. Its name and size are not shown.")
    else:
        st.markdown(
            f"{omitted} nationality groups were omitted. Their names and sizes are not shown."
        )
    curves = chart_curves(
        report["nationality_table"], report["nationality_curves"], NATIONALITY_CHART_LIMIT
    )
    n_published = len(report["nationality_table"])
    chart_title = (
        f"Share still open, {NATIONALITY_CHART_LIMIT} largest nationality groups"
        if n_published > NATIONALITY_CHART_LIMIT
        else "Share still open, by nationality"
    )
    figure = km_figure(curves, chart_title)
    if figure is not None:
        st.plotly_chart(figure)
    st.markdown(MEDIAN_NOTE)
    if not report["nationality_table"].empty:
        st.dataframe(_display_table(report["nationality_table"]), hide_index=True, width="stretch")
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

Absolute error uses only decided proceedings in the later cohort whose baseline group reached a
finite median. Censored proceedings and unreached medians are left out of that average, so it
tilts toward shorter cases. It is reported so that bias stays visible. It is not the primary check.

Calibration asks whether the share still open, learned from earlier filings, matches the later
filings. A proceeding is included only when it was filed early enough to be followed for the
full horizon and was not censored before it.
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


def page_model() -> None:
    render_limits()
    st.title("Survival model")
    results = load_model_results(_repo_root() / MODEL_OUTPUT_DIR)
    if results is None or not results["runs"]:
        st.info(
            "The survival model has not been run on this machine yet. From the repo root, run "
            "`python -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30`, "
            "then reload this page. It takes a few minutes."
        )
        render_footer()
        return
    main_run = find_run(results, "main", "with_demographics") or results["runs"][0]

    st.markdown(
        """
How long does a removal case stay open, and what goes along with a faster or slower decision?
About half of these cases are still open, so we use **survival analysis**: it counts every
open case for as long as we have watched it, instead of dropping it or guessing when it will end.
        """
    )
    st.subheader("The short version")
    st.markdown("\n".join(f"- {point}" for point in headline_points(results, main_run)))

    charts = results.get("charts", {})
    if "court" in charts:
        st.subheader("Same city, very different waits")
        st.image(str(charts["court"]))
        st.markdown(
            "Each line follows every case filed at one court. It starts at 100% on the filing day and "
            "drops as cases are decided, so **a line that falls faster means a court that decides "
            "sooner**. Broadway and Varick are in Manhattan like 26 Federal Plaza, yet their cases are "
            "decided much sooner. Newark keeps the most cases waiting."
        )
    if "attorney" in charts:
        st.subheader("Cases with an attorney wait longer")
        st.image(str(charts["attorney"]))
        st.markdown(
            "Cases with an attorney on record stay open longer. That does not mean attorneys slow "
            "cases down: people with attorneys often apply for asylum or other relief, which takes more "
            "hearings, and a long case has more time to pick up an attorney along the way."
        )

    st.subheader("Does the model beat a simple baseline?")
    st.markdown(
        f"""
We fit on cases filed before **{results['split']}** and score on cases filed after it, the same
split as the baseline check. Follow-up ends on **{results['as_of']}**. The score is the **C-index**:
pick two cases, and it is the share of the time the model correctly says which one is decided first.
0.5 is a coin flip. The baseline gives every case the curve of its court x custody group and ranks
by the share of that group still open at 365 days.

A judge decision or a failure to prosecute (F) counts as decided, and everything else is censored,
including administrative closure (A). The baseline check page uses the shared provisional rule,
which also counts A as decided, so compare the model with the baseline in this table, not with the
numbers on that page. These results were written on {results['written']}.
        """
    )
    st.dataframe(scores_table(results), hide_index=True, width="stretch")

    st.subheader("What goes along with a faster or slower decision")
    choice = st.radio(
        "Model",
        ["With nationality and language", "Without nationality and language"],
        horizontal=True,
    )
    features = "with_demographics" if choice.startswith("With ") else "no_demographics"
    run = find_run(results, "main", features) or main_run
    ratios = run["ratios"]
    if ratios.empty:
        st.warning("The hazard ratio file for this run is missing. Run the model again.")
    else:
        core = ratios.loc[~ratios["demographic"]]
        st.markdown(
            "A **hazard ratio** says how fast cases reach a decision compared with a reference group. "
            "2 means about twice as fast, 0.5 about half as fast, and 1 the same pace. "
            f"{reference_sentence(run)}"
        )
        figure = hazard_ratio_figure(core, "Hazard ratios, court, custody and attorney")
        if figure is not None:
            st.plotly_chart(figure)
        st.dataframe(ratio_display(core), hide_index=True, width="stretch")
        st.markdown(
            """
- **Court** differences shrink a little once nationality and language are in the model, so part of
  a court's pace comes from who is filed there.
- **Attorney on record** is a snapshot taken at extract time, so longer proceedings have more time
  to get one. It is an association.
- **Detained** proceedings often end in a transfer to a court outside this scope. They count as
  censored here, so detention looks slower when many of those cases are decided elsewhere.
            """
        )
        demographic = ratios.loc[ratios["demographic"]]
        if not demographic.empty:
            with st.expander(f"Nationality and language hazard ratios ({len(demographic)} levels)"):
                st.markdown(
                    "The team decided to include nationality and language as model inputs. These ratios "
                    "are **associations, not evidence of discrimination**. Nationality goes along with the "
                    "kind of relief sought, country-specific programs, access to attorneys and interpreter "
                    "availability, none of which the model sees. Nationality and language are correlated, "
                    "so do not read their ratios one at a time. Levels with fewer than "
                    f"{DEFAULT_MIN_GROUP_SIZE} training proceedings have no ratio of their own."
                )
                st.dataframe(
                    ratio_display(demographic.sort_values("hazard_ratio")),
                    hide_index=True,
                    width="stretch",
                )

    periods = results.get("periods", pd.DataFrame())
    if not periods.empty:
        st.subheader("Do these effects hold over time?")
        st.markdown(
            "A Cox model gives each input one ratio for a case's whole life. To check that, we fit it "
            "twice on the training cases: once on the first year after filing, and once on the cases "
            "still open after a year (court, custody and attorney only). The direction holds for court "
            "and attorney, but the size changes, so **read the single ratios above as averages over a "
            "case's life, not fixed multipliers**. The C-index is a ranking check and does not rely on "
            "this assumption."
        )
        st.dataframe(period_display(periods), hide_index=True, width="stretch")
    else:
        st.caption(
            "Effects change over time: read each ratio as an average over a case's life. Run the model "
            "again to see the first-year and later ratios."
        )
    render_footer()
