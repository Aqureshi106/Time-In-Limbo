"""Streamlit pages for the group-level analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.dashboard_snapshot import SNAPSHOT_PATH, read_snapshot
from evaluation.charts import (
    c_index_figure,
    calibration_figure,
    hazard_ratio_figure,
    km_figure,
    outcome_bars,
    period_ratio_figure,
    released_outcome_bars,
    volume_bars,
)
from evaluation.constants import (
    DATASET_PATHS,
    DAYS_PER_MONTH,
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
from evaluation.narrative import CUSTODY_CURVE_NOTE, event_rule_sentence, median_note, omission_sentence
from evaluation.nationality import STORY_LABEL, STORY_NOTE, fictional_stories, nationality_volume_map
from evaluation.outcomes import (
    OUTCOME_ORDER, PENDING_OUTCOME, RELEASED_OUTCOME_INTRO, released_outcome_sentence,
)
from evaluation.report import (
    AVERAGE_COLUMN,
    BASELINE_LABELS,
    MEDIAN_COLUMN,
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


def show_chart(figure, *, key: str) -> None:
    with st.container(border=True, key=f"chart-panel-{key}"):
        st.plotly_chart(figure, theme=None, key=key, config={"displaylogo": False, "scrollZoom": False})


def render_footer() -> None:
    with st.expander("Scope and limitations"):
        st.markdown(limits_statement())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@st.cache_data(max_entries=4, show_spinner="Building the group-level summary…")
def _cached_report(csv_name: str, mtime_ns: int) -> dict:
    """Build the aggregate views for this version of the analysis extract."""
    del mtime_ns
    frame = pd.read_csv(_repo_root() / csv_name, low_memory=False)
    return build_report(frame, cutoff=DEFAULT_CUTOFF, min_group_size=DEFAULT_MIN_GROUP_SIZE)


@st.cache_data(max_entries=2, show_spinner=False)
def _cached_snapshot(path: Path, mtime_ns: int) -> dict:
    del mtime_ns
    return read_snapshot(path)


def _bundled_snapshot() -> dict | None:
    path = _repo_root() / SNAPSHOT_PATH
    if not path.is_file():
        return None
    try:
        return _cached_snapshot(path, path.stat().st_mtime_ns)
    except (OSError, EOFError, KeyError, ValueError) as exc:
        st.error(f"Could not read the bundled dashboard results: {exc}")
        return None


def load_report() -> dict | None:
    available = {label: name for label, name in DATASET_PATHS.items() if (_repo_root() / name).exists()}
    if not available:
        snapshot = _bundled_snapshot()
        return snapshot["report"] if snapshot is not None else None
    labels = list(available)
    label = labels[0]
    if len(labels) > 1:
        current = st.session_state.get("dataset_label")
        label = st.sidebar.radio("Court scope", labels, index=labels.index(current) if current in labels else 0)
        st.session_state["dataset_label"] = label
    path = _repo_root() / available[label]
    try:
        return _cached_report(path.name, path.stat().st_mtime_ns)
    except ValueError as exc:
        st.error(f"Could not load `{path.name}`: {exc}")
        return None


def _require_report() -> dict | None:
    report = load_report()
    if report is None:
        if not (_repo_root() / SNAPSHOT_PATH).is_file() and not any(
            (_repo_root() / name).exists() for name in DATASET_PATHS.values()
        ):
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
    analysis_date = pd.Timestamp(report["as_of"])
    with st.container(key="overview-intro"):
        st.title("Time in Limbo")
        st.markdown("How long do removal proceedings stay open?")
        st.caption(f"NYC-area immigration courts · Data through {analysis_date:%B} {analysis_date.day}, {analysis_date.year}")
    excluded = report["excluded"]
    decided = report["train_completed"] + report["test_completed"]
    censored = report["analysis_rows"] - decided
    total, completed, incomplete = st.columns(3)
    total.metric("Proceedings analyzed", f"{report['analysis_rows']:,}", border=True)
    completed.metric("Counted as decided", f"{decided:,}", border=True)
    incomplete.metric(
        "Censored", f"{censored:,}", border=True,
        help="Includes proceedings still pending at the cutoff and proceedings followed up to a transfer or change of venue.",
    )
    split_counts = pd.DataFrame(
        {"label": ["Earlier filings", "Later filings"], "n": [report["train_rows"], report["test_rows"]]}
    )
    show_chart(volume_bars(split_counts, "Proceedings by filing cohort"), key="cohort-volume")
    st.caption(
        "The cohort covers 26 Federal Plaza, Broadway, Varick, and Newark. Earlier filings fit the "
        "baselines. Later filings test them."
    )
    stories = fictional_stories(report["nationality_table"])
    if stories:
        st.subheader("What the wait can feel like")
        st.caption(STORY_NOTE)
        for offset in range(0, len(stories), 2):
            columns = st.columns(2)
            for column, (name, nationality, story) in zip(columns, stories[offset:offset + 2]):
                with column.container(border=True):
                    st.caption(STORY_LABEL)
                    st.markdown(f"**{name} · {nationality}**")
                    st.markdown(story)

    with st.expander("Cohort definition, counts, and exclusions"):
        st.markdown(
            f"""
Each row is one removal proceeding. The curves count pending proceedings up to the cutoff and
follow transfers and venue changes up to the date they moved.
{event_rule_sentence(report['event_rule_version'])}
Filings on or after **{report['cutoff']}** are held out for baseline testing.

- Rows in the table: **{report['source_rows']:,}**
- Dropped because completion was before filing: **{excluded['completion_before_filing']:,}**
- Dropped because filing was after the analysis date: **{excluded['filed_after_as_of']:,}**
- Dropped as duplicate proceeding ids: **{excluded['duplicate_proceeding_id']:,}**
- Dropped for an invalid event or duration: **{excluded['invalid_event'] + excluded['missing_duration'] + excluded['negative_duration']:,}**
- Earlier filings, used to fit the baselines: **{report['train_rows']:,}**, of which **{report['train_completed']:,}** were decided
- Later filings, used to check the baselines: **{report['test_rows']:,}**, of which **{report['test_completed']:,}** were decided
            """
        )
    render_footer()


def page_groups() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Duration by group")
    by = st.radio("Group by", ["Court", "Custody status"], horizontal=True)
    key = "court" if by == "Court" else "custody"
    table = report[f"{key}_table"]
    custody_followup = key == "custody" and "last_supported_day" in table
    figure = km_figure(
        report[f"{key}_curves"], f"Share still open, by {by.lower()}", summary=table if custody_followup else None
    )
    if figure is None:
        st.info("No group met the minimum size for this view.")
    else:
        show_chart(figure, key="group-duration")
        caption = "Hover over the 12- and 24-month dots for estimates."
        if custody_followup:
            caption = f"{CUSTODY_CURVE_NOTE} Hover over the 12- and 24-month dots for estimates and counts."
        st.caption(f"{caption} The dashed 50% line marks the median where a curve reaches it.")
    if not table.empty:
        show_chart(volume_bars(table, f"Proceedings by {by.lower()}"), key="group-volume")
        with st.expander("Duration estimates and counts"):
            st.caption(MEDIAN_NOTE)
            columns = None
            if custody_followup:
                columns = {
                    "Group": st.column_config.TextColumn(width=115),
                    MEDIAN_COLUMN: st.column_config.TextColumn(width=275),
                    AVERAGE_COLUMN: st.column_config.TextColumn("Avg. months, first 3 years", width=170),
                }
            st.dataframe(_display_table(table), column_config=columns, hide_index=True, width="stretch")
    if report["custody_omitted"] or report["court_omitted"]:
        st.caption(omission_sentence(report["custody_omitted"], report["court_omitted"], report["min_group_size"]))
    render_footer()


def page_filing_year() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Duration by filing year")
    if report["year_sentence"]:
        st.markdown(report["year_sentence"])
    figure = km_figure(report["year_curves"], "Share still open, by filing year")
    if figure is None:
        st.info("No filing year has been followed long enough to compare yet.")
    else:
        show_chart(figure, key="filing-year-duration")
        show_chart(volume_bars(report["year_table"], "Proceedings by eligible filing year"), key="filing-year-volume")
        with st.expander("Duration estimates and counts"):
            st.markdown(year_intro(report))
            st.markdown(YEAR_CAVEAT)
            st.caption(MEDIAN_NOTE)
            st.dataframe(_display_table(report["year_table"]), hide_index=True, width="stretch")
    render_footer()


def page_outcomes() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("How cases end")
    view = st.radio("Outcome view", ["By court", "Released custody group"], horizontal=True)
    if view == "Released custody group":
        shares = report["released_outcome_shares"]
        figure = released_outcome_bars(shares, PENDING_OUTCOME)
        if figure is None:
            st.info("Released outcomes are unavailable for this cohort or below the disclosure threshold.")
        else:
            summary = released_outcome_sentence(shares)
            if summary:
                st.markdown(summary)
            show_chart(figure, key="released-outcomes")
        st.caption(RELEASED_OUTCOME_INTRO)
        if report["released_outcomes_suppressed"]:
            st.caption("Some Released outcome counts are withheld under the disclosure threshold.")
        render_footer()
        return
    if report["outcome_shares"].empty:
        st.info("Court outcomes are unavailable for this cohort or below the disclosure threshold.")
        render_footer()
        return
    if report["absentia_sentence"]:
        st.markdown(report["absentia_sentence"])
    note = suppressed_sentence(report["outcomes_suppressed"], report["min_group_size"])
    if note:
        st.caption(note)
    show_chart(outcome_bars(report["outcome_shares"], OUTCOME_ORDER), key="court-outcomes")
    st.caption(OUTCOME_INTRO)
    with st.expander("Court outcome counts and coding"):
        st.caption(
            "The chart groups relief grants, terminations, and other judge decisions together. "
            f"The table marks zero counts and counts under {report['min_group_size']} as “Not shown.”"
        )
        st.dataframe(outcome_table(report["outcome_shares"]), hide_index=True, width="stretch")
    render_footer()


def page_nationality() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Nationality")
    table = report["nationality_table"]
    volume_map, unmapped = nationality_volume_map(table)
    if volume_map is not None:
        show_chart(volume_map, key="nationality_volume")
        st.caption(
            "Counts are proceedings in the selected courts by recorded nationality. Gray means no published count. "
            "[Made with Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/)."
        )
    else:
        st.info("No published nationality group could be placed on the map.")
    if not unmapped.empty:
        labels = ", ".join(f"{row.label} ({row.n:,})" for row in unmapped.itertuples(index=False))
        st.caption(f"Published groups outside the map: {labels}.")

    curves = chart_curves(
        table, report["nationality_curves"], NATIONALITY_CHART_LIMIT
    )
    n_published = len(table)
    chart_title = (
        f"Share still open, {NATIONALITY_CHART_LIMIT} largest nationality groups"
        if n_published > NATIONALITY_CHART_LIMIT
        else "Share still open, by nationality"
    )
    figure = km_figure(curves, chart_title)
    if figure is not None:
        show_chart(figure, key="nationality-duration")
    if not table.empty:
        with st.expander("Nationality figures"):
            st.markdown(MEDIAN_NOTE)
            st.dataframe(_display_table(table), hide_index=True, width="stretch")
    render_footer()


def page_baselines() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Baseline check on later filings")
    st.markdown("The baselines learn from earlier filings. These charts show how they performed on later filings.")
    scores = report["baseline_metrics"].assign(label=lambda table: table["baseline"].map(BASELINE_LABELS))
    scores_figure = c_index_figure(scores, "Baseline C-index on later filings")
    if scores_figure is not None:
        show_chart(scores_figure, key="baseline-score")
    figure = calibration_figure(report["calibration"], "custody_status", 365)
    if figure is not None:
        show_chart(figure, key="baseline-calibration")
    with st.expander("How the baselines were checked"):
        st.markdown(
            """
A C-index of 0.5 is the benchmark for giving every proceeding the same expected duration.
Higher scores indicate that the baseline more often ranked comparable proceedings in the right order.
Absolute error uses decided proceedings whose group reached a finite median, which gives shorter
proceedings more weight.

Calibration compares the predicted and observed share still open among proceedings with enough follow-up.
            """
        )
        for note in report["notes"]:
            if not note.startswith("The Kaplan-Meier"):
                st.markdown(note)
        st.dataframe(_metrics_display(report["baseline_metrics"]), hide_index=True, width="stretch")
        if not report["calibration"].empty:
            show = report["calibration"].copy()
            show["Follow-up (months)"] = show.pop("horizon_days") / DAYS_PER_MONTH
            for column in ("predicted_still_open", "observed_still_open", "abs_gap", "brier"):
                show[column] = show[column].map(lambda value: f"{value:.3f}")
            st.dataframe(show, hide_index=True, width="stretch")
    render_footer()


def page_model() -> None:
    st.title("Cox Model")
    results = load_model_results(_repo_root() / MODEL_OUTPUT_DIR)
    if results is None or not results["runs"]:
        snapshot = _bundled_snapshot()
        if snapshot is not None:
            results = snapshot["model"]
    if results is None or not results["runs"]:
        st.info(
            "The Cox model has not been run on this machine yet. From the repo root, run "
            "`python -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30`, "
            "then reload this page. It takes a few minutes."
        )
        render_footer()
        return
    main_run = find_run(results, "main", "with_demographics") or results["runs"][0]

    st.subheader("Does the model beat a simple baseline?")
    st.markdown(
        "The C-index measures how often each approach correctly orders comparable proceedings by time to decision."
    )
    scores = [{"label": "Court × custody baseline", "c_index": main_run.get("c_index_km_court_custody")}]
    for feature_set, label in (
        ("no_demographics", "Cox · Court, custody, attorney"),
        ("with_demographics", "Cox · With nationality and language"),
    ):
        score_run = find_run(results, main_run["rule"], feature_set)
        if score_run is not None:
            scores.append({"label": label, "c_index": score_run.get("c_index_cox")})
    score_figure = c_index_figure(pd.DataFrame(scores), "Model and baseline C-index on later filings")
    if score_figure is not None:
        show_chart(score_figure, key="model-score")
    with st.expander("Model scores, data split, and decision rules"):
        st.markdown(
            f"""
We train on filings before **{results['split']}** and evaluate on later filings through **{results['as_of']}**.
The baseline ranks proceedings by the estimated share still open at one year for their court and custody group.

The main model counts judge decisions and failure to prosecute (F) as events. The separate Baseline check
page uses the provisional rule, which also counts administrative closures (A). The comparison above uses
the model’s rule for both approaches. Results were written on {results['written']}.
            """
        )
        st.dataframe(scores_table(results), hide_index=True, width="stretch")

    st.subheader("The short version")
    st.markdown("\n".join(f"- {point}" for point in headline_points(results, main_run)))

    charts = results.get("charts", {})
    if "attorney" in charts:
        st.subheader("Cases with an attorney wait longer")
        attorney_chart = charts["attorney"]
        with st.container(border=True):
            st.image(str(attorney_chart) if isinstance(attorney_chart, Path) else attorney_chart)
        st.caption(
            "Attorney status is recorded at extract time. Longer proceedings give people more time to acquire counsel."
        )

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
            show_chart(figure, key="model-hazard-ratios")
        with st.expander("Core hazard ratios and confidence intervals"):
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
        show_chart(period_ratio_figure(periods), key="model-period-ratios")
        with st.expander("First-year and later hazard ratios"):
            st.dataframe(period_display(periods), hide_index=True, width="stretch")
    else:
        st.caption(
            "Effects change over time: read each ratio as an average over a case's life. Run the model "
            "again to see the first-year and later ratios."
        )
    render_footer()
