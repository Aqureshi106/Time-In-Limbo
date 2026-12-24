"""Streamlit pages for the group-level analysis."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import pandas as pd
import streamlit as st

from app.dashboard_snapshot import SNAPSHOT_PATH, read_snapshot
from app.judge_context import VIEWS, render_context
from evaluation.charts import (
    c_index_figure,
    calibration_figure,
    hazard_ratio_figure,
    judge_bars,
    km_figure,
    outcome_bars,
    period_ratio_figure,
    released_outcome_bars,
    volume_bars,
)
from evaluation.constants import (
    COURT_LABELS,
    DATASET_PATHS,
    DEFAULT_CUTOFF,
    DEFAULT_MIN_GROUP_SIZE,
    JUDGE_DIRECTORIES,
    MODEL_OUTPUT_DIR,
    NATIONALITY_CHART_LIMIT,
    limits_statement,
)
from evaluation.court_stories import COURT_STORIES, STORY_HEADING, STORY_NOTE
from evaluation.judicial_decisions import OUTCOMES, SNAPSHOT as JUDICIAL_SNAPSHOT
from evaluation.model_results import (
    find_run,
    headline_points,
    load_model_results,
    period_display,
    ratio_display,
    reference_sentence,
    scores_table,
)
from evaluation.narrative import CUSTODY_CURVE_NOTE, median_note, omission_sentence
from evaluation.nationality import nationality_volume_map
from evaluation.outcomes import (
    OUTCOME_ORDER, PENDING_OUTCOME, RELEASED_OUTCOME_INTRO, released_outcome_sentence,
)
from evaluation.report import (
    AVERAGE_COLUMN,
    BASELINE_LABELS,
    MEDIAN_COLUMN,
    OUTCOME_INTRO,
    YEAR_CAVEAT,
    _calibration_display,
    _display_table,
    _metrics_display,
    build_report,
    outcome_table,
    suppressed_sentence,
    year_intro,
)
from evaluation.summarize import chart_curves


MEDIAN_NOTE = median_note()


def show_chart(figure, *, key: str) -> None:
    with st.container(border=True, key=f"chart-panel-{key}"):
        st.plotly_chart(figure, theme=None, key=key, config={"displaylogo": False, "scrollZoom": False})


def render_footer() -> None:
    with st.expander("What these numbers can tell us"):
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
    except (OSError, EOFError, KeyError, ValueError, zlib.error) as exc:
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
        st.markdown("How long do people wait for immigration courts to resolve their cases?")
        st.caption(f"Four courts in Manhattan and Newark · Data through {analysis_date:%B} {analysis_date.day}, {analysis_date.year}")
    excluded = report["excluded"]
    decided = report["train_completed"] + report["test_completed"]
    censored = report["analysis_rows"] - decided
    total, completed, incomplete = st.columns(3)
    total.metric("Total proceedings", f"{report['analysis_rows']:,}", border=True,
                 help="Each record tracks one removal proceeding. A person can have more than one.")
    completed.metric("Decisions and other closures", f"{decided:,}", border=True,
                     help="Includes recorded decisions and closures for reasons other than a move to another court.")
    incomplete.metric(
        "Pending or moved to another court", f"{censored:,}", border=True,
        help="We follow these proceedings until the data ends or the case moves to another court.",
    )
    split_date = pd.Timestamp(report["cutoff"])
    split_label = f"{split_date:%b} {split_date.day}, {split_date.year}"
    split_counts = pd.DataFrame(
        {"label": [f"Before {split_label}", f"From {split_label}"], "n": [report["train_rows"], report["test_rows"]]}
    )
    show_chart(volume_bars(split_counts, "When were the cases filed?", largest_first=False), key="cohort-volume")
    st.caption(
        "We used earlier filings to estimate wait times and later filings to check those estimates. "
        "Each proceeding counts once. One person can have several proceedings."
    )
    st.subheader(STORY_HEADING)
    st.caption(STORY_NOTE)
    for offset in range(0, len(COURT_STORIES), 2):
        for column, story in zip(st.columns(2), COURT_STORIES[offset:offset + 2]):
            with column.container(border=True, key=f"court-story-{story.court}"):
                st.caption(COURT_LABELS[story.court])
                st.markdown(f"**{story.title}**")
                st.markdown(story.account)
                st.caption(" · ".join(f"[{name}]({url})" for name, url in story.sources))

    with st.expander("Which cases did we count?"):
        st.markdown(
            f"""
These public court records cover removal proceedings at 26 Federal Plaza, 290 Broadway, 201 Varick Street
and Newark. In a removal proceeding, the immigration court considers whether a person may stay in the U.S.
We measure time from filing. If a case moves courts, we count only the time up to that move.

We started with **{report['source_rows']:,} records** and excluded the following.

- **{excluded['completion_before_filing']:,}** with an end date before filing
- **{excluded['filed_after_as_of']:,}** filed after the last date covered
- **{excluded['duplicate_proceeding_id']:,}** duplicate proceedings
- **{excluded['invalid_event'] + excluded['missing_duration'] + excluded['negative_duration']:,}** with missing or invalid timing or outcome information

The earlier filings include **{report['train_completed']:,}** decisions and other closures.
The later filings include **{report['test_completed']:,}**. The recording rule is `{report['event_rule_version']}`.
            """
        )
    render_footer()


def page_groups() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Wait times by group")
    by = st.radio("Compare cases by", ["Court", "Custody status"], horizontal=True)
    key = "court" if by == "Court" else "custody"
    table = report[f"{key}_table"]
    custody_followup = key == "custody" and "last_supported_day" in table
    st.markdown("A higher line means a larger share of cases were still open at that point.")
    if key == "custody":
        st.caption("Time starts at filing. The custody label alone cannot tell us how long someone spent in detention.")
    title = "Cases still open by court" if key == "court" else "Cases still open by custody"
    figure = km_figure(report[f"{key}_curves"], title, summary=table if custody_followup else None)
    if figure is None:
        st.info("There are too few cases to show a comparison.")
    else:
        show_chart(figure, key="group-duration")
        caption = "Hover over the 12- and 24-month dots for estimates."
        if custody_followup:
            caption = (
                f"{CUSTODY_CURVE_NOTE} Hover over the 12- and 24-month dots for estimates. "
                "The count shows how many cases we could still follow at that point."
            )
        st.caption(f"{caption} Where a line crosses 50%, half the cases are estimated to be closed.")
        # Compare only points within the same follow-up limits as the displayed lines.
        year_two = table.loc[table.get("last_supported_day", table["last_followup_day"]) >= 730]
        if len(year_two) > 1 and year_two["still_open_at_730"].nunique() > 1:
            ordered = year_two.sort_values("still_open_at_730")
            low, high = ordered.iloc[0], ordered.iloc[-1]
            st.markdown(
                f"At **24 months**, the estimated share still open ranged from "
                f"**{low['still_open_at_730']:.1%}** for {low['label']} "
                f"to **{high['still_open_at_730']:.1%}** for {high['label']}."
            )
    if key == "court":
        with st.expander("Who are the immigration judges at each court?"):
            st.markdown(
                "The Justice Department lists judges under **Immigration Judges** on each court’s page. "
                "These are current directories. Cases can change hands, and the time a case took cannot "
                "tell us which judge, if any, caused a delay."
            )
            st.markdown(" · ".join(f"[{COURT_LABELS[code]}]({url})" for code, url in JUDGE_DIRECTORIES.items()))
    if not table.empty:
        show_chart(volume_bars(table, f"Cases by {by.lower()}"), key="group-volume")
        with st.expander("Wait times and case counts"):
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
    st.title("Wait times by filing year")
    if report["year_sentence"]:
        st.markdown(report["year_sentence"])
    figure = km_figure(report["year_curves"], "Cases still open by filing year")
    if figure is None:
        st.info("No filing year has been followed long enough to compare yet.")
    else:
        show_chart(figure, key="filing-year-duration")
        st.caption("Compare the lines at 12 months to see how many cases were still open a year after filing. Each year shown has at least a full year of follow-up.")
        show_chart(volume_bars(report["year_table"], "Cases filed each year", largest_first=False), key="filing-year-volume")
        with st.expander("Wait times and case counts"):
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
            st.info("There are too few cases marked Released to show a breakdown.")
        else:
            summary = released_outcome_sentence(shares)
            if summary:
                st.markdown(summary)
            show_chart(figure, key="released-outcomes")
        st.caption(RELEASED_OUTCOME_INTRO)
        if report["released_outcomes_suppressed"]:
            st.caption("We hide small counts to protect privacy, so the percentages may add up to less than 100%.")
        render_footer()
        return
    if report["outcome_shares"].empty:
        st.info("There are too few recorded outcomes to compare the courts.")
        render_footer()
        return
    if report["absentia_sentence"]:
        st.markdown(report["absentia_sentence"])
    note = suppressed_sentence(report["outcomes_suppressed"], report["min_group_size"])
    if note:
        st.caption(note)
    show_chart(outcome_bars(report["outcome_shares"], OUTCOME_ORDER), key="court-outcomes")
    st.caption(OUTCOME_INTRO)
    with st.expander("Case counts and what the categories mean"):
        st.caption(
            "A removal order directs a person to leave the U.S. Other judge decisions include "
            "granting relief from removal or ending the proceeding. "
            f"“Not shown” means zero or fewer than {report['min_group_size']} cases."
        )
        st.dataframe(outcome_table(report["outcome_shares"]), hide_index=True, width="stretch")
    render_footer()


def _keep_judge_view() -> None:
    """Streamlit clears the selection when someone clicks the open view again. Put it back."""
    if st.session_state["judge-view"] is None:
        st.session_state["judge-view"] = st.session_state["judge-view-open"]


def page_judges() -> None:
    st.title("Decisions by judge")
    path = _repo_root() / JUDICIAL_SNAPSHOT
    if not path.is_file():
        st.info("The published judge comparison is unavailable.")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    courts = data["courts"]
    st.session_state.setdefault("judge-view", "O")
    view = st.segmented_control("Explore judge decisions", list(VIEWS), format_func=VIEWS.get,
                                key="judge-view", on_change=_keep_judge_view, label_visibility="collapsed")
    st.session_state["judge-view-open"] = view
    if view != "O":
        render_context(_repo_root(), data, view, show_chart)
        render_footer()
        return
    st.markdown(
        "We count decisions where **the same judge** appears on the case and the hearing that ended it. "
        "A removal order alone cannot tell us whether someone was deported."
    )
    left, right = st.columns([2, 3])
    code = left.selectbox("Court", [c for c in COURT_LABELS if c in courts],
                          format_func=COURT_LABELS.get, key="judge-court")
    key = right.selectbox("Outcome", list(OUTCOMES), format_func=OUTCOMES.get)
    court = courts[code]
    judges = court["judges"]
    matched, eligible = court["matched"].get(key), court["eligible"].get(key)
    show_share = False
    if key != "decisions":
        mode = st.radio("Compare by", ["Number of decisions", "Percentage of each judge’s decisions"],
                        horizontal=True, label_visibility="collapsed")
        show_share = mode.startswith("Percentage")
    label = OUTCOMES[key].lower() if key != "decisions" else "decisions"
    if matched and eligible:
        st.markdown(
            f"At **{COURT_LABELS[code]}**, we matched **{matched:,} of {eligible:,}** "
            f"{label} ({matched / eligible:.1%}) to a judge before hiding small counts."
        )
    st.caption(
        ("100% means every matched decision for this judge at this court had the selected outcome. "
         "The comparison excludes decisions outside hearings. " if show_share else "")
        + "Caseload, case type, attendance and time on the bench can all affect these figures."
    )
    rows = pd.DataFrame([
        {"judge": j["judge"], "decisions": j["decisions"], "count": j[key], "share": j[key] / j["decisions"]}
        for j in judges if key in j
    ])
    if not rows.empty:
        sort = "share" if show_share else "count"
        rows = rows.sort_values([sort, "decisions", "judge"], ascending=[False, False, True])
        show_all = len(rows) > 10 and st.checkbox(f"Show all {len(rows)} judges with published counts")
        chart_rows = rows if show_all else rows.head(10)
        show_chart(judge_bars(chart_rows, OUTCOMES[key], share=show_share), key="judge-decisions")
        st.caption(
            f"Showing {len(chart_rows)} of {len(rows)} judges with published counts, highest first. "
            "Some high or low percentages may be missing because we hide small counts."
        )
    else:
        st.info("No counts for this outcome meet the publication rules at this court.")
    if key == "absent":
        st.caption(
            "These orders are included in the removal orders total. The percentage uses all matched "
            "decisions, including those where the person attended."
        )
    with st.expander(f"Compare all outcomes for {len(judges)} judges"):
        st.caption(
            "Each row covers one judge at this court. Orders in the person’s absence are part of removal "
            "orders. Totals include other outcomes, such as voluntary departure."
        )
        labels = {"decisions": "All decisions", "removal": "Removal orders", "absent": "Of those, absent",
                  "relief": "Relief granted", "dismissed": "Dismissed", "terminated": "Terminated"}
        table = pd.DataFrame(judges).set_index("judge").reindex(columns=list(labels)).rename(columns=labels)
        table.index.name = "Judge"
        st.dataframe(table.astype("Int64"), width="stretch", column_config={
            name: st.column_config.NumberColumn(format="localized") for name in labels.values()
        })
    floor = data["minimum"]
    st.caption(
        f"We show judges with at least {floor} matched decisions at this court. A missing value can mean zero, "
        f"fewer than {floor}, or a count hidden to prevent identifying a small group by subtraction."
    )
    with st.expander("Which cases and judges are included?"):
        st.markdown(
            f"We used removal proceedings filed from **{data['start']}** through **{data['cutoff']}** "
            "with a recorded judge decision by that date. We excluded pending cases, moves and other "
            "administrative closures. One person can have several proceedings."
        )
        st.markdown(
            "For each proceeding, we required one hearing marked **completed at the hearing** "
            "on the decision date (code 8B). The court, case and judge had to agree across both records. "
            "We excluded missing or conflicting names and assignments. The comparison misses decisions "
            "outside hearings. The records cannot confirm who signed an order, what happened "
            "on appeal or why the judge reached a decision."
        )
        st.markdown(
            "The court’s current directory may differ from its past assignments. "
            f"[{COURT_LABELS[code]} judge directory]({JUDGE_DIRECTORIES[code]}) · "
            "[EOIR data fields](https://www.justice.gov/eoir/page/file/eoir-case-data-code-key/dl) · "
            "[Hearing codes](https://www.justice.gov/eoir/policy-manual-eoir/part-VII/appendices/m) · "
            "[Public data](https://huggingface.co/datasets/Nason/eoir-database)"
        )
    render_footer()


def page_nationality() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Nationality")
    table = report["nationality_table"]
    if not table.empty:
        most = table.loc[table["n"].idxmax()]
        st.markdown(
            f"**{most['label']}** was the most common nationality in these four courts, "
            f"with **{most['n']:,}** proceedings. A person can have more than one proceeding."
        )
    volume_map, unmapped = nationality_volume_map(table)
    if volume_map is not None:
        show_chart(volume_map, key="nationality_volume")
        st.caption(
            "Darker blue means more proceedings. Hover over a country to see its count. Gray means no published count. "
            "[Made with Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/)."
        )
    else:
        st.info("No published nationality group could be placed on the map.")
    if not unmapped.empty:
        labels = ", ".join(f"{row.label} ({row.n:,})" for row in unmapped.itertuples(index=False))
        st.caption(f"The map also leaves out {labels}.")

    curves = chart_curves(
        table, report["nationality_curves"], NATIONALITY_CHART_LIMIT
    )
    n_published = len(table)
    figure = km_figure(curves, "Cases still open by nationality")
    if figure is not None:
        st.subheader("How do wait times compare?")
        scope = f"The lines show the {NATIONALITY_CHART_LIMIT} largest groups. " if n_published > NATIONALITY_CHART_LIMIT else ""
        st.markdown(
            f"{scope}Read each line at 12 or 24 months after filing. A higher line means a larger share "
            "of cases were still open. Select a country in the legend to hide or show its line."
        )
        show_chart(figure, key="nationality-duration")
        st.caption("Groups can differ in their courts, filing dates and access to lawyers. These lines cannot explain why waits differ.")
    if not table.empty:
        with st.expander("Wait times and case counts by nationality"):
            st.markdown(MEDIAN_NOTE)
            st.dataframe(_display_table(table), hide_index=True, width="stretch")
    render_footer()


def page_baselines() -> None:
    report = _require_report()
    if report is None:
        return
    st.title("Simple estimates")
    st.markdown(
        "Can earlier cases tell us which later cases took longer? We tried three ways to make an estimate. "
        "We used all earlier cases together, grouped them by court, or grouped them by custody status."
    )
    scores = report["baseline_metrics"].assign(label=lambda table: table["baseline"].map(BASELINE_LABELS))
    scores_figure = c_index_figure(scores, "Ranking scores for later cases")
    if scores_figure is not None:
        show_chart(scores_figure, key="baseline-score")
        st.caption(
            "Higher scores mean the estimate more often put two cases in the right order. "
            "The dashed line marks 50%, the score for giving every case the same estimate."
        )
    figure = calibration_figure(report["calibration"], "custody_status", 365)
    if figure is not None:
        st.subheader("How close were the one-year estimates?")
        st.markdown(
            "Compare the two bars for each custody group. A wider gap means the earlier cases "
            "were a poorer guide to how many later cases would still be open."
        )
        show_chart(figure, key="baseline-calibration")
        custody = report["calibration"]
        custody = custody.loc[(custody["baseline"] == "custody_status") & (custody["horizon_days"] == 365)]
        gap = custody.loc[custody["abs_gap"].idxmax()]
        st.markdown(
            f"**{gap['label']} had the largest gap.** Earlier cases suggested {gap['predicted_still_open']:.1%} "
            f"would still be open. The records showed {gap['observed_still_open']:.1%} among the "
            f"{int(gap['n_evaluable']):,} of {int(gap['n_group']):,} later cases we could check."
        )
        st.caption(
            "This check excludes cases filed too recently or moved before the year ended. "
            "The wait-time charts use all filing years and count time up to a move, so the percentages can differ."
        )
    with st.expander("How we checked the estimates"):
        st.markdown(
            f"We used filings before {report['cutoff']} to estimate the time for half the cases in "
            "each group to close. We then checked the estimates against later filings. "
            "The ranking score (C-index) compares pairs where the records show which case closed sooner. "
            "Tied estimates earn half credit."
        )
        st.caption(
            "Average error measures how far the estimate was from the actual wait. We can only check "
            "closed cases with a usable estimate, so this measure favors shorter waits."
        )
        st.dataframe(_metrics_display(report["baseline_metrics"]), hide_index=True, width="stretch")
        if not report["calibration"].empty:
            st.caption(
                "The gap is the difference between the two percentages. The Brier score measures how close "
                "the estimated chances were to what happened in each case. Lower scores are better."
            )
            st.dataframe(_calibration_display(report["calibration"]), hide_index=True, width="stretch")
        for note in report["notes"]:
            if note.startswith("We can’t check"):
                st.caption(note)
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

    st.subheader("Which case took longer?")
    st.markdown(
        "The Cox model compares wait times while accounting for cases that are still open. "
        "We tested it on pairs of later cases where the records tell us which one ended first."
    )
    scores = [{"label": "Court and custody", "c_index": main_run.get("c_index_km_court_custody")}]
    for feature_set, label in (
        ("no_demographics", "Cox with 3 factors"),
        ("with_demographics", "Cox with 5 factors"),
    ):
        score_run = find_run(results, main_run["rule"], feature_set)
        if score_run is not None:
            scores.append({"label": label, "c_index": score_run.get("c_index_cox")})
    score_figure = c_index_figure(pd.DataFrame(scores), "Ranking cases by wait time")
    if score_figure is not None:
        show_chart(score_figure, key="model-score")
        st.caption(
            "Higher is better. The dashed line marks 50%, what you’d expect from guessing. "
            "Tied estimates earn half credit. This score cannot tell someone when their own case will end."
        )
    cox, simple = main_run.get("c_index_cox"), main_run.get("c_index_km_court_custody")
    if cox is not None and simple is not None:
        st.markdown(
            f"The Cox model scored **{cox:.1%}** compared with **{simple:.1%}** for court and custody alone. "
            "The three factors are court, custody status and whether a lawyer was on record. "
            "The five-factor model adds nationality and language."
        )
    with st.expander("How we calculated the ranking score"):
        st.markdown(
            f"We used filings before **{results['split']}** to build the model and checked later filings "
            f"through **{results['as_of']}**. The table shows the ranking score as a decimal (C-index). "
            "The simpler comparison groups cases by court and custody status together and uses the share "
            "still open after one year to rank their waits."
        )
        st.markdown(
            "Both methods above count judge decisions and closures for failure to prosecute. "
            "The table also shows what happens if we count only judge decisions. "
            "The Simple estimates page also counts administrative closures and checks one factor at a time."
        )
        st.dataframe(scores_table(results), hide_index=True, width="stretch")

    st.subheader("How do decision rates compare?")
    st.markdown(
        "Among similar cases still open after the same amount of time, how often did a court reach a decision? "
        "The chart summarizes the whole wait. **Differences between groups can change after the first year.**"
    )
    choice = st.radio(
        "Model",
        ["With nationality and language", "Without nationality and language"],
        horizontal=True,
    )
    features = "with_demographics" if choice.startswith("With ") else "no_demographics"
    run = find_run(results, "main", features) or main_run
    ratios = run["ratios"]
    if ratios.empty:
        st.warning("Decision rates are unavailable for this model.")
    else:
        core = ratios.loc[~ratios["demographic"]]
        st.markdown(
            "At **1×** the decision rates are equal. At **2×** the rate is twice as high. "
            "That does not mean each case takes half as long. "
            f"{reference_sentence(run)}"
        )
        figure = hazard_ratio_figure(core, "Relative decision rates")
        if figure is not None:
            show_chart(figure, key="model-hazard-ratios")
            st.caption("Each dot is an estimate. The thin bars show its uncertainty (95% confidence interval).")
        points = headline_points(run)
        if points:
            st.markdown("\n".join(f"- {point}" for point in points))
        st.caption(
            "We stop following cases when they move. A decision elsewhere may be missing, especially for "
            "people in detention. Court differences cannot establish that an individual judge caused a delay."
        )
        with st.expander("Decision rates and uncertainty"):
            st.caption("The hazard ratio is the decision rate divided by the comparison group’s rate.")
            st.dataframe(ratio_display(core), hide_index=True, width="stretch")
        demographic = ratios.loc[ratios["demographic"]]
        if not demographic.empty:
            with st.expander("Decision rates by nationality and language"):
                st.markdown(
                    "Nationality and language often overlap. The model cannot account for every difference in "
                    "the type of relief sought, legal help or interpreter availability. These results cannot "
                    "establish discrimination. We group together categories with fewer than "
                    f"{DEFAULT_MIN_GROUP_SIZE} earlier proceedings."
                )
                st.dataframe(ratio_display(demographic.sort_values("label")), hide_index=True, width="stretch")

    periods = results.get("periods", pd.DataFrame())
    if not periods.empty:
        with st.expander("Do the differences change after a year?"):
            st.markdown(
                "Compare the circle and diamond on each row. The farther apart they are, the more the "
                "decision rate changed relative to the comparison group."
            )
            show_chart(period_ratio_figure(periods), key="model-period-ratios")
            st.caption(
                "This separate check uses earlier filings and only court, custody and attorney status. "
                "The second period includes only cases still open after one year."
            )
            st.dataframe(period_display(periods), hide_index=True, width="stretch")
    attorney_chart = results.get("charts", {}).get("attorney")
    if attorney_chart is not None:
        with st.expander("How do waits differ when a lawyer is on record?"):
            st.markdown(
                "A higher line means more cases were still open at that point. The records show who had a lawyer "
                "when the data was collected. People with longer waits also had more time to find a lawyer."
            )
            st.image(str(attorney_chart) if isinstance(attorney_chart, Path) else attorney_chart)
            st.caption("These records cannot tell us whether having a lawyer changed the wait.")
    render_footer()
