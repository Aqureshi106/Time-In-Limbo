"""Build the group-level evaluation report and write it to disk."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import pandas as pd

from evaluation.baselines import KaplanMeierBaseline
from evaluation.charts import (
    c_index_figure, calibration_figure, km_figure, outcome_bars, released_outcome_bars, volume_bars,
)
from evaluation.cohort import prepare_cohort, time_split
from evaluation.constants import (
    ANALYSIS_CSV,
    COURT_LABELS,
    CUSTODY_MIN_AT_RISK,
    DAYS_PER_MONTH,
    DEFAULT_CUTOFF,
    DEFAULT_MIN_GROUP_SIZE,
    HORIZONS,
    JUDGE_DIRECTORIES,
    NATIONALITY_CHART_LIMIT,
    RESTRICTED_MEAN_DAYS,
    limits_statement,
)
from evaluation.metrics import c_index, calibration_table, completed_mae, horizons_within_followup
from evaluation.court_stories import COURT_STORIES, STORY_HEADING, STORY_NOTE
from evaluation.nationality import nationality_volume_map
from evaluation.narrative import (
    CUSTODY_CURVE_NOTE,
    custody_comparison,
    event_rule_sentence,
    filing_year_sentence,
    followup_label,
    largest_gap_sentence,
    median_note,
    omission_sentence,
    skipped_horizon_sentence,
)
from evaluation.outcomes import (
    OUTCOME_LABELS, OUTCOME_ORDER, PENDING_OUTCOME, RELEASED_OUTCOME_INTRO,
    absentia_sentence, outcomes_by_court, released_outcome_sentence, released_outcomes,
)
from evaluation.summarize import chart_curves, describe_groups, filing_year_groups, group_label

BASELINE_NAMES = (
    (None, "overall"),
    ("custody_status", "custody_status"),
    ("court_code", "court_code"),
)
BASELINE_LABELS = {
    "overall": "All cases together",
    "custody_status": "By custody status",
    "court_code": "By court",
}


def build_report(
    df: pd.DataFrame,
    cutoff: str = DEFAULT_CUTOFF,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    as_of=None,
) -> dict:
    cohort = prepare_cohort(df, as_of=as_of)
    train, test = time_split(cohort.frame, cutoff)
    court_table, court_curves, court_omitted = describe_groups(cohort.frame, "court_code", min_group_size)
    custody_table, custody_curves, custody_omitted = describe_groups(
        cohort.frame, "custody_status", min_group_size, min_at_risk=CUSTODY_MIN_AT_RISK
    )
    nationality_table, nationality_curves, nationality_omitted = describe_groups(
        cohort.frame, "nationality", min_group_size
    )
    year_table, year_curves, year_omitted, years_left_out = filing_year_groups(
        cohort.frame, cohort.as_of, min_group_size
    )
    outcome_shares, outcome_summary, outcomes_suppressed = outcomes_by_court(cohort.frame, min_group_size)
    released_outcome_shares, released_outcomes_suppressed = released_outcomes(cohort.frame, min_group_size)

    metric_rows = []
    calibration_frames = []
    for by, name in BASELINE_NAMES:
        model = KaplanMeierBaseline(by=by, min_group_size=min_group_size).fit(train)
        predicted_days = model.predict_median(test)
        mae, n_completed = completed_mae(test, predicted_days)
        metric_rows.append(
            {
                "baseline": name,
                "c_index": c_index(test, predicted_days),
                "mae_completed_days": mae,
                "n_completed_scored": n_completed,
            }
        )
        calibration_frames.append(
            calibration_table(
                model,
                test,
                horizons=HORIZONS,
                min_group_size=min_group_size,
                label_for=group_label,
            )
        )

    calibration = (
        pd.concat(calibration_frames, ignore_index=True)
        if calibration_frames
        else pd.DataFrame()
    )
    _kept, skipped = horizons_within_followup(test, HORIZONS)
    notes = [
        note
        for note in (
            custody_comparison(custody_table),
            skipped_horizon_sentence(skipped, str(cohort.as_of.date()), str(pd.Timestamp(cutoff).date())),
            largest_gap_sentence(calibration),
        )
        if note
    ]
    return {
        "limits": limits_statement(min_group_size),
        "as_of": str(cohort.as_of.date()),
        "event_rule_version": cohort.event_rule_version,
        "cutoff": str(pd.Timestamp(cutoff).date()),
        "min_group_size": min_group_size,
        "source_rows": cohort.source_rows,
        "analysis_rows": cohort.analysis_rows,
        "excluded": cohort.excluded,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_completed": int(train["event"].sum()),
        "test_completed": int(test["event"].sum()),
        "court_table": court_table,
        "custody_table": custody_table,
        "court_curves": court_curves,
        "custody_curves": custody_curves,
        "court_omitted": court_omitted,
        "custody_omitted": custody_omitted,
        "nationality_table": nationality_table,
        "nationality_curves": nationality_curves,
        "nationality_omitted": nationality_omitted,
        "year_table": year_table,
        "year_curves": year_curves,
        "year_omitted": year_omitted,
        "years_left_out": years_left_out,
        "year_sentence": filing_year_sentence(year_table),
        "outcome_shares": outcome_shares,
        "outcome_summary": outcome_summary,
        "outcomes_suppressed": outcomes_suppressed,
        "released_outcome_shares": released_outcome_shares,
        "released_outcomes_suppressed": released_outcomes_suppressed,
        "absentia_sentence": absentia_sentence(outcome_summary),
        "baseline_metrics": pd.DataFrame(metric_rows),
        "calibration": calibration,
        "skipped_horizons": list(skipped),
        "notes": notes,
    }


def _records(frame: pd.DataFrame) -> list:
    if frame.empty:
        return []
    exported = frame.replace([float("inf"), float("-inf")], None).copy()
    for column in exported.columns:
        if pd.api.types.is_datetime64_any_dtype(exported[column]):
            exported[column] = exported[column].dt.strftime("%Y-%m-%d")
    return json.loads(exported.to_json(orient="records"))


def metrics_payload(report: dict) -> dict:
    payload = {
        key: report[key]
        for key in (
            "limits",
            "as_of",
            "event_rule_version",
            "cutoff",
            "min_group_size",
            "source_rows",
            "analysis_rows",
            "excluded",
            "train_rows",
            "test_rows",
            "train_completed",
            "test_completed",
            "court_omitted",
            "custody_omitted",
            "nationality_omitted",
            "year_omitted",
            "years_left_out",
            "outcomes_suppressed",
            "released_outcomes_suppressed",
            "skipped_horizons",
            "notes",
        )
    }
    payload["court_table"] = _records(report["court_table"])
    payload["custody_table"] = _records(report["custody_table"])
    payload["nationality_table"] = _records(report["nationality_table"])
    payload["year_table"] = _records(report["year_table"])
    payload["outcome_shares"] = _records(report["outcome_shares"])
    payload["outcome_summary"] = _records(report["outcome_summary"])
    payload["released_outcome_shares"] = _records(report["released_outcome_shares"])
    payload["baseline_metrics"] = _records(report["baseline_metrics"])
    payload["calibration"] = _records(report["calibration"])
    return payload


MEDIAN_COLUMN = "Median months to completion"
AVERAGE_COLUMN = f"Average months open, first {followup_label(RESTRICTED_MEAN_DAYS)}"


def median_text(reached, days, last_followup) -> str:
    """Display the median or its lower bound within the supported follow-up."""

    if pd.isna(last_followup) or (reached and days > last_followup):
        return "Insufficient follow-up for a stable estimate"
    if reached:
        return f"{days / DAYS_PER_MONTH:,.1f}"
    lower_bound = math.floor(10 * last_followup / DAYS_PER_MONTH) / 10
    return f"More than {lower_bound:,.1f} (over half still open)"


def average_text(days) -> str:
    if days is None or pd.isna(days):
        return "Not enough follow-up"
    return f"{days / DAYS_PER_MONTH:,.1f}"


def _display_table(table: pd.DataFrame) -> pd.DataFrame:
    last_followup = table["last_followup_day"]
    last_supported = table.get("last_supported_day", last_followup)
    full_curve_supported = last_supported.eq(last_followup)
    percent_decimals = 1 if "last_supported_day" in table else 0
    horizon_columns = {}
    for horizon in HORIZONS:
        estimates = table[f"still_open_at_{horizon}"]
        supported = (last_supported >= horizon) | (full_curve_supported & estimates.eq(0))
        horizon_columns[f"Still open at {followup_label(horizon)}"] = estimates.where(supported).map(
            lambda value: "Not enough follow-up" if pd.isna(value) else f"{value:.{percent_decimals}%}"
        )
    average = table["restricted_mean_days"].where((last_supported >= RESTRICTED_MEAN_DAYS) | full_curve_supported)
    show = pd.DataFrame(
        {
            "Group": table["label"],
            "Proceedings": table["n"].map(lambda value: f"{int(value):,}"),
            "Decided": table["n_completed"].map(lambda value: f"{int(value):,}"),
            **horizon_columns,
            MEDIAN_COLUMN: [
                median_text(reached, days, last)
                for reached, days, last in zip(
                    table["median_reached"], table["median_days"], last_supported
                )
            ],
            AVERAGE_COLUMN: average.map(average_text),
        }
    )
    return show


def year_intro(report: dict) -> str:
    left_out = report["years_left_out"]
    skipped = (
        f" We left out {', '.join(str(year) for year in left_out)} because some cases were filed too recently."
        if left_out
        else ""
    )
    return (
        f"We show years where every case was filed at least {followup_label(min(HORIZONS))} "
        f"before the data ended. Fewer records support estimates farther to the right.{skipped}"
    )


YEAR_CAVEAT = (
    "The mix of courts, custody status and access to lawyers can vary by year. "
    "We follow cases that moved to another court only until the move."
)

OUTCOME_INTRO = (
    "Each bar represents all cases that closed at that court. A move counts as a closure there, "
    "even if the case continued elsewhere. Hover over a section to see the count and percentage."
)


def outcome_table(shares: pd.DataFrame) -> pd.DataFrame:
    columns = ["Court", *OUTCOME_ORDER]
    if shares.empty:
        return pd.DataFrame(columns=columns).rename(columns=OUTCOME_LABELS)
    wide = shares.pivot(index="label", columns="outcome", values="share")
    counts = shares.pivot(index="label", columns="outcome", values="n")
    courts = list(dict.fromkeys(shares["label"]))
    rows = []
    for court in courts:
        row = {"Court": court}
        for outcome in OUTCOME_ORDER:
            value = wide.at[court, outcome] if outcome in wide.columns else None
            row[outcome] = (
                "Not shown" if value is None or pd.isna(value)
                else f"{value:.0%} ({int(counts.at[court, outcome]):,})"
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).rename(columns=OUTCOME_LABELS)


def suppressed_sentence(count: int, min_group_size: int) -> str:
    """"Not shown" in the table means no cases, or a cell under the floor."""

    if count == 0:
        return ""
    noun = "count" if count == 1 else "counts"
    return f"We hid {count} outcome {noun} below {min_group_size} cases to protect privacy."


def _table_html(table: pd.DataFrame) -> str:
    if table.empty:
        return ""
    return table.to_html(index=False, escape=True, border=0)


def _detail_html(label: str, body: str) -> str:
    if not body:
        return ""
    return f"<details><summary>{html.escape(label)}</summary>{body}</details>"


def _metrics_display(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in table.iterrows():
        c_value = row["c_index"]
        mae = row["mae_completed_days"]
        rows.append(
            {
                "Estimate based on": BASELINE_LABELS.get(row["baseline"], row["baseline"]),
                "Ranking score": "n/a" if pd.isna(c_value) else f"{c_value:.1%}",
                "Average error in months": "n/a" if pd.isna(mae) else f"{mae / DAYS_PER_MONTH:.1f}",
                "Closed cases checked": f"{int(row['n_completed_scored']):,}",
            }
        )
    return pd.DataFrame(rows)


def _calibration_display(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "Estimate based on": table["baseline"].replace(BASELINE_LABELS),
        "Group": table["label"],
        "Months since filing": table["horizon_days"] / DAYS_PER_MONTH,
        "Later filings": table["n_group"].map("{:,}".format),
        "Cases checked": table["n_evaluable"].map("{:,}".format),
        "Estimated open": table["predicted_still_open"].map("{:.1%}".format),
        "Observed open": table["observed_still_open"].map("{:.1%}".format),
        "Gap in percentage points": (100 * table["abs_gap"]).map("{:.1f}".format),
        "Brier score": table["brier"].map("{:.3f}".format),
    })


def _section(title: str, limits: str, body: str) -> str:
    return (
        "<section>"
        f"<h2>{html.escape(title)}</h2>"
        f"{body}"
        f"<details><summary>Scope and limitations</summary><p>{html.escape(limits)}</p></details>"
        "</section>"
    )


def _figure_html(figure, include_js: bool) -> str:
    if figure is None:
        return "<p>No group was large enough to chart.</p>"
    chart = figure.to_html(
        full_html=False, include_plotlyjs=include_js, config={"displaylogo": False, "scrollZoom": False}
    )
    return f"<div class='chart'>{chart}</div>"


def render_html(report: dict) -> str:
    include_js = True

    def take_figure(figure) -> str:
        nonlocal include_js
        if figure is None:
            return _figure_html(None, False)
        block = _figure_html(figure, include_js)
        include_js = False
        return block

    excluded = report["excluded"]
    nationality_table = report["nationality_table"]
    cohort_body = (
        "<p>We counted one record per immigration removal proceeding at 26 Federal Plaza, "
        "290 Broadway, 201 Varick Street and Newark. A person may have more than one proceeding. "
        f"We followed cases from filing until they closed, moved courts or reached {html.escape(report['as_of'])}. "
        f"We used filings from {html.escape(report['cutoff'])} onward to check estimates made from earlier cases.</p>"
        "<ul>"
        f"<li>Rows in the table: {report['source_rows']:,}</li>"
        f"<li>Rows in the analysis: {report['analysis_rows']:,}</li>"
        f"<li>Earlier filings: {report['train_rows']:,} ({report['train_completed']:,} decided)</li>"
        f"<li>Later filings: {report['test_rows']:,} ({report['test_completed']:,} decided)</li>"
        f"<li>Dropped because completion was before filing: {excluded['completion_before_filing']:,}</li>"
        f"<li>Dropped because filing was after the analysis date: {excluded['filed_after_as_of']:,}</li>"
        f"<li>Dropped as duplicate proceeding ids: {excluded['duplicate_proceeding_id']:,}</li>"
        f"<li>Dropped for an invalid event or duration: {excluded['invalid_event'] + excluded['missing_duration'] + excluded['negative_duration']:,}</li>"
        "</ul>"
    )
    cohort_body += _detail_html(
        "How the data records a closure",
        "<p>The analysis marks a decision or other closure as 1. A pending case or a move "
        "to another court counts as 0. "
        f"{html.escape(event_rule_sentence(report['event_rule_version']))}</p>",
    )
    cohort_body += f"<h3>{html.escape(STORY_HEADING)}</h3><p>{html.escape(STORY_NOTE)}</p>"
    for story in COURT_STORIES:
        links = " · ".join(
            f'<a href="{html.escape(url)}">{html.escape(source)}</a>' for source, url in story.sources
        )
        cohort_body += (
            f"<h4>{html.escape(story.title)} · {html.escape(COURT_LABELS[story.court])}</h4>"
            f"<p>{html.escape(story.account)}</p><p>{links}</p>"
        )
    group_notes = "".join(
        f"<p>{html.escape(note)}</p>" for note in report["notes"] if note.startswith("The Kaplan-Meier")
    )
    omission = (
        "<p>"
        + html.escape(
            omission_sentence(report["custody_omitted"], report["court_omitted"], report["min_group_size"])
        )
        + "</p>"
    )
    directories = " · ".join(
        f'<a href="{html.escape(url)}">{html.escape(COURT_LABELS[code])}</a>'
        for code, url in JUDGE_DIRECTORIES.items()
    )
    group_body = (
        group_notes
        + omission
        + "<p>Hover over the 12- and 24-month dots for estimates at those points. "
        "The dashed 50% line marks the median where a curve reaches it.</p>"
        + _detail_html(
            "Who are the immigration judges at each court?",
            "<p>The Justice Department lists current judges on each court’s page. These lists "
            "cannot tell us who caused a delay in a past case.</p>" + directories,
        )
    )
    for key, label in (("court", "court"), ("custody", "custody status")):
        table = report[f"{key}_table"]
        custody_followup = key == "custody" and "last_supported_day" in table
        figure = km_figure(
            report[f"{key}_curves"], f"Share still open, by {label}", summary=table if custody_followup else None
        )
        group_body += (
            take_figure(figure)
            + (f"<p>{html.escape(CUSTODY_CURVE_NOTE)}</p>" if custody_followup and figure is not None else "")
            + (take_figure(volume_bars(table, f"Proceedings by {label}")) if not table.empty else "")
            + _detail_html(
                f"Duration estimates and counts by {label}",
                f"<p>{html.escape(median_note())}</p>" + _table_html(_display_table(table))
                if not table.empty else "",
            )
        )
    omitted = report["nationality_omitted"]
    if omitted == 0:
        omitted_text = "No nationality group was omitted."
    elif omitted == 1:
        omitted_text = "1 nationality group was omitted. Its name and size are not shown."
    else:
        omitted_text = (
            f"{omitted} nationality groups were omitted. Their names and sizes are not shown."
        )
    map_figure, unmapped = nationality_volume_map(nationality_table)
    nationality_body = f"<p>{html.escape(omitted_text)}</p>"
    if map_figure is not None:
        nationality_body += (
            take_figure(map_figure)
            + "<p>Gray means no published count. "
            "<a href='https://www.naturalearthdata.com/about/terms-of-use/'>Made with Natural Earth</a>.</p>"
        )
    if not unmapped.empty:
        labels = ", ".join(f"{row.label} ({row.n:,})" for row in unmapped.itertuples(index=False))
        nationality_body += f"<p>Published groups outside the map include {html.escape(labels)}.</p>"
    nationality_body += (
        take_figure(
            km_figure(
                chart_curves(nationality_table, report["nationality_curves"], NATIONALITY_CHART_LIMIT),
                "Share still open, largest nationality groups",
            )
        )
        + _detail_html("Nationality duration estimates and counts", _table_html(_display_table(nationality_table)))
    )
    year_body = (
        f"<p>{html.escape(year_intro(report))}</p>"
        + (f"<p>{html.escape(report['year_sentence'])}</p>" if report["year_sentence"] else "")
        + f"<p>{html.escape(YEAR_CAVEAT)}</p>"
        + take_figure(km_figure(report["year_curves"], "Share still open, by filing year"))
        + (
            take_figure(volume_bars(report["year_table"], "Proceedings by eligible filing year", largest_first=False))
            if not report["year_table"].empty else ""
        )
        + _detail_html("Filing-year duration estimates and counts", _table_html(_display_table(report["year_table"])))
    )
    outcome_body = (
        f"<p>{html.escape(OUTCOME_INTRO)}</p>"
        + (f"<p>{html.escape(report['absentia_sentence'])}</p>" if report["absentia_sentence"] else "")
        + f"<p>{html.escape(suppressed_sentence(report['outcomes_suppressed'], report['min_group_size']))}</p>"
        + take_figure(outcome_bars(report["outcome_shares"], OUTCOME_ORDER))
        + _detail_html("Court outcome counts", _table_html(outcome_table(report["outcome_shares"])))
    )
    released_shares = report["released_outcome_shares"]
    released_summary = released_outcome_sentence(released_shares)
    released_body = f"<p>{html.escape(RELEASED_OUTCOME_INTRO)}</p>"
    if released_summary:
        released_body += f"<p>{html.escape(released_summary)}</p>"
    if released_shares.empty:
        released_body += "<p>Released outcomes are unavailable for this cohort or below the disclosure threshold.</p>"
    else:
        released_body += take_figure(released_outcome_bars(released_shares, PENDING_OUTCOME))
    if report["released_outcomes_suppressed"]:
        released_body += "<p>Some Released outcome counts are withheld under the disclosure threshold.</p>"
    metric_note = (
        "<p>The ranking score shows how often each method puts two comparable waits in the right order. "
        "Tied estimates earn half credit. Giving every case the same estimate scores 50%. "
        "We can only check the average error for closed cases with an estimate, which favors shorter waits. "
        "The one-year check leaves out cases filed too recently or moved before the year ended. "
        "The Brier score measures how close the estimated chances were to what happened in each case. "
        "Lower scores are better.</p>"
    )
    baseline_notes = "".join(
        f"<p>{html.escape(note)}</p>"
        for note in report["notes"]
        if not note.startswith("The Kaplan-Meier")
    )
    scores = report["baseline_metrics"].assign(label=lambda table: table["baseline"].map(BASELINE_LABELS))
    baseline_body = (
        metric_note
        + baseline_notes
        + take_figure(c_index_figure(scores, "Which estimates ranked wait times best?"))
        + take_figure(calibration_figure(report["calibration"], "custody_status", 365))
        + _detail_html(
            "Ranking scores and estimated versus observed percentages",
            _table_html(_metrics_display(report["baseline_metrics"]))
            + _table_html(_calibration_display(report["calibration"])),
        )
    )
    style = """
        body { font: 1rem/1.6 system-ui, sans-serif; max-width: 70rem; margin: 2rem auto;
               padding: 0 1rem; color: #16263b; background: #f5f7fb; }
        header { background: linear-gradient(110deg, #13243b, #1b3d58); color: #f0f5fb;
                 padding: clamp(1.5rem, 4vw, 3rem); border-radius: .85rem; }
        h1 { font: 500 clamp(2.6rem, 6vw, 4.25rem)/1 Georgia, serif; margin: 0; letter-spacing: -.035em; }
        header p { margin-bottom: 0; }
        h2 { line-height: 1.2; }
        section { margin: 2.75rem 0; }
        .chart, details { background: #fff; border: 1px solid #dbe4ef; border-radius: .65rem; margin: 1rem 0; }
        .chart { padding: .25rem; }
        details { padding: .65rem 1rem; overflow-x: auto; }
        summary { cursor: pointer; font-weight: 600; }
        table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
        td, th { border-bottom: 1px solid #dbe4ef; padding: .4rem; text-align: left; }
        a { color: #215da6; }
    """
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Time in Limbo evaluation</title>"
        f"<style>{style}</style></head><body>"
        "<header><h1>Time in Limbo</h1>"
        "<p>How long do removal proceedings stay open?</p></header>"
        + _section("How to read this report", report["limits"], cohort_body)
        + _section("Nationality", report["limits"], nationality_body)
        + _section("Simple estimates", report["limits"], baseline_body)
        + _section("Wait times by group", report["limits"], group_body)
        + _section("Wait times by filing year", report["limits"], year_body)
        + _section("How cases end, by court", report["limits"], outcome_body)
        + _section("How cases end, Released custody group", report["limits"], released_body)
        + "</body></html>"
    )


def write_report(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload(report), indent=2), encoding="utf-8"
    )
    (out_dir / "report.html").write_text(render_html(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate the group-level evaluation report.")
    parser.add_argument("--csv", default=ANALYSIS_CSV, help="Wide analysis table to read.")
    parser.add_argument("--out", default="outputs/report", help="Directory for report.html and metrics.json.")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    parser.add_argument("--min-group-size", type=int, default=DEFAULT_MIN_GROUP_SIZE)
    parser.add_argument(
        "--as-of",
        default=None,
        help="Analysis date. Defaults to the table's as_of column, else the latest completion date.",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(
            f"Missing {csv_path}. From the repo root, run: python3 -m evaluation.provisional_table"
        )
    try:
        report = build_report(
            pd.read_csv(csv_path, low_memory=False),
            cutoff=args.cutoff,
            min_group_size=args.min_group_size,
            as_of=args.as_of,
        )
    except ValueError as exc:
        raise SystemExit(f"Could not evaluate {csv_path}: {exc}") from exc
    write_report(report, Path(args.out))
    metrics = report["baseline_metrics"].set_index("baseline")
    print(f"Analysis date: {report['as_of']}")
    print(event_rule_sentence(report["event_rule_version"]))
    print(f"Analysis rows: {report['analysis_rows']:,} of {report['source_rows']:,}")
    print(
        f"Earlier filings: {report['train_rows']:,}. Later filings: {report['test_rows']:,}."
    )
    for name, row in metrics.iterrows():
        c_text = "n/a" if pd.isna(row["c_index"]) else f"{row['c_index']:.3f}"
        print(f"{name} C-index: {c_text}")
    print(f"Wrote {args.out}/report.html and {args.out}/metrics.json")


if __name__ == "__main__":
    main()
