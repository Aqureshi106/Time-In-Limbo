"""Build the group-level evaluation report and write it to disk."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd

from evaluation.baselines import KaplanMeierBaseline
from evaluation.charts import calibration_figure, km_figure, outcome_bars, still_open_bars
from evaluation.cohort import prepare_cohort, time_split
from evaluation.constants import (
    ANALYSIS_CSV,
    DEFAULT_CUTOFF,
    DEFAULT_MIN_GROUP_SIZE,
    HORIZONS,
    NATIONALITY_CHART_LIMIT,
    RESTRICTED_MEAN_DAYS,
    limits_statement,
)
from evaluation.metrics import c_index, calibration_table, completed_mae, horizons_within_followup
from evaluation.narrative import (
    custody_comparison,
    event_rule_sentence,
    filing_year_sentence,
    largest_gap_sentence,
    median_note,
    omission_sentence,
    skipped_horizon_sentence,
)
from evaluation.outcomes import OUTCOME_ORDER, absentia_sentence, outcomes_by_court
from evaluation.summarize import chart_curves, describe_groups, filing_year_groups, group_label

BASELINE_NAMES = (
    (None, "overall"),
    ("custody_status", "custody_status"),
    ("court_code", "court_code"),
)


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
        cohort.frame, "custody_status", min_group_size
    )
    nationality_table, nationality_curves, nationality_omitted = describe_groups(
        cohort.frame, "nationality", min_group_size
    )
    year_table, year_curves, year_omitted, years_left_out = filing_year_groups(
        cohort.frame, cohort.as_of, min_group_size
    )
    outcome_shares, outcome_summary, outcomes_suppressed = outcomes_by_court(cohort.frame, min_group_size)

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
    payload["baseline_metrics"] = _records(report["baseline_metrics"])
    payload["calibration"] = _records(report["calibration"])
    return payload


AVERAGE_COLUMN = f"Average days open, first {RESTRICTED_MEAN_DAYS // 365} years"


def median_text(reached, days, last_followup) -> str:
    """A reached median, or the lower bound we do know when it was not reached."""

    if reached:
        return f"{days:,.0f}"
    return f"More than {int(last_followup):,} (over half still open)"


def average_text(days) -> str:
    if days is None or pd.isna(days):
        return "Not enough follow-up"
    return f"{days:,.0f}"


def _display_table(table: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Group",
        "Proceedings",
        "Decided",
        "Still open at 365 days",
        "Still open at 730 days",
        "Median days to completion",
        AVERAGE_COLUMN,
    ]
    if table.empty:
        return pd.DataFrame(columns=columns)
    show = pd.DataFrame(
        {
            "Group": table["label"],
            "Proceedings": table["n"].map(lambda value: f"{int(value):,}"),
            "Decided": table["n_completed"].map(lambda value: f"{int(value):,}"),
            "Still open at 365 days": table["still_open_at_365"].map(lambda value: f"{value:.0%}"),
            "Still open at 730 days": table["still_open_at_730"].map(lambda value: f"{value:.0%}"),
            "Median days to completion": [
                median_text(reached, days, last)
                for reached, days, last in zip(
                    table["median_reached"], table["median_days"], table["last_followup_day"]
                )
            ],
            AVERAGE_COLUMN: table["restricted_mean_days"].map(average_text),
        }
    )
    return show


def year_intro(report: dict) -> str:
    left_out = report["years_left_out"]
    skipped = (
        f" Filings from {', '.join(str(year) for year in left_out)} are left out: some of them were "
        f"followed for less than {min(HORIZONS)} days, so their curves would not be comparable yet."
        if left_out
        else ""
    )
    return (
        "Each line follows every proceeding filed in one calendar year, from its filing day. "
        "A line that stays higher means that year's cases waited longer for a decision. "
        f"Every year shown was followed for at least {min(HORIZONS)} days, so the "
        f"{min(HORIZONS)}-day column compares like with like. Later columns lean on the "
        f"earlier filings of the most recent year.{skipped}"
    )


YEAR_CAVEAT = (
    "These are raw curves. The mix of courts, custody and representation changed from year to year, "
    "so part of a difference between years comes from who was filed where. Proceedings that moved to "
    "another court count as still open here, like everywhere else on these pages."
)

OUTCOME_INTRO = (
    "A court that closes cases quickly is not necessarily more efficient. A removal order issued in "
    "absentia, when the person does not appear, ends a case at the first missed hearing. This chart "
    "shows how every proceeding a court completed by the analysis date ended, including proceedings "
    "that moved to another court. Read it next to the duration curves by court."
)


def outcome_table(shares: pd.DataFrame) -> pd.DataFrame:
    columns = ["Court", *OUTCOME_ORDER]
    if shares.empty:
        return pd.DataFrame(columns=columns)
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
    return pd.DataFrame(rows, columns=columns)


def suppressed_sentence(count: int, min_group_size: int) -> str:
    """"Not shown" in the table means no cases, or a cell under the floor."""

    if count == 0:
        return ""
    noun = "cell was" if count == 1 else "cells were"
    return f"{count} court-outcome {noun} under {min_group_size} proceedings and {'is' if count == 1 else 'are'} not shown."


def _table_html(table: pd.DataFrame) -> str:
    if table.empty:
        return ""
    return table.to_html(index=False, escape=True, border=0)


def _metrics_display(table: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "overall": "Overall Kaplan-Meier",
        "custody_status": "Custody-status Kaplan-Meier",
        "court_code": "Court Kaplan-Meier",
    }
    rows = []
    for _, row in table.iterrows():
        c_value = row["c_index"]
        mae = row["mae_completed_days"]
        rows.append(
            {
                "Baseline": labels.get(row["baseline"], row["baseline"]),
                "C-index on later filings": "n/a" if pd.isna(c_value) else f"{c_value:.3f}",
                "MAE on completed proceedings (days)": "n/a" if pd.isna(mae) else f"{mae:.0f}",
                "Completed proceedings scored": f"{int(row['n_completed_scored']):,}",
            }
        )
    return pd.DataFrame(rows)


def _section(title: str, limits: str, body: str) -> str:
    return (
        "<section>"
        f"<h2>{html.escape(title)}</h2>"
        f"<blockquote>{html.escape(limits)}</blockquote>"
        f"{body}</section>"
    )


def _figure_html(figure, include_js: bool) -> str:
    if figure is None:
        return "<p>No group was large enough to chart.</p>"
    return figure.to_html(full_html=False, include_plotlyjs=include_js)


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
    cohort_body = (
        "<p>A row is one removal proceeding. event and duration_days come from the analysis table. "
        "event = 1 means the proceeding was decided. event = 0 means it is censored: still pending, "
        "or closed only because it changed venue or transferred. "
        f"The analysis date is {html.escape(report['as_of'])}. "
        f"{html.escape(event_rule_sentence(report['event_rule_version']))} "
        f"Filings on or after {html.escape(report['cutoff'])} are the later cohort used to check baselines. "
        "The court scope is the wide set: 26 Federal Plaza, Broadway, Varick, and Newark.</p>"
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
    group_body = (
        group_notes
        + omission
        + f"<p>{html.escape(median_note())}</p>"
        + take_figure(km_figure(report["custody_curves"], "Share still open, by custody status"))
        + _table_html(_display_table(report["custody_table"]))
        + take_figure(still_open_bars(report["custody_table"]))
        + take_figure(km_figure(report["court_curves"], "Share still open, by court"))
        + _table_html(_display_table(report["court_table"]))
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
    nationality_body = (
        "<p>Nationality is shown as a group description. It is not an input to the baselines. "
        f"The chart shows up to the {NATIONALITY_CHART_LIMIT} largest groups that clear the size floor. "
        "The table lists every group that clears it. "
        f"{html.escape(omitted_text)} "
        "The size floor is not yet confirmed with the TA.</p>"
        + take_figure(
            km_figure(
                chart_curves(report["nationality_table"], report["nationality_curves"], NATIONALITY_CHART_LIMIT),
                "Share still open, largest nationality groups",
            )
        )
        + _table_html(_display_table(report["nationality_table"]))
    )
    year_body = (
        f"<p>{html.escape(year_intro(report))}</p>"
        + (f"<p>{html.escape(report['year_sentence'])}</p>" if report["year_sentence"] else "")
        + f"<p>{html.escape(YEAR_CAVEAT)}</p>"
        + take_figure(km_figure(report["year_curves"], "Share still open, by filing year"))
        + _table_html(_display_table(report["year_table"]))
    )
    outcome_body = (
        f"<p>{html.escape(OUTCOME_INTRO)}</p>"
        + (f"<p>{html.escape(report['absentia_sentence'])}</p>" if report["absentia_sentence"] else "")
        + f"<p>{html.escape(suppressed_sentence(report['outcomes_suppressed'], report['min_group_size']))}</p>"
        + take_figure(outcome_bars(report["outcome_shares"], OUTCOME_ORDER))
        + _table_html(outcome_table(report["outcome_shares"]))
    )
    metric_note = (
        "<p>The C-index asks, among pairs where the data show who finished first, how often the "
        "baseline gave the longer time to the proceeding that lasted longer. A value of 0.5 is no "
        "better than giving every proceeding the same time. The absolute error uses only decided "
        "proceedings in the later cohort whose baseline group reached a finite median, so it tilts "
        "toward shorter cases and is not the primary check. Calibration compares the share still open "
        "at a horizon. A proceeding is included only when it was filed early enough to be followed for "
        "that entire horizon and was not censored before it.</p>"
    )
    baseline_notes = "".join(
        f"<p>{html.escape(note)}</p>"
        for note in report["notes"]
        if not note.startswith("The Kaplan-Meier")
    )
    baseline_body = (
        metric_note
        + baseline_notes
        + _metrics_display(report["baseline_metrics"]).to_html(index=False, escape=True, border=0)
        + take_figure(calibration_figure(report["calibration"], "custody_status", 365))
        + (
            report["calibration"].to_html(index=False, escape=True, border=0, float_format=lambda value: f"{value:.3f}")
            if not report["calibration"].empty
            else ""
        )
    )
    style = (
        "body{font-family:Georgia,serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1c1917;}"
        "blockquote{border-left:4px solid #1f4e79;background:#eef3f8;margin:1rem 0;padding:0.8rem 1rem;}"
        "table{border-collapse:collapse;margin:1rem 0;width:100%;} td,th{border-bottom:1px solid #d6d3d1;padding:0.4rem;text-align:left;}"
        "h1,h2{font-weight:600;}"
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Time in Limbo evaluation</title>"
        f"<style>{style}</style></head><body>"
        "<h1>Time in Limbo</h1>"
        "<p>Group-level duration of NYC-area removal proceedings.</p>"
        + _section("How to read this report", report["limits"], cohort_body)
        + _section("Duration by group", report["limits"], group_body)
        + _section("Duration by filing year", report["limits"], year_body)
        + _section("How cases end, by court", report["limits"], outcome_body)
        + _section("Nationality", report["limits"], nationality_body)
        + _section("Baseline check on later filings", report["limits"], baseline_body)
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
