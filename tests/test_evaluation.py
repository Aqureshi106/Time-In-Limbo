"""Cohort rules, suppression, baselines, and the written report."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.baselines import KaplanMeierBaseline
from evaluation.cohort import prepare_cohort, time_split
from evaluation.constants import ANALYSIS_CSV, limits_statement
from evaluation.metrics import c_index, calibration_table, completed_mae
from evaluation.narrative import custody_comparison, largest_gap_sentence, skipped_horizon_sentence
from evaluation.privacy import published_keys
from evaluation.provisional_table import assign_event, build_analysis_table
from evaluation.report import build_report, main as report_main, render_html, write_report
from evaluation.summarize import describe_groups


def _row(
    proceeding_id,
    custody,
    court,
    filing,
    completion,
    case_id=1,
    nationality="Mexico",
    event=None,
    duration_days=None,
    as_of="2028-01-01",
):
    filing_ts = pd.Timestamp(filing)
    completion_ts = pd.NaT if completion is None else pd.Timestamp(completion)
    as_of_ts = pd.Timestamp(as_of)
    if event is None:
        decided = pd.notna(completion_ts) and filing_ts <= completion_ts <= as_of_ts
        event = int(decided)
    if duration_days is None:
        end = completion_ts if event == 1 else as_of_ts
        duration_days = int((end - filing_ts).days)
    return {
        "case_id": case_id,
        "proceeding_id": proceeding_id,
        "court_code": court,
        "custody_status": custody,
        "filing_date": filing,
        "completion_date": completion,
        "nationality": nationality,
        "event": event,
        "duration_days": duration_days,
    }


def _pattern_frame():
    """Detained proceedings finish quickly. Never-detained proceedings stay open."""

    rows = []
    proceeding_id = 1
    for split, filing in (("train", "2024-06-01"), ("test", "2025-06-01")):
        for _ in range(40):
            rows.append(_row(proceeding_id, "Detained", "NYC", filing, "2024-07-01" if split == "train" else "2025-07-01"))
            proceeding_id += 1
            rows.append(_row(proceeding_id, "Never Detained", "NEW", filing, None))
            proceeding_id += 1
        for _ in range(5):
            rows.append(
                _row(
                    proceeding_id,
                    "Rare status",
                    "NYC",
                    filing,
                    None,
                    case_id=424242,
                    nationality="Rareland",
                )
            )
            proceeding_id += 1
    rows.append(_row(proceeding_id, "Detained", "NYC", "2022-01-01", "2021-01-01"))
    rows.append(_row(proceeding_id + 1, "Detained", "NYC", "2029-01-01", None))
    rows.append(_row(900, "Detained", "NYC", "2024-06-01", "2024-07-01"))
    rows.append(_row(900, "Detained", "NYC", "2024-06-01", "2024-08-01"))
    return pd.DataFrame(rows)


def test_prepare_cohort_censors_pending_and_drops_bad_rows():
    cohort = prepare_cohort(_pattern_frame(), as_of="2028-01-01")
    assert "case_id" not in cohort.frame.columns
    assert "proceeding_id" not in cohort.frame.columns
    assert cohort.excluded["completion_before_filing"] == 1
    assert cohort.excluded["filed_after_as_of"] == 1
    assert cohort.excluded["duplicate_proceeding_id"] == 1
    detained = cohort.frame.loc[cohort.frame["custody_status"] == "Detained"]
    never = cohort.frame.loc[cohort.frame["custody_status"] == "Never Detained"]
    assert set(detained["event"]) == {1}
    assert set(never["event"]) == {0}
    assert detained["duration_days"].median() < never["duration_days"].median()


def test_builder_keeps_the_table_event_for_a_transfer():
    frame = pd.DataFrame(
        [
            _row(
                1,
                "Detained",
                "NYB",
                "2024-01-01",
                "2024-04-01",
                event=0,
                duration_days=91,
                nationality="Mexico",
            )
        ]
    )
    cohort = prepare_cohort(frame, as_of="2026-08-31")
    assert cohort.frame.loc[0, "event"] == 0
    assert cohort.frame.loc[0, "duration_days"] == 91
    assert "case_id" not in cohort.frame.columns


def test_time_split_puts_cutoff_day_in_the_later_cohort():
    cohort = prepare_cohort(_pattern_frame(), as_of="2028-01-01")
    train, test = time_split(cohort.frame, "2025-01-01")
    assert train["filing_date"].max() < pd.Timestamp("2025-01-01")
    assert test["filing_date"].min() >= pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError):
        time_split(train, "1990-01-01")


def test_small_groups_are_omitted_without_labels():
    cohort = prepare_cohort(_pattern_frame(), as_of="2028-01-01")
    keys, omitted = published_keys(cohort.frame, "custody_status", min_group_size=20)
    assert "Rare status" not in keys
    assert omitted == 1
    table, _curves, omitted_again = describe_groups(cohort.frame, "custody_status", min_group_size=20)
    assert omitted_again == 1
    assert "Rare status" not in set(table["group"])
    assert set(table["group"]) == {"Detained", "Never Detained"}


def test_stratified_baseline_beats_a_constant_on_separated_groups():
    cohort = prepare_cohort(_pattern_frame(), as_of="2028-01-01")
    train, test = time_split(cohort.frame, "2025-01-01")
    constant = KaplanMeierBaseline(by=None, min_group_size=20).fit(train)
    custody = KaplanMeierBaseline(by="custody_status", min_group_size=20).fit(train)
    assert c_index(test, constant.predict_median(test)) == pytest.approx(0.5)
    assert c_index(test, custody.predict_median(test)) == pytest.approx(1.0)
    calibration = calibration_table(custody, test, horizons=(365,), min_group_size=20)
    assert "Rare status" not in set(calibration["group"])
    detained = calibration.loc[calibration["group"] == "Detained"].iloc[0]
    never = calibration.loc[calibration["group"] == "Never Detained"].iloc[0]
    assert detained["predicted_still_open"] == pytest.approx(0.0)
    assert detained["observed_still_open"] == pytest.approx(0.0)
    assert never["predicted_still_open"] == pytest.approx(1.0)
    assert never["observed_still_open"] == pytest.approx(1.0)


def test_report_html_repeats_limits_and_hides_ids():
    report = build_report(_pattern_frame(), cutoff="2025-01-01", min_group_size=20, as_of="2028-01-01")
    page = render_html(report)
    assert page.count(limits_statement(20)) >= 4
    assert "424242" not in page
    assert "Rare status" not in page
    assert "Rareland" not in page
    assert custody_comparison(report["custody_table"]) in page
    gap = largest_gap_sentence(report["calibration"])
    assert gap is not None
    assert "judge" not in gap.lower()
    assert "cause" not in gap.lower()


def test_horizon_check_ignores_filings_that_cannot_reach_it():
    rows = [_row(i, "Detained", "NYC", "2024-01-01", None) for i in range(30)]
    rows += [_row(i, "Detained", "NYC", "2026-06-01", "2026-07-01") for i in range(30, 60)]
    cohort = prepare_cohort(pd.DataFrame(rows), as_of="2026-08-31")
    model = KaplanMeierBaseline(by=None, min_group_size=20).fit(cohort.frame)
    table = calibration_table(model, cohort.frame, horizons=(365,), min_group_size=20)
    assert table.iloc[0]["observed_still_open"] == pytest.approx(1.0)
    assert table.iloc[0]["n_evaluable"] == 30

    short = prepare_cohort(
        pd.DataFrame([_row(i, "Detained", "NYC", "2025-06-01", None) for i in range(30)]),
        as_of="2026-08-31",
    )
    short_model = KaplanMeierBaseline(by=None, min_group_size=20).fit(short.frame)
    short_table = calibration_table(short_model, short.frame, horizons=(365, 730), min_group_size=20)
    assert list(short_table["horizon_days"]) == [365]
    note = skipped_horizon_sentence((730,), "2026-08-31", "2025-01-01")
    assert "2 years" in note
    assert "2026-08-31" in note


def test_early_transfer_is_not_counted_as_resolved_at_the_horizon():
    decided = [
        _row(i, "Detained", "NYC", "2024-01-01", "2024-02-01", event=1, duration_days=31, as_of="2026-08-31")
        for i in range(30)
    ]
    moved = [
        _row(i, "Detained", "NYC", "2024-01-01", "2024-01-21", event=0, duration_days=20, as_of="2026-08-31")
        for i in range(30, 60)
    ]
    cohort = prepare_cohort(pd.DataFrame(decided + moved), as_of="2026-08-31")
    model = KaplanMeierBaseline(by=None, min_group_size=20).fit(cohort.frame)
    table = calibration_table(model, cohort.frame, horizons=(365,), min_group_size=20)
    assert table.iloc[0]["n_evaluable"] == 30
    assert table.iloc[0]["observed_still_open"] == pytest.approx(0.0)


def test_provisional_event_censors_pending_and_court_moves():
    frame = pd.DataFrame(
        [
            {"filing_date": "2024-01-01", "completion_date": None, "other_comp": None},
            {"filing_date": "2024-01-01", "completion_date": "2024-03-01", "other_comp": "C"},
            {"filing_date": "2024-01-01", "completion_date": "2024-03-01", "other_comp": "T"},
            {"filing_date": "2024-01-01", "completion_date": "2024-03-01", "other_comp": None},
            {"filing_date": "2024-01-01", "completion_date": "2024-03-01", "other_comp": "A"},
        ]
    )
    assigned = assign_event(frame, pd.Timestamp("2026-08-31"))
    assert list(assigned["event"]) == [0, 0, 0, 1, 1]
    assert assigned.loc[0, "duration_days"] == (pd.Timestamp("2026-08-31") - pd.Timestamp("2024-01-01")).days
    assert assigned.loc[3, "duration_days"] == (pd.Timestamp("2024-03-01") - pd.Timestamp("2024-01-01")).days


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        prepare_cohort(pd.DataFrame({"case_id": [1]}))


def test_completion_after_analysis_date_is_censored_and_durations_capped():
    expected_days = (pd.Timestamp("2024-12-31") - pd.Timestamp("2024-01-01")).days
    frame = pd.DataFrame(
        [
            _row(
                1,
                "Detained",
                "NYC",
                "2024-01-01",
                "2025-06-01",
                event=1,
                duration_days=517,
                as_of="2026-08-31",
            ),
            _row(
                2,
                "Never Detained",
                "NEW",
                "2024-01-01",
                None,
                event=0,
                duration_days=973,
                as_of="2026-08-31",
            ),
            _row(
                3,
                "Detained",
                "NYB",
                "2024-01-01",
                "2025-04-01",
                event=0,
                duration_days=456,
                as_of="2026-08-31",
            ),
        ]
    )
    cohort = prepare_cohort(frame, as_of="2024-12-31")
    assert list(cohort.frame["event"]) == [0, 0, 0]
    assert list(cohort.frame["duration_days"]) == [expected_days, expected_days, expected_days]
    assert (cohort.frame["duration_days"] <= cohort.frame["potential_followup_days"]).all()


def test_duplicate_after_excluded_row_is_preserved_and_missing_filing_excluded():
    bad_first = _row(777, "Detained", "NYC", "2024-06-01", "2024-01-01")
    valid_second = _row(777, "Detained", "NYC", "2024-06-01", "2024-07-01")
    missing_filing = {
        "case_id": 2,
        "proceeding_id": 778,
        "court_code": "NYC",
        "custody_status": "Detained",
        "filing_date": None,
        "completion_date": None,
        "nationality": "Mexico",
        "event": 0,
        "duration_days": 10,
    }
    inf_duration = _row(779, "Detained", "NYC", "2024-06-01", None, duration_days=float("inf"))
    cohort = prepare_cohort(
        pd.DataFrame([bad_first, valid_second, missing_filing, inf_duration]),
        as_of="2026-08-31",
    )
    assert cohort.analysis_rows == 1
    assert cohort.excluded["completion_before_filing"] == 1
    assert cohort.excluded["duplicate_proceeding_id"] == 0
    assert cohort.excluded["missing_duration"] == 2
    assert cohort.source_rows == cohort.analysis_rows + sum(cohort.excluded.values())


def test_calibration_counts_censored_at_exact_horizon_as_still_open():
    rows = []
    for i in range(12):
        rows.append(
            _row(
                i,
                "Detained",
                "NYC",
                "2025-01-01",
                "2025-07-01",
                event=1,
                duration_days=181,
                as_of="2026-01-01",
            )
        )
    for i in range(12, 30):
        rows.append(
            _row(
                i,
                "Detained",
                "NYC",
                "2025-01-01",
                None,
                event=0,
                duration_days=365,
                as_of="2026-01-01",
            )
        )
    cohort = prepare_cohort(pd.DataFrame(rows), as_of="2026-01-01")
    model = KaplanMeierBaseline(by=None, min_group_size=20).fit(cohort.frame)
    table = calibration_table(model, cohort.frame, horizons=(365,), min_group_size=20)
    assert table.iloc[0]["n_evaluable"] == 30
    assert table.iloc[0]["predicted_still_open"] == pytest.approx(0.6)
    assert table.iloc[0]["observed_still_open"] == pytest.approx(0.6)
    assert table.iloc[0]["abs_gap"] == pytest.approx(0.0)


def test_c_index_returns_none_when_no_comparable_pairs(tmp_path: Path):
    rows = []
    pid = 1
    for filing in ("2024-06-01", "2025-06-01"):
        for _ in range(25):
            rows.append(_row(pid, "Never Detained", "NYC", filing, None, as_of="2026-08-31"))
            pid += 1
    csv_path = tmp_path / "all_censored.csv"
    out_dir = tmp_path / "report"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cohort = prepare_cohort(pd.read_csv(csv_path), as_of="2026-08-31")
    assert c_index(cohort.frame, np.ones(len(cohort.frame))) is None

    report_main(
        [
            "--csv",
            str(csv_path),
            "--out",
            str(out_dir),
            "--min-group-size",
            "20",
            "--as-of",
            "2026-08-31",
        ]
    )
    assert (out_dir / "report.html").exists()
    assert (out_dir / "metrics.json").exists()


def test_completed_mae_ignores_unreached_medians():
    report = build_report(_pattern_frame(), cutoff="2025-01-01", min_group_size=20, as_of="2028-01-01")
    metrics = report["baseline_metrics"].set_index("baseline")
    assert pd.isna(metrics.loc["overall", "mae_completed_days"])
    assert metrics.loc["overall", "n_completed_scored"] == 0
    assert metrics.loc["custody_status", "mae_completed_days"] == pytest.approx(0.0)
    assert metrics.loc["custody_status", "n_completed_scored"] == 40


def test_nan_groups_in_summarize_metrics_and_baselines():
    frame = pd.DataFrame(
        {
            "duration_days": [30] * 25 + [400] * 25,
            "potential_followup_days": [500] * 50,
            "event": [1] * 25 + [0] * 25,
            "custody_status": [np.nan] * 25 + ["Never Detained"] * 25,
        }
    )
    table, curves, omitted = describe_groups(frame, "custody_status", min_group_size=20)
    assert omitted == 0
    assert len(table) == 2
    assert not curves.empty

    model = KaplanMeierBaseline(by="custody_status", min_group_size=20).fit(frame)
    cal = calibration_table(model, frame, horizons=(365,), min_group_size=20)
    assert len(cal) == 2
    assert completed_mae(frame, model.predict_median(frame)) == (pytest.approx(0.0), 25)


def test_write_report_utf8_and_plotly_js_before_every_chart(tmp_path: Path):
    from plotly.offline import get_plotlyjs

    report = build_report(_pattern_frame(), cutoff="2025-01-01", min_group_size=20, as_of="2028-01-01")
    write_report(report, tmp_path)
    html_text = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html_text

    sparse = dict(report)
    sparse["custody_curves"] = report["custody_curves"].iloc[0:0].copy()
    sparse["custody_table"] = report["custody_table"].iloc[0:0].copy()
    sparse_html = render_html(sparse)
    assert "No group was large enough to chart." in sparse_html
    for page in (html_text, sparse_html):
        # Charts draw while the page loads, so any chart above Plotly's code stays blank.
        assert page.count(get_plotlyjs()) == 1
        assert page.index(get_plotlyjs()) < page.index("plotly-graph-div")


def test_still_open_chart_marks_supported_horizons_in_months():
    from evaluation.charts import km_figure

    curves = pd.DataFrame({
        "label": ["Longer"] * 4 + ["Shorter"] * 2,
        "day": [0, 340, 365, 900, 0, 400],
        "still_open": [1, 0.9, 0.8, 0.6, 1, 0.7],
    })
    figure = km_figure(curves, "Share still open")
    markers = [(trace.name, trace.x[0], trace.y[0]) for trace in figure.data if trace.mode == "markers"]
    assert markers == [("Longer", 12, 0.8), ("Longer", 24, 0.8), ("Shorter", 12, 1)]
    # Over a wider dot, Plotly shows the tooltip of the line underneath instead.
    assert all(trace.marker.size <= 6 for trace in figure.data if trace.mode == "markers")
    assert figure.layout.xaxis.title.text == "Months since filing"


def test_custody_curve_and_median_use_the_supported_followup():
    from evaluation.charts import km_figure
    from evaluation.constants import CUSTODY_MIN_AT_RISK
    from evaluation.report import _display_table

    # Day 365 falls between observations, and the day 730 event shares a time with a marker.
    followup = [
        (100, 0, 40), (360, 1, 3), (400, 0, 2), (730, 1, 1), (760, 0, 4), (800, 0, 19), (900, 1, 1),
    ]
    frame = pd.DataFrame(
        [("Detained", day, event) for day, event, count in followup for _ in range(count)]
        + [("Released", 300, 0)] * 6 + [("Released", 900, 0)] * 19,
        columns=["custody_status", "duration_days", "event"],
    )
    table, curves, _ = describe_groups(frame, "custody_status", min_group_size=20, min_at_risk=CUSTODY_MIN_AT_RISK)
    assert curves.groupby("label")["day"].max().to_dict() == {"Detained": 800, "Released": 300}
    detained = table.set_index("label").loc["Detained"]
    assert detained["median_days"] == 900
    assert detained["at_risk_at_365"] == 27
    assert detained["at_risk_at_730"] == 25

    figure = km_figure(curves, "Share still open", summary=table)
    markers = [trace for trace in figure.data if trace.mode == "markers"]
    assert [trace.x[0] for trace in markers] == [12, 24]
    assert [trace.y[0] for trace in markers] == pytest.approx([0.9, 0.864])
    assert "27 under observation" in markers[0].hovertemplate
    assert "25 under observation" in markers[1].hovertemplate

    shown = _display_table(table).set_index("Group")
    assert shown.loc["Detained", "Median months to completion"] == "Insufficient follow-up for a stable estimate"
    assert shown.loc["Released", "Median months to completion"] == "More than 9.8 (over half still open)"
    assert shown.loc["Released", "Still open at 1 year"] == "Not enough follow-up"
    assert figure.layout.yaxis.range == (0, 1)
    assert figure.layout.yaxis.tickformat == ".0%"
    assert tuple(figure.data[0].y) == (0.5, 0.5)
    assert figure.data[0].line.dash == "dash"


def test_provisional_event_respects_as_of_and_strips_codes():
    frame = pd.DataFrame(
        [
            {"filing_date": "2024-01-01", "completion_date": "2024-03-01", "other_comp": " c "},
            {"filing_date": "2024-01-01", "completion_date": "2025-06-01", "other_comp": None},
        ]
    )
    assigned = assign_event(frame, pd.Timestamp("2024-12-31"))
    assert list(assigned["event"]) == [0, 0]
    assert assigned.loc[0, "duration_days"] == (pd.Timestamp("2024-03-01") - pd.Timestamp("2024-01-01")).days
    assert assigned.loc[1, "duration_days"] == (pd.Timestamp("2024-12-31") - pd.Timestamp("2024-01-01")).days


def test_streamlit_dashboard_renders_all_pages(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import app.pages_impl as pages_impl

    monkeypatch.setattr(pages_impl, "_repo_root", lambda: tmp_path)
    pages_impl._cached_report.clear()

    at_missing = AppTest.from_file("app/streamlit_app.py")
    at_missing.run(timeout=30)
    assert len(at_missing.exception) == 0
    assert any("missing" in err.value.lower() for err in at_missing.error)

    rows = []
    pid = 1
    for split, filing in (("train", "2023-06-01"), ("test", "2025-02-01")):
        for _ in range(55):
            rows.append(
                _row(
                    pid,
                    "Detained",
                    "NYC",
                    filing,
                    "2023-07-01" if split == "train" else "2025-03-01",
                    nationality="Mexico",
                    as_of="2026-08-31",
                )
            )
            pid += 1
            rows.append(
                _row(
                    pid,
                    "Never Detained",
                    "NEW",
                    filing,
                    None,
                    nationality="Honduras",
                    as_of="2026-08-31",
                )
            )
            pid += 1
    rows.append(
        _row(pid, "Detained", "NYB", "2026-08-01", "2026-08-31", nationality="Rareland", as_of="2026-08-31")
    )
    pd.DataFrame(rows).to_csv(tmp_path / ANALYSIS_CSV, index=False)
    pages_impl._cached_report.clear()

    at = AppTest.from_file("app/streamlit_app.py")
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert at.title[0].value == "Time in Limbo"

    for page_name, expected_title in (
        ("page_groups", "Wait times by group"),
        ("page_nationality", "Nationality"),
        ("page_baselines", "Simple estimates"),
        ("page_filing_year", "Wait times by filing year"),
        ("page_outcomes", "How cases end"),
    ):
        runner = tmp_path / f"run_{page_name}.py"
        runner.write_text(
            f"from app.pages_impl import {page_name}\n{page_name}()\n",
            encoding="utf-8",
        )
        page_test = AppTest.from_file(str(runner))
        page_test.run(timeout=30)
        assert len(page_test.exception) == 0
        assert page_test.title[0].value == expected_title
        if page_name == "page_outcomes":
            page_test.radio[0].set_value("Released custody group").run(timeout=30)
            assert len(page_test.exception) == 0
            assert any("too few cases marked Released" in item.value for item in page_test.info)


def test_build_analysis_table_deduplicates_lookups_and_filters_scope(tmp_path: Path):
    import duckdb

    db_path = tmp_path / "mock_eoir.duckdb"
    out_csv = tmp_path / "wide_analysis.csv"
    with duckdb.connect(str(db_path)) as con:
        con.sql(
            """
            CREATE TABLE proceedings (
                IDNPROCEEDING INTEGER,
                IDNCASE INTEGER,
                OSC_DATE DATE,
                COMP_DATE DATE,
                BASE_CITY_CODE VARCHAR,
                CASE_TYPE VARCHAR,
                CUSTODY VARCHAR,
                NAT VARCHAR,
                LANG VARCHAR,
                DEC_CODE VARCHAR,
                OTHER_COMP VARCHAR,
                ABSENTIA VARCHAR
            );
            INSERT INTO proceedings VALUES
                (1, 100, DATE '2024-01-10', DATE '2024-05-10', 'NYC', 'RMV', 'D', 'MX', 'SP', 'R', NULL, 'N'),
                (2, 101, DATE '2024-02-01', DATE '2024-04-01', 'NYB', 'RMV', 'N', 'EC', 'SP', NULL, ' c ', 'N'),
                (3, 102, DATE '2025-03-01', NULL, 'NYV', 'RMV', 'N', 'MX', 'SP', NULL, NULL, 'N'),
                (4, 103, DATE '2020-05-01', DATE '2021-01-01', 'NYC', 'RMV', 'D', 'MX', 'SP', 'R', NULL, 'N'),
                (5, 104, DATE '2024-02-01', NULL, 'LAX', 'RMV', 'D', 'MX', 'SP', NULL, NULL, 'N');
            CREATE TABLE lu_custody_status (strCode VARCHAR, strDescription VARCHAR);
            INSERT INTO lu_custody_status VALUES
                ('D', 'Detained'),
                ('D', 'Detained duplicate'),
                ('N', 'Never Detained');
            CREATE TABLE lu_nationality (NAT_CODE VARCHAR, NAT_NAME VARCHAR);
            INSERT INTO lu_nationality VALUES ('MX', 'MEXICO'), ('EC', 'ECUADOR');
            CREATE TABLE lu_language (strCode VARCHAR, strDescription VARCHAR);
            INSERT INTO lu_language VALUES ('SP', 'SPANISH');
            CREATE TABLE representatives (IDNCASE INTEGER, E_28_DATE DATE);
            INSERT INTO representatives VALUES
                (100, DATE '2024-01-15'),
                (100, DATE '2024-02-01'),
                (999, DATE '2024-01-01');
            """
        )

    written = build_analysis_table(destination=out_csv, source=str(db_path))
    table = pd.read_csv(written)
    assert list(table["proceeding_id"].sort_values()) == [1, 2, 3]
    indexed = table.set_index("proceeding_id")
    assert indexed.loc[1, "event"] == 1
    assert bool(indexed.loc[1, "has_attorney"]) is True
    assert pd.Timestamp(indexed.loc[1, "first_attorney_date"]) == pd.Timestamp("2024-01-15")
    assert indexed.loc[2, "event"] == 0
    assert indexed.loc[3, "event"] == 0
    assert bool(indexed.loc[3, "has_attorney"]) is False
    assert pd.isna(indexed.loc[3, "first_attorney_date"])


def _prepared_frame(**options):
    from data.prepare_features import prepare

    raw = pd.DataFrame(
        [
            {
                "proceeding_id": str(pid),
                "case_id": str(pid),
                "court_code": "NYC",
                "custody_status": "Detained",
                "filing_date": filing,
                "completion_date": completion,
                "nationality": "MX",
                "dec_code": "X" if completion else "",
                "other_comp": "",
            }
            for pid, (filing, completion) in enumerate(
                [("2024-01-01", "2024-03-01"), ("2024-06-01", ""), ("2025-02-01", "2026-10-01"),
                 ("2025-03-01", "2025-04-01")],
                start=1,
            )
        ]
    )
    accepted, _rejected, _audit = prepare(raw, as_of="2026-08-31", **options)
    return accepted


def test_prepared_table_cutoff_is_the_default_analysis_date():
    frame = _prepared_frame(provisional=True)
    cohort = prepare_cohort(frame)
    # Proceeding 3 completes after the table's cutoff, so its completion date
    # must not move the analysis date past what the table observed.
    assert cohort.as_of == pd.Timestamp("2026-08-31")
    assert cohort.event_rule_version == "provisional-C-T-v0"
    assert list(cohort.frame["event"]) == [1, 0, 0, 1]
    assert cohort.frame.loc[2, "duration_days"] == (pd.Timestamp("2026-08-31") - pd.Timestamp("2025-02-01")).days


def test_prepared_table_refuses_a_later_analysis_date_but_allows_an_earlier_one():
    frame = _prepared_frame(provisional=True)
    with pytest.raises(ValueError, match="after the table's cutoff"):
        prepare_cohort(frame, as_of="2026-10-01")
    assert prepare_cohort(frame, as_of="2026-01-01").as_of == pd.Timestamp("2026-01-01")


def test_prepared_table_without_event_rules_is_refused():
    with pytest.raises(ValueError, match="without event rules"):
        prepare_cohort(_prepared_frame())


def test_mixed_cutoffs_in_one_table_are_refused():
    frame = _prepared_frame(provisional=True)
    frame.loc[0, "as_of"] = "2026-01-01"
    with pytest.raises(ValueError, match="mixes"):
        prepare_cohort(frame)


def test_provisional_table_records_its_cutoff_and_rule():
    frame = pd.DataFrame([{"filing_date": "2024-01-01", "completion_date": None, "other_comp": None}])
    assigned = assign_event(frame, pd.Timestamp("2026-08-31"))
    assert assigned.loc[0, "as_of"] == "2026-08-31"
    assert assigned.loc[0, "event_rule_version"] == "provisional-C-T-v0"


def test_report_names_the_event_rule(tmp_path: Path):
    frame = _pattern_frame()
    frame["as_of"] = "2028-01-01"
    frame["event_rule_version"] = "provisional-C-T-v0"
    report = build_report(frame, cutoff="2025-01-01", min_group_size=20)
    assert report["as_of"] == "2028-01-01"
    write_report(report, tmp_path)
    assert "provisional-C-T-v0" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert '"event_rule_version": "provisional-C-T-v0"' in (tmp_path / "metrics.json").read_text(encoding="utf-8")


def test_restricted_mean_is_the_area_under_the_curve():
    from evaluation.baselines import fit_km, restricted_mean_days

    # Half decided on day 100, half still open at day 400.
    frame = pd.DataFrame({"duration_days": [100] * 10 + [400] * 10, "event": [1] * 10 + [0] * 10})
    model = fit_km(frame)
    # Open for all of days 0-100, then half open for days 100-300.
    assert restricted_mean_days(model, 300) == pytest.approx(100 + 0.5 * 200)
    # The curve stops at day 400 with half still open, so day 500 has no data.
    assert restricted_mean_days(model, 500) is None


def test_restricted_mean_is_known_when_every_proceeding_was_decided_early():
    from evaluation.baselines import fit_km, restricted_mean_days

    model = fit_km(pd.DataFrame({"duration_days": [50] * 5 + [150] * 5, "event": [1] * 10}))
    assert restricted_mean_days(model, 1095) == pytest.approx(100.0)


def test_unreached_median_shows_its_lower_bound_and_the_average():
    from evaluation.report import AVERAGE_COLUMN, _display_table

    frame = pd.DataFrame(
        {
            "duration_days": [100] * 20 + [1200] * 30 + [400] * 30,
            "potential_followup_days": [1200] * 50 + [400] * 30,
            "event": [1] * 20 + [0] * 60,
            "custody_status": ["Released"] * 50 + ["Detained"] * 30,
        }
    )
    table, _curves, _omitted = describe_groups(frame, "custody_status", min_group_size=20)
    released = table.set_index("group").loc["Released"]
    assert not released["median_reached"]
    assert released["last_followup_day"] == 1200
    assert released["restricted_mean_days"] == pytest.approx(100 + 0.6 * 995)
    detained = table.set_index("group").loc["Detained"]
    assert detained["restricted_mean_days"] is None or pd.isna(detained["restricted_mean_days"])

    shown = _display_table(table).set_index("Group")
    assert shown.loc["Released", "Median months to completion"] == "More than 39.4 (over half still open)"
    assert shown.loc["Released", AVERAGE_COLUMN] == "22.9"
    assert shown.loc["Detained", AVERAGE_COLUMN] == "Not enough follow-up"
    assert shown.loc["Detained", "Still open at 2 years"] == "Not enough follow-up"
    assert "Not reached" not in shown.to_string()


def test_model_results_loader_reads_runs_and_labels(tmp_path: Path):
    import json

    from evaluation.model_results import find_run, load_model_results, scores_table

    assert load_model_results(tmp_path) is None
    run = {
        "rule": "main",
        "features": "with_demographics",
        "references": {"court_code": "NYC", "custody_status": "Never Detained", "nationality": "ECUADOR"},
        "test_rows": 1234,
        "c_index_cox": 0.7371,
        "c_index_km_court_custody": 0.702,
    }
    (tmp_path / "results.json").write_text(
        json.dumps({"as_of": "2026-09-30", "split": "2025-01-01", "source_rows": 9, "runs": [run]}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "hazard_ratio": [3.1, 0.3, 1.5],
            "ci_lower_95": [3.0, 0.29, 1.2],
            "ci_upper_95": [3.2, 0.31, 1.8],
            "p": [0.0, 0.0, 0.01],
        },
        index=pd.Index(["court_code=NYB", "has_attorney", "nationality=GUATEMALA"], name="covariate"),
    ).to_csv(tmp_path / "hazard_ratios_main_with_demographics.csv")

    results = load_model_results(tmp_path)
    ratios = find_run(results, "main", "with_demographics")["ratios"]
    assert ratios["label"].tolist() == ["Court: 290 Broadway", "Attorney on record", "Nationality: Guatemala"]
    assert ratios["demographic"].tolist() == [False, False, True]
    assert scores_table(results).iloc[0]["Cox C-index"] == "0.737"


def _write_model_outputs(out_dir: Path) -> None:
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    run = {
        "rule": "main",
        "features": "with_demographics",
        "references": {"court_code": "NYC", "custody_status": "Never Detained"},
        "test_rows": 1234,
        "c_index_cox": 0.737,
        "c_index_km_court_custody": 0.702,
    }
    (out_dir / "results.json").write_text(
        json.dumps({"as_of": "2026-09-30", "split": "2025-01-01", "source_rows": 9, "runs": [run]}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "hazard_ratio": [2.9, 2.7, 0.43, 0.33],
            "ci_lower_95": [2.8, 2.6, 0.42, 0.32],
            "ci_upper_95": [3.0, 2.8, 0.44, 0.34],
            "p": [0.0, 0.0, 0.0, 0.0],
        },
        index=pd.Index(["court_code=NYB", "court_code=NYV", "court_code=NEW", "has_attorney"], name="covariate"),
    ).to_csv(out_dir / "hazard_ratios_main_with_demographics.csv")
    pd.DataFrame(
        {"first_year": [2.49, 0.19], "after_first_year": [3.62, 0.39]},
        index=pd.Index(["court_code=NYB", "has_attorney"], name="covariate"),
    ).to_csv(out_dir / "hazard_ratios_by_period.csv")


def test_model_headline_and_period_table(tmp_path: Path):
    from evaluation.model_results import find_run, headline_points, load_model_results, period_display

    _write_model_outputs(tmp_path)
    results = load_model_results(tmp_path)
    run = find_run(results, "main", "with_demographics")
    points = headline_points(run)
    assert "290 Broadway" in points[0] and "2.9 times the rate at 26 Federal Plaza" in points[0]
    assert "201 Varick Street" in points[1] and "2.7 times the rate" in points[1]
    assert "Newark" in points[2] and "57% lower" in points[2]
    assert headline_points({**run, "references": {}}) == []
    table = period_display(results["periods"])
    assert table.iloc[0].tolist() == ["Court: 290 Broadway", "2.49", "3.62"]
    assert results["charts"] == {}


def test_model_page_renders_story_charts_and_periods(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import app.pages_impl as pages_impl

    out_dir = tmp_path / "outputs" / "model"
    _write_model_outputs(out_dir)
    for name in ("km_court.png", "km_attorney.png"):
        fig, _ax = plt.subplots(figsize=(2, 2))
        fig.savefig(out_dir / name)
        plt.close(fig)
    monkeypatch.setattr(pages_impl, "_repo_root", lambda: tmp_path)

    runner = tmp_path / "run_page_model.py"
    runner.write_text(
        "import app.pages_impl as p\n"
        "from pathlib import Path\n"
        f"p._repo_root = lambda: Path({str(tmp_path)!r})\n"
        "p.page_model()\n",
        encoding="utf-8",
    )
    page = AppTest.from_file(str(runner))
    page.run(timeout=30)
    assert len(page.exception) == 0
    headers = [header.value for header in page.subheader]
    assert headers == ["Which case took longer?", "How do decision rates compare?"]
    extras = {section.label: section for section in page.expander}
    assert extras["How do waits differ when a lawyer is on record?"].get("imgs")
    assert extras["Do the differences change after a year?"].get("plotly_chart")
    assert any("can change after the first year" in p.value for p in page.markdown)


def test_the_map_draws_the_bundled_country_outlines():
    import gzip
    import json

    import evaluation.nationality as nationality

    table = pd.DataFrame({"label": ["Mexico", "Ecuador", "Atlantis"], "n": [80_000, 300, 60]})
    figure, unmapped = nationality.nationality_volume_map(table)
    assert unmapped["label"].tolist() == ["Atlantis"]

    bundled = Path(nationality.__file__).with_name("world_map.geojson.gz")
    outlines = {
        feature["id"]: [
            point
            for polygon in feature["geometry"]["coordinates"]
            for ring in polygon
            for point in (*ring, (None, None))
        ]
        for feature in json.loads(gzip.decompress(bundled.read_bytes()))["features"]
    }
    no_count, *countries, _ = figure.data
    drawn = {trace.name: trace for trace in countries}
    assert set(drawn) == {"Mexico<br>80,000 proceedings", "Ecuador<br>300 proceedings"}
    mexico, ecuador = drawn["Mexico<br>80,000 proceedings"], drawn["Ecuador<br>300 proceedings"]
    assert (mexico.fillcolor, ecuador.fillcolor) == (nationality._VOLUME_COLORS[5], nationality._VOLUME_COLORS[1])
    for trace, expected in (
        (mexico, outlines.pop("MEX")),
        (ecuador, outlines.pop("ECU")),
        (no_count, [point for outline in outlines.values() for point in outline]),
    ):
        # Half of the bundled file's last decimal, so every point still rounds to the same place.
        np.testing.assert_allclose(
            np.column_stack([np.asarray(trace.x, dtype=float), np.asarray(trace.y, dtype=float)]),
            np.asarray(expected, dtype=float),
            rtol=0,
            atol=0.0005,
        )


def test_code_names_map_codes_and_pass_unknown_names_through():
    from evaluation.code_names import build_lookup, code_name, display_name
    from evaluation.model_results import covariate_label, reference_sentence

    raw = pd.DataFrame(
        {"proceeding_id": ["1", "2", "3", "4"], "nationality": ["EC", "EC", "EC", "DC"], "language": ["SP"] * 4}
    )
    named = pd.DataFrame(
        {
            "proceeding_id": ["1", "2", "3", "4"],
            "nationality": ["ECUADOR", "ECUADOR", "PERU", "DEMOCRATIC REPUBLIC OF CONGO"],
            "language": ["SPANISH"] * 4,
        }
    )
    lookup = build_lookup(raw, named).set_index(["field", "code"])
    assert lookup.loc[("nationality", "EC"), "name"] == "ECUADOR"
    assert lookup.loc[("nationality", "EC"), "share"] == pytest.approx(0.667, abs=0.001)
    assert display_name("DEMOCRATIC REPUBLIC OF CONGO") == "Democratic Republic of Congo"
    assert display_name("Jamaican Creole English") == "Jamaican Creole English"
    # The saved lookup labels the model's codes.
    assert code_name("nationality", "EC") == "Ecuador"
    assert code_name("language", "SP") == "Spanish"
    assert covariate_label("nationality=EC") == "Nationality: Ecuador"
    assert covariate_label("language=SP") == "Language: Spanish"
    assert covariate_label("nationality=GUATEMALA") == "Nationality: Guatemala"
    sentence = reference_sentence({"references": {"nationality": "MX", "language": "SP"}})
    assert "nationality Mexico" in sentence and "language Spanish" in sentence


def test_filing_year_curves_keep_only_years_followed_a_full_year():
    from evaluation.summarize import filing_year_groups

    rows = []
    pid = 1
    for year, completion in (("2022", "2022-09-01"), ("2023", None), ("2024", None)):
        for _ in range(60):
            rows.append(_row(pid, "Never Detained", "NYC", f"{year}-03-01", completion, as_of="2025-06-30"))
            pid += 1
    cohort = prepare_cohort(pd.DataFrame(rows), as_of="2025-06-30")
    table, curves, omitted, left_out = filing_year_groups(cohort.frame, cohort.as_of, min_group_size=50)
    assert table["label"].tolist() == ["2022", "2023"]
    assert left_out == [2024]
    assert omitted == 0
    assert set(curves["label"]) == {"2022", "2023"}
    assert table.loc[table["label"] == "2022", "still_open_at_365"].item() == 0
    assert table.loc[table["label"] == "2023", "still_open_at_365"].item() == 1

    from evaluation.narrative import filing_year_sentence

    sentence = filing_year_sentence(table)
    assert "0% of 2022 filings and 100% of 2023 filings" in sentence
    assert "waiting longer" in sentence


def test_outcomes_by_court_split_absentia_and_hide_small_cells():
    from evaluation.outcomes import ABSENTIA, absentia_sentence, classify_outcome, outcomes_by_court

    def rows(court, count, dec, other, absentia, completion="2024-06-01"):
        return [
            {**_row(i, "Never Detained", court, "2024-01-01", completion, as_of="2025-01-01"),
             "dec_code": dec, "other_comp": other, "absentia": absentia}
            for i in range(count)
        ]

    frame = pd.DataFrame(
        rows("NYC", 60, "X", None, "Y")
        + rows("NYC", 55, "X", None, "N")
        + rows("NYC", 51, None, "C", None)
        + rows("NYC", 3, "R", None, "N")
        + rows("NYC", 40, None, None, None, completion=None)
        + rows("NYB", 70, "X", None, "Y")
        + rows("NYB", 80, "U", None, "N")
    )
    frame["proceeding_id"] = range(len(frame))
    cohort = prepare_cohort(frame, as_of="2025-01-01")
    assert classify_outcome(cohort.frame.loc[cohort.frame["completed"]]).value_counts()[ABSENTIA] == 130
    shares, summary, suppressed = outcomes_by_court(cohort.frame, min_group_size=50)
    nyc = shares.loc[shares["court"] == "NYC"].set_index("outcome")
    # Pending cases are not completed; the 3 relief grants are under the floor and hidden.
    assert nyc.loc[ABSENTIA, "share"] == pytest.approx(60 / 169)
    assert "Other judge decision (relief, termination, other)" not in nyc.index
    assert suppressed == 1
    by_court = summary.set_index("court")
    assert by_court.loc["NYC", "absentia_share_of_removals"] == pytest.approx(60 / 115)
    assert by_court.loc["NYB", "absentia_share_of_completed"] == pytest.approx(70 / 150)
    assert "130 of 185 removal orders (70%)" in absentia_sentence(summary)

    no_codes, _summary, _ = outcomes_by_court(prepare_cohort(frame.drop(columns=["dec_code"])).frame)
    assert no_codes.empty


def test_report_html_has_filing_year_and_outcome_sections(tmp_path: Path):
    from evaluation.constants import JUDGE_DIRECTORIES
    from evaluation.court_stories import COURT_STORIES

    frame = _pattern_frame()
    frame["dec_code"] = "X"
    frame["other_comp"] = None
    frame["absentia"] = "Y"
    report = build_report(frame, cutoff="2025-01-01", min_group_size=5)
    page = render_html(report)
    assert "Wait times by filing year" in page
    assert all(url in page for url in JUDGE_DIRECTORIES.values())
    assert all(url in page for story in COURT_STORIES for _, url in story.sources)
    assert "How cases end, by court" in page
    assert "removal orders" in page


def test_report_lists_filing_years_in_order_instead_of_by_size():
    years = ["2022"] * 20 + ["2023"] * 40 + ["2025"] * 20
    frame = pd.DataFrame(
        [_row(pid, "Detained", "NYC", f"{year}-03-01", f"{year}-09-01") for pid, year in enumerate(years)]
    )
    page = render_html(build_report(frame, cutoff="2025-01-01", min_group_size=5))
    assert '"y":["2022","2023"]' in page
