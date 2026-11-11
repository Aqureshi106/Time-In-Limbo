"""Cohort rules, suppression, baselines, and the written report."""

from pathlib import Path

import pandas as pd
import pytest

from evaluation.baselines import KaplanMeierBaseline
from evaluation.cohort import prepare_cohort, time_split
from evaluation.constants import limits_statement
from evaluation.metrics import c_index, calibration_table
from evaluation.narrative import custody_comparison, largest_gap_sentence, skipped_horizon_sentence
from evaluation.privacy import published_keys
from evaluation.provisional_table import assign_event
from evaluation.report import build_report, render_html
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
    assert "730" in note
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
