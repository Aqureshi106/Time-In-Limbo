import pandas as pd
import pytest

from evaluation.cohort import prepare_cohort
from evaluation.outcomes import (
    ABSENTIA,
    ATTENDANCE_UNRECORDED,
    DISMISSED,
    MOVED,
    OTHER_RECORDED_COMPLETION,
    PENDING_OUTCOME,
    PRESENT,
    RELIEF_GRANTED,
    TERMINATED,
    released_outcome_sentence,
    released_outcomes,
)
from evaluation.report import build_report, metrics_payload


def test_released_outcomes_use_all_released_proceedings_at_the_cutoff():
    rows = []

    def add_rows(count, dec=None, other=None, absentia=None, completed="2024-06-01", custody="Released"):
        for _ in range(count):
            rows.append({
                "proceeding_id": len(rows),
                "case_id": len(rows),
                "court_code": "NYC",
                "nationality": "ECUADOR",
                "filing_date": "2024-01-01",
                "completion_date": completed,
                "duration_days": 152 if completed else 366,
                "event": int(completed is not None and other not in {"C", "T"}),
                "custody_status": custody,
                "dec_code": dec,
                "other_comp": other,
                "absentia": absentia,
            })

    add_rows(4, completed=None)
    add_rows(2, dec="X", absentia="Y", completed="2025-02-01")
    add_rows(3, other="C")
    add_rows(1, dec="X", other="T", absentia="Y")
    add_rows(3, dec="X", absentia="Y")
    add_rows(3, dec="X", absentia="N")
    add_rows(3, dec="X")
    add_rows(3, dec="U")
    add_rows(3, dec="R")
    add_rows(3, dec="T")
    add_rows(3, dec="V")
    add_rows(2, other="A")
    add_rows(1, other="F")
    add_rows(3, dec="X", absentia="Y", custody="Detained")

    data = pd.DataFrame(rows)
    cohort = prepare_cohort(data, as_of="2025-01-01")
    shares, suppressed = released_outcomes(cohort.frame, min_group_size=3)
    counts = shares.set_index("outcome")["n"].to_dict()
    assert counts == {
        PENDING_OUTCOME: 6,
        MOVED: 4,
        ABSENTIA: 3,
        PRESENT: 3,
        ATTENDANCE_UNRECORDED: 3,
        DISMISSED: 3,
        TERMINATED: 3,
        RELIEF_GRANTED: 3,
        "Other judge decision": 3,
        OTHER_RECORDED_COMPLETION: 3,
    }
    assert suppressed == 0
    assert shares["share"].sum() == pytest.approx(1)
    assert released_outcome_sentence(shares) == (
        "Among cases marked Released, 17.6% (6) had no recorded end date "
        "and 11.8% (4) moved to another court."
    )

    data.loc[data["custody_status"].eq("Detained"), "filing_date"] = "2024-05-01"
    report = build_report(data, as_of="2025-01-01", cutoff="2024-05-01", min_group_size=3)
    payload = metrics_payload(report)
    assert {row["outcome"]: row["n"] for row in payload["released_outcome_shares"]} == counts
    assert payload["released_outcomes_suppressed"] == 0


def test_released_outcomes_withhold_small_cohorts_and_recoverable_small_cells():
    frame = pd.DataFrame({
        "custody_status": "Released",
        "completed": [False] + [True] * 23,
        "dec_code": [None] + ["X"] * 12 + ["R"] * 10 + [None],
        "other_comp": [None] * 23 + ["F"],
        "absentia": ["N"] * 24,
    })
    shares, suppressed = released_outcomes(frame, min_group_size=5)
    assert shares["outcome"].tolist() == [PRESENT]
    assert shares["share"].tolist() == [0.5]
    assert suppressed == 3
    assert released_outcome_sentence(shares) is None

    small, _ = released_outcomes(frame.head(4), min_group_size=5)
    missing_codes, _ = released_outcomes(frame.drop(columns=["dec_code"]), min_group_size=5)
    assert small.empty
    assert missing_codes.empty
