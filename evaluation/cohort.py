"""Read the shared analysis table. One row is one proceeding."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = (
    "case_id",
    "proceeding_id",
    "court_code",
    "custody_status",
    "filing_date",
    "completion_date",
    "nationality",
    "event",
    "duration_days",
)

ANALYSIS_COLUMNS = (
    "duration_days",
    "potential_followup_days",
    "event",
    "court_code",
    "custody_status",
    "nationality",
    "filing_date",
)


@dataclass(frozen=True)
class Cohort:
    """Analysis rows only. Case and proceeding ids are not kept."""

    frame: pd.DataFrame
    as_of: pd.Timestamp
    source_rows: int
    excluded: dict[str, int]

    @property
    def analysis_rows(self) -> int:
        return int(len(self.frame))


def _as_day(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(None)
    return stamp.normalize()


def prepare_cohort(df: pd.DataFrame, as_of=None) -> Cohort:
    """Use event and duration_days from the analysis table.

    This does not decide who is censored. Pending rows and change-of-venue or
    transfer rows are already marked event = 0 on the table. event = 1 means
    the proceeding was decided.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Analysis table is missing columns: {', '.join(missing)}")

    work = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    work["filing_date"] = pd.to_datetime(work["filing_date"])
    work["completion_date"] = pd.to_datetime(work["completion_date"])
    work["event"] = pd.to_numeric(work["event"], errors="coerce")
    work["duration_days"] = pd.to_numeric(work["duration_days"], errors="coerce")

    if as_of is None:
        if work["completion_date"].notna().any():
            as_of = work["completion_date"].max()
        else:
            as_of = work["filing_date"].max()
    as_of = _as_day(as_of)

    completion_before = work["completion_date"].notna() & (
        work["completion_date"] < work["filing_date"]
    )
    filed_after = ~completion_before & (work["filing_date"] > as_of)
    negative = ~(completion_before | filed_after) & work["duration_days"].notna() & (
        work["duration_days"] < 0
    )
    invalid_event = ~(completion_before | filed_after | negative) & ~work["event"].isin([0, 1])
    missing_duration = ~(completion_before | filed_after | negative | invalid_event) & work[
        "duration_days"
    ].isna()
    already_out = completion_before | filed_after | negative | invalid_event | missing_duration
    duplicate = ~already_out & work["proceeding_id"].duplicated(keep="first")
    excluded = {
        "invalid_event": int(invalid_event.sum()),
        "missing_duration": int(missing_duration.sum()),
        "negative_duration": int(negative.sum()),
        "completion_before_filing": int(completion_before.sum()),
        "filed_after_as_of": int(filed_after.sum()),
        "duplicate_proceeding_id": int(duplicate.sum()),
    }
    data = work.loc[~(already_out | duplicate)].copy()
    data["event"] = data["event"].astype(int)
    data["duration_days"] = data["duration_days"].astype(int)
    data["potential_followup_days"] = (as_of - data["filing_date"]).dt.days.astype(int)
    data["custody_status"] = (
        data["custody_status"].replace("", pd.NA).fillna("Missing custody status").astype(str)
    )
    data["court_code"] = data["court_code"].replace("", pd.NA).fillna("Missing court").astype(str)
    data["nationality"] = (
        data["nationality"].replace("", pd.NA).fillna("Missing nationality").astype(str)
    )
    data = data.loc[:, ANALYSIS_COLUMNS].reset_index(drop=True)
    return Cohort(frame=data, as_of=as_of, source_rows=int(len(df)), excluded=excluded)


def time_split(frame: pd.DataFrame, cutoff) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by filing date. The cutoff day itself goes to the later cohort."""

    day = _as_day(cutoff)
    train = frame.loc[frame["filing_date"] < day].reset_index(drop=True)
    test = frame.loc[frame["filing_date"] >= day].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"Time split at {day.date()} left one side empty.")
    return train, test
