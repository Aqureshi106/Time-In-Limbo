"""Turn an extract into a censored duration cohort."""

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
)

ANALYSIS_COLUMNS = (
    "duration_days",
    "potential_followup_days",
    "event",
    "court_code",
    "custody_status",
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
    """Define duration and censoring for removal proceedings.

    The clock starts on the filing date. A proceeding with a completion date
    on or before the analysis date counts as completed. A proceeding that is
    still open, or that completes after the analysis date, is censored at the
    analysis date. The extract has no official release date, so the default
    analysis date is the latest completion date in the file.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Extract is missing columns: {', '.join(missing)}")

    work = df.loc[:, REQUIRED_COLUMNS].copy()
    work["filing_date"] = pd.to_datetime(work["filing_date"])
    work["completion_date"] = pd.to_datetime(work["completion_date"])

    if as_of is None:
        if work["completion_date"].notna().any():
            as_of = work["completion_date"].max()
        else:
            as_of = work["filing_date"].max()
    as_of = _as_day(as_of)

    negative = work["completion_date"].notna() & (work["completion_date"] < work["filing_date"])
    filed_after = ~negative & (work["filing_date"] > as_of)
    duplicate = ~(negative | filed_after) & work["proceeding_id"].duplicated(keep="first")
    excluded = {
        "completion_before_filing": int(negative.sum()),
        "filed_after_as_of": int(filed_after.sum()),
        "duplicate_proceeding_id": int(duplicate.sum()),
    }
    keep = ~(negative | filed_after | duplicate)
    data = work.loc[keep].copy()

    completed = data["completion_date"].notna() & (data["completion_date"] <= as_of)
    data["event"] = completed.astype(int)
    end = data["completion_date"].where(completed, as_of)
    data["duration_days"] = (end - data["filing_date"]).dt.days.astype(int)
    data["potential_followup_days"] = (as_of - data["filing_date"]).dt.days.astype(int)
    if (data["duration_days"] < 0).any():
        raise ValueError("Duration went negative after cohort rules. This is a bug.")

    data["custody_status"] = (
        data["custody_status"].replace("", pd.NA).fillna("Missing custody status").astype(str)
    )
    data["court_code"] = data["court_code"].replace("", pd.NA).fillna("Missing court").astype(str)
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
