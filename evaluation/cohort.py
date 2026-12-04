"""Read the shared analysis table. One row is one proceeding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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

# Kept when the table has them, for the outcome-by-court view. They describe
# how a completed proceeding ended and never change event or duration_days.
OUTCOME_COLUMNS = ("dec_code", "other_comp", "absentia")


@dataclass(frozen=True)
class Cohort:
    """Analysis rows only. Case and proceeding ids are not kept."""

    frame: pd.DataFrame
    as_of: pd.Timestamp
    source_rows: int
    excluded: dict[str, int]
    event_rule_version: str | None = None

    @property
    def analysis_rows(self) -> int:
        return int(len(self.frame))


def _as_day(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(None)
    return stamp.normalize()


def _day_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series)
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed.dt.normalize()


def _clean_label_series(series: pd.Series, missing_label: str) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.replace("", pd.NA).fillna(missing_label).astype(str)


def _single_value(df: pd.DataFrame, column: str):
    """The one value a provenance column carries, or None when the column is absent."""

    if column not in df.columns:
        return None
    values = df[column].dropna().astype(str).str.strip()
    values = values.loc[values != ""].unique()
    if len(values) > 1:
        raise ValueError(
            f"Analysis table mixes {len(values)} values in `{column}`. Prepare it again with one setting."
        )
    return values[0] if len(values) else None


def _table_provenance(df: pd.DataFrame, as_of):
    """Read the cutoff and event rule the analysis table was prepared with.

    `data.prepare_features` writes `as_of` and `event_rule_version` on every
    row. Its event and duration fields are only valid through that cutoff, so a
    later analysis date would count completions the table already censored.
    """

    rule_version = _single_value(df, "event_rule_version")
    if rule_version == "unresolved":
        raise ValueError(
            "Analysis table was prepared without event rules, so it holds only pending proceedings. "
            "Prepare it again with --provisional or --rules before evaluating."
        )
    table_as_of = _single_value(df, "as_of")
    if table_as_of is None:
        return as_of, rule_version
    table_day = _as_day(table_as_of)
    if as_of is None:
        return table_day, rule_version
    if _as_day(as_of) > table_day:
        raise ValueError(
            f"Analysis date {_as_day(as_of).date()} is after the table's cutoff {table_day.date()}. "
            "Events after that cutoff are not in the table."
        )
    return as_of, rule_version


def prepare_cohort(df: pd.DataFrame, as_of=None) -> Cohort:
    """Use event and duration_days from the analysis table.

    This does not decide who is censored among completed rows at or before the
    analysis date: pending rows and change-of-venue or transfer rows are already
    marked event = 0 on the table, while event = 1 means the proceeding was
    decided. Completions after `as_of` are treated as still open at `as_of`.

    When the table carries an `as_of` column, that cutoff is the default
    analysis date. Otherwise the latest valid completion date is used.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Analysis table is missing columns: {', '.join(missing)}")
    as_of, rule_version = _table_provenance(df, as_of)

    outcome_columns = [column for column in OUTCOME_COLUMNS if column in df.columns]
    work = df.loc[:, [*REQUIRED_COLUMNS, *outcome_columns]].copy()
    work["filing_date"] = _day_series(work["filing_date"])
    work["completion_date"] = _day_series(work["completion_date"])
    work["event"] = pd.to_numeric(work["event"], errors="coerce")
    work["duration_days"] = pd.to_numeric(work["duration_days"], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

    missing_filing = work["filing_date"].isna()
    completion_before = (
        ~missing_filing
        & work["completion_date"].notna()
        & (work["completion_date"] < work["filing_date"])
    )

    if as_of is None:
        valid_completions = work.loc[~completion_before, "completion_date"].dropna()
        if not valid_completions.empty:
            as_of = valid_completions.max()
        else:
            valid_pending = work.loc[
                ~missing_filing & work["duration_days"].notna() & (work["duration_days"] >= 0)
            ]
            if not valid_pending.empty:
                inferred_end = valid_pending["filing_date"] + pd.to_timedelta(
                    valid_pending["duration_days"], unit="D"
                )
                as_of = inferred_end.max()
            else:
                as_of = work["filing_date"].dropna().max()
    if pd.isna(as_of):
        raise ValueError("Cannot determine an analysis date from empty or missing dates.")
    as_of = _as_day(as_of)

    filed_after = ~(missing_filing | completion_before) & (work["filing_date"] > as_of)
    negative = (
        ~(missing_filing | completion_before | filed_after)
        & work["duration_days"].notna()
        & (work["duration_days"] < 0)
    )
    invalid_event = (
        ~(missing_filing | completion_before | filed_after | negative)
        & ~work["event"].isin([0, 1])
    )
    missing_duration = missing_filing | (
        ~(completion_before | filed_after | negative | invalid_event)
        & work["duration_days"].isna()
    )
    already_out = completion_before | filed_after | negative | invalid_event | missing_duration
    duplicate = pd.Series(False, index=work.index)
    duplicate.loc[~already_out] = work.loc[~already_out, "proceeding_id"].duplicated(keep="first")
    excluded = {
        "invalid_event": int(invalid_event.sum()),
        "missing_duration": int(missing_duration.sum()),
        "negative_duration": int(negative.sum()),
        "completion_before_filing": int(completion_before.sum()),
        "filed_after_as_of": int(filed_after.sum()),
        "duplicate_proceeding_id": int(duplicate.sum()),
    }
    data = work.loc[~(already_out | duplicate)].copy()
    potential_followup = (as_of - data["filing_date"]).dt.days.astype(int)
    after_as_of = (
        (data["completion_date"].notna() & (data["completion_date"] > as_of))
        | (data["duration_days"] > potential_followup)
    )
    data["event"] = data["event"].where(~after_as_of, 0).astype(int)
    data["duration_days"] = (
        np.rint(data["duration_days"]).astype(int).where(~after_as_of, potential_followup)
    )
    data["potential_followup_days"] = potential_followup
    data["custody_status"] = _clean_label_series(data["custody_status"], "Missing custody status")
    data["court_code"] = _clean_label_series(data["court_code"], "Missing court")
    data["nationality"] = _clean_label_series(data["nationality"], "Missing nationality")
    data["completed"] = data["completion_date"].notna() & (data["completion_date"] <= as_of)
    for column in outcome_columns:
        data[column] = data[column].astype("string").str.strip().str.upper().replace("", pd.NA)
    data = data.loc[:, [*ANALYSIS_COLUMNS, "completed", *outcome_columns]].reset_index(drop=True)
    return Cohort(
        frame=data,
        as_of=as_of,
        source_rows=int(len(df)),
        excluded=excluded,
        event_rule_version=rule_version,
    )


def time_split(frame: pd.DataFrame, cutoff) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by filing date. The cutoff day itself goes to the later cohort."""

    day = _as_day(cutoff)
    train = frame.loc[frame["filing_date"] < day].reset_index(drop=True)
    test = frame.loc[frame["filing_date"] >= day].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"Time split at {day.date()} left one side empty.")
    return train, test
