"""Short group-level sentences. No individual cases and no causal claims."""

from __future__ import annotations

import pandas as pd

from evaluation.constants import RESTRICTED_MEAN_DAYS


def _median_phrase(row: pd.Series) -> str:
    if bool(row["median_reached"]):
        return f"{row['median_days']:,.0f} days"
    return (
        f"more than {int(row['last_followup_day']):,} days "
        "(over half were still open at the last follow-up, so the exact median is not known yet)"
    )


def _average_phrase(detained: pd.Series, never: pd.Series, window: int) -> str:
    values = (detained.get("restricted_mean_days"), never.get("restricted_mean_days"))
    if any(value is None or pd.isna(value) for value in values):
        return ""
    return (
        f"Within the first {window:,} days, detained proceedings were open {values[0]:,.0f} days "
        f"on average and never-detained proceedings {values[1]:,.0f} days. "
    )


def custody_comparison(summary: pd.DataFrame, window: int = RESTRICTED_MEAN_DAYS) -> str | None:
    if summary.empty:
        return None
    indexed = summary.set_index("group")
    by_lower = {str(key).strip().lower(): key for key in indexed.index}
    if "detained" not in by_lower or "never detained" not in by_lower:
        return None
    detained = indexed.loc[by_lower["detained"]]
    never = indexed.loc[by_lower["never detained"]]
    return (
        "The Kaplan-Meier median time to completion is "
        f"{_median_phrase(detained)} for detained proceedings and "
        f"{_median_phrase(never)} for never-detained proceedings. "
        f"At 365 days, {detained['still_open_at_365']:.0%} of detained proceedings "
        f"and {never['still_open_at_365']:.0%} of never-detained proceedings were still open. "
        f"At 730 days, those shares are {detained['still_open_at_730']:.0%} and "
        f"{never['still_open_at_730']:.0%}. "
        f"{_average_phrase(detained, never, window)}"
        "This is a group difference, not a causal effect of detention."
    )


def event_rule_sentence(version: str | None) -> str:
    if not version:
        return "The table does not record which event rule set event = 0 or 1."
    return f"The event rule that set event = 0 or 1 is {version}."


def omission_sentence(custody_omitted: int, court_omitted: int, min_group_size: int) -> str:
    def clause(count: int, noun: str) -> str:
        if count == 0:
            return f"no {noun} group was omitted"
        if count == 1:
            return f"1 {noun} group was omitted"
        return f"{count} {noun} groups were omitted"

    return (
        f"{clause(custody_omitted, 'custody').capitalize()}, and {clause(court_omitted, 'court')}, "
        f"because a group is omitted when it has fewer than {min_group_size} proceedings. "
        "Names and sizes of omitted groups are not shown, and the tables do not sum to the cohort total."
    )


def skipped_horizon_sentence(skipped: tuple[int, ...] | list[int], as_of: str, cutoff: str) -> str | None:
    if not skipped:
        return None
    days = ", ".join(str(day) for day in skipped)
    return (
        f"The later cohort is not checked at {days} days. "
        f"Filings in that cohort start on {cutoff} and follow-up ends on {as_of}, "
        "which is shorter than that horizon. A still-open rate there would look low "
        "only because the window has not elapsed."
    )


def largest_gap_sentence(calibration: pd.DataFrame) -> str | None:
    if calibration.empty:
        return None
    row = calibration.loc[calibration["abs_gap"].idxmax()]
    return (
        f"The largest gap is {row['label']} at {int(row['horizon_days'])} days: "
        f"the baseline expected {row['predicted_still_open']:.0%} still open and "
        f"the later cohort showed {row['observed_still_open']:.0%} "
        f"(n={int(row['n_evaluable']):,} proceedings that could be checked at that horizon). "
        "A gap means the earlier pattern did not carry forward unchanged."
    )


def median_note(window: int = RESTRICTED_MEAN_DAYS) -> str:
    return (
        "A median exists only once half of a group has been decided. Filings start in 2022 and "
        "follow-up ends on the analysis date, so groups that move slowly, or that many proceedings "
        "leave by transfer or change of venue, have not reached that point yet. For them the table "
        "gives the bound the data do support: the median is more than the last day observed. The "
        "average column is the restricted mean: the average number of days a proceeding was open "
        f"during its first {window // 365} years, read from the same curve, so it counts censored "
        "proceedings for as long as they were followed. It is not the average total length, which "
        "the data cannot give yet. It is left blank when a group was not followed for the full window."
    )


def filing_year_sentence(table: pd.DataFrame, horizon: int = 365) -> str | None:
    """Share still open at `horizon` days, by filing year. A description, not a forecast."""

    column = f"still_open_at_{horizon}"
    if table.empty or column not in table.columns or len(table) < 2:
        return None
    values = [
        f"{row[column]:.0%} of {row['label']} filings"
        for _, row in table.iterrows()
        if row[column] is not None and not pd.isna(row[column])
    ]
    if len(values) < 2:
        return None
    first, last = table.iloc[0], table.iloc[-1]
    change = last[column] - first[column]
    if abs(change) < 0.02:
        trend = f"about the same for {last['label']} filings as for {first['label']} filings"
    elif change > 0:
        trend = (
            f"higher for {last['label']} filings than for {first['label']} filings, "
            "so later cohorts were waiting longer at the same point"
        )
    else:
        trend = (
            f"lower for {last['label']} filings than for {first['label']} filings, "
            "so later cohorts were decided sooner at the same point"
        )
    return (
        f"{horizon} days after filing, " + ", ".join(values[:-1]) + f" and {values[-1]} were still open. "
        f"The share still open is {trend}."
    )
