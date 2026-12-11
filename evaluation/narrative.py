"""Short group-level sentences. No individual cases and no causal claims."""

from __future__ import annotations

import pandas as pd

from evaluation.constants import CUSTODY_MIN_AT_RISK, DAYS_PER_MONTH, HORIZONS, RESTRICTED_MEAN_DAYS


CUSTODY_CURVE_NOTE = (
    f"Each custody line ends when fewer than {CUSTODY_MIN_AT_RISK} proceedings are still under observation."
)


def followup_label(days: int) -> str:
    if days % 365 == 0 and days > 0:
        years = days // 365
        return f"{years} {'year' if years == 1 else 'years'}"
    return f"{days / DAYS_PER_MONTH:.1f} months"


def _median_phrase(row: pd.Series) -> str:
    last_day = row.get("last_supported_day", row["last_followup_day"])
    if pd.isna(last_day) or (row["median_reached"] and row["median_days"] > last_day):
        return "too uncertain to estimate with the available follow-up"
    if bool(row["median_reached"]):
        return f"{row['median_days'] / DAYS_PER_MONTH:,.1f} months"
    return (
        f"more than {last_day / DAYS_PER_MONTH:,.1f} months "
        "(the estimated share still open stayed above 50%)"
    )


def _average_phrase(detained: pd.Series, never: pd.Series, window: int) -> str:
    values = (detained.get("restricted_mean_days"), never.get("restricted_mean_days"))
    if any(value is None or pd.isna(value) for value in values):
        return ""
    for row in (detained, never):
        last_day = row.get("last_supported_day", row["last_followup_day"])
        if pd.isna(last_day) or last_day < min(window, row["last_followup_day"]):
            return ""
    return (
        f"Within the first {followup_label(window)}, detained proceedings were open "
        f"{values[0] / DAYS_PER_MONTH:,.1f} months on average and never-detained proceedings "
        f"{values[1] / DAYS_PER_MONTH:,.1f} months. "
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
    comparisons = []
    for horizon in HORIZONS:
        risk_column = f"at_risk_at_{horizon}"
        if risk_column in indexed and (pd.isna(detained[risk_column]) or pd.isna(never[risk_column])):
            continue
        estimate_column = f"still_open_at_{horizon}"
        comparisons.append(
            f"At {followup_label(horizon)}, the estimated shares still open were "
            f"{detained[estimate_column]:.0%} for detained proceedings and "
            f"{never[estimate_column]:.0%} for never-detained proceedings. "
        )
    return (
        "The Kaplan-Meier median time to completion for detained proceedings is "
        f"{_median_phrase(detained)}. For never-detained proceedings it is {_median_phrase(never)}. "
        + "".join(comparisons)
        + _average_phrase(detained, never, window)
        + "These estimates describe differences between custody groups."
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
    horizons = ", ".join(followup_label(day) for day in skipped)
    return (
        f"The later cohort has insufficient follow-up for a check at {horizons}. "
        f"Filings in that cohort start on {cutoff} and follow-up ends on {as_of}, "
        "which is shorter than that horizon. A still-open rate there would look low "
        "only because the window has not elapsed."
    )


def largest_gap_sentence(calibration: pd.DataFrame) -> str | None:
    if calibration.empty:
        return None
    row = calibration.loc[calibration["abs_gap"].idxmax()]
    return (
        f"The largest gap is {row['label']} at {followup_label(int(row['horizon_days']))}. "
        f"The baseline expected {row['predicted_still_open']:.0%} still open and "
        f"the later cohort showed {row['observed_still_open']:.0%} "
        f"(n={int(row['n_evaluable']):,} proceedings that could be checked at that horizon). "
        "A gap means the earlier pattern did not carry forward unchanged."
    )


def median_note(window: int = RESTRICTED_MEAN_DAYS) -> str:
    return (
        "The median is when the estimated share still open first reaches 50%. The table can give "
        "a lower bound when the curve stays above 50%. The average is the estimated time open "
        f"during the first {followup_label(window)} after filing. Censored proceedings contribute "
        "for as long as they were followed."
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
        f"At {followup_label(horizon)} after filing, " + ", ".join(values[:-1]) + f" and {values[-1]} were still open. "
        f"The share still open is {trend}."
    )
