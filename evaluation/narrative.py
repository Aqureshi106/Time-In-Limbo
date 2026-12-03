"""Short group-level sentences. No individual cases and no causal claims."""

from __future__ import annotations

import pandas as pd


def _median_phrase(row: pd.Series) -> str:
    if bool(row["median_reached"]):
        return f"{row['median_days']:.0f} days"
    return "not reached (more than half were still open at the last follow-up)"


def custody_comparison(summary: pd.DataFrame) -> str | None:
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
