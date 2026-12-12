"""What happened to proceedings by court and for the Released custody group.

The completion breakdown distinguishes removal orders issued in the respondent's
absence and closures recorded when proceedings moved to another court.

Codes come from the EOIR extract (see data/data_engineering_code_key.md). Only
documented codes get their own category. Everything else is grouped as
"other", so no undocumented code is given a meaning.
"""

from __future__ import annotations

import pandas as pd

from evaluation.constants import DEFAULT_MIN_GROUP_SIZE
from evaluation.privacy import published_keys
from evaluation.summarize import group_label

ABSENTIA = "Removal order, in absentia"
PRESENT = "Removal order, respondent present"
MOVED = "Moved to another court (C, T)"
OTHER_DECISION = "Other judge decision (relief, termination, other)"
OTHER_COMPLETION = "Other completion (A and others)"
FAILURE_TO_PROSECUTE = "Failure to prosecute (F)"
OUTCOME_ORDER = (
    ABSENTIA,
    PRESENT,
    OTHER_DECISION,
    FAILURE_TO_PROSECUTE,
    MOVED,
    OTHER_COMPLETION,
)
OUTCOME_COLUMNS = ["court", "label", "outcome", "n", "share"]
SUMMARY_COLUMNS = ["court", "label", "completed", "removal_orders", "absentia_orders",
                   "absentia_share_of_completed", "absentia_share_of_removals"]
PENDING_OUTCOME = "No completion recorded by cutoff"
RELIEF_GRANTED = "Relief granted"
DISMISSED = "Dismissed by judge"
TERMINATED = "Terminated"
ATTENDANCE_UNRECORDED = "Removal order, attendance unrecorded"
OTHER_RECORDED_COMPLETION = "Other recorded completion"
RELEASED_OUTCOME_INTRO = (
    "These percentages include every case marked Released. A move closes the record at the first court. "
    "These records tell us neither the release date nor what happened after a move."
)
# The stored outcome names also appear in older dashboard snapshots.
OUTCOME_LABELS = {
    PENDING_OUTCOME: "No end date on record",
    MOVED: "Moved to another court",
    ABSENTIA: "Removal ordered, person absent",
    PRESENT: "Removal ordered, person present",
    ATTENDANCE_UNRECORDED: "Removal ordered, attendance unknown",
    OTHER_DECISION: "Other judge decisions",
    FAILURE_TO_PROSECUTE: "Failure to prosecute",
    OTHER_COMPLETION: "Other closures",
    OTHER_RECORDED_COMPLETION: "Other closures",
    DISMISSED: "Case dismissed by judge",
    TERMINATED: "Proceedings terminated",
    RELIEF_GRANTED: "Relief from removal granted",
}
RELEASED_OUTCOME_ORDER = (
    PENDING_OUTCOME,
    MOVED,
    ABSENTIA,
    PRESENT,
    ATTENDANCE_UNRECORDED,
    DISMISSED,
    TERMINATED,
    RELIEF_GRANTED,
    "Other judge decision",
    FAILURE_TO_PROSECUTE,
    OTHER_RECORDED_COMPLETION,
)


def classify_outcome(frame: pd.DataFrame) -> pd.Series:
    """One category per completed row, from dec_code, absentia and other_comp."""

    dec = frame["dec_code"].astype("string")
    other = frame["other_comp"].astype("string")
    absentia = frame["absentia"].astype("string").eq("Y").fillna(False)
    removal = dec.eq("X").fillna(False)
    judged = dec.notna()
    outcome = pd.Series(OTHER_COMPLETION, index=frame.index, dtype="object")
    outcome[~judged & other.isin(["C", "T"]).fillna(False)] = MOVED
    outcome[~judged & other.eq("F").fillna(False)] = FAILURE_TO_PROSECUTE
    outcome[judged & ~removal] = OTHER_DECISION
    outcome[removal & ~absentia] = PRESENT
    outcome[removal & absentia] = ABSENTIA
    return outcome


def outcomes_by_court(frame: pd.DataFrame, min_group_size: int = DEFAULT_MIN_GROUP_SIZE):
    """(shares, summary, suppressed). Empty tables when the outcome codes are not in the table.

    Shares are of all proceedings a court completed by the analysis date,
    including those that moved to another court. A court-outcome cell under
    `min_group_size` is not shown; `suppressed` counts those cells.
    """

    needed = {"completed", "dec_code", "other_comp", "absentia", "court_code"}
    if not needed.issubset(frame.columns):
        return pd.DataFrame(columns=OUTCOME_COLUMNS), pd.DataFrame(columns=SUMMARY_COLUMNS), 0
    done = frame.loc[frame["completed"]].copy()
    done["outcome"] = classify_outcome(done)
    keys, _omitted = published_keys(done, "court_code", min_group_size)
    rows, summary, suppressed = [], [], 0
    for key in keys:
        court = done.loc[done["court_code"] == key]
        label = group_label("court_code", key)
        counts = court["outcome"].value_counts()
        for outcome in OUTCOME_ORDER:
            n = int(counts.get(outcome, 0))
            if n == 0:
                continue
            if n < min_group_size:
                suppressed += 1
                continue
            rows.append({"court": key, "label": label, "outcome": outcome, "n": n, "share": n / len(court)})
        removals = int(court["dec_code"].eq("X").sum())
        absentia = int(counts.get(ABSENTIA, 0))
        # Publish the absentia counts only when they clear the floor, like any other cell.
        shown = absentia >= min_group_size
        summary.append(
            {
                "court": key,
                "label": label,
                "completed": int(len(court)),
                "removal_orders": removals if removals >= min_group_size else None,
                "absentia_orders": absentia if shown else None,
                "absentia_share_of_completed": absentia / len(court) if shown else None,
                "absentia_share_of_removals": absentia / removals if shown and removals else None,
            }
        )
    return (
        pd.DataFrame(rows, columns=OUTCOME_COLUMNS),
        pd.DataFrame(summary, columns=SUMMARY_COLUMNS),
        suppressed,
    )


def released_outcomes(
    frame: pd.DataFrame, min_group_size: int = DEFAULT_MIN_GROUP_SIZE
) -> tuple[pd.DataFrame, int]:
    """Counts and shares among all Released proceedings, plus the number of hidden cells.

    A missing or post-cutoff completion remains a separate status. Changes of venue
    and transfers are local closures, with no later result observable in this view.
    """
    columns = ["label", "outcome", "n", "share"]
    needed = {"custody_status", "completed", "dec_code", "other_comp", "absentia"}
    if not needed.issubset(frame.columns):
        return pd.DataFrame(columns=columns), 0
    released = frame.loc[frame["custody_status"].eq("Released")]
    if len(released) < min_group_size:
        return pd.DataFrame(columns=columns), 0

    done = released.loc[released["completed"]]
    outcome = classify_outcome(done).replace({OTHER_DECISION: "Other judge decision"})
    outcome.loc[outcome.eq(PRESENT) & ~done["absentia"].isin(["Y", "N"])] = ATTENDANCE_UNRECORDED
    outcome.loc[done["dec_code"].eq("R").fillna(False)] = RELIEF_GRANTED
    outcome.loc[done["dec_code"].eq("U").fillna(False)] = DISMISSED
    outcome.loc[done["dec_code"].eq("T").fillna(False)] = TERMINATED
    outcome.loc[done["other_comp"].isin(["C", "T"])] = MOVED
    counts = outcome.value_counts()
    counts[PENDING_OUTCOME] = len(released) - len(done)
    counts = counts[counts > 0]

    # Combine sparse types of recorded completion while keeping pending cases
    # and moves separate because they have no observed final outcome here.
    other = (counts.index == OTHER_COMPLETION) | (
        (counts < min_group_size) & ~counts.index.isin([PENDING_OUTCOME, MOVED])
    )
    other_count = int(counts[other].sum())
    counts = counts[~other].copy()
    if other_count:
        counts[OTHER_RECORDED_COMPLETION] = other_count

    shown = counts[counts >= min_group_size]
    hidden = counts[counts < min_group_size]
    # The Released cohort size is published elsewhere. Keep a small remainder
    # from being recoverable just by subtracting the displayed counts from it.
    if 0 < hidden.sum() < min_group_size and not shown.empty:
        shown = shown.drop(shown.idxmin())
    rows = [
        {"label": "Released", "outcome": label, "n": n, "share": n / len(released)}
        for label, n in shown.reindex(RELEASED_OUTCOME_ORDER).dropna().astype(int).items()
    ]
    return pd.DataFrame(rows, columns=columns), len(counts) - len(shown)


def released_outcome_sentence(shares: pd.DataFrame) -> str | None:
    """Summarize observable follow-up for the Released group."""
    if shares.empty:
        return None
    by_outcome = shares.set_index("outcome")
    parts = []
    for outcome, description in (
        (PENDING_OUTCOME, "had no recorded end date"),
        (MOVED, "moved to another court"),
    ):
        if outcome in by_outcome.index:
            row = by_outcome.loc[outcome]
            parts.append(f"{row['share']:.1%} ({int(row['n']):,}) {description}")
    return f"Among cases marked Released, {' and '.join(parts)}." if parts else None


def absentia_sentence(summary: pd.DataFrame) -> str | None:
    """Totals and the courts with the highest and lowest in absentia share."""

    known = summary.dropna(subset=["absentia_share_of_completed"])
    if known.empty:
        return None
    removals = summary["removal_orders"].dropna().sum()
    absentia = known["absentia_orders"].sum()
    text = (
        f"Across these courts, {int(absentia):,} of {int(removals):,} removal orders "
        f"({absentia / removals:.0%}) were issued when the person was absent. "
        if removals
        else ""
    )
    if len(known) < 2:
        return text.strip() or None
    high = known.loc[known["absentia_share_of_completed"].idxmax()]
    low = known.loc[known["absentia_share_of_completed"].idxmin()]
    return (
        text
        + f"These orders accounted for {high['absentia_share_of_completed']:.0%} of closed cases at "
        f"{high['label']} and {low['absentia_share_of_completed']:.0%} at {low['label']}."
    )
