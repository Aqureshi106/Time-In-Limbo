"""How completed proceedings ended, by court. Group counts only.

A court that closes cases quickly is not necessarily more efficient: a removal
order issued in absentia ends a proceeding at the first missed hearing. This
view puts the in absentia share next to the duration curves so that speed is
read in context.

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
OUTCOME_ORDER = (
    ABSENTIA,
    "Removal order, respondent present",
    "Other judge decision (relief, termination, other)",
    "Failure to prosecute (F)",
    "Moved to another court (C, T)",
    "Other completion (A and others)",
)
OUTCOME_COLUMNS = ["court", "label", "outcome", "n", "share"]
SUMMARY_COLUMNS = ["court", "label", "completed", "removal_orders", "absentia_orders",
                   "absentia_share_of_completed", "absentia_share_of_removals"]


def classify_outcome(frame: pd.DataFrame) -> pd.Series:
    """One category per completed row, from dec_code, absentia and other_comp."""

    dec = frame["dec_code"].astype("string")
    other = frame["other_comp"].astype("string")
    absentia = frame["absentia"].astype("string").eq("Y").fillna(False)
    removal = dec.eq("X").fillna(False)
    judged = dec.notna()
    outcome = pd.Series(OUTCOME_ORDER[5], index=frame.index, dtype="object")
    outcome[~judged & other.isin(["C", "T"]).fillna(False)] = OUTCOME_ORDER[4]
    outcome[~judged & other.eq("F").fillna(False)] = OUTCOME_ORDER[3]
    outcome[judged & ~removal] = OUTCOME_ORDER[2]
    outcome[removal & ~absentia] = OUTCOME_ORDER[1]
    outcome[removal & absentia] = OUTCOME_ORDER[0]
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


def absentia_sentence(summary: pd.DataFrame) -> str | None:
    """Totals and the courts with the highest and lowest in absentia share."""

    known = summary.dropna(subset=["absentia_share_of_completed"])
    if known.empty:
        return None
    removals = summary["removal_orders"].dropna().sum()
    absentia = known["absentia_orders"].sum()
    text = (
        f"Across these courts, {int(absentia):,} of {int(removals):,} removal orders "
        f"({absentia / removals:.0%}) were issued in absentia, when the person did not appear. "
        if removals
        else ""
    )
    if len(known) < 2:
        return text.strip() or None
    high = known.loc[known["absentia_share_of_completed"].idxmax()]
    low = known.loc[known["absentia_share_of_completed"].idxmin()]
    return (
        text
        + f"In absentia removal orders are {high['absentia_share_of_completed']:.0%} of completed cases at "
        f"{high['label']}, the highest, and {low['absentia_share_of_completed']:.0%} at {low['label']}, the lowest."
    )
