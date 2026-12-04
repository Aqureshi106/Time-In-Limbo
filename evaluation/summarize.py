"""Group-level tables and curve points. Ids never leave this layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.baselines import fit_km, last_followup_day, median_days, restricted_mean_days, survival_at
from evaluation.constants import COURT_LABELS, DEFAULT_MIN_GROUP_SIZE, HORIZONS, RESTRICTED_MEAN_DAYS
from evaluation.privacy import published_keys


def chart_curves(table: pd.DataFrame, curves: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Keep the largest groups for a chart. The full table still lists every published group."""

    if table.empty or curves.empty or len(table) <= limit:
        return curves
    keep = list(table.sort_values("n", ascending=False)["label"].head(limit))
    return curves.loc[curves["label"].isin(keep)].copy()


def group_label(by: str, key) -> str:
    if pd.isna(key):
        return "Missing"
    if by == "court_code":
        return COURT_LABELS.get(str(key), str(key))
    return str(key)


def describe_groups(
    frame: pd.DataFrame,
    by: str,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    horizons=HORIZONS,
    mean_window: int = RESTRICTED_MEAN_DAYS,
):
    """Kaplan-Meier summary and curve points for groups large enough to publish.

    The median is missing when more than half of a group was still open at its
    last follow-up day; `last_followup_day` then bounds it from below. The
    restricted mean over `mean_window` days is reported for every group whose
    curve covers that window.
    """

    keys, omitted = published_keys(frame, by, min_group_size)
    rows = []
    curves = []
    for key in keys:
        group = frame.loc[frame[by].isna()] if pd.isna(key) else frame.loc[frame[by] == key]
        model = fit_km(group)
        median = median_days(model)
        label = group_label(by, key)
        row = {
            "group": key,
            "label": label,
            "n": int(len(group)),
            "n_completed": int(group["event"].sum()),
            "share_censored": float(1 - group["event"].mean()),
            "median_days": None if np.isinf(median) else float(median),
            "median_reached": not np.isinf(median),
            "last_followup_day": int(last_followup_day(model)),
            "restricted_mean_days": restricted_mean_days(model, mean_window),
        }
        for horizon in horizons:
            row[f"still_open_at_{horizon}"] = survival_at(model, horizon)
        rows.append(row)
        survival = model.survival_function_
        curves.append(
            pd.DataFrame(
                {
                    "group": key,
                    "label": label,
                    "day": survival.index.to_numpy(),
                    "still_open": survival.iloc[:, 0].to_numpy(),
                }
            )
        )
    columns = [
        "group",
        "label",
        "n",
        "n_completed",
        "share_censored",
        "median_days",
        "median_reached",
        "last_followup_day",
        "restricted_mean_days",
        *[f"still_open_at_{horizon}" for horizon in horizons],
    ]
    table = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    curve = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=["group", "label", "day", "still_open"])
    return table, curve, omitted
