"""Group-level tables and curve points. Ids never leave this layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.baselines import fit_km, last_followup_day, median_days, restricted_mean_days, survival_at
from evaluation.code_names import code_name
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
    if by == "nationality":
        return code_name(by, str(key))
    return str(key)


def describe_groups(
    frame: pd.DataFrame,
    by: str,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    horizons=HORIZONS,
    mean_window: int = RESTRICTED_MEAN_DAYS,
    *,
    min_at_risk: int | None = None,
):
    """Kaplan-Meier summary and curve points for groups large enough to publish.

    The median is missing when more than half of a group was still open at its
    last follow-up day; `last_followup_day` then bounds it from below. The
    restricted mean over `mean_window` days is reported for every group whose
    curve covers that window.

    When a display minimum is set, the curve stops at the last supported
    point and the table includes that day and the supported horizon counts.
    """

    keys, omitted = published_keys(frame, by, min_group_size)
    groups = frame.groupby(by)
    rows = []
    curves = []
    for key in keys:
        group = frame.loc[frame[by].isna()] if pd.isna(key) else groups.get_group(key)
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
        survival = model.survival_function_
        if min_at_risk is not None:
            at_risk = model.event_table["at_risk"]
            survival = survival.loc[at_risk >= min_at_risk]
            last_supported_day = None if survival.empty else int(survival.index[-1])
            row["last_supported_day"] = last_supported_day
            for horizon in horizons:
                # Between observation times, the next row has the risk set at the horizon.
                row[f"at_risk_at_{horizon}"] = (
                    int(at_risk.iloc[at_risk.index.searchsorted(horizon)])
                    if last_supported_day is not None and horizon <= last_supported_day else None
                )
        rows.append(row)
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
    if min_at_risk is not None:
        columns.extend(["last_supported_day", *(f"at_risk_at_{horizon}" for horizon in horizons)])
    table = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    curve = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=["group", "label", "day", "still_open"])
    return table, curve, omitted


def filing_year_groups(
    frame: pd.DataFrame,
    as_of,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    min_followup_days: int = min(HORIZONS),
):
    """Kaplan-Meier curves by filing year, for years followed long enough to compare.

    A year is kept only when its last possible filing day is at least
    `min_followup_days` before `as_of`, so every filing in it was followed for
    that long and the curves compare like with like up to that day. Returns
    (table, curves, omitted, left_out_years).
    """

    years = frame["filing_date"].dt.year
    last_day = pd.to_datetime(years.astype(str) + "-12-31")
    followed = (pd.Timestamp(as_of) - last_day).dt.days >= min_followup_days
    left_out = sorted(int(year) for year in years.loc[~followed].unique())
    kept = frame.loc[followed].assign(filing_year=years.loc[followed].astype(int))
    table, curves, omitted = describe_groups(kept, "filing_year", min_group_size)
    order = sorted(table["group"])
    table = table.set_index("group").loc[order].reset_index()
    table["label"] = table["group"].astype(str)
    curves["label"] = curves["group"].astype(str)
    curves = curves.sort_values(["group", "day"], kind="stable").reset_index(drop=True)
    return table, curves, omitted, left_out
