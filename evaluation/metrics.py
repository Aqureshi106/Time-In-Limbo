"""Censoring-aware checks for a duration baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from evaluation.baselines import KaplanMeierBaseline
from evaluation.constants import DEFAULT_MIN_GROUP_SIZE, HORIZONS
from evaluation.privacy import published_keys


def c_index(frame: pd.DataFrame, predicted_scores: np.ndarray) -> float | None:
    """Harrell's C. Higher predicted scores must mean a longer duration.

    Returns None when censoring leaves no comparable pairs.
    """

    if len(frame) == 0:
        return None
    scores = np.asarray(predicted_scores, dtype=float)
    if np.isnan(scores).any():
        return None
    try:
        score = concordance_index(
            frame["duration_days"].to_numpy(),
            scores,
            frame["event"].to_numpy(),
        )
    except ZeroDivisionError:
        return None
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    return float(score)


def completed_mae(frame: pd.DataFrame, predicted_days: np.ndarray) -> tuple[float | None, int]:
    """Absolute error in days, only where a decision and finite median exist.

    Censored proceedings and strata whose median was not reached are excluded,
    so this number tilts toward shorter cases.
    """

    predictions = np.asarray(predicted_days, dtype=float)
    scorable = (frame["event"].to_numpy() == 1) & np.isfinite(predictions)
    n_scored = int(scorable.sum())
    if n_scored == 0:
        return None, 0
    error = np.abs(frame.loc[scorable, "duration_days"].to_numpy() - predictions[scorable])
    return float(np.mean(error)), n_scored


def horizons_within_followup(frame: pd.DataFrame, horizons) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Keep a horizon only when some proceedings were filed early enough to reach it."""

    if frame.empty or "potential_followup_days" not in frame.columns:
        longest = 0
    else:
        longest = int(frame["potential_followup_days"].max())
    kept = tuple(int(horizon) for horizon in horizons if longest >= horizon)
    skipped = tuple(int(horizon) for horizon in horizons if longest < horizon)
    return kept, skipped


def _calibration_row(model: KaplanMeierBaseline, group: pd.DataFrame, key, label: str, horizon: int, min_group_size: int):
    if len(group) < min_group_size:
        return None
    # A proceeding counts only if follow-up could have reached the horizon.
    # Counting short filings that happened to finish early would make the
    # still-open rate look too low.
    # Filed early enough to reach the horizon, and not censored before it.
    # A transfer censored on day 40 is not evidence about day 365.
    classifiable = (group["potential_followup_days"] >= horizon) & (
        (group["event"] == 1) | (group["duration_days"] >= horizon)
    )
    checked = group.loc[classifiable]
    if len(checked) < min_group_size:
        return None
    predicted = model.predict_still_open(checked, horizon)
    observed_flag = (
        (checked["duration_days"].to_numpy() > horizon) | (checked["event"].to_numpy() == 0)
    ).astype(float)
    observed = float(observed_flag.mean())
    predicted_mean = float(predicted.mean())
    return {
        "baseline": model.by or "overall",
        "group": key,
        "label": label,
        "horizon_days": horizon,
        "n_group": int(len(group)),
        "n_evaluable": int(len(checked)),
        "predicted_still_open": predicted_mean,
        "observed_still_open": observed,
        "abs_gap": abs(predicted_mean - observed),
        "brier": float(np.mean((predicted - observed_flag) ** 2)),
    }


def calibration_table(
    model: KaplanMeierBaseline,
    frame: pd.DataFrame,
    horizons=HORIZONS,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    label_for=None,
) -> pd.DataFrame:
    """Compare predicted and observed shares still open.

    A proceeding counts only when it was filed early enough to be followed
    for the full horizon and was not censored before that horizon. This is
    not an inverse-probability-weighted score.
    """

    horizons, _skipped = horizons_within_followup(frame, horizons)
    rows = []
    if model.by is None:
        groups = [("all", "All proceedings in the later cohort", frame)]
    else:
        keys, _omitted = published_keys(frame, model.by, min_group_size)
        groups = []
        for key in keys:
            label = label_for(model.by, key) if label_for else ("Missing" if pd.isna(key) else str(key))
            subset = frame.loc[frame[model.by].isna()] if pd.isna(key) else frame.loc[frame[model.by] == key]
            groups.append((key, label, subset))
    for key, label, group in groups:
        for horizon in horizons:
            row = _calibration_row(model, group, key, label, int(horizon), min_group_size)
            if row is not None:
                rows.append(row)
    return pd.DataFrame(rows)
