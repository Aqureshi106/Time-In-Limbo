"""Kaplan-Meier baselines fit on earlier filings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from evaluation.constants import DEFAULT_MIN_GROUP_SIZE

if TYPE_CHECKING:
    from lifelines import KaplanMeierFitter


def fit_km(frame: pd.DataFrame) -> KaplanMeierFitter:
    # The dashboard imports this module but fits nothing from published results,
    # so the slow lifelines import waits until a curve is needed.
    from lifelines import KaplanMeierFitter

    model = KaplanMeierFitter()
    model.fit(frame["duration_days"], frame["event"])
    return model


def survival_at(model: KaplanMeierFitter, day: float) -> float:
    """Share still open at `day`, from a fitted Kaplan-Meier curve."""

    return float(model.survival_function_at_times([day]).iloc[0])


def median_days(model: KaplanMeierFitter) -> float:
    """Median days to completion. Infinity means the median was not reached."""

    value = float(model.median_survival_time_)
    if np.isnan(value):
        return np.inf
    return value


def last_followup_day(model: KaplanMeierFitter) -> float:
    """Last day the curve is estimated. An unreached median lies beyond it."""

    return float(model.survival_function_.index.max())


def restricted_mean_days(model: KaplanMeierFitter, window: float) -> float | None:
    """Average days open within the first `window` days: the area under the curve.

    Defined even when the median is not reached. Returns None when the group's
    curve stops before `window` with proceedings still open, because the rest of
    the window has no data. A curve that reaches zero earlier is fully known.
    """

    from lifelines.utils import restricted_mean_survival_time

    curve_ended_open = float(model.survival_function_.iloc[-1, 0]) > 0
    if last_followup_day(model) < window and curve_ended_open:
        return None
    return float(restricted_mean_survival_time(model, t=window))


class KaplanMeierBaseline:
    """Predict a group's curve from earlier filings.

    A stratum is fit only when the training group has at least `min_group_size`
    proceedings. Smaller or unseen groups get the overall training curve.
    """

    def __init__(self, by: str | None, min_group_size: int = DEFAULT_MIN_GROUP_SIZE):
        self.by = by
        self.min_group_size = min_group_size
        self.overall: KaplanMeierFitter | None = None
        self.models: dict = {}
        self.na_model: KaplanMeierFitter | None = None

    def fit(self, frame: pd.DataFrame) -> "KaplanMeierBaseline":
        if frame.empty:
            raise ValueError("Cannot fit a baseline on an empty training cohort.")
        self.overall = fit_km(frame)
        self.models = {}
        self.na_model = None
        if self.by is None:
            return self
        for key, group in frame.groupby(self.by, dropna=False):
            if len(group) < self.min_group_size:
                continue
            if pd.isna(key):
                self.na_model = fit_km(group)
            else:
                self.models[key] = fit_km(group)
        return self

    def _fallback_median(self) -> float:
        return median_days(self.overall)

    def predict_median(self, frame: pd.DataFrame) -> np.ndarray:
        """Longer values mean the baseline expects the proceeding to last longer.

        Returns `np.inf` for strata whose Kaplan-Meier curve did not reach 50%.
        """

        fallback = self._fallback_median()
        if self.by is None or (not self.models and self.na_model is None):
            return np.full(len(frame), fallback, dtype=float)
        medians = {key: median_days(model) for key, model in self.models.items()}
        series = frame[self.by]
        predicted = series.map(medians).astype(float)
        if self.na_model is not None:
            predicted = predicted.where(~series.isna(), median_days(self.na_model))
        return np.where(predicted.isna(), fallback, predicted.to_numpy(dtype=float))

    def predict_still_open(self, frame: pd.DataFrame, horizon: float) -> np.ndarray:
        fallback = survival_at(self.overall, horizon)
        if self.by is None or (not self.models and self.na_model is None):
            return np.full(len(frame), fallback, dtype=float)
        rates = {key: survival_at(model, horizon) for key, model in self.models.items()}
        series = frame[self.by]
        predicted = series.map(rates).astype(float)
        if self.na_model is not None:
            predicted = predicted.where(~series.isna(), survival_at(self.na_model, horizon))
        return np.where(predicted.isna(), fallback, predicted.to_numpy(dtype=float))
