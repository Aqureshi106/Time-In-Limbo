"""Kaplan-Meier baselines fit on earlier filings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from evaluation.constants import DEFAULT_MIN_GROUP_SIZE


def fit_km(frame: pd.DataFrame) -> KaplanMeierFitter:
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


class KaplanMeierBaseline:
    """Predict a group's curve from earlier filings.

    A stratum is fit only when the training group is large enough and has at
    least one completion. Everyone else gets the overall training curve.
    """

    def __init__(self, by: str | None, min_group_size: int = DEFAULT_MIN_GROUP_SIZE):
        self.by = by
        self.min_group_size = min_group_size
        self.overall: KaplanMeierFitter | None = None
        self.models: dict = {}

    def fit(self, frame: pd.DataFrame) -> "KaplanMeierBaseline":
        if frame.empty:
            raise ValueError("Cannot fit a baseline on an empty training cohort.")
        self.overall = fit_km(frame)
        self.models = {}
        if self.by is None:
            return self
        for key, group in frame.groupby(self.by, dropna=False):
            if len(group) < self.min_group_size:
                continue
            self.models[key] = fit_km(group)
        return self

    def _fallback_median(self) -> float:
        value = median_days(self.overall)
        if np.isinf(value):
            return float(np.max(self.overall.durations) + 1)
        return value

    def predict_median(self, frame: pd.DataFrame) -> np.ndarray:
        """Longer values mean the baseline expects the proceeding to last longer."""

        if self.by is None or not self.models:
            return np.full(len(frame), self._fallback_median())
        medians = {}
        for key, model in self.models.items():
            value = median_days(model)
            medians[key] = float(np.max(self.overall.durations) + 1) if np.isinf(value) else value
        predicted = frame[self.by].map(medians)
        return predicted.fillna(self._fallback_median()).to_numpy(dtype=float)

    def predict_still_open(self, frame: pd.DataFrame, horizon: float) -> np.ndarray:
        if self.by is None or not self.models:
            return np.full(len(frame), survival_at(self.overall, horizon))
        rates = {key: survival_at(model, horizon) for key, model in self.models.items()}
        predicted = frame[self.by].map(rates)
        return predicted.fillna(survival_at(self.overall, horizon)).to_numpy(dtype=float)
