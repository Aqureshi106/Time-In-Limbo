"""Omit groups that are too small to publish."""

from __future__ import annotations

import pandas as pd

from evaluation.constants import DEFAULT_MIN_GROUP_SIZE


def published_keys(frame: pd.DataFrame, by: str, min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> tuple[list, int]:
    """Return group keys at or above the size floor, largest first.

    Omitted keys are not returned. Callers must not label them or print their sizes.
    """

    if min_group_size < 1:
        raise ValueError("min_group_size must be at least 1.")
    sizes = frame.groupby(by, dropna=False).size()
    keep = sizes[sizes >= min_group_size].sort_values(ascending=False)
    omitted = int((sizes < min_group_size).sum())
    return list(keep.index), omitted
