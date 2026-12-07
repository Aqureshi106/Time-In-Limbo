"""Cox proportional hazards model for time to a judge's decision.

Reads the raw wide extract (`nyc_rmv_2022_2026_wide.csv`), labels each
proceeding with an event and a duration, fits a Cox model on filings before
the split date and scores it on later filings against a court x custody
Kaplan-Meier baseline, using the same C-index as `evaluation.metrics`.

Event rule (main): decided = a judge decision (`dec_code` present) or a
failure to prosecute closure (`other_comp` F) on or before the cutoff. F counts
because the proceeding is over for the respondent even though no judge ruled.
Everything else is censored: pending, change of venue (C), transfer (T),
administrative closure (A) and other completions without a judge decision.
The `judge_only` variant counts only judge decisions, to show how much the F
choice moves the scores.

Inputs are court, custody status, nationality, language and the attorney
snapshot flag. A comparison run leaves nationality and language out, to show
how much they change the scores and the other hazard ratios. Nationality and
language levels with fewer than 50 training proceedings are folded into the
reference level, so no small group gets its own hazard ratio.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

from evaluation.baselines import KaplanMeierBaseline
from evaluation.constants import COURT_LABELS, DAYS_PER_MONTH, DEFAULT_CUTOFF, DEFAULT_MIN_GROUP_SIZE
from evaluation.metrics import c_index

USE_COLUMNS = (
    "proceeding_id",
    "court_code",
    "custody_status",
    "filing_date",
    "completion_date",
    "has_attorney",
    "nationality",
    "language",
    "dec_code",
    "other_comp",
)
# Reference levels: every hazard ratio is relative to these. None means the
# most common level in the training rows.
REFERENCE = {"court_code": "NYC", "custody_status": "Never Detained", "nationality": None, "language": None}
FEATURE_SETS = {
    "with_demographics": ("court_code", "custody_status", "nationality", "language"),
    "no_demographics": ("court_code", "custody_status"),
}
# The baseline is ranked by its share still open at this many days. Most
# court x custody curves never reach 50% within follow-up, so ranking by
# median would leave most of the test set tied at infinity.
BASELINE_RANK_DAYS = 365
# Hazard ratios are refit before and after this many days, to show how the
# effects change over a proceeding's life.
PERIOD_SPLIT_DAYS = 365
RULES = {
    "main": "decided = judge decision (dec_code) or failure to prosecute (other_comp F) on or before the cutoff",
    "judge_only": "decided = judge decision (dec_code) only; failure to prosecute (F) is censored",
}


def _day(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce").dt.normalize()


def _clean(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.upper().replace("", pd.NA)


def label_events(raw: pd.DataFrame, as_of, f_decided: bool = True) -> tuple[pd.DataFrame, dict]:


    cutoff = pd.Timestamp(as_of).normalize()
    df = raw.copy()
    df["filing_date"] = _day(df["filing_date"])
    df["completion_date"] = _day(df["completion_date"])
    df["dec_code"] = _clean(df["dec_code"])
    df["other_comp"] = _clean(df["other_comp"])

    missing_filing = df["filing_date"].isna()
    filed_after = ~missing_filing & (df["filing_date"] > cutoff)
    completed_before = df["completion_date"].notna() & (df["completion_date"] < df["filing_date"])
    drop = missing_filing | filed_after | completed_before
    dropped = {
        "missing_filing_date": int(missing_filing.sum()),
        "filed_after_cutoff": int(filed_after.sum()),
        "completion_before_filing": int((completed_before & ~filed_after).sum()),
    }
    df = df.loc[~drop].copy()

    observed = df["completion_date"].notna() & (df["completion_date"] <= cutoff)
    decided = df["dec_code"].notna()
    if f_decided:
        decided = decided | (df["other_comp"] == "F")
    df["event"] = (observed & decided).astype(int)
    end = df["completion_date"].where(observed, cutoff)
    df["duration_days"] = (end - df["filing_date"]).dt.days.astype(int)
    return df.reset_index(drop=True), dropped


def prepare_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Normalized labels for court, custody, nationality, language and attorney."""

    out = df.copy()
    out["court_code"] = _clean(out["court_code"]).fillna("Unknown").astype(str)
    out["custody_status"] = (
        out["custody_status"].astype("string").str.strip().replace("", pd.NA).fillna("Unknown").astype(str)
    )
    for column in ("nationality", "language"):
        out[column] = _clean(out[column]).fillna("Unknown").astype(str)
    attorney = out["has_attorney"].astype("string").str.strip().str.lower()
    out["has_attorney"] = attorney.isin(["true", "1", "yes"]).astype(int)
    out["court_custody"] = out["court_code"] + " | " + out["custody_status"]
    return out


class CoxDurationModel:
    #Cox model on one-hot court and custody plus the attorney flag.

    def __init__(self, features=FEATURE_SETS["with_demographics"],
                 min_group_size: int = DEFAULT_MIN_GROUP_SIZE, penalizer: float = 0.0):
        self.features = tuple(features)
        self.min_group_size = min_group_size
        self.penalizer = penalizer
        self.levels: dict[str, list[str]] = {}
        self.references: dict[str, str] = {}
        self.rows_fitted = 0
        self.fitter: CoxPHFitter | None = None

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = {}
        for column, levels in self.levels.items():
            for level in levels:
                columns[f"{column}={level}"] = (frame[column] == level).astype(np.int8)
        columns["has_attorney"] = frame["has_attorney"].astype(np.int8)
        return pd.DataFrame(columns, index=frame.index)

    def fit(self, frame: pd.DataFrame) -> "CoxDurationModel":
        self.levels = {}
        self.references = {}
        for column in self.features:
            counts = frame[column].value_counts()
            reference = REFERENCE[column] if REFERENCE[column] is not None else counts.index[0]
            self.references[column] = reference
            self.levels[column] = sorted(
                level for level, n in counts.items() if level != reference and n >= self.min_group_size
            )
        # Every input is categorical and durations are whole days, so many
        # proceedings share one row. Fitting on unique rows with a count weight
        # needs a fraction of the memory (about 261k rows instead of 720k on
        # the Dec 3 extract; the full table did not fit in 2 GB free). lifelines
        # handles tied weighted rows slightly differently from repeated rows,
        # so coefficients can move in the fourth decimal: on the Dec 3 extract
        # the largest change was 0.00005, and every published figure is unchanged.
        keys = [*self.features, "has_attorney", "duration_days", "event"]
        unique = frame.groupby(keys, sort=False, observed=True).size().rename("weight").reset_index()
        design = self._design(unique)
        design["duration_days"] = unique["duration_days"].to_numpy()
        design["event"] = unique["event"].to_numpy()
        design["weight"] = unique["weight"].to_numpy()
        self.rows_fitted = len(design)
        self.fitter = CoxPHFitter(penalizer=self.penalizer)
        with warnings.catch_warnings():
            # lifelines suggests robust errors for any weights; ours are whole
            # counts, where the ordinary errors are the right ones.
            warnings.filterwarnings("ignore", message=".*weights.*")
            self.fitter.fit(design, duration_col="duration_days", event_col="event", weights_col="weight")
        return self

    def predict_score(self, frame: pd.DataFrame) -> np.ndarray:
        """Higher means a longer expected duration, as `evaluation.metrics.c_index` expects."""

        return -self.fitter.predict_log_partial_hazard(self._design(frame)).to_numpy(dtype=float)

    def hazard_ratios(self) -> pd.DataFrame:
        summary = self.fitter.summary
        return pd.DataFrame(
            {
                "hazard_ratio": summary["exp(coef)"],
                "ci_lower_95": summary["exp(coef) lower 95%"],
                "ci_upper_95": summary["exp(coef) upper 95%"],
                "p": summary["p"],
            }
        )


def split_by_filing(frame: pd.DataFrame, split_date=DEFAULT_CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    day = pd.Timestamp(split_date).normalize()
    train = frame.loc[frame["filing_date"] < day].reset_index(drop=True)
    test = frame.loc[frame["filing_date"] >= day].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"Split at {day.date()} left one side empty.")
    return train, test


def evaluate(raw: pd.DataFrame, as_of, f_decided: bool, split_date=DEFAULT_CUTOFF,
             min_group_size: int = DEFAULT_MIN_GROUP_SIZE, features: str = "with_demographics") -> dict:
    """Fit on earlier filings, score Cox and the KM baseline on later filings."""

    labeled, dropped = label_events(raw, as_of, f_decided=f_decided)
    data = prepare_inputs(labeled)
    train, test = split_by_filing(data, split_date)

    cox = CoxDurationModel(FEATURE_SETS[features], min_group_size=min_group_size).fit(train)
    baseline = KaplanMeierBaseline(by="court_custody", min_group_size=min_group_size).fit(train)
    return {
        "rule": "main" if f_decided else "judge_only",
        "rule_text": RULES["main" if f_decided else "judge_only"],
        "features": features,
        "references": cox.references,
        "rows_used": int(len(data)),
        "dropped": dropped,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "events_train": int(train["event"].sum()),
        "events_test": int(test["event"].sum()),
        "c_index_cox": c_index(test, cox.predict_score(test)),
        "c_index_km_court_custody": c_index(test, baseline.predict_still_open(test, BASELINE_RANK_DAYS)),
        "hazard_ratios": cox.hazard_ratios(),
        "data": data,
    }


def hazard_ratios_by_period(train: pd.DataFrame, split_days: int = PERIOD_SPLIT_DAYS,
                            features: str = "no_demographics",
                            min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> pd.DataFrame:
    """Hazard ratios fit on the first `split_days` and on proceedings still open after it.

    The first fit censors every proceeding at `split_days`. The second keeps
    only proceedings still open at `split_days`. A Cox model assumes one ratio
    for a proceeding's whole life; when the two columns differ, the single
    ratio is an average.
    """

    early = train.copy()
    late_decision = early["duration_days"] > split_days
    early.loc[late_decision, "event"] = 0
    early["duration_days"] = early["duration_days"].clip(upper=split_days)
    late = train.loc[train["duration_days"] > split_days]
    first = CoxDurationModel(FEATURE_SETS[features], min_group_size=min_group_size).fit(early)
    after = CoxDurationModel(FEATURE_SETS[features], min_group_size=min_group_size).fit(late)
    table = pd.DataFrame(
        {
            "first_year": first.hazard_ratios()["hazard_ratio"],
            "after_first_year": after.hazard_ratios()["hazard_ratio"],
        }
    )
    table.index.name = "covariate"
    return table


def km_chart(data: pd.DataFrame, column: str, labels: dict, title: str, path: Path,
             min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> None:
    """Group-level Kaplan-Meier curves. Groups under the size floor are left out."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, group in data.groupby(column):
        if len(group) < min_group_size:
            continue
        fitter = KaplanMeierFitter(label=labels.get(key, str(key)))
        fitter.fit(group["duration_days"] / DAYS_PER_MONTH, group["event"])
        fitter.plot_survival_function(ax=ax, ci_show=False)
    ax.set_title(title)
    ax.set_xlabel("Months since filing")
    ax.set_ylabel("Share still open")
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MultipleLocator(6))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path, help="Raw wide extract")
    parser.add_argument("--as-of", required=True, help="Observation cutoff, YYYY-MM-DD")
    parser.add_argument("--split", default=DEFAULT_CUTOFF, help="Train on filings before this date")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/model"))
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.csv, usecols=list(USE_COLUMNS), dtype="string", keep_default_na=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"source_rows": int(len(raw)), "as_of": str(pd.Timestamp(args.as_of).date()),
               "split": str(pd.Timestamp(args.split).date()), "runs": []}
    main_data = None
    runs = ((True, "with_demographics"), (True, "no_demographics"), (False, "with_demographics"))
    for f_decided, features in runs:
        result = evaluate(raw, args.as_of, f_decided, args.split, features=features)
        ratios = result.pop("hazard_ratios")
        data = result.pop("data")
        name = f"{result['rule']}_{features}"
        ratios.to_csv(args.out_dir / f"hazard_ratios_{name}.csv")
        result["hazard_ratios"] = ratios["hazard_ratio"].round(3).to_dict()
        summary["runs"].append(result)
        if main_data is None:
            main_data = data
        print(f"[{name}] Cox C-index {result['c_index_cox']:.3f} | "
              f"KM court x custody {result['c_index_km_court_custody']:.3f}")

    attorney_labels = {0: "No attorney on record", 1: "Attorney on record"}
    km_chart(main_data, "court_code", COURT_LABELS, "How long cases wait for a decision, by court",
             args.out_dir / "km_court.png")
    km_chart(main_data, "has_attorney", attorney_labels,
             "How long cases wait for a decision, with and without an attorney on record",
             args.out_dir / "km_attorney.png")
    train, _ = split_by_filing(main_data, args.split)
    hazard_ratios_by_period(train).round(3).to_csv(args.out_dir / "hazard_ratios_by_period.csv")
    (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
