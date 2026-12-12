"""Read the survival model's saved outputs for the report and the dashboard.

`python -m model.survival_model` takes several minutes, so the dashboard reads
what it wrote to `outputs/model` instead of fitting on page load.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evaluation.code_names import code_name
from evaluation.constants import COURT_LABELS

RULE_LABELS = {
    "main": "Judge decision or failure to prosecute (F)",
    "judge_only": "Judge decision only",
}
FEATURE_LABELS = {
    "with_demographics": "Court, custody, attorney, nationality, language",
    "no_demographics": "Court, custody, attorney",
}
DEMOGRAPHIC_PREFIXES = ("nationality=", "language=")


def covariate_label(name: str) -> str:
    if name == "has_attorney":
        return "Attorney on record"
    column, _, level = name.partition("=")
    if column == "court_code":
        return f"Court: {COURT_LABELS.get(level, level)}"
    if column == "custody_status":
        return f"Custody: {level}"
    if column == "nationality":
        return f"Nationality: {code_name('nationality', level)}"
    if column == "language":
        return f"Language: {code_name('language', level)}"
    return name


def load_model_results(out_dir: Path) -> dict | None:
    """Runs from results.json plus each run's hazard ratios. None when not run yet."""

    summary_path = out_dir / "results.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = []
    for run in summary.get("runs", []):
        features = run.get("features", "no_demographics")
        ratios_path = out_dir / f"hazard_ratios_{run['rule']}_{features}.csv"
        if not ratios_path.exists():
            # Output from before nationality and language were added.
            ratios_path = out_dir / f"hazard_ratios_{run['rule']}.csv"
        ratios = pd.read_csv(ratios_path, index_col=0) if ratios_path.exists() else pd.DataFrame()
        if not ratios.empty:
            ratios.index.name = "covariate"
            ratios = ratios.reset_index()
            ratios["label"] = ratios["covariate"].map(covariate_label)
            ratios["demographic"] = ratios["covariate"].str.startswith(DEMOGRAPHIC_PREFIXES)
        runs.append({**run, "features": features, "ratios": ratios})
    periods_path = out_dir / "hazard_ratios_by_period.csv"
    periods = pd.read_csv(periods_path) if periods_path.exists() else pd.DataFrame()
    if not periods.empty:
        periods["label"] = periods["covariate"].map(covariate_label)
    charts = {name: out_dir / f"km_{name}.png" for name in ("court", "attorney")}
    return {
        "as_of": summary.get("as_of"),
        "split": summary.get("split"),
        "source_rows": summary.get("source_rows"),
        "written": pd.Timestamp(summary_path.stat().st_mtime, unit="s").strftime("%Y-%m-%d"),
        "runs": runs,
        "periods": periods,
        "charts": {name: path for name, path in charts.items() if path.exists()},
    }


def find_run(results: dict, rule: str, features: str) -> dict | None:
    return next(
        (run for run in results["runs"] if run["rule"] == rule and run["features"] == features),
        None,
    )


def scores_table(results: dict) -> pd.DataFrame:
    rows = []
    for run in results["runs"]:
        cox = run.get("c_index_cox")
        km = run.get("c_index_km_court_custody")
        rows.append(
            {
                "Counted as decided": RULE_LABELS.get(run["rule"], run["rule"]),
                "Model inputs": FEATURE_LABELS.get(run["features"], run["features"]),
                "Cox C-index": "n/a" if cox is None else f"{cox:.3f}",
                "Court x custody baseline C-index": "n/a" if km is None else f"{km:.3f}",
                "Later filings scored": f"{int(run['test_rows']):,}",
            }
        )
    return pd.DataFrame(rows)


def reference_sentence(run: dict) -> str:
    references = run.get("references") or {}
    parts = []
    if "court_code" in references:
        parts.append(COURT_LABELS.get(references["court_code"], references["court_code"]))
    if "custody_status" in references:
        parts.append(f"{references['custody_status'].lower()}")
    parts.append("no attorney on record")
    if "nationality" in references:
        parts.append(f"nationality {code_name('nationality', references['nationality'])}")
    if "language" in references:
        parts.append(f"language {code_name('language', references['language'])}")
    return "Each ratio compares against " + ", ".join(parts) + "."


def ratio_display(ratios: pd.DataFrame) -> pd.DataFrame:
    if ratios.empty:
        return pd.DataFrame(columns=["Input", "Hazard ratio", "95% interval"])
    return pd.DataFrame(
        {
            "Input": ratios["label"],
            "Hazard ratio": ratios["hazard_ratio"].map(lambda value: f"{value:.2f}"),
            "95% interval": [
                f"{low:.2f} to {high:.2f}"
                for low, high in zip(ratios["ci_lower_95"], ratios["ci_upper_95"])
            ],
        }
    )


def headline_points(run: dict) -> list[str]:
    """Compare decision rates for similar cases still open, without inferring causes."""
    if run["ratios"].empty:
        return []
    ratios = run["ratios"].set_index("covariate")["hazard_ratio"]
    points = []
    reference = (run.get("references") or {}).get("court_code")
    if reference:
        base = COURT_LABELS.get(reference, reference)
        for code in ("NYB", "NYV", "NEW", "NYC"):
            if f"court_code={code}" not in ratios:
                continue
            rate = ratios[f"court_code={code}"]
            comparison = (
                f"{rate:.1f} times the rate at {base}" if rate >= 1
                else f"{1 - rate:.0%} lower than at {base}"
            )
            points.append(f"At **{COURT_LABELS[code]}**, the estimated decision rate was {comparison}.")
    return points


def _ratio_text(value) -> str:
    # A level can be folded into Other in one period's fit and not the other.
    return "n/a" if pd.isna(value) else f"{value:.2f}"


def period_display(periods: pd.DataFrame) -> pd.DataFrame:
    if periods.empty:
        return pd.DataFrame(columns=["Input", "First year", "After the first year"])
    return pd.DataFrame(
        {
            "Input": periods["label"],
            "First year": periods["first_year"].map(_ratio_text),
            "After the first year": periods["after_first_year"].map(_ratio_text),
        }
    )
