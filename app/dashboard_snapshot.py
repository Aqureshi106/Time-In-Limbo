"""Package the published dashboard results for hosts without the local extract."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import tempfile
from pathlib import Path

import pandas as pd

from evaluation.constants import ANALYSIS_CSV, MODEL_OUTPUT_DIR, NATIONALITY_CHART_LIMIT
from evaluation.model_results import load_model_results
from evaluation.report import build_report, metrics_payload
from evaluation.summarize import chart_curves

SNAPSHOT_PATH = Path("app/data/dashboard.json.gz")
SNAPSHOT_VERSION = 1
REPORT_TABLES = (
    "court_table", "custody_table", "nationality_table", "year_table",
    "outcome_shares", "outcome_summary", "released_outcome_shares", "baseline_metrics", "calibration",
)
CURVES = ("court_curves", "custody_curves", "nationality_curves", "year_curves")
MODEL_FIELDS = ("as_of", "split", "written")
RUN_FIELDS = ("rule", "features", "references", "test_rows", "c_index_cox", "c_index_km_court_custody")
RATIO_FIELDS = ("covariate", "label", "demographic", "hazard_ratio", "ci_lower_95", "ci_upper_95")
PERIOD_FIELDS = ("label", "first_year", "after_first_year")


def _pack_frame(frame: pd.DataFrame) -> dict:
    return json.loads(frame.to_json(orient="split", index=False, double_precision=15))


def _unpack_frame(frame: dict) -> pd.DataFrame:
    return pd.DataFrame(frame["data"], columns=frame["columns"])


def _pack_report(report: dict) -> dict:
    published = metrics_payload(report)
    for name in REPORT_TABLES:
        published[name] = _pack_frame(report[name])
    for name in CURVES:
        points = report[name]
        if name == "nationality_curves":
            points = chart_curves(report["nationality_table"], points, NATIONALITY_CHART_LIMIT)
        published[name] = _pack_frame(points[["label", "day", "still_open"]])
    published["year_sentence"] = report["year_sentence"]
    published["absentia_sentence"] = report["absentia_sentence"]
    return published


def _pack_model(results: dict) -> dict:
    published = {key: results.get(key) for key in MODEL_FIELDS}
    published["runs"] = [
        {
            **{key: run.get(key) for key in RUN_FIELDS},
            "ratios": _pack_frame(run["ratios"].reindex(columns=RATIO_FIELDS)),
        }
        for run in results["runs"]
    ]
    published["periods"] = _pack_frame(results["periods"].reindex(columns=PERIOD_FIELDS))
    attorney_chart = results["charts"].get("attorney")
    if attorney_chart is not None:
        published["attorney_chart"] = base64.b64encode(attorney_chart.read_bytes()).decode("ascii")
    return published


def write_snapshot(path: Path, report: dict, model: dict) -> None:
    payload = {
        "version": SNAPSHOT_VERSION,
        "report": _pack_report(report),
        "model": _pack_model(model),
    }
    compressed = gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(compressed)
    temp_path = Path(temporary.name)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_snapshot(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("version") != SNAPSHOT_VERSION:
        raise ValueError("Unsupported dashboard snapshot version.")

    report = payload["report"]
    for name in (*REPORT_TABLES, *CURVES):
        report[name] = _unpack_frame(report[name])

    model = payload["model"]
    for run in model["runs"]:
        run["ratios"] = _unpack_frame(run["ratios"])
    model["periods"] = _unpack_frame(model["periods"])
    chart = model.pop("attorney_chart", None)
    model["charts"] = {"attorney": base64.b64decode(chart, validate=True)} if chart else {}
    return {"report": report, "model": model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(ANALYSIS_CSV))
    parser.add_argument("--model-dir", type=Path, default=Path(MODEL_OUTPUT_DIR))
    parser.add_argument("--output", type=Path, default=SNAPSHOT_PATH)
    args = parser.parse_args()
    model = load_model_results(args.model_dir)
    if model is None or not model["runs"]:
        parser.error(f"Generate the survival model in {args.model_dir} before exporting the snapshot.")
    report = build_report(pd.read_csv(args.csv, low_memory=False))
    write_snapshot(args.output, report, model)
    print(f"Wrote dashboard results through {report['as_of']} to {args.output}")


if __name__ == "__main__":
    main()
