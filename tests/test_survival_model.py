"""Synthetic checks only: no EOIR download or real person records."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model.survival_model import (
    FEATURE_SETS,
    CoxDurationModel,
    evaluate,
    hazard_ratios_by_period,
    label_events,
    main,
    prepare_inputs,
)


def row(pid="1", **changes):
    result = dict(proceeding_id=pid, court_code="NYC", custody_status="Never Detained",
                  filing_date="2024-01-01", completion_date="", has_attorney="True",
                  nationality="EC", language="SP", dec_code="", other_comp="")
    result.update(changes)
    return result


def synthetic_cohort(n=400, seed=0):
    """Courts NYB finish fast, NYC slow; filings span the 2025 split."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        court = "NYB" if i % 2 else "NYC"
        filed = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 900)))
        days = int(rng.exponential(120 if court == "NYB" else 600))
        done = filed + pd.Timedelta(days=days)
        rows.append(row(str(i), court_code=court, filing_date=filed.date().isoformat(),
                        completion_date=done.date().isoformat(), dec_code="X",
                        has_attorney="True" if i % 3 else "False",
                        nationality="GT" if i % 4 == 0 else "EC",
                        language="SP" if i < n - 5 else "ZZZ"))
    return pd.DataFrame(rows)


class EventRuleTests(unittest.TestCase):
    def test_decided_censored_and_cutoff(self):
        frame = pd.DataFrame([
            row("1"),                                                    # pending
            row("2", completion_date="2024-02-01", dec_code="x"),       # decided
            row("3", completion_date="2024-02-01", other_comp="C"),     # change of venue
            row("4", completion_date="2024-02-01", other_comp="F"),     # failure to prosecute
            row("5", completion_date="2024-06-01", dec_code="X"),       # decided after cutoff
        ])
        labeled, dropped = label_events(frame, "2024-03-01")
        self.assertEqual(labeled.event.tolist(), [0, 1, 0, 1, 0])
        self.assertEqual(labeled.duration_days.tolist(), [60, 31, 31, 31, 60])
        self.assertEqual(sum(dropped.values()), 0)

        judge_only, _ = label_events(frame, "2024-03-01", f_decided=False)
        self.assertEqual(judge_only.event.tolist(), [0, 1, 0, 0, 0])

    def test_bad_dates_are_dropped_and_counted(self):
        frame = pd.DataFrame([
            row("1"),
            row("2", filing_date="2024-05-01"),
            row("3", completion_date="2023-12-01", dec_code="X"),
        ])
        labeled, dropped = label_events(frame, "2024-03-01")
        self.assertEqual(labeled.proceeding_id.tolist(), ["1"])
        self.assertEqual(dropped["filed_after_cutoff"], 1)
        self.assertEqual(dropped["completion_before_filing"], 1)


class ModelTests(unittest.TestCase):
    def test_feature_sets_with_and_without_demographics(self):
        data = prepare_inputs(label_events(synthetic_cohort(), "2026-09-30")[0])
        full = CoxDurationModel(FEATURE_SETS["with_demographics"], min_group_size=10).fit(data)
        ratios = full.hazard_ratios().index.tolist()
        self.assertIn("nationality=GT", ratios)
        self.assertEqual(full.references["nationality"], "EC")
        # Five rows of a rare language fold into the most common one.
        self.assertFalse(any(name.startswith("language=") for name in ratios))

        reduced = CoxDurationModel(FEATURE_SETS["no_demographics"], min_group_size=10).fit(data)
        names = reduced.hazard_ratios().index.tolist()
        self.assertFalse(any(name.startswith(("nationality", "language")) for name in names))

    def test_missing_nationality_and_language_become_unknown(self):
        frame = pd.DataFrame([row(nationality="", language=" ")])
        data = prepare_inputs(label_events(frame, "2024-03-01")[0])
        self.assertEqual(data.loc[0, ["nationality", "language"]].tolist(), ["Unknown", "Unknown"])

    def test_cox_learns_faster_court_and_scores_direction(self):
        data = prepare_inputs(label_events(synthetic_cohort(), "2026-09-30")[0])
        model = CoxDurationModel(min_group_size=10).fit(data)
        ratios = model.hazard_ratios()["hazard_ratio"]
        self.assertGreater(ratios["court_code=NYB"], 1)
        scores = model.predict_score(data)
        # Higher score means longer: the slow court must score higher.
        self.assertGreater(scores[data.court_code == "NYC"].mean(), scores[data.court_code == "NYB"].mean())

    def test_rare_levels_fold_into_reference(self):
        data = prepare_inputs(label_events(synthetic_cohort(), "2026-09-30")[0])
        data.loc[0, "custody_status"] = "Unknown"
        model = CoxDurationModel(min_group_size=10).fit(data)
        self.assertNotIn("Unknown", model.levels["custody_status"])

    def test_hazard_ratios_by_period(self):
        data = prepare_inputs(label_events(synthetic_cohort(n=800), "2026-09-30")[0])
        table = hazard_ratios_by_period(data, split_days=200, min_group_size=10)
        self.assertEqual(table.columns.tolist(), ["first_year", "after_first_year"])
        self.assertIn("court_code=NYB", table.index)
        self.assertGreater(table.loc["court_code=NYB", "first_year"], 1)

    def test_evaluate_beats_coin_flip(self):
        result = evaluate(synthetic_cohort(), "2026-09-30", f_decided=True, min_group_size=10)
        self.assertGreater(result["c_index_cox"], 0.6)
        self.assertIsNotNone(result["c_index_km_court_custody"])
        self.assertEqual(result["train_rows"] + result["test_rows"], result["rows_used"])

    def test_cli_writes_results_and_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "synthetic.csv"
            synthetic_cohort().to_csv(csv, index=False)
            out = Path(tmp) / "out"
            main(["--csv", str(csv), "--as-of", "2026-09-30", "--out-dir", str(out)])
            summary = json.loads((out / "results.json").read_text())
            self.assertEqual([r["rule"] for r in summary["runs"]], ["main", "main", "judge_only"])
            for name in ("km_court.png", "km_attorney.png", "hazard_ratios_main_with_demographics.csv",
                         "hazard_ratios_by_period.csv"):
                self.assertTrue((out / name).exists(), name)


if __name__ == "__main__":
    unittest.main()


class CompressedFitTests(unittest.TestCase):
    def test_weighted_unique_rows_nearly_match_a_fit_on_every_row(self):
        from lifelines import CoxPHFitter

        data = prepare_inputs(label_events(synthetic_cohort(), "2026-09-30")[0])
        model = CoxDurationModel(FEATURE_SETS["with_demographics"], min_group_size=10).fit(data)
        # The fit ran on fewer, weighted rows that still stand for every proceeding.
        self.assertLess(model.rows_fitted, len(data))
        self.assertEqual(int(model.fitter.weights.sum()), len(data))
        design = model._design(data).astype(int)
        design["duration_days"] = data["duration_days"].to_numpy()
        design["event"] = data["event"].to_numpy()
        full = CoxPHFitter().fit(design, duration_col="duration_days", event_col="event")
        # Weighted ties are handled slightly differently, so allow a small gap.
        np.testing.assert_allclose(model.fitter.params_.to_numpy(), full.params_.to_numpy(), atol=5e-3)
        np.testing.assert_allclose(
            model.fitter.summary["se(coef)"].to_numpy(), full.summary["se(coef)"].to_numpy(), rtol=1e-2
        )


class DashboardPageTests(unittest.TestCase):
    def test_model_page_without_and_with_results(self):
        from streamlit.testing.v1 import AppTest

        import app.pages_impl as pages_impl

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = pages_impl._repo_root
            pages_impl._repo_root = lambda: root
            try:
                runner = root / "run_model_page.py"
                runner.write_text("from app.pages_impl import page_model\npage_model()\n", encoding="utf-8")

                empty = AppTest.from_file(str(runner))
                empty.run(timeout=30)
                self.assertEqual(len(empty.exception), 0)
                self.assertIn("has not been run", empty.info[0].value)

                csv = root / "wide.csv"
                synthetic_cohort().to_csv(csv, index=False)
                main(["--csv", str(csv), "--as-of", "2026-09-30", "--out-dir", str(root / "outputs" / "model")])
                page = AppTest.from_file(str(runner))
                page.run(timeout=30)
                self.assertEqual(len(page.exception), 0)
                self.assertEqual(page.title[0].value, "Survival model")
                self.assertEqual(len(page.dataframe), 4)  # scores, core ratios, nationality ratios, periods
                page.radio[0].set_value("Without nationality and language").run(timeout=30)
                self.assertEqual(len(page.exception), 0)
            finally:
                pages_impl._repo_root = original
