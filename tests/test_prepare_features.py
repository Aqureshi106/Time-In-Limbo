"""Synthetic checks only: no EOIR download or real person records."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data.prepare_features import prepare


def row(pid="1", **changes):
    result = dict(proceeding_id=pid, case_id="case1", court_code="NYC",
                  custody_status=" Detained ", filing_date="2024-01-01",
                  completion_date="", dec_code="", other_comp="")
    result.update(changes)
    return result


RULES = {"version": "synthetic-test-only", "source": "test fixture, not EOIR rules",
         "dec_code": {"D": 1}, "other_comp": {"C": 0, "T": 0}}


class PreparationTests(unittest.TestCase):
    def test_pending_transfer_decided_and_future_completion(self):
        frame = pd.DataFrame([
            row(), row("2", completion_date="2024-02-01", other_comp=" c "),
            row("3", completion_date="2024-02-01", dec_code="D"),
            row("4", completion_date="2025-01-01", dec_code="UNMAPPED")])
        accepted, rejected, audit = prepare(frame, as_of="2024-03-01", rules=RULES)
        self.assertTrue(rejected.empty)
        self.assertEqual(accepted.event.tolist(), [0, 0, 1, 0])
        self.assertEqual(accepted.duration_days.tolist(), [60, 31, 31, 60])
        self.assertEqual(audit["accepted_rows"], 4)

    def test_unknown_conflicting_and_missing_codes_are_quarantined(self):
        frame = pd.DataFrame([
            row(completion_date="2024-02-01", dec_code="X"),
            row("2", completion_date="2024-02-01", dec_code="D", other_comp="T"),
            row("3", completion_date="2024-02-01")])
        accepted, rejected, _ = prepare(frame, as_of="2024-03-01", rules=RULES)
        self.assertTrue(accepted.empty)
        self.assertEqual(len(rejected), 3)
        self.assertIn("conflicting_event_rules", rejected.iloc[1].exclusion_reasons)

    def test_duplicate_ids_invalid_dates_and_scope(self):
        frame = pd.DataFrame([row(), row(), row("2", completion_date="broken"),
                              row("3", completion_date="2023-12-31"),
                              row("4", filing_date="2025-01-01"),
                              row("5", court_code="LAX"), row("", case_id=""),
                              row("6", filing_date=""), row("7", filing_date="2020-01-01")])
        accepted, rejected, audit = prepare(frame, as_of="2024-03-01")
        self.assertTrue(accepted.empty)
        self.assertEqual(len(rejected), 9)
        self.assertEqual(rejected.loc[rejected.proceeding_id == "2", "raw_completion_date"].iloc[0], "broken")
        self.assertEqual(audit["exclusion_counts_overlap"]["duplicate_proceeding_id"], 2)

    def test_attorney_is_dated_not_copied_from_snapshot(self):
        frame = pd.DataFrame([row(first_attorney_date="2023-12-31", has_attorney=True),
                              row("2", first_attorney_date="2024-01-01", has_attorney=True),
                              row("3", first_attorney_date="2024-01-02", has_attorney=True),
                              row("4", first_attorney_date="", has_attorney=False),
                              row("5", first_attorney_date="broken", has_attorney=True)])
        accepted, _, audit = prepare(frame, as_of="2024-03-01")
        self.assertEqual(accepted.attorney_recorded_by_filing.iloc[:3].tolist(), [True, True, False])
        self.assertTrue(accepted.attorney_recorded_by_filing.iloc[3:].isna().all())
        self.assertNotIn("has_attorney", accepted.columns)
        self.assertFalse(audit["feature_timing_verified"])

    def test_provisional_requires_explicit_opt_in(self):
        frame = pd.DataFrame([row(completion_date="2024-02-01", dec_code="X")])
        accepted, rejected, _ = prepare(frame, as_of="2024-03-01")
        self.assertTrue(accepted.empty)
        self.assertEqual(rejected.iloc[0].exclusion_reasons, "event_rules_required")
        accepted, _, audit = prepare(frame, as_of="2024-03-01", provisional=True)
        self.assertEqual(accepted.event.iloc[0], 1)
        self.assertEqual(audit["event_rule_version"], "provisional-C-T-v0")

    def test_missing_labels_same_day_and_input_unchanged(self):
        frame = pd.DataFrame([row(custody_status=" ", completion_date="2024-01-01", dec_code="D")])
        original = frame.copy(deep=True)
        accepted, _, _ = prepare(frame, as_of="2024-03-01", rules=RULES)
        self.assertEqual(accepted.duration_days.iloc[0], 0)
        self.assertEqual(accepted.custody_status.iloc[0], "Unknown")
        pd.testing.assert_frame_equal(frame, original)

    def test_invalid_cutoff_or_rules_fail(self):
        for opts in ({"as_of": "invalid"}, {"as_of": "2024-03-01", "rules": {}},
                     {"as_of": "2024-03-01", "rules": RULES, "provisional": True}):
            with self.assertRaises(ValueError):
                prepare(pd.DataFrame([row()]), **opts)

    def test_cli_writes_audit_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            pd.DataFrame([row(pid="001", case_id="0002")]).to_csv(base / "input.csv", index=False)
            cmd = [sys.executable, "-m", "data.prepare_features", "--input", str(base / "input.csv"),
                   "--as-of", "2024-03-01", "--output-dir", str(base / "prepared")]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            output = pd.read_csv(base / "prepared/analysis.csv", dtype="string")
            self.assertEqual(output.proceeding_id.iloc[0], "001")
            features = pd.read_csv(base / "prepared/feature_candidates.csv", dtype="string")
            self.assertEqual(features.proceeding_id.iloc[0], "001")
            self.assertNotIn("event", features.columns)
            self.assertNotIn("nationality", features.columns)
            self.assertEqual(json.loads((base / "prepared/audit.json").read_text())["accepted_rows"], 1)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
