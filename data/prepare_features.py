"""Elhadji's auditable preparation step; no remote queries on import or execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

WIDE_COURTS = {"NYC", "NEW", "NYB", "NYV"}
REQUIRED = {"proceeding_id", "case_id", "court_code", "custody_status",
            "filing_date", "completion_date", "dec_code", "other_comp"}
# Review candidates only: their historical availability is not yet verified.
FEATURE_CANDIDATES = ("proceeding_id", "filing_year", "court_code", "custody_status",
                      "custody_status_missing", "attorney_recorded_by_filing",
                      "attorney_timing_unknown", "feature_timing_status")


def clean(values):
    return values.astype("string").str.strip().replace("", pd.NA)


def dates(values):
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed").dt.tz_convert(None).dt.normalize()


def validate_rules(rules):
    """Require explicit disjoint mappings; never guess what an unknown code means."""
    if not isinstance(rules, dict) or not rules.get("version") or not rules.get("source"):
        raise ValueError("Rules require a version and source.")
    for field in ("dec_code", "other_comp"):
        mapping = rules.get(field, {})
        if not isinstance(mapping, dict):
            raise ValueError(f"{field} rules must be a code-to-event mapping.")
        for code, event in mapping.items():
            if not isinstance(code, str) or not code or code != code.strip().upper():
                raise ValueError("Rule codes must be nonempty, trimmed uppercase strings.")
            if type(event) is not int or event not in (0, 1):
                raise ValueError("Rule values must be integer 0 (censored) or 1 (decided).")


def prepare(frame, *, as_of, rules=None, provisional=False):
    """Return accepted rows, quarantined rows, and aggregate audit information.

    Rules map DEC_CODE and OTHER_COMP independently to 0 or 1. Conflicting or
    unmapped populated codes are quarantined. No completed code is inferred
    without rules unless the caller explicitly selects provisional mode.
    """
    if rules is not None and provisional:
        raise ValueError("Choose rules or provisional mode, not both.")
    if rules is not None:
        validate_rules(rules)
    cutoff = pd.to_datetime(as_of, errors="coerce", utc=True)
    if not isinstance(cutoff, pd.Timestamp) or pd.isna(cutoff):
        raise ValueError("A valid explicit as_of date is required.")
    cutoff = cutoff.tz_convert(None).normalize()
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    out = frame.copy().reset_index(drop=True)
    out["source_row"] = out.index + 2  # CSV header occupies row 1
    reasons = [[] for _ in range(len(out))]

    def flag(mask, reason):
        for i in out.index[mask.fillna(False)]:
            reasons[i].append(reason)

    for col in ("case_id", "proceeding_id", "court_code", "custody_status", "dec_code", "other_comp"):
        out[col] = clean(out[col])
    for col in ("court_code", "dec_code", "other_comp"):
        out[col] = out[col].str.upper()
    for col in ("filing_date", "completion_date"):
        original = clean(out[col])
        out[f"raw_{col}"] = out[col]
        out[col] = dates(original)
        flag(original.notna() & out[col].isna(), f"invalid_{col}")
    flag(out["filing_date"].isna(), "missing_filing_date")
    flag(out["case_id"].isna() | out["proceeding_id"].isna(), "missing_id")
    flag(out["proceeding_id"].notna() & out["proceeding_id"].duplicated(keep=False), "duplicate_proceeding_id")
    flag(~out["court_code"].isin(WIDE_COURTS), "outside_wide_courts")
    flag(out["filing_date"].notna() & ~out["filing_date"].dt.year.between(2022, 2026), "outside_filing_window")
    flag(out["filing_date"] > cutoff, "filed_after_as_of")
    flag(out["completion_date"] < out["filing_date"], "completion_before_filing")

    observed = out["completion_date"].notna() & (out["completion_date"] <= cutoff)
    out["event"] = pd.Series(0, index=out.index, dtype="Int64")
    out["event_reason"] = "pending_at_cutoff"
    out.loc[out["completion_date"] > cutoff, "event_reason"] = "completion_after_cutoff"
    out["event_rule_version"] = rules["version"] if rules else ("provisional-C-T-v0" if provisional else "unresolved")
    if provisional:
        moved = out["other_comp"].isin(["C", "T"])
        out.loc[observed & ~moved, "event"] = 1
        out.loc[observed & moved, "event_reason"] = "provisional_court_move"
        out.loc[observed & ~moved, "event_reason"] = "provisional_other_completion"
    elif rules is None:
        flag(observed, "event_rules_required")
    else:
        dec = out["dec_code"].map(rules.get("dec_code", {}))
        other = out["other_comp"].map(rules.get("other_comp", {}))
        unknown = ((out["dec_code"].notna() & dec.isna()) |
                   (out["other_comp"].notna() & other.isna()) |
                   (dec.isna() & other.isna()))
        conflict = dec.notna() & other.notna() & (dec != other)
        flag(observed & unknown, "unmapped_completion_code")
        flag(observed & conflict, "conflicting_event_rules")
        assigned = observed & ~unknown & ~conflict
        out.loc[assigned, "event"] = dec.where(dec.notna(), other).loc[assigned].astype("Int64")
        out.loc[assigned, "event_reason"] = "mapped_completion_code"
    out["observation_end"] = out["completion_date"].where(observed, cutoff)
    out["duration_days"] = (out["observation_end"] - out["filing_date"]).dt.days.astype("Int64")
    out["as_of"] = cutoff.date().isoformat()
    out["prediction_date"] = out["filing_date"]
    out["filing_year"] = out["filing_date"].dt.year.astype("Int64")
    out["custody_status_missing"] = out["custody_status"].isna()
    out["custody_status"] = out["custody_status"].fillna("Unknown")

    # Axel reported a '0' typo. Do not silently interpret digit zero as oral 'O'.
    if "dec_type" in out:
        out["raw_dec_type"] = out["dec_type"]
        method = clean(out["dec_type"]).str.upper()
        out["dec_type_invalid"] = method.notna() & ~method.isin(["W", "O"])
        out["dec_type"] = method.where(method.isin(["W", "O"]), pd.NA)
    else:
        out["dec_type_invalid"] = False

    # Preserve the old snapshot field for auditing, never pass it off as known at filing.
    if "has_attorney" in out:
        out = out.rename(columns={"has_attorney": "has_attorney_snapshot"})
    out["attorney_recorded_by_filing"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    if "first_attorney_date" in out:
        raw = clean(out["first_attorney_date"])
        first = dates(raw)
        valid = first.notna() & out["filing_date"].notna()
        out.loc[valid, "attorney_recorded_by_filing"] = first.loc[valid] <= out.loc[valid, "filing_date"]
        out["first_attorney_date_invalid"] = raw.notna() & first.isna()
        out["first_attorney_date"] = first
    out["attorney_timing_unknown"] = out["attorney_recorded_by_filing"].isna()
    # Court and custody can be latest snapshot values; dates alone do not prove history.
    out["feature_timing_status"] = "court_custody_and_representation_history_unverified"
    out["exclusion_reasons"] = [";".join(row) for row in reasons]
    rejected = out.loc[out["exclusion_reasons"] != ""].copy()
    accepted = out.loc[out["exclusion_reasons"] == ""].drop(columns="exclusion_reasons").copy()
    counts = {}
    for row in reasons:
        for reason in row:
            counts[reason] = counts.get(reason, 0) + 1
    audit = {"source_rows": len(out), "accepted_rows": len(accepted),
             "quarantined_rows": len(rejected), "as_of": cutoff.date().isoformat(),
             "event_rule_version": rules["version"] if rules else ("provisional-C-T-v0" if provisional else "unresolved"),
             "event_rule_source": rules.get("source") if rules else None,
             "exclusion_counts_overlap": counts,
             "missing_custody_accepted": int(accepted["custody_status_missing"].sum()),
             "unknown_attorney_timing_accepted": int(accepted["attorney_timing_unknown"].sum()),
             "invalid_dec_type_source": int(out["dec_type_invalid"].sum()),
             "invalid_dec_type_accepted": int(accepted["dec_type_invalid"].sum()),
             "event_counts_accepted": {str(k): int(v) for k, v in accepted["event"].value_counts().items()},
             "has_dated_attorney_input": "first_attorney_date" in frame.columns,
             "source_filing_date_max": out["filing_date"].max().date().isoformat() if out["filing_date"].notna().any() else None,
             "candidate_features_are_verified": False,
             "feature_timing_verified": False}
    return accepted, rejected, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--as-of", required=True, help="Verified source snapshot/observation cutoff, YYYY-MM-DD")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory; existing files are never overwritten")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rules", type=Path, help="Team-confirmed JSON mappings")
    group.add_argument("--provisional", action="store_true", help="Explicitly opt into the existing unconfirmed C/T rule")
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text(encoding="utf-8")) if args.rules else None
    frame = pd.read_csv(args.input, dtype="string", keep_default_na=False)
    accepted, rejected, audit = prepare(frame, as_of=args.as_of, rules=rules, provisional=args.provisional)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    accepted.to_csv(args.output_dir / "analysis.csv", index=False)
    accepted.loc[:, list(FEATURE_CANDIDATES)].to_csv(args.output_dir / "feature_candidates.csv", index=False)
    rejected.to_csv(args.output_dir / "quarantine.csv", index=False)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
