# Elhadji: feature preparation handoff

This work is on `codex/elhadji-feature-engineering`, based on the team's
`evaluation-dashboard` branch. It is a preparation tool, not a completed analysis
of the real EOIR records. Axel's extraction and code key from remote main commit
`b6e6e22` were incorporated into this local branch. The updated extraction was run
locally with attorney dates; aggregate diagnostics are in
`outputs/elhadji/raw_profile.json` and the raw extract is
`outputs/elhadji/axel-wide-dated.csv`. Both remain ignored by Git.

## Verified on the local extract

- 823,230 rows and unique proceeding IDs; 776,172 unique cases.
- 416,891 missing completion dates, retained as pending candidates.
- 27 completion dates before filing; 2 missing custody labels; one `dec_type=0`.
- Court counts match Axel's notes: NYC 352,900; NEW 261,787; NYB 131,340; NYV 77,203.
- Latest completion: 2026-08-31. Latest filing: 2026-12-11. Two filings are later
  than the 2026-11-13 review date. These are observed source values, not a cutoff.
- Earliest case-level attorney date is on/before filing for 430 rows, after filing
  for 363,832, and missing/unparseable for 458,968. These are recording-date
  comparisons, not verified historical representation states.

The real-data extraction and profile are complete. A final event/duration table
has **not** been produced because the observation cutoff and event rules still
need confirmation. Synthetic end-to-end tests validate the preparation path.

## Implemented

`python -m data.prepare_features` reads a local wide CSV, validates it, and writes
four files to a **new** output directory:

- `analysis.csv`: accepted proceedings, event/duration fields, normalized labels,
  filing year, timing indicators, and audit provenance.
- `quarantine.csv`: rejected proceedings with all applicable exclusion reasons.
  Event/duration fields in this file are not valid modeling targets.
- `audit.json`: aggregate row counts, exclusions, cutoff and rule provenance.
- `feature_candidates.csv`: proceeding key, filing year, court/custody and attorney
  timing candidates, with missingness and unverified timing flags. No nationality,
  language, decision codes, completion dates or target variables. This is a review
  file, not a claim that every candidate is safe for prediction at filing.

IDs remain strings, including leading zeros. All occurrences of a duplicate
proceeding ID are quarantined; we do not silently choose an arbitrary record.
Repeated case IDs are allowed because one case can have multiple proceedings.
The scope is NYC, NEW, NYB and NYV, with calendar-year filings 2022–2026.
Missing custody labels become `Unknown` with a missingness indicator. Nationality
and language are preserved if present; neither is automatically selected as a
model input. No encoding is fitted on the full dataset.
`dec_type` is normalized to W/O or missing. Digit `0` and other invalid values are
preserved in `raw_dec_type`, flagged and counted; they are not guessed to mean O.
This does not exclude an otherwise usable proceeding. Negative durations are
quarantined, and missing custody does not cause a row to be dropped.

## Event and duration rules

Supply an explicit, verified observation cutoff with `--as-of`. Do not infer it
from the latest completion date or assume today's date represents the snapshot.
Pending proceedings and completions after the cutoff have event 0 and are
observed only through that cutoff. A completion at/before the cutoff uses its
completion date as the observation end, including a censored court transfer.
Duration is observation end minus filing date in whole calendar days. Same-day
durations are retained as zero. Invalid dates, completion before filing, filings
after the cutoff, missing IDs and out-of-scope rows are quarantined.

Default mode keeps observable pending rows but quarantines completed rows until
rules are supplied. This incomplete subset must not be treated as the final cohort.
`--provisional` explicitly opts into the dashboard branch's existing unconfirmed
rule: OTHER_COMP C/T means censored; other observed completions mean decided.
This is labeled `provisional-C-T-v0` in the data and audit, not a final definition.

For confirmed rules, use `--rules path/to/confirmed_rules.json`. The JSON object
must contain `version`, `source`, and code-to-event mappings named `dec_code` and
`other_comp`. Values are integer 0 (censored) or 1 (decided). Populate mappings
only after the teammate supplies the exact rules. Populated but unmapped codes,
missing completion codes and conflicting mappings are quarantined for review.
The tool deliberately does not invent precedence between conflicting codes.

## Attorney and other feature timing

Axel's CSV schema has only an undated `has_attorney` flag. Our local
`data.pipeline` adds optional `--with-attorney-dates`, which also extracts the
earliest non-null E_28_DATE per case as `first_attorney_date`. Existing snapshot
flag behavior is preserved, including cases with representatives but no dated
record. The dashboard's separate extraction helper also retains the earliest date.

The preparation tool renames that existing flag `has_attorney_snapshot`. It
creates `attorney_recorded_by_filing` by comparing the earliest recorded date
with filing: true on/before filing, false after filing, unknown when the date is
missing or invalid. This is a **dated case-level record proxy**, not proof of
active representation for this particular proceeding at filing. A missing date
does not automatically mean no attorney. Dates are compared at day precision;
within-day ordering is unavailable.

Court and custody fields may also describe the extraction-time snapshot rather
than filing-time history. All rows therefore carry an unverified timing status.
Do not use those fields or the attorney proxy as verified point-in-time model
inputs until their history/availability is confirmed. Filing year is derived
directly from filing date. Completion date, decision codes, observation end,
event and duration are target/audit information, never predictor inputs.

## Extraction and preparation

The source CSV remains gitignored. Use Axel's delivered CSV if available. To
recreate the wide extract with dated case-level evidence from the remote source:

```powershell
.\.venv\Scripts\python.exe -m data.pipeline --with-attorney-dates --output nyc_rmv_2022_2026_wide.csv
```

The extractor refuses to overwrite an existing file and rejects missing or
duplicate proceeding IDs. `--source` accepts a local DuckDB file or a remote URL.
Extraction alone does not establish the observation cutoff.

From the repo root, set `--as-of` to the actual verified snapshot date (replace
`YYYY-MM-DD` below). Use a new output directory for each run:

```powershell
.\.venv\Scripts\python.exe -m data.prepare_features --input nyc_rmv_2022_2026_wide.csv --as-of YYYY-MM-DD --provisional --output-dir outputs/elhadji/prepared-v1
```

After rules are confirmed, replace `--provisional` with
`--rules path/to/confirmed_rules.json`. Review the audit and quarantine before
modeling. If using the existing evaluator, pass the same explicit cutoff:

```powershell
python -m evaluation --csv outputs/elhadji/prepared-v1/analysis.csv --as-of YYYY-MM-DD
```

The evaluator selects its own baseline columns; it does not consume the new
attorney proxy or filing year automatically. Full model integration waits for
timing confirmation. Keep both `analysis.csv` and `quarantine.csv` local.

## Remaining team inputs

1. Confirm case-level attorney links are appropriate for each proceeding and
   review historical availability. The extract and earliest dates are now local.
2. Exact DEC_CODE/OTHER_COMP event rules and their source/version from the team.
3. Verified snapshot date and agreement on the filing-time prediction point.
4. Evidence that custody and court reflect filing-time values, or historical fields
   from which those values can be reconstructed.

Axel's updated notes give a filing-window endpoint of **2026-12-11**, later than
the review date of **2026-11-13**. Ask whether this is a typo or a property of the
source (the local extract confirms that endpoint). A maximum filing date is not a verified snapshot/observation date either
way. Do not silently adopt it for pending-case durations. His updated event rule
still explicitly asks the team to confirm the C/T code definitions, so the current
rule remains opt-in and provisional.

Synthetic tests cover pending/transfer/decided cases, cutoff censoring, code
conflicts, invalid dates, duplicates, missing values, attorney timing and the CLI:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
