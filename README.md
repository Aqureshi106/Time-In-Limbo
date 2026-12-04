# Time in Limbo

Elhadji's preparation step and remaining team dependencies are documented in
[data/FEATURE_HANDOFF.md](data/FEATURE_HANDOFF.md). It uses an explicit observation
cutoff, quarantines invalid records, and keeps provisional event rules and
unverified feature timing visible.

Group-level study of how long NYC-area immigration-court removal proceedings stay open. The question is duration. The project does not predict whether a person wins or loses, and it does not rank judges.

## What is implemented

Axel's extract (`data/pipeline.py`) queries the community DuckDB build of EOIR and writes one wide CSV file, `nyc_rmv_2022_2026_wide.csv`. Elhadji's `data/prepare_features.py` turns that file into a validated analysis table with an explicit cutoff.

The shared analysis table is one row per proceeding, with `event` (1 = decided, 0 = censored) and `duration_days` already filled. The wide scope is the one in use: 26 Federal Plaza (`NYC`), Broadway (`NYB`), Varick (`NYV`), and Newark (`NEW`). Narrow drops Broadway and Varick.

Ashir's evaluation slice reads that table and:

- uses the table's `event` and `duration_days` instead of deciding censoring itself
- describes duration by court, custody status, and nationality with Kaplan-Meier curves
- compares filing years (2022, 2023, 2024) with Kaplan-Meier curves, keeping only years whose filings were all followed for at least a year
- shows how completed cases ended at each court, with removal orders in absentia shown separately
- omits any group with fewer than 50 proceedings. That floor is not yet confirmed with the TA
- does not use nationality as a baseline input
- fits baselines on filings before 2025-01-01 and checks them on later filings
- writes a report and serves a Streamlit dashboard, including a Survival model page that reads the model's saved results
- reports a median only where half of a group has been decided. Elsewhere it shows the lower bound ("more than N days") and, for every group followed for three years, the restricted mean: the average days open during the first three years

Valentina's survival model (`model/survival_model.py`) fits a Cox proportional hazards model on court, custody status, attorney on record, nationality and language, and scores it against a court x custody Kaplan-Meier baseline with the same C-index. First results and open questions are in [model/RESULTS.md](model/RESULTS.md).

## Limits

These results describe groups of public EOIR removal proceedings. They do not predict an individual outcome, name or rank judges, or offer legal advice. Pending proceedings, and proceedings closed only because they changed venue or transferred, stay in the analysis as censored records. Any group with fewer than 50 proceedings is omitted. That size floor is the working default and is not yet confirmed with the TA. Nationality is a group description, not a baseline input. The survival model uses nationality and language as inputs by team decision, and its hazard ratios are associations, not evidence of discrimination. Court, custody, and nationality differences can reflect policy and scheduling, so the figures are associations, not causes.

The dashboard does not offer a control to lower the size floor. Omitted groups are not named, and breakdowns do not include a total row, so they will not sum to the cohort count.

The extract has no official release date. When the analysis table has an `as_of` column, as tables from `data.prepare_features` and `evaluation.provisional_table` do, that cutoff is the analysis date, and a later `--as-of` is refused. Otherwise the analysis date defaults to the latest completion date in the file. Filings after that date are dropped. Completions after that date are treated as still open at the analysis date. A handful of rows have a completion before the filing date; those are dropped and counted.

Calibration leaves out proceedings censored before the horizon. That check is naive. Absolute error is only computed for proceedings that already completed, so it tilts toward shorter cases. The C-index is the primary comparison.

## Run it

From the repo root, with Python 3.12:

```bash
python3 -m pip install --user -r requirements.txt
python3 -m evaluation.provisional_table
python3 -m evaluation
python3 -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30
python3 -m streamlit run app/streamlit_app.py
```

The survival model step takes a few minutes and writes `outputs/model/`. The dashboard's Survival model page reads those files and asks you to run it if they are missing. Nationality and language codes on that page are shown by name, using `evaluation/code_names.csv` (rebuild it with `python -m evaluation.code_names`). It compares the model against its own court x custody baseline, because the model labels events with its own rule (judge decision or failure to prosecute), not the provisional rule used by the baseline check.

`python3 -m evaluation.provisional_table` writes `nyc_rmv_2022_2026_wide_analysis.csv` for the wide courts. Until the posted event rule replaces it, a completion is censored when `OTHER_COMP` is `C` (change of venue) or `T` (transfer) on the May 2019 EOIR removal code key, and when the completion date is missing. `python3 -m evaluation` reads that file and writes `outputs/report/report.html` and `outputs/report/metrics.json`. The CSV files are gitignored.

To evaluate Elhadji's prepared table instead, point the evaluator at its `analysis.csv`. The analysis date comes from the table's `as_of` column. A table prepared without `--provisional` or `--rules` holds only pending proceedings, and the evaluator refuses it.

```bash
python3 -m data.prepare_features --input nyc_rmv_2022_2026_wide.csv --as-of YYYY-MM-DD --provisional --output-dir outputs/prepared-v1
python3 -m evaluation --csv outputs/prepared-v1/analysis.csv
```
