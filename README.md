# Time in Limbo

Group-level study of how long NYC-area immigration-court removal proceedings stay open. The question is duration. The project does not predict whether a person wins or loses, and it does not rank judges.

## What is implemented

Axel's extract (`data/pipeline.py`) queries the community DuckDB build of EOIR and writes two CSV files.

Ashir's evaluation slice reads those files and:

- keeps pending proceedings as censored records
- describes duration by court and custody status with Kaplan-Meier curves
- omits any group with fewer than 50 proceedings
- fits baselines on filings before 2025-01-01 and checks them on later filings
- writes a report and serves a Streamlit dashboard

Feature engineering and the survival model that should beat these baselines are still separate pieces of work.

## Limits

These results describe groups of public EOIR removal proceedings. They do not predict an individual outcome, name or rank judges, or offer legal advice. Proceedings that are still open stay in the analysis as censored records; they are not dropped. Any group with fewer than 50 proceedings is omitted. Court and custody differences can reflect charging, detention, and scheduling policy, so the figures are associations, not causes.

The size floor is provisional until the team confirms it with the TA. The dashboard does not offer a control to lower it. Omitted groups are not named, and breakdowns do not include a total row, so they will not sum to the cohort count.

The extract has no official release date. The analysis date defaults to the latest completion date in the file. Filings after that date are dropped. Completions after that date are treated as still open at the analysis date. A handful of rows have a completion before the filing date; those are dropped and counted.

Calibration leaves out proceedings censored before the horizon. That check is naive. Absolute error is only computed for proceedings that already completed, so it tilts toward shorter cases. The C-index is the primary comparison.

## Run it

From the repo root, with Python 3.12:

```bash
python3 -m pip install --user -r requirements.txt
python3 data/pipeline.py
python3 -m evaluation
python3 -m streamlit run app/streamlit_app.py
```

`python3 -m evaluation` reads `nyc_rmv_2022_2026_narrow.csv` and writes `outputs/report/report.html` and `outputs/report/metrics.json`. Pass `--csv nyc_rmv_2022_2026_wide.csv` for the wider court set. The CSV files are gitignored because they are generated extracts.
