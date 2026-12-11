# Time in Limbo

**Deployed dashboard** · [time-in-limbo.streamlit.app](https://time-in-limbo.streamlit.app)

Time in Limbo is an interactive Streamlit dashboard that follows **830,098 immigration removal proceedings** across four New York metro-area courts through October 1, 2026. It shows how long proceedings stay open, which nationality groups appear most often, and what happened to proceedings recorded as Released.

[Run the dashboard locally](#run-it) · [Model results](model/RESULTS.md)

## Dashboard preview

**Overview**

Overview introduces the four-court cohort and includes five stories labeled as fictional illustrations.

![Time in Limbo Overview showing 830,098 proceedings, filing cohorts, and fictional illustrations](docs/screenshots/dashboard-overview.png)

**Released outcomes**

![Time in Limbo Released outcomes chart showing no recorded completion, court moves, and recorded decisions](docs/screenshots/released-outcomes.png)

## What is implemented

Axel's extract (`data/pipeline.py`) queries a [community DuckDB build of public EOIR data](https://huggingface.co/datasets/Nason/eoir-database) and writes one wide CSV file, `nyc_rmv_2022_2026_wide.csv`. Elhadji's `data/prepare_features.py` uses an explicit observation cutoff, quarantines invalid records, and records event-rule provenance. See the [feature handoff](data/FEATURE_HANDOFF.md).

The shared analysis table is one row per proceeding, with `event` (1 = decided, 0 = censored) and `duration_days` already filled. The wide scope is the one in use: 26 Federal Plaza (`NYC`), Broadway (`NYB`), Varick (`NYV`), and Newark (`NEW`). Narrow drops Broadway and Varick.

Ashir's evaluation slice reads that table and:

- uses the table's `event` and `duration_days` instead of deciding censoring itself
- describes duration by court, custody status, and nationality with Kaplan-Meier curves
- compares filing years (2022, 2023, 2024) with Kaplan-Meier curves, keeping only years whose filings were all followed for at least a year
- shows how completed cases ended at each court, with removal orders in absentia shown separately
- omits groups with fewer than 50 proceedings from published breakdowns
- does not use nationality as a baseline input
- fits baselines on filings before 2025-01-01 and checks them on later filings
- writes a report and serves a Streamlit dashboard, including a Cox Model page that reads the model's saved results
- shows the median where the estimated share still open reaches 50%, along with the estimated average time open during the first three years where follow-up supports it
- ends each custody curve when fewer than 20 proceedings are still under observation, shows follow-up counts at 12 and 24 months, and flags medians that rely on the sparse tail

Valentina's survival model (`model/survival_model.py`) fits a Cox proportional hazards model on court, custody status, attorney on record, nationality and language, and scores it against a court x custody Kaplan-Meier baseline with the same C-index. First results and open questions are in [model/RESULTS.md](model/RESULTS.md).

## Limits

These results describe groups of public EOIR removal proceedings. They do not predict an individual outcome, name or rank judges, or offer legal advice. Pending proceedings, and proceedings closed only because they changed venue or transferred, stay in the analysis as censored records. Published breakdowns omit groups with fewer than 50 proceedings. Nationality is a group description, not a baseline input. The survival model uses nationality and language as inputs by team decision, and its hazard ratios are associations, not evidence of discrimination. Court, custody, and nationality differences can reflect policy and scheduling, so the figures are associations, not causes.

The dashboard does not offer a control to lower the size floor. Omitted groups are not named, and breakdowns do not include a total row, so they will not sum to the cohort count.

The extract has no official release date. When the analysis table has an `as_of` column, as tables from `data.prepare_features` and `evaluation.provisional_table` do, that cutoff is the analysis date, and a later `--as-of` is refused. Otherwise the analysis date defaults to the latest completion date in the file. Filings after that date are dropped. Completions after that date are treated as still open at the analysis date. A handful of rows have a completion before the filing date; those are dropped and counted.

Calibration leaves out proceedings censored before the horizon. That check is naive. Absolute error is only computed for proceedings that already completed, so it tilts toward shorter cases. The C-index is the primary comparison.

## Run it

From the repo root, with Python 3.12:

```bash
python3 -m pip install --user -r requirements.txt
python3 -m streamlit run app/streamlit_app.py
```

Open [the local dashboard](http://localhost:8501). A fresh checkout loads the published aggregate snapshot from `app/data/dashboard.json.gz`. To recompute the dashboard with local data, run `python3 -m evaluation.provisional_table`. To refit the survival model locally:

```bash
python3 -m data.pipeline
python3 -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30
```

The survival model writes `outputs/model/`. Its page shows nationality and language names from `evaluation/code_names.csv` and uses a court × custody baseline fitted under the same decision rule as Cox.

`python3 -m evaluation.provisional_table` writes `nyc_rmv_2022_2026_wide_analysis.csv` for the wide courts. Under the provisional event rule, proceedings with no completion by the cutoff and those coded `C` (change of venue) or `T` (transfer) are censored. Run `python3 -m evaluation` to generate `outputs/report/report.html` and `outputs/report/metrics.json`. The CSV files and generated outputs are gitignored.

After rebuilding the analysis CSV and model, run `python3 -m app.dashboard_snapshot` to refresh the aggregate snapshot used by Streamlit Community Cloud. The bundle contains group summaries, chart values, and fitted model results.

To evaluate Elhadji's prepared table instead, point the evaluator at its `analysis.csv`. The analysis date comes from the table's `as_of` column. A table prepared without `--provisional` or `--rules` holds only pending proceedings, and the evaluator refuses it.

```bash
python3 -m data.prepare_features --input nyc_rmv_2022_2026_wide.csv --as-of YYYY-MM-DD --provisional --output-dir outputs/prepared-v1
python3 -m evaluation --csv outputs/prepared-v1/analysis.csv
```

## Tests

```bash
python3 -m pytest -q
```
