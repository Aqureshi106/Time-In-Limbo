# Time in Limbo

**Deployed dashboard** · [time-in-limbo.streamlit.app](https://time-in-limbo.streamlit.app)

Time in Limbo follows **830,098 immigration removal proceedings** across four New York metro-area courts through October 1, 2026. Explore how long cases stay open, which nationalities appear most often, how cases marked Released ended and how recorded decisions vary by judge within each court.

[Run the dashboard locally](#run-it) · [Model results](model/RESULTS.md)

## Dashboard preview

**Overview**

Overview introduces the four courts and shares a [documented account from each court](evaluation/court_stories.py). Each account links to dated reporting or a federal court record. The accounts describe detention during proceedings, including later release or an order for release. We did not match anyone to an entry in the data or infer anyone’s current custody status.

![Overview showing 830,098 proceedings, filings before and after January 1, 2025, and public accounts at Federal Plaza and Broadway](docs/screenshots/dashboard-overview.png)

<details>
<summary>View the map of cases by recorded nationality</summary>

![The four courts recorded the most proceedings for Ecuador, followed by Venezuela, Colombia and Peru. Gray indicates no published count.](docs/screenshots/nationality-map.png)

The map counts proceedings filed in the four study courts. [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) provides the boundaries.

</details>

**Released outcomes**

![Time in Limbo Released outcomes chart showing no recorded completion, court moves, and recorded decisions](docs/screenshots/released-outcomes.png)

## Explore the dashboard

- **Nationality** shows recorded case counts on a map. Compare the largest groups at 12 or 24 months to see the estimated share of cases still open.
- **Cox Model** shows two main charts. The first measures how often the model puts two comparable waits in the right order. A tie earns half credit. The second compares how often similar open cases reach a decision. Expand the sections below to explore changes after a year and differences by lawyer status.
- **Simple estimates** compares earlier estimates with later cases we could follow long enough.
- **Wait times by group** compares courts and custody categories. Under **Court**, expand **Who are the immigration judges at each court?** for the Justice Department’s current directories at [26 Federal Plaza](https://www.justice.gov/eoir/new-york-federal-plaza-immigration-court), [290 Broadway](https://www.justice.gov/eoir/new-york-broadway-immigration-court), [201 Varick Street](https://www.justice.gov/eoir/new-york-varick-immigration-court) and [Newark](https://www.justice.gov/eoir/newark-immigration-court). Court records cannot establish who caused a delay.
- **Wait times by filing year** compares cases at the same point after filing. **How cases end** distinguishes decisions, court moves and missing end dates for cases marked Released.
- **[Decisions by judge](https://time-in-limbo.streamlit.app/page_judges)** compares counts and percentages within one court. Select removal orders, orders in the person's absence, grants of relief, dismissals, terminations or all matched decisions.

## How we match decisions to judges

<details>
<summary>See removal order counts at 26 Federal Plaza</summary>

![Decisions by judge at 26 Federal Plaza. The dashboard matched 53,741 of 69,959 removal orders before hiding small counts.](docs/screenshots/decisions-by-judge.png)

</details>

We matched **165,536 of 221,803 recorded decisions (74.6%)** before hiding small counts. The same judge must appear on both the proceeding and a single completion hearing for the same case, court and date. We use the [EOIR case data key](https://www.justice.gov/eoir/page/file/eoir-case-data-code-key/dl) and [hearing code 8B](https://www.justice.gov/eoir/policy-manual-eoir/part-VII/appendices/m). The comparison excludes conflicting assignments, missing names and decisions outside a hearing.

Coverage varies by outcome. For example, we matched 136,603 of 175,327 removal orders (77.9%) and 3,643 of 10,833 terminations (33.6%). The dashboard shows the match rate for the selected court and outcome. Each judge’s percentage uses all their matched decisions at that court, including other outcomes such as voluntary departure. Orders in a person's absence are part of the removal count.

The team revised its court-only scope to include named comparisons of recorded decisions. The records cannot verify who signed an order, whether someone was deported, what happened on appeal or who caused a delay. Caseloads, case types, attendance and time on the bench differ. These figures cannot measure a judge's fairness.

### What can affect a judge comparison?

Try **Assignments** at 26 Federal Plaza and then select Newark. Across the four courts, **661,130 of 830,098 proceedings (79.6%)** had a [random assignment code](https://deportationdata.org/docs/eoir/codebook-original.html) on the earliest recorded schedule entry. Within that group, we identified the judge at both scheduling and the completion hearing for 128,584 proceedings. **40,411 (31.4%)** listed a different judge at the end. We exclude unnamed visiting judges, administrative codes and ambiguous matches from this comparison. An unclear scheduling entry cannot establish how a judge was chosen.

<details>
<summary>See how first assignments compare with the judges at completion</summary>

![At 26 Federal Plaza, 279,474 of 355,424 proceedings had a random assignment code. Of those with identifiable judges at both stages, 11,926 of 51,143 listed a different final judge.](docs/screenshots/judge-assignments.png)

</details>

The other views let you check one question at a time.

- **Case mix** compares a judge’s matched decisions with the whole court, including that judge. A representation filing counts only if the first case-level EOIR-28 was on file by the decision date. It cannot verify that a representative attended. The absence flag concerns the decision and cannot describe every hearing. The nationality chart shows the court’s eight most frequent groups. For relief requested, each application type counts once per proceeding if received by the decision date. People can request multiple forms of relief.
- **Presidential terms** groups matched decisions by date, splitting on January 20, 2025. Choose **Same judges in both periods** to limit both groups to judges with at least 50 matched decisions in each period. The policy notes link to the [original dedicated docket](https://www.justice.gov/eoir/additional-dedicated-docket-statistics) and [2025 changes](https://www.justice.gov/eoir/media/1411511/dl). The windows differ in length and case mix. The comparison cannot isolate a policy effect.
- **Workload & service** shows study proceedings listing a judge, those still open at the cutoff or matched decisions. The horizontal axis shows time between the [published appointment month](evaluation/judge_appointments.json) and the last matched decision at that court. It can include breaks or service elsewhere. Each appointment links to a biography from the Justice Department or [TRAC](https://tracreports.org/immigration/reports/judgereports/).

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

These results describe groups of public EOIR removal proceedings. They cannot predict an individual outcome or provide legal advice. We count time until the data ends for pending cases and until the move for cases that change courts. Published breakdowns omit groups with fewer than 50 proceedings. The Cox model can include nationality and language. The simple estimates use neither. Differences across groups can reflect case mix, policies and scheduling. They cannot establish causes or discrimination.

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

For the judge comparisons, run `python3 -m evaluation.judicial_decisions` with the dated analysis CSV. The command exports `app/data/judicial_decisions.json` and `app/data/judicial_context.json`. Use `--source path/to/eoir.duckdb` for a local copy of the [database version used for this release](https://huggingface.co/datasets/Nason/eoir-database/tree/ceb07cc10960694ae20dc5388bca673fe1354128). The app uses aggregate files without respondent, case or proceeding IDs. We omit small counts and withhold additional values to protect small groups.

To evaluate Elhadji's prepared table instead, point the evaluator at its `analysis.csv`. The analysis date comes from the table's `as_of` column. A table prepared without `--provisional` or `--rules` holds only pending proceedings, and the evaluator refuses it.

```bash
python3 -m data.prepare_features --input nyc_rmv_2022_2026_wide.csv --as-of YYYY-MM-DD --provisional --output-dir outputs/prepared-v1
python3 -m evaluation --csv outputs/prepared-v1/analysis.csv
```

## Tests

```bash
python3 -m pytest -q
```
