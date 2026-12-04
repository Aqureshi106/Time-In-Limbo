# Survival model: first results (Valentina)

Run from the repo root:

```bash
python -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30
```

It takes about 4 minutes and writes `outputs/model/results.json`, one
`hazard_ratios_*.csv` per run, `km_court.png` and `km_attorney.png`. The
`outputs/` folder is gitignored.

## Setup

- **Data:** the wide extract Ashir shared on Dec 3, 830,108 proceedings.
  Completions run through Sept 30, 2026, so the cutoff is **2026-09-30** (not
  Aug 31, which was the date in Elhadji's older extract).
- **Dropped:** 4 rows filed after the cutoff and 27 with a completion date
  before the filing date. 830,077 rows used.
- **Event rule:** decided = a judge decision (`dec_code`) **or** a failure to
  prosecute closure (`other_comp` F) on or before the cutoff. F counts because
  DHS dropped the case, so it is over for the respondent even though no judge
  ruled. This matches the team's provisional rule, which also counts F as
  decided. Everything else is censored: pending, change of venue (C), transfer
  (T), administrative closure (A), and other completions without a judge
  decision. No row has both a `dec_code` and an `other_comp`, so there are no
  conflicts.
- **Inputs:** court, custody status, attorney on record, nationality and
  language (the team decided to add the last two). A comparison run leaves
  nationality and language out. Nationalities and languages with fewer than
  50 training proceedings are grouped with the reference level, so no small
  group gets its own estimate.
- **Split:** train on filings before 2025-01-01 (720,195 rows), test on filings
  from 2025 on (109,882 rows).

## Scores (test set C-index: higher is better, 0.5 = coin flip)

| Model | Main rule (F counts as decided) | Judge decisions only |
|---|---|---|
| Cox, with nationality and language | **0.737** | **0.747** |
| Cox, without nationality and language | 0.720 | — |
| Group Kaplan-Meier baseline (court x custody) | 0.702 | 0.729 |

The model beats the baseline under both rules. Adding nationality and language
raises the C-index from 0.720 to 0.737. The "judge decisions only" column
shows how much the F choice moves the scores.

The baseline is a court x custody Kaplan-Meier curve fit on the same training
rows, using `evaluation.baselines.KaplanMeierBaseline` and scored with
`evaluation.metrics.c_index`. It ranks proceedings by the share of their group
still open at 365 days. Ranking by median does not work here: about 76% of
test rows are in groups whose curve never reaches 50%, so they would all tie
at "infinite". Ashir's `metrics.json` remains the official baseline number.

## What the model says

Hazard ratio = how fast cases reach a decision, relative to 26 Federal Plaza,
never detained, no attorney on record, Ecuador and Spanish (the most common
nationality and language). Main rule:

| Input | With nationality and language | Without |
|---|---|---|
| Court: Broadway (NYB) | 2.86 | 3.10 |
| Court: Varick (NYV) | 2.70 | 3.29 |
| Court: Newark (NEW) | 0.43 | 0.53 |
| Custody: Released | 0.65 | 0.65 |
| Custody: Detained | 0.32 | 0.30 |
| Attorney on record | 0.33 | 0.29 |

- **Court:** Broadway and Varick are about 2.7–2.9x as fast as 26 Federal
  Plaza, and Newark runs at well under half its pace. The court gaps shrink a
  little once nationality and language are in the model, so part of the court
  difference comes from who is filed at which court.
- **Attorney on record:** about 0.33x, meaning slower. This is an association, not a cause. Cases with attorneys
  often pursue relief, which takes longer, and `has_attorney` is a snapshot, so
  longer cases have more time to get one.
- **Custody:** About 70% of detained cases end in a transfer to a court outside 
  our scope. Here they count as censored, so detention looks "slower" when those 
  cases are really decided elsewhere.

- **Nationality and language:** 92 nationalities and 90 languages get their
  own estimate. Relative to Ecuador, nationality hazard ratios range from
  about 0.4x to 2.6x; language ratios relative to Spanish range from about
  0.2x to 1.8x. Full values are in `hazard_ratios_main_with_demographics.csv`.
  These are associations, **not evidence of discrimination**. Nationality
  goes along with the kind of relief people seek (asylum takes longer),
  country-specific programs and policies, access to attorneys, and
  interpreter availability, and the model does not see any of those.
  Nationality and language are also correlated with each other, so their
  separate ratios should not be read one at a time.

## Proportional hazards check

A Cox model gives one hazard ratio per input and assumes it holds for the
whole life of a case. We tested this on a random sample of 50,000 training
proceedings (main rule, without nationality and language) with a Schoenfeld
residual test, and refit the model
separately on the first year and on cases still open after a year. The
model writes that table, fit on every training proceeding, to
`hazard_ratios_by_period.csv`, and the dashboard shows it:

| Input | First year | After first year |
|---|---|---|
| Court: Broadway (NYB) | 2.58 | 3.56 |
| Court: Varick (NYV) | 2.97 | 3.51 |
| Court: Newark (NEW) | 0.39 | 0.66 |
| Custody: Released | 0.35 | 0.76 |
| Custody: Detained | 0.44 | 0.22 |
| Attorney on record | 0.20 | 0.39 |

Every input except Varick fails the test, so the effects change over time.
For court and attorney, the **direction stays the same**: Broadway and Varick
are always faster than 26 Federal Plaza, and Newark and attorney cases are
always slower. The sizes drift, so read the single hazard ratios above as
averages over a case's life, not fixed multipliers. The C-index comparison is
a ranking check and does not depend on this assumption. If we want exact
sizes on a slide, we can show the two-period table above or stratify the
model by the input that drifts most.

## Open questions for the team

1. F (failure to prosecute, 51,304 cases) now counts as decided, matching the
   provisional rule. Does everyone agree?
2. Administrative closure (A, 2,175 cases) is censored here but decided in the
   provisional rule. Which should we use? It is small, so scores barely move.
3. Should transferred detained cases be handled differently, or should we just
   state this limit?
4. Axel's code key (`data/data_engineering_code_key.md`) and Elhadji's
   handoff still say to keep nationality and language out of the model. They
   should be updated to match the team's new decision, along with how we
   frame these results in the slides.
5. The attorney input is the snapshot flag. The filing-time version
   (`attorney_recorded_by_filing`) is true for only about 430 rows, so it
   cannot carry the model on its own.

Charts (`km_court.png`, `km_attorney.png`) are Kaplan-Meier curves, group-level
only. Groups under 50 proceedings are left out.
