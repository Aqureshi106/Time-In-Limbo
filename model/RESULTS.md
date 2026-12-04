# Survival model: first results (Valentina)

Run from the repo root:

```bash
python -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30
```

It writes `outputs/model/results.json`, `hazard_ratios_main.csv`,
`hazard_ratios_judge_only.csv`, `km_court.png` and `km_attorney.png`. The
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
- **Inputs:** court, custody status and attorney on record. No nationality or
  language.
- **Split:** train on filings before 2025-01-01 (720,195 rows), test on filings
  from 2025 on (109,882 rows).

## Scores (test set C-index: higher is better, 0.5 = coin flip)

| Model | Main rule (F counts as decided) | Judge decisions only |
|---|---|---|
| Cox proportional hazards | **0.720** | **0.739** |
| Group Kaplan-Meier baseline (court x custody) | 0.702 | 0.729 |

The model beats the baseline under both rules. The "judge decisions only"
column shows how much the F choice moves the scores.

The baseline is a court x custody Kaplan-Meier curve fit on the same training
rows, using `evaluation.baselines.KaplanMeierBaseline` and scored with
`evaluation.metrics.c_index`. It ranks proceedings by the share of their group
still open at 365 days. Ranking by median does not work here: about 76% of
test rows are in groups whose curve never reaches 50%, so they would all tie
at "infinite". Ashir's `metrics.json` remains the official baseline number.

## What the model says

Hazard ratio = how fast cases reach a decision, relative to 26 Federal Plaza,
never detained, no attorney on record. Main rule:

| Input | Hazard ratio |
|---|---|
| Court: Broadway (NYB) | 3.10 |
| Court: Varick (NYV) | 3.29 |
| Court: Newark (NEW) | 0.53 |
| Custody: Released | 0.65 |
| Custody: Detained | 0.30 |
| Attorney on record | 0.29 |

- **Court:** Broadway is about 3.1x as fast as 26 Federal Plaza and Varick
  about 3.3x. Newark runs at about half the pace of 26 Federal Plaza.
- **Attorney on record:** about 0.29x, meaning slower (0.45x when only judge
  decisions count). This is an association, not a cause. Cases with attorneys
  often pursue relief, which takes longer, and `has_attorney` is a snapshot, so
  longer cases have more time to get one.
- **Custody:** About 70% of detained cases end in a transfer to a court outside 
  our scope. Here they count as censored, so detention looks "slower" when those 
  cases are really decided elsewhere.

## Proportional hazards check

A Cox model gives one hazard ratio per input and assumes it holds for the
whole life of a case. We tested this on a random sample of 50,000 training
proceedings (main rule) with a Schoenfeld residual test, and refit the model
separately on the first year and on cases still open after a year:

| Input | First year | After first year |
|---|---|---|
| Court: Broadway (NYB) | 2.49 | 3.62 |
| Court: Varick (NYV) | 2.90 | 3.56 |
| Court: Newark (NEW) | 0.39 | 0.66 |
| Custody: Released | 0.35 | 0.77 |
| Custody: Detained | 0.41 | 0.14 |
| Attorney on record | 0.19 | 0.39 |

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
4. The attorney input is the snapshot flag. The filing-time version
   (`attorney_recorded_by_filing`) is true for only about 430 rows, so it
   cannot carry the model on its own.

Charts (`km_court.png`, `km_attorney.png`) are Kaplan-Meier curves, group-level
only. Groups under 50 proceedings are left out.
