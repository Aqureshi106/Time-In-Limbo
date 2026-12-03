# Survival model: first results (Valentina)

Run from the repo root:

```bash
python -m model.survival_model --csv nyc_rmv_2022_2026_wide.csv --as-of 2026-09-30
```

It writes `outputs/model/results.json`, `hazard_ratios_main.csv`,
`hazard_ratios_f_decided.csv`, `km_court.png` and `km_attorney.png`. The
`outputs/` folder is gitignored.

## Setup

- **Data:** the wide extract Ashir shared on Dec 3, 830,108 proceedings.
  Completions run through Sept 30, 2026, so the cutoff is **2026-09-30** (not
  Aug 31, which was the date in Elhadji's older extract).
- **Dropped:** 4 rows filed after the cutoff and 27 with a completion date
  before the filing date. 830,077 rows used.
- **Event rule:** decided = a judge decision (`dec_code`) on or before the
  cutoff. Everything else is censored: pending, change of venue (C), transfer
  (T), administrative closure, and other completions without a judge decision.
  No row has both a `dec_code` and an `other_comp`, so there are no conflicts.
- **Inputs:** court, custody status and attorney on record. No nationality or
  language.
- **Split:** train on filings before 2025-01-01 (720,195 rows), test on filings
  from 2025 on (109,882 rows).

## Scores (test set C-index: higher is better, 0.5 = coin flip)

| Model | Main rule | If F (failure to prosecute) counts as decided |
|---|---|---|
| Cox proportional hazards | **0.739** | **0.720** |
| Group Kaplan-Meier baseline (court x custody) | 0.729 | 0.702 |

The baseline is a court x custody Kaplan-Meier curve fit on the same training
rows, using `evaluation.baselines.KaplanMeierBaseline` and scored with
`evaluation.metrics.c_index`. It ranks proceedings by the share of their group
still open at 365 days. Ranking by median does not work here: about 76% of
test rows are in groups whose curve never reaches 50%, so they would all tie
at "infinite". Ashir's `metrics.json` remains the official baseline number.

## What the model says

Hazard ratio = how fast cases reach a judge's decision, relative to 26 Federal
Plaza, never detained, no attorney on record. Main rule:

| Input | Hazard ratio |
|---|---|
| Court: Broadway (NYB) | 3.39 |
| Court: Varick (NYV) | 3.19 |
| Court: Newark (NEW) | 0.50 |
| Custody: Released | 0.71 |
| Custody: Detained | 0.35 |
| Attorney on record | 0.45 |

- **Court:** Broadway is about 3.4x as fast as 26 Federal Plaza and Varick
  about 3.2x. Newark runs at about half the pace of 26 Federal Plaza.
- **Attorney on record:** about 0.45x, meaning slower. This is an association,
  not a cause. Cases with attorneys often pursue relief, which takes longer,
  and `has_attorney` is a snapshot, so longer cases have more time to get one.
- **Custody:** do not read this one as a finding. About 70% of detained cases
  end in a transfer to a court outside our scope. Here they count as censored,
  so detention looks "slower" when those cases are really decided elsewhere.

## Open questions for the team

1. Should F (failure to prosecute, 51,304 cases) count as decided? The table
   shows both versions, and the model beats the baseline either way.
2. Should transferred detained cases be handled differently, or should we just
   state this limit?
3. The proportional hazards assumption is not checked yet.
4. The attorney input is the snapshot flag. The filing-time version
   (`attorney_recorded_by_filing`) is true for only about 430 rows, so it
   cannot carry the model on its own.

Charts (`km_court.png`, `km_attorney.png`) are Kaplan-Meier curves, group-level
only. Groups under 50 proceedings are left out.
