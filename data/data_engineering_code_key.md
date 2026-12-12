# Data Engineering Pipeline & Code Key

**Team:** SQL Sorcerers
**Project:** Time in Limbo: What Predicts How Long Immigration Court Cases Take?
**Owner:** Axel Mizerovskiy (Data Engineering)

## Overview
This document outlines the data extraction pipeline used to generate our base analysis dataset (`nyc_rmv_2022_2026_wide.csv`). The pipeline queries the Executive Office for Immigration Review (EOIR) case database remotely via DuckDB without downloading the full 4.4+ GB archive locally, pulling only the records in our project's scope.

## Data Source
We query the **Community DuckDB build of EOIR** hosted on Hugging Face (`Nason/eoir-database`).
* **Connection Method:** DuckDB via Python using the `httpfs` extension (HTTP range requests over the remote `.duckdb` file).

## Pipeline Filters & Scope Bounds
1. **Case Type:** `p.CASE_TYPE = 'RMV'`
   * *Meaning:* Standard Removal Proceedings only.
2. **Timeframe:** `EXTRACT(YEAR FROM p.OSC_DATE) BETWEEN 2022 AND 2026`
   * *Meaning:* Filtered on the charging document filing date (Order to Show Cause date) to capture our defined start-date window (`2022-01-01` through `2026-12-11` in the current snapshot).
3. **Grain & Uniqueness Guarantee:**
   * **1 row = 1 `proceeding_id` (`IDNPROCEEDING`)**, yielding `823,230` unique proceedings across `776,172` unique cases (`case_id`).
   * Lookup tables (`lu_custody_status`, `lu_base_city`) and `eoir.representatives` (`SELECT DISTINCT IDNCASE`) are deduplicated in CTEs prior to `LEFT JOIN` to prevent many-to-one row multiplication. `pipeline.py` enforces `assert df["proceeding_id"].is_unique` before exporting.

### Jurisdiction Mapping (`nyc_rmv_2022_2026_wide.csv`)
Per the official EOIR Three-Letter Court Codes (Appendix N), New York City operates three separate immigration court locations in Manhattan, alongside Newark across the Hudson. Based on team v0 decisions, we use the `_wide` scope so that two of the three Manhattan courts (`NYB` and `NYV`) are not excluded:

* `NYC`: New York – Federal Plaza (26 Federal Plaza, Manhattan) — `352,900` rows
* `NEW`: Newark, NJ (970 Broad Street) — `261,787` rows
* `NYB`: New York – Broadway (290 Broadway, Manhattan) — `131,340` rows
* `NYV`: New York – Varick Street (201 Varick Street, Manhattan) — `77,203` rows

## Data Dictionary (Extracted Columns)
* `proceeding_id`: Unique EOIR tracking number for the specific proceeding (`proceedings.IDNPROCEEDING`). Primary key (`823,230` unique values).
* `case_id`: Unique EOIR tracking number for the individual case (`cases.IDNCASE`).
* `court_code`: 3-letter abbreviation for the base city court location (`BASE_CITY_CODE`).
* `custody_status`: Human-readable description of detention status joined from `lu_custody_status` (`Never Detained`, `Released`, `Detained`; `2` nulls).
* `filing_date`: Date the charging document was filed (`proceedings.OSC_DATE`).
* `completion_date`: Date the proceeding concluded (`proceedings.COMP_DATE`). `NULL` (`416,891` rows) indicates the proceeding is still pending.
* `nationality`: 2-letter respondent nationality code (`cases.NAT`, maps to `lu_nationality`; `15` nulls). *Per team ethics bounds, exclude from default predictive modeling inputs.*
* `language`: Language code spoken by the respondent (`cases.LANG`, maps to `lu_language`; `1` null). *Per team ethics bounds, exclude from default predictive modeling inputs.*
* `has_attorney`: Boolean (`True`/`False`) indicating whether at least one representation record (Form EOIR-28) exists for the `case_id` in `eoir.representatives` (`IDNCASE`-level join, as `eoir.representatives` does not include `IDNPROCEEDING`).
* `dec_code` records the judge's decision. In `lu_court_decision` for `strCaseType = 'RMV'` and `strDecType = 'C'`, `X` means removal, `U` means dismissal by the judge, `T` means termination and `R` means relief granted. A `T` in the separate `other_comp` field means a transfer.
* `dec_type`: Immigration Judge decision method/type code (`proceedings.DEC_TYPE`; `W` = Written, `O` = Oral; `1` upstream typo recorded as `'0'`).
* `other_comp`: Other completion code for non-merits completions such as transfers or change of venue (`proceedings.OTHER_COMP`; e.g., `C` = Change of Venue, `F` = Failure to Prosecute, `T` = Transfer).
* `absentia`: Indicator flag for whether the decision was issued *in absentia* (`proceedings.ABSENTIA`; `Y`, `N`, or `NULL`).

## Teammate Handoff Notes

### For Elhadji (Feature Engineering)
* **Deriving `event` and `duration_days`:**
  * `event = 0` (censored) when `completion_date IS NULL` (pending) **or** when `other_comp` indicates a Change of Venue / Transfer (confirm exact EOIR code key definitions for `C` and `T` in `other_comp`).
  * `event = 1` (decided) for all remaining completed proceedings.
* **Data Cleaning:** Handle the `27` upstream records where `completion_date < filing_date` (negative duration), `2` null `custody_status` rows, and `1` `'0'` entry in `dec_type`.
* **Ethics Bounds:** Keep `nationality` and `language` out of default survival model feature matrices per Phase 5 of the PRD.

### For Valentina (Data Science / Survival Analysis)
* **Censored Records:** Do not drop the `416,891` rows with `NULL` `completion_date` or the Change of Venue / Transfer completions; both must be treated as right-censored (`event = 0`) in the survival model.
