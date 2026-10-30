# Data Engineering Pipeline & Code Key

**Team:** SQL Sorcerers
**Project:** Time in Limbo: What Predicts How Long Immigration Court Cases Take?
**Owner:** Axel Mizerovskiy (Data Engineering)

## Overview
This document outlines the data extraction pipeline used to generate our base datasets. The pipeline queries the massive Executive Office for Immigration Review (EOIR) case database without downloading it locally, pulling only the records in our project's scope. 

We generated two versions of the dataset so the team can decide how broadly we want to define the "NYC area" before modeling.

## Data Source
We are querying the **Community DuckDB build of EOIR** hosted on Hugging Face (`Nason/eoir-database`). 
*   **Connection Method:** DuckDB via Python using the `httpfs` extension (allowing remote queries without loading all 4.7 GB into memory).

## Pipeline Filters & Scope Bounds
To meet our MVP requirements, the following filters were applied during the SQL extraction:

1. **Case Type:** `p.CASE_TYPE = 'RMV'` 
   * *Meaning:* We are only looking at standard Removal Proceedings.
2. **Timeframe:** `EXTRACT(YEAR FROM p.OSC_DATE) BETWEEN 2022 AND 2026`
   * *Meaning:* We filter based on the filing date (Order to Show Cause date) to capture our defined start-date window. 

### Jurisdiction Mapping (The Two Datasets)
Because almost all courts are generically named "IMMIGRATION COURT" in the database, we verified the 3-letter codes using the official EOIR ZIP-code-to-court mapping PDF. We produced two CSVs:

*   **`nyc_rmv_2022_2026_narrow.csv`**: Contains only the core urban courts.
    *   `NYC` (Covers Manhattan & Brooklyn ZIPs, e.g., 10014, 10007, 11201)
    *   `NEW` (Covers Newark, NJ ZIPs, e.g., 07102)
*   **`nyc_rmv_2022_2026_wide.csv`**: Contains the core courts plus the outer boroughs and suburbs.
    *   Includes `NYC` and `NEW`
    *   `NYB` (Covers the Bronx)
    *   `NYV` (Covers Fishers Island, Franklin Square, etc.)

## Data Dictionary (Extracted Columns)
*   `case_id`: The unique EOIR tracking number for the individual case (`IDNCASE`).
*   `proceeding_id`: The unique tracking number for the specific proceeding (`IDNPROCEEDING`).
*   `court_code`: The 3-letter abbreviation for the court location (`BASE_CITY_CODE`).
*   `custody_status`: The human-readable description of the immigrant's detention status, joined from the `lu_custody_status` table (`strDescription`).
*   `filing_date`: The date the charging document was filed, using the Order to Show Cause date (`OSC_DATE`).
*   `completion_date`: The date the proceeding concluded (`COMP_DATE`).

## Teammate Handoff Notes

### For Elhadji (Feature Engineering)
The resulting CSV files are ready for you. You and Valentina need to decide whether to use the `_narrow` or `_wide` dataset for the final model. Once decided, you can use it to define our specific cohorts, handle any missing attributes, and build the point-in-time features before passing it to modeling.

### For Valentina (Data Science / Survival Analysis)
**Important:** Cases that are still pending have a `NULL` value in the `completion_date` column. **Do not drop these rows.** As agreed in our project bounds, these must be treated as *censored* data in the survival analysis model.