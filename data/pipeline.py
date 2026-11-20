import argparse
from pathlib import Path

import duckdb
import pandas as pd


def extract_and_verify(
    con: duckdb.DuckDBPyConnection, query: str, output_path: str
) -> pd.DataFrame:
    df = con.sql(query).df()
    if df["proceeding_id"].isna().any() or not df["proceeding_id"].is_unique:
        raise ValueError(
            f"Missing or duplicate proceeding_id values detected in {output_path}! "
            f"Total rows: {len(df)}, Unique proceedings: {df['proceeding_id'].nunique()}"
        )
    df.to_csv(output_path, index=False, mode="x")
    print(f"Saved {output_path} | Rows: {len(df):,} (proceeding_id verified unique)")
    return df


def build_wide_query(with_attorney_dates=False):
    # Deduplicate lookup tables and pre-aggregate representative IDs to prevent fan-out joins
    representatives = (
        "SELECT IDNCASE, MIN(E_28_DATE) AS first_attorney_date "
        "FROM eoir.representatives WHERE IDNCASE IS NOT NULL GROUP BY IDNCASE"
        if with_attorney_dates else
        "SELECT DISTINCT IDNCASE FROM eoir.representatives WHERE IDNCASE IS NOT NULL"
    )
    attorney_date_column = "r.first_attorney_date," if with_attorney_dates else ""
    return f"""
        WITH custody_lu AS (
            SELECT strCode, FIRST(strDescription) AS custody_status
            FROM eoir.lu_custody_status
            GROUP BY strCode
        ),
        city_lu AS (
            SELECT DISTINCT BASE_CITY_CODE
            FROM eoir.lu_base_city
        ),
        reps_distinct AS (
            {representatives}
        )
        SELECT 
            p.IDNPROCEEDING AS proceeding_id,
            c.IDNCASE AS case_id,
            loc.BASE_CITY_CODE AS court_code,
            cust.custody_status,
            p.OSC_DATE AS filing_date,
            p.COMP_DATE AS completion_date,
            c.NAT AS nationality,
            c.LANG AS language,
            (r.IDNCASE IS NOT NULL) AS has_attorney,
            {attorney_date_column}
            p.DEC_CODE AS dec_code,
            p.DEC_TYPE AS dec_type,
            p.OTHER_COMP AS other_comp,
            p.ABSENTIA AS absentia
        FROM eoir.cases c
        JOIN eoir.proceedings p ON c.IDNCASE = p.IDNCASE 
        LEFT JOIN city_lu loc ON p.BASE_CITY_CODE = loc.BASE_CITY_CODE
        LEFT JOIN custody_lu cust ON p.CUSTODY = cust.strCode
        LEFT JOIN reps_distinct r ON r.IDNCASE = c.IDNCASE
        WHERE 
            p.CASE_TYPE = 'RMV' 
            AND EXTRACT(YEAR FROM p.OSC_DATE) BETWEEN 2022 AND 2026
            AND loc.BASE_CITY_CODE IN ('NYC', 'NEW', 'NYB', 'NYV')
    """

def main():
    parser = argparse.ArgumentParser(description="Extract Axel's wide proceeding table locally.")
    parser.add_argument("--output", type=Path, default=Path("nyc_rmv_2022_2026_wide.csv"))
    parser.add_argument("--source", default="https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb")
    parser.add_argument("--with-attorney-dates", action="store_true",
                        help="Include earliest case-level E_28_DATE for timing review")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    with duckdb.connect() as con:
        if args.source.startswith(("https://", "http://")):
            con.sql("INSTALL httpfs; LOAD httpfs; SET http_timeout=30; SET http_retries=1;")
        con.sql("SET threads=4; SET memory_limit='1GB';")
        escaped_source = args.source.replace("'", "''")
        con.sql(f"ATTACH '{escaped_source}' AS eoir (READ_ONLY)")
        print("Extracting wide scope (All 3 NYC Manhattan courts + Newark)...", flush=True)
        extract_and_verify(con, build_wide_query(args.with_attorney_dates), str(args.output))


if __name__ == "__main__":
    main()
