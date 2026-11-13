import duckdb
import pandas as pd


def extract_and_verify(
    con: duckdb.DuckDBPyConnection, query: str, output_path: str
) -> pd.DataFrame:
    df = con.sql(query).df()
    assert df["proceeding_id"].is_unique, (
        f"Duplicate proceeding_id values detected in {output_path}! "
        f"Total rows: {len(df)}, Unique proceedings: {df['proceeding_id'].nunique()}"
    )
    df.to_csv(output_path, index=False)
    print(f"Saved {output_path} | Rows: {len(df):,} (proceeding_id verified unique)")
    return df


def main():
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql("""
        ATTACH 'https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb' 
        AS eoir (READ_ONLY)
    """)

    # Deduplicate lookup tables and pre-aggregate representative IDs to prevent fan-out joins
    wide_query = """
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
            SELECT DISTINCT IDNCASE
            FROM eoir.representatives
            WHERE IDNCASE IS NOT NULL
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

    print("Extracting wide scope (All 3 NYC Manhattan courts + Newark)...")
    extract_and_verify(
        con,
        wide_query,
        "nyc_rmv_2022_2026_wide.csv",
    )


if __name__ == "__main__":
    main()
