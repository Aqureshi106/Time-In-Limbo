import duckdb
import pandas as pd


def main():
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql("""
        ATTACH 'https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb' 
        AS eoir (READ_ONLY)
    """)

    base_query = """
        SELECT 
            c.IDNCASE AS case_id,
            p.IDNPROCEEDING AS proceeding_id,
            loc.BASE_CITY_CODE AS court_code,
            cust.strDescription AS custody_status,
            p.OSC_DATE AS filing_date,
            p.COMP_DATE AS completion_date
        FROM eoir.cases c
        JOIN eoir.proceedings p ON c.IDNCASE = p.IDNCASE 
        LEFT JOIN eoir.lu_base_city loc ON p.BASE_CITY_CODE = loc.BASE_CITY_CODE
        LEFT JOIN eoir.lu_custody_status cust ON p.CUSTODY = cust.strCode
        WHERE 
            p.CASE_TYPE = 'RMV' 
            AND EXTRACT(YEAR FROM p.OSC_DATE) BETWEEN 2022 AND 2026
    """

    print("Extracting narrow scope (Manhattan/Brooklyn/Newark)...")
    df_narrow = con.sql(base_query + " AND loc.BASE_CITY_CODE IN ('NYC', 'NEW')").df()
    df_narrow.to_csv("nyc_rmv_2022_2026_narrow.csv", index=False)
    print(f"Narrow extraction complete! Rows: {len(df_narrow)}")

    print("\nExtracting wide scope (including Bronx/suburbs)...")
    df_wide = con.sql(
        base_query + " AND loc.BASE_CITY_CODE IN ('NYC', 'NEW', 'NYB', 'NYV')"
    ).df()
    df_wide.to_csv("nyc_rmv_2022_2026_wide.csv", index=False)
    print(f"Wide extraction complete! Rows: {len(df_wide)}")


if __name__ == "__main__":
    main()
