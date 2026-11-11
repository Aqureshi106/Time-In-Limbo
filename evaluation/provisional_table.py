"""Write the wide analysis table the cohort builder reads.

The cohort builder does not decide the event rule. This file applies the v0
rule from the team note, using the May 2019 EOIR code key for removal
proceedings, until the posted OTHER_COMP/DEC_CODE list replaces it.

- No completion date: censored. The case is still pending.
- OTHER_COMP C (Change of Venue) or T (Transfer): censored. The case moved courts.
- Any other completion: decided.

One output row is one proceeding.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from evaluation.constants import ANALYSIS_CSV

WIDE_COURTS = ("NYC", "NEW", "NYB", "NYV")
# RMV other-completion codes whose code-key description is a court move.
TRANSFER_OTHER_COMP = ("C", "T")
SOURCE = "https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb"


def assign_event(frame: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Fill event and duration_days. Does not drop rows."""

    out = frame.copy()
    filing = pd.to_datetime(out["filing_date"])
    completion = pd.to_datetime(out["completion_date"])
    other = out["other_comp"].fillna("").astype(str).str.strip().str.upper()
    moved = other.isin(TRANSFER_OTHER_COMP)
    pending = completion.isna()
    out["event"] = (~pending & ~moved).astype(int)
    end = completion.where(~pending, as_of)
    out["duration_days"] = (end - filing).dt.days
    return out


def fetch_wide_proceedings() -> pd.DataFrame:
    courts = ", ".join(f"'{code}'" for code in WIDE_COURTS)
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql(f"ATTACH '{SOURCE}' AS eoir (READ_ONLY)")
    frame = con.sql(
        f"""
        WITH nationality AS (
            SELECT NAT_CODE, ANY_VALUE(NAT_NAME) AS nationality
            FROM eoir.lu_nationality
            GROUP BY 1
        ),
        language AS (
            SELECT strCode, ANY_VALUE(strDescription) AS language
            FROM eoir.lu_language
            GROUP BY 1
        ),
        attorney AS (
            SELECT IDNCASE, TRUE AS has_attorney
            FROM eoir.representatives
            WHERE E_28_DATE IS NOT NULL
            GROUP BY 1
        )
        SELECT
            p.IDNPROCEEDING AS proceeding_id,
            p.IDNCASE AS case_id,
            p.BASE_CITY_CODE AS court_code,
            cust.strDescription AS custody_status,
            p.OSC_DATE AS filing_date,
            p.COMP_DATE AS completion_date,
            nat.nationality AS nationality,
            lang.language AS language,
            COALESCE(attorney.has_attorney, FALSE) AS has_attorney,
            p.DEC_CODE AS dec_code,
            p.OTHER_COMP AS other_comp,
            p.ABSENTIA AS absentia
        FROM eoir.proceedings p
        LEFT JOIN eoir.lu_custody_status cust ON p.CUSTODY = cust.strCode
        LEFT JOIN nationality nat ON p.NAT = nat.NAT_CODE
        LEFT JOIN language lang ON p.LANG = lang.strCode
        LEFT JOIN attorney ON p.IDNCASE = attorney.IDNCASE
        WHERE p.CASE_TYPE = 'RMV'
          AND EXTRACT(YEAR FROM p.OSC_DATE) BETWEEN 2022 AND 2026
          AND p.BASE_CITY_CODE IN ({courts})
        """
    ).df()
    con.close()
    return frame


def build_analysis_table(destination: Path | None = None) -> Path:
    raw = fetch_wide_proceedings()
    completion = pd.to_datetime(raw["completion_date"])
    as_of = completion.max()
    table = assign_event(raw, as_of)
    path = Path(destination or ANALYSIS_CSV)
    table.to_csv(path, index=False)
    decided = int(table["event"].sum())
    moved = int(table["other_comp"].fillna("").astype(str).str.upper().isin(TRANSFER_OTHER_COMP).sum())
    print(f"Analysis date: {pd.Timestamp(as_of).date()}")
    print(f"Proceedings: {len(table):,}")
    print(f"Decided: {decided:,}")
    print(f"Change of venue or transfer (OTHER_COMP C or T): {moved:,}")
    print(f"Wrote {path}")
    return path


def main() -> None:
    build_analysis_table()


if __name__ == "__main__":
    main()
