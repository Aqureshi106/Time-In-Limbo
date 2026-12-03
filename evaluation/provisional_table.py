"""Write the wide analysis table the cohort builder reads.

The cohort builder does not decide the event rule. This file applies the v0
rule from the team note, using the May 2019 EOIR code key for removal
proceedings, until the posted OTHER_COMP/DEC_CODE list replaces it.

- No completion date: censored. The case is still pending.
- OTHER_COMP C (Change of Venue) or T (Transfer): censored. The case moved courts.
- Any other completion: decided.

One output row is one proceeding. Each row also carries `as_of` and
`event_rule_version`, the same provenance columns `data.prepare_features`
writes, so the evaluator reads the cutoff from the table instead of guessing it.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from evaluation.constants import ANALYSIS_CSV

WIDE_COURTS = ("NYC", "NEW", "NYB", "NYV")
# RMV other-completion codes whose code-key description is a court move.
TRANSFER_OTHER_COMP = ("C", "T")
# Same label `data.prepare_features --provisional` gives this rule.
EVENT_RULE_VERSION = "provisional-C-T-v0"
SOURCE = "https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb"


def _as_day(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(None)
    return stamp.normalize()


def _day_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series)
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed.dt.normalize()


def assign_event(frame: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Fill event and duration_days. Does not drop rows."""

    out = frame.copy()
    as_of_day = _as_day(as_of)
    filing = _day_series(out["filing_date"])
    completion = _day_series(out["completion_date"])
    other = out["other_comp"].fillna("").astype(str).str.strip().str.upper()
    moved = other.isin(TRANSFER_OTHER_COMP)
    still_open = completion.isna() | (completion > as_of_day)
    out["event"] = (~still_open & ~moved).astype(int)
    end = completion.where(~still_open, as_of_day)
    out["duration_days"] = (end - filing).dt.days
    out["as_of"] = as_of_day.date().isoformat()
    out["event_rule_version"] = EVENT_RULE_VERSION
    return out


def fetch_wide_proceedings(source: str = SOURCE) -> pd.DataFrame:
    courts = ", ".join(f"'{code}'" for code in WIDE_COURTS)
    escaped_source = source.replace("'", "''")
    with duckdb.connect() as con:
        if source.startswith(("http://", "https://", "s3://")):
            con.sql(
                """
                INSTALL httpfs;
                LOAD httpfs;
                SET enable_http_metadata_cache = true;
                SET http_timeout = 120;
                SET http_retries = 5;
                SET http_retry_wait_ms = 500;
                """
            )
        con.sql(f"ATTACH '{escaped_source}' AS eoir (READ_ONLY)")
        frame = con.sql(
            f"""
            WITH filtered AS MATERIALIZED (
                SELECT
                    p.IDNPROCEEDING AS proceeding_id,
                    p.IDNCASE AS case_id,
                    p.BASE_CITY_CODE AS court_code,
                    p.CUSTODY AS custody_code,
                    p.OSC_DATE AS filing_date,
                    p.COMP_DATE AS completion_date,
                    p.NAT AS nat_code,
                    p.LANG AS lang_code,
                    p.DEC_CODE AS dec_code,
                    p.OTHER_COMP AS other_comp,
                    p.ABSENTIA AS absentia
                FROM eoir.proceedings p
                WHERE p.CASE_TYPE = 'RMV'
                  AND p.OSC_DATE >= DATE '2022-01-01'
                  AND p.OSC_DATE <= DATE '2026-12-31'
                  AND p.BASE_CITY_CODE IN ({courts})
            ),
            custody AS (
                SELECT strCode, ANY_VALUE(strDescription) AS custody_status
                FROM eoir.lu_custody_status
                GROUP BY 1
            ),
            nationality AS (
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
                SELECT r.IDNCASE, TRUE AS has_attorney,
                       MIN(r.E_28_DATE) AS first_attorney_date
                FROM eoir.representatives r
                SEMI JOIN filtered f ON r.IDNCASE = f.case_id
                WHERE r.E_28_DATE IS NOT NULL
                GROUP BY 1
            )
            SELECT
                f.proceeding_id,
                f.case_id,
                f.court_code,
                cust.custody_status,
                f.filing_date,
                f.completion_date,
                nat.nationality,
                lang.language,
                COALESCE(attorney.has_attorney, FALSE) AS has_attorney,
                attorney.first_attorney_date,
                f.dec_code,
                f.other_comp,
                f.absentia
            FROM filtered f
            LEFT JOIN custody cust ON f.custody_code = cust.strCode
            LEFT JOIN nationality nat ON f.nat_code = nat.NAT_CODE
            LEFT JOIN language lang ON f.lang_code = lang.strCode
            LEFT JOIN attorney ON f.case_id = attorney.IDNCASE
            """
        ).df()
    return frame


def build_analysis_table(destination: Path | None = None, source: str = SOURCE) -> Path:
    raw = fetch_wide_proceedings(source=source)
    filing = _day_series(raw["filing_date"])
    completion = _day_series(raw["completion_date"])
    valid_completion = completion.loc[completion.notna() & (filing.isna() | (completion >= filing))]
    as_of = valid_completion.max() if not valid_completion.empty else filing.max()
    table = assign_event(raw, as_of)
    path = Path(destination or ANALYSIS_CSV)
    table.to_csv(path, index=False)
    decided = int(table["event"].sum())
    moved = int(
        (
            completion.notna()
            & (completion <= _as_day(as_of))
            & table["other_comp"].fillna("").astype(str).str.strip().str.upper().isin(TRANSFER_OTHER_COMP)
        ).sum()
    )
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
