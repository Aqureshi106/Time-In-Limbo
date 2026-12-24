"""Build the public Decisions by judge totals from the same proceedings as the dashboard.

Only a judge on both the proceeding and its completion hearing (EOIR code 8B)
can appear. Neither table supplies a signed order. Case keys stay in DuckDB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from evaluation.constants import ANALYSIS_CSV, COURT_LABELS, DEFAULT_MIN_GROUP_SIZE
from evaluation.judicial_context import CONTEXT_PATH, build_context

if TYPE_CHECKING:
    import duckdb

DEFAULT_SOURCE = "https://huggingface.co/datasets/Nason/eoir-database/resolve/main/eoir.duckdb"
SNAPSHOT = Path("app/data/judicial_decisions.json")
OUTCOMES = {
    "removal": "Removal orders",
    "absent": "Removal orders when the person was absent",
    "relief": "Grants of relief from removal",
    "dismissed": "Dismissals by the judge",
    "terminated": "Proceedings terminated",
    "decisions": "All matched decisions",
}


def publish_counts(row: dict) -> dict | None:
    """Withhold small cells before export, including counts recoverable by subtraction."""
    floor = DEFAULT_MIN_GROUP_SIZE
    total = row["decisions"]
    if total < floor:
        return None
    # These are disjoint. Other decision codes stay in the denominator.
    primary = ("removal", "relief", "dismissed", "terminated")
    visible = {k: row[k] for k in primary if row[k] >= floor}
    remainder = total - sum(visible.values())
    if 0 < remainder < floor:
        del visible[min(visible, key=visible.get)]
    # Absence is a subset of removal. Protect both sides of that split.
    absent = row["absent"]
    if ("removal" in visible and absent >= floor
            and (absent == row["removal"] or row["removal"] - absent >= floor)):
        visible["absent"] = absent
    return {"judge": row["judge"], "decisions": total, **visible}


def prepare_decisions(con: duckdb.DuckDBPyConnection, csv: Path) -> tuple[str, str]:
    """Select one decision per eligible removal proceeding within the extract's dates."""
    con.read_csv(str(csv)).create_view("analysis")
    start, cutoff, versions, rows, unique = con.execute("""
        SELECT min(filing_date::DATE), min(as_of::DATE), count(DISTINCT as_of),
               count(*), count(DISTINCT proceeding_id)
        FROM analysis
    """).fetchone()
    if rows != unique or versions != 1 or start is None:
        raise ValueError("Expected unique proceeding IDs and a single analysis cutoff.")
    con.execute("""
        CREATE TEMP TABLE decisions AS
        SELECT proceeding_id, case_id, court_code, filing_date::DATE AS filed,
               completion_date::DATE AS decided, dec_code, absentia
        FROM analysis
        WHERE court_code IN (SELECT unnest(?))
          AND nullif(trim(dec_code), '') IS NOT NULL
          AND nullif(trim(other_comp), '') IS NULL
          AND completion_date::DATE BETWEEN filing_date::DATE AND as_of::DATE
    """, [list(COURT_LABELS)])
    return start.isoformat(), cutoff.isoformat()


def match_judges(con: duckdb.DuckDBPyConnection) -> None:
    """Reject conflicting assignments, including other judges on the same date."""
    con.execute("""
        CREATE TEMP TABLE assignments AS
        SELECT d.proceeding_id, min(p.IJ_CODE) AS judge_code
        FROM decisions d JOIN eoir.proceedings p
          ON p.IDNPROCEEDING = d.proceeding_id AND p.IDNCASE = d.case_id
         AND p.BASE_CITY_CODE = d.court_code AND p.CASE_TYPE = 'RMV'
         AND p.OSC_DATE::DATE = d.filed AND p.COMP_DATE::DATE = d.decided
         AND p.DEC_CODE = d.dec_code AND p.ABSENTIA IS NOT DISTINCT FROM d.absentia
        GROUP BY d.proceeding_id
        HAVING count(*) = 1 AND min(nullif(trim(p.IJ_CODE), '')) IS NOT NULL
    """)
    con.execute("""
        CREATE TEMP TABLE hearings AS
        SELECT d.proceeding_id, min(s.IJ_CODE) AS judge_code
        FROM decisions d JOIN eoir.schedule s
          ON s.IDNPROCEEDING = d.proceeding_id AND s.ADJ_DATE::DATE = d.decided
        GROUP BY d.proceeding_id
        HAVING count(*) FILTER (WHERE s.ADJ_RSN = '8B') = 1
           AND count(DISTINCT s.IJ_CODE) = 1 AND count(s.IJ_CODE) = count(*)
           AND count(*) FILTER (WHERE s.BASE_CITY_CODE = d.court_code
                                 AND s.IDNCASE = d.case_id) = count(*)
    """)
    con.execute("""
        CREATE TEMP TABLE named_judges AS
        SELECT * FROM (
            SELECT JUDGE_CODE, min(trim(JUDGE_NAME)) AS judge
            FROM eoir.lu_judge
            GROUP BY JUDGE_CODE
            HAVING count(DISTINCT lower(trim(JUDGE_NAME))) = 1
        )
        WHERE regexp_matches(judge, '^[^,<>]+, +[^,<>]+')
          AND NOT regexp_matches(lower(judge), 'training|visiting judge|docket|calendar|unknown|test judge')
    """)
    con.execute("""
        CREATE TEMP TABLE matched AS
        WITH candidates AS (
            SELECT d.*, a.judge_code, n.judge
            FROM decisions d
            JOIN assignments a USING (proceeding_id)
            JOIN hearings h USING (proceeding_id, judge_code)
            JOIN named_judges n ON n.JUDGE_CODE = a.judge_code
        )
        SELECT * FROM candidates
        QUALIFY count(DISTINCT judge_code) OVER (PARTITION BY court_code, lower(judge)) = 1
    """)


def build_snapshot(con: duckdb.DuckDBPyConnection, csv: Path) -> dict:
    start, cutoff = prepare_decisions(con, csv)
    match_judges(con)
    # Count the same categories for matched judges and the unnamed remainder.
    counts = con.execute("""
        SELECT d.court_code, m.judge, count(*) AS decisions,
               count(*) FILTER (WHERE d.dec_code = 'X') AS removal,
               count(*) FILTER (WHERE d.dec_code = 'X' AND d.absentia = 'Y') AS absent,
               count(*) FILTER (WHERE d.dec_code = 'R') AS relief,
               count(*) FILTER (WHERE d.dec_code = 'U') AS dismissed,
               count(*) FILTER (WHERE d.dec_code = 'T') AS terminated
        FROM decisions d LEFT JOIN matched m USING (court_code, proceeding_id)
        GROUP BY d.court_code, m.judge ORDER BY d.court_code, m.judge
    """)
    fields = [col[0] for col in counts.description]
    courts = {}
    for values in counts.fetchall():
        row = dict(zip(fields, values))
        court = courts.setdefault(row["court_code"], {"eligible": {}, "matched": {}, "judges": []})
        for metric in OUTCOMES:
            for group in ("eligible", "matched") if row["judge"] else ("eligible",):
                court[group][metric] = court[group].get(metric, 0) + row[metric]
        if row["judge"]:
            public = publish_counts(row)
            if public is not None:
                court["judges"].append(public)
    for court in courts.values():
        for group in ("eligible", "matched"):
            court[group] = {k: n for k, n in court[group].items() if n >= DEFAULT_MIN_GROUP_SIZE}
    courts = {code: court for code, court in courts.items() if court["judges"]}
    return {"start": start, "cutoff": cutoff, "minimum": DEFAULT_MIN_GROUP_SIZE, "courts": courts}


def main() -> None:
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(ANALYSIS_CSV))
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="EOIR DuckDB file or URL")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    parser.add_argument("--context-output", type=Path, help="Also export the context views for these same decisions")
    args = parser.parse_args()
    context_path = args.context_output or (CONTEXT_PATH if args.output == SNAPSHOT else None)
    if context_path and context_path.resolve() == args.output.resolve():
        parser.error("Use different output files for decisions and context.")
    with duckdb.connect() as con:
        con.execute("SET threads=4; SET memory_limit='1GB'")
        if args.source.startswith(("https://", "http://")):
            con.execute("INSTALL httpfs; LOAD httpfs; SET http_timeout=180; SET http_retries=4")
        source = args.source.replace("'", "''")
        con.execute(f"ATTACH '{source}' AS eoir (READ_ONLY)")
        result = build_snapshot(con, args.csv)
        if context_path:
            context = build_context(con, result)
    if any(not result["courts"].get(code, {}).get("judges") for code in COURT_LABELS):
        raise ValueError("No publishable judge totals for at least one court. Check both source versions.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if context_path:
        context_path.parent.mkdir(exist_ok=True, parents=True)
        context_path.write_text(json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for code, court in result["courts"].items():
        print(f"{code}  {court['matched']['decisions']:,} of {court['eligible']['decisions']:,} decisions matched")


if __name__ == "__main__":
    main()
