"""Generate aggregate context for the Decisions by judge page, offline.

The same DuckDB connection must first run judicial_decisions.build_snapshot.
A single matched proceeding is the unit of analysis unless noted otherwise.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from evaluation.code_names import display_name
from evaluation.constants import DEFAULT_MIN_GROUP_SIZE as MINIMUM

CONTEXT_PATH = Path("app/data/judicial_context.json")
APPOINTMENTS = Path(__file__).with_name("judge_appointments.json")
CHANGEOVER = "2025-01-20"

# lu_application groups. A proceeding may contain several distinct requests.
REQUESTS = {
    "ASYL": "Asylum",
    "ASYW": "Withholding of removal",
    "WCAT": "Protection under the Convention Against Torture",
    "VD": "Voluntary departure",
    "42A": "Cancellation of removal",
    "42B": "Cancellation of removal",
    "245": "Adjustment of status",
}


def _large_split(n: int, total: int) -> bool:
    return n >= MINIMUM and (total == n or total - n >= MINIMUM)


def _assignments(con):
    """First creation timestamp, including open cases and future hearing dates.

    Do not treat later rescheduling as the initial assignment. A tie must agree
    on path for the method comparison and also on judge for the handoff check.
    """
    rows = con.execute("""
        WITH first_entries AS (
            SELECT d.proceeding_id, s.IJ_CODE, s.ASSIGNMENT_PATH,
                   s.IDNCASE = d.case_id AND s.BASE_CITY_CODE = d.court_code AS agrees
            FROM study d JOIN eoir.schedule s ON d.proceeding_id = s.IDNPROCEEDING
            WHERE s.INPUT_DATE::DATE <= d.as_of
              AND (d.completion_date IS NULL OR s.INPUT_DATE::DATE <= d.completion_date)
            QUALIFY dense_rank() OVER (PARTITION BY d.proceeding_id
                      ORDER BY s.INPUT_DATE, s.INPUT_TIME) = 1
        ), first_record AS (
            SELECT proceeding_id,
                   CASE WHEN count(DISTINCT coalesce(ASSIGNMENT_PATH, '?')) = 1
                        THEN min(ASSIGNMENT_PATH) END AS method,
                   CASE WHEN count(DISTINCT IJ_CODE) = 1 AND count(IJ_CODE) = count(*)
                        THEN min(nullif(trim(IJ_CODE), '')) END AS first_judge
            FROM first_entries GROUP BY proceeding_id
            HAVING count(*) FILTER (WHERE agrees) = count(*)
        )
        SELECT d.court_code, count(*),
               count(*) FILTER (WHERE method = 'W'),
               count(*) FILTER (WHERE method = 'A'),
               count(*) FILTER (WHERE method = 'W' AND f.judge IS NOT NULL AND m.judge IS NOT NULL),
               count(*) FILTER (WHERE method = 'W' AND lower(f.judge) <> lower(m.judge))
        FROM study d LEFT JOIN first_record USING (proceeding_id)
        LEFT JOIN matched m USING (proceeding_id)
        LEFT JOIN named_judges f ON first_judge = f.JUDGE_CODE
        GROUP BY d.court_code
    """).fetchall()
    result = {}
    for code, total, random, assigned, linked, changed in rows:
        if total < MINIMUM:
            continue
        counts = {"Random assignment recorded": random, "Judge already assigned": assigned,
                  "Method unclear": total - random - assigned}
        block = {"total": total, "counts": _partition(counts, total)}
        if _large_split(changed, linked):
            block.update(linked=linked, changed=changed)
        result[code] = block
    return result


def _partition(counts: dict, total: int) -> dict:
    """Hide small cells and prevent a small remainder being known by subtraction."""
    shown = {k: n for k, n in counts.items() if n >= MINIMUM}
    if shown and 0 < total - sum(shown.values()) < MINIMUM:
        del shown[min(shown, key=shown.get)]
    return shown


def _workload(con):
    """Count all valid study filings under the recorded assignment, once per ID."""
    return {(code, judge_code): (n, pending) for code, judge_code, n, pending in con.execute("""
        WITH listed AS (
            SELECT s.court_code, s.proceeding_id, p.IJ_CODE,
                   s.completion_date IS NULL OR s.completion_date > s.as_of AS pending
            FROM study s JOIN eoir.proceedings p
              ON p.IDNPROCEEDING = s.proceeding_id AND p.IDNCASE = s.case_id
             AND p.CASE_TYPE = 'RMV' AND p.BASE_CITY_CODE = s.court_code
             AND p.OSC_DATE::DATE = s.filing_date
             AND p.COMP_DATE::DATE IS NOT DISTINCT FROM s.completion_date
             AND p.DEC_CODE IS NOT DISTINCT FROM s.dec_code
            QUALIFY count(*) OVER (PARTITION BY s.proceeding_id) = 1
        )
        SELECT court_code, IJ_CODE, count(*), count(*) FILTER (WHERE pending)
        FROM listed GROUP BY court_code, IJ_CODE
    """).fetchall()}


def _case_groups(con):
    # A first EOIR-28 is a dated, case-level filing. It need not be from this
    # proceeding and does not guarantee active representation at a hearing.
    con.execute("""
        CREATE TEMP TABLE context_cases AS
        SELECT m.*, coalesce(a.first_attorney_date::DATE <= m.decided, false) AS represented,
               nullif(trim(a.nationality), '') AS nation, m.dec_code = 'X' AS removal
        FROM matched m JOIN analysis a USING (proceeding_id, case_id, court_code)
    """)
    con.execute("""
        CREATE TEMP TABLE requests AS
        SELECT DISTINCT m.proceeding_id, coalesce(r.label, 'Other requests') AS kind
        FROM context_cases m JOIN eoir.applications a
          ON m.proceeding_id = a.IDNPROCEEDING AND m.case_id = a.IDNCASE
        LEFT JOIN (SELECT unnest(?) AS code, unnest(?) AS label) r ON a.APPL_CODE = r.code
        WHERE a.APPL_RECD_DATE::DATE <= m.decided AND nullif(trim(a.APPL_CODE), '') IS NOT NULL
    """, [list(REQUESTS), list(REQUESTS.values())])
    return con.execute("""
        WITH topics AS (
            SELECT court_code, judge, removal, 'representation' AS topic,
                   CASE WHEN represented THEN 'Filing by decision date' ELSE 'No filing by then' END AS category
            FROM context_cases
            UNION ALL
            SELECT court_code, judge, removal, 'nationality', nation FROM context_cases WHERE nation IS NOT NULL
            UNION ALL
            SELECT m.court_code, m.judge, m.removal, 'requests', coalesce(r.kind, 'No request on file by then')
            FROM context_cases m LEFT JOIN requests r USING (proceeding_id)
        )
        SELECT court_code, judge, topic, category, count(*), count(*) FILTER (WHERE removal)
        FROM topics GROUP BY GROUPING SETS ((court_code, judge, topic, category), (court_code, topic, category))
        ORDER BY court_code, judge, topic, 5 DESC, category
    """).fetchall()


def _terms(con):
    """Use decision dates and compare the same set of judges where possible."""
    rows = con.execute("""
        WITH periods AS (
            SELECT court_code, judge, CASE WHEN decided < ?::DATE THEN 'Biden' ELSE 'Trump' END AS term,
                   count(*) AS n, count(*) FILTER (WHERE removal) AS orders
            FROM context_cases GROUP BY court_code, judge, term
        ), repeated AS (
            SELECT court_code, judge FROM periods GROUP BY court_code, judge
            HAVING count(*) = 2 AND min(n) >= ?
        )
        SELECT p.court_code, p.term, sum(n), sum(orders), count(*),
               sum(n) FILTER (WHERE r.judge IS NOT NULL),
               sum(orders) FILTER (WHERE r.judge IS NOT NULL), count(r.judge)
        FROM periods p LEFT JOIN repeated r USING (court_code, judge)
        GROUP BY p.court_code, p.term ORDER BY p.term
    """, [CHANGEOVER, MINIMUM]).fetchall()
    terms = defaultdict(dict)
    for code, term, n, orders, judges, paired, paired_orders, paired_judges in rows:
        for group, size, x, count in (("all", n, orders, judges), ("both", paired, paired_orders, paired_judges)):
            if size and _large_split(x, size):
                terms[code].setdefault(group, {})[term] = {"n": size, "orders": x, "judges": count}
    return terms


def _attendance(total: int, absent: int, known: int) -> int | None:
    # Published order counts already split out removals in absence. Avoid
    # exposing the exact, often tiny, number of other decisions in absence.
    if known == total and min(absent, total - absent) >= MINIMUM:
        return round(100 * absent / total)
    return None


def build_context(con, snapshot: dict) -> dict:
    """Produce only court summaries and breakdowns for already published judges."""
    con.execute("""
        CREATE TEMP TABLE study AS
        SELECT proceeding_id, case_id, court_code, dec_code, filing_date::DATE AS filing_date,
               completion_date::DATE AS completion_date, as_of::DATE AS as_of
        FROM analysis WHERE filing_date::DATE <= as_of::DATE
          AND (completion_date IS NULL OR completion_date::DATE >= filing_date::DATE)
    """)
    assignments = _assignments(con)
    workload = _workload(con)
    groups = _case_groups(con)
    terms = _terms(con)
    profiles = con.execute("""
        SELECT court_code, judge, min(judge_code), count(*),
               count(*) FILTER (WHERE absentia='Y'), count(*) FILTER (WHERE absentia IN ('Y','N')),
               min(decided), max(decided)
        FROM context_cases GROUP BY GROUPING SETS ((court_code, judge), (court_code))
        ORDER BY court_code, judge
    """).fetchall()
    appointments = json.loads(APPOINTMENTS.read_text(encoding="utf-8"))
    allowed = {(code, j["judge"]) for code, court in snapshot["courts"].items() for j in court["judges"]}
    courts = {code: {"assignment": assignments[code], "terms": terms[code], "judges": {}}
              for code in snapshot["courts"]}
    for code, judge, judge_code, n, absent, known, first, last in profiles:
        if code not in courts or (judge and (code, judge) not in allowed):
            continue
        profile = {"n": n, "absent_pct": _attendance(n, absent, known)}
        if judge is None:
            courts[code]["overall"] = profile
            if n != snapshot["courts"][code]["matched"]["decisions"]:
                raise ValueError("Context must use the same matched decisions as the main chart.")
            continue
        total, pending = workload.get((code, judge_code), (0, 0))
        if total >= n and (total == n or total - n >= MINIMUM):
            profile["listed"] = total
            if _large_split(pending, total) and (total - pending == n or total - pending - n >= MINIMUM):
                profile["pending"] = pending
        appointment = appointments.get(judge)
        if appointment and first.strftime("%Y-%m") >= appointment["start"]:
            profile["last_month"] = last.strftime("%Y-%m")
        courts[code]["judges"][judge] = profile

    by_topic = defaultdict(dict)
    for code, judge, topic, label, n, x in groups:
        if code not in courts or (judge and (code, judge) not in allowed):
            continue
        label = display_name(label) if topic == "nationality" else label
        by_topic[code, judge, topic][label] = (n, x)
    for (code, judge, topic), counts in by_topic.items():
        profile = courts[code]["judges"][judge] if judge else courts[code]["overall"]
        total = profile["n"]
        if topic == "requests":
            # Types overlap, so protect each type and its complement separately.
            visible = {k: n for k, (n, _) in counts.items() if _large_split(n, total)}
        else:
            visible = _partition({k: n for k, (n, _) in counts.items()}, total)
        if topic == "nationality":
            top = list(by_topic[code, None, topic])[:8]
            visible = {k: visible[k] for k in top if k in visible}
        profile[topic] = visible
        if judge is None:
            profile.setdefault("orders", {})[topic] = {
                k: counts[k][1] for k, n in visible.items() if _large_split(counts[k][1], n)
            }
    return {"cutoff": snapshot["cutoff"], "minimum": MINIMUM, "courts": courts}
