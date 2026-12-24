"""Reproduce the context checks without access to the public database."""

import json
from pathlib import Path

import duckdb
from streamlit.testing.v1 import AppTest

from app import pages_impl
from evaluation.charts import context_bars
from evaluation.constants import DEFAULT_MIN_GROUP_SIZE
from evaluation.judicial_context import APPOINTMENTS, CONTEXT_PATH, build_context
from evaluation.judicial_decisions import SNAPSHOT


def test_context_distinguishes_assignments_requests_and_decision_dates():
    snapshot = {"cutoff": "2026-10-01", "courts": {
        "NYC": {"matched": {"decisions": 300}, "judges": [{"judge": "A"}, {"judge": "B"}]}
    }}
    with duckdb.connect() as con:
        con.execute("""
            CREATE SCHEMA eoir;
            CREATE TABLE analysis AS
            SELECT i AS proceeding_id, i+500 AS case_id, 'NYC' AS court_code,
                   DATE '2023-03-04' AS filing_date, DATE '2026-10-01' AS as_of,
                   CASE WHEN i <= 120 THEN DATE '2025-01-19'
                        WHEN i <= 300 THEN DATE '2025-01-20' END AS completion_date,
                   CASE WHEN i <= 100 THEN DATE '2025-01-19'
                        WHEN i <= 120 THEN DATE '2025-01-20' END AS first_attorney_date,
                   CASE WHEN i <= 90 THEN 'CHINA' ELSE 'PERU' END AS nationality,
                   CASE WHEN i <= 60 OR i BETWEEN 121 AND 190 THEN 'X'
                        WHEN i <= 300 THEN 'R' END AS dec_code,
                   CASE WHEN i <= 60 THEN 'Y' ELSE 'N' END AS absentia,
                   CASE WHEN i BETWEEN 241 AND 300 THEN 'B' ELSE 'A' END AS judge
            FROM range(1, 401) numbers(i);
            CREATE TABLE matched AS
            SELECT *, judge AS judge_code, completion_date AS decided FROM analysis WHERE dec_code IS NOT NULL;
            CREATE TABLE named_judges AS
            SELECT * FROM (VALUES ('A','A'), ('B','B'), ('C','C')) names(JUDGE_CODE, judge);
            CREATE TABLE eoir.proceedings AS
            SELECT proceeding_id AS IDNPROCEEDING, case_id AS IDNCASE, 'RMV' AS CASE_TYPE,
                   filing_date AS OSC_DATE, completion_date AS COMP_DATE, court_code AS BASE_CITY_CODE,
                   judge AS IJ_CODE, dec_code
            FROM analysis;
            CREATE TABLE eoir.schedule AS
            SELECT IDNPROCEEDING, IDNCASE, BASE_CITY_CODE, DATE '2023-04-01' AS INPUT_DATE, '0800' AS INPUT_TIME,
                   CASE WHEN IDNPROCEEDING<=70 THEN 'C' ELSE IJ_CODE END AS IJ_CODE,
                   CASE WHEN IDNPROCEEDING <= 280 THEN 'W' ELSE 'A' END AS ASSIGNMENT_PATH
            FROM eoir.proceedings WHERE IDNPROCEEDING<=350;
            INSERT INTO eoir.schedule SELECT * REPLACE ('A' AS ASSIGNMENT_PATH)
                FROM eoir.schedule WHERE IDNPROCEEDING=1;
            INSERT INTO eoir.schedule SELECT * REPLACE ('D' AS IJ_CODE)
                FROM eoir.schedule WHERE IDNPROCEEDING=2;
            INSERT INTO eoir.schedule SELECT * REPLACE ('0801' AS INPUT_TIME, 'A' AS ASSIGNMENT_PATH)
                FROM eoir.schedule;
            UPDATE eoir.schedule SET IJ_CODE='IAD' WHERE IDNPROCEEDING=3;
            INSERT INTO eoir.schedule VALUES (351,851,'NYC','2027-01-01','0800','A','W');
            CREATE TABLE eoir.applications AS
            SELECT i AS IDNPROCEEDING, i+500 AS IDNCASE, unnest(['ASYL','ASYL','ASYW']) AS APPL_CODE,
                   DATE '2025-01-19' AS APPL_RECD_DATE FROM range(1,61) numbers(i);
            INSERT INTO eoir.applications
            SELECT i, i+500, unnest(['42A','42B']), DATE '2024-01-01' FROM range(61,121) numbers(i);
            INSERT INTO eoir.applications
            SELECT i, i+500, 'ASYL', DATE '2025-01-21' FROM range(121,181) numbers(i);
            INSERT INTO eoir.applications VALUES (130,999,'ASYL','2024-03-01');
        """)
        court = build_context(con, snapshot)["courts"]["NYC"]
    assert court["assignment"] == {
        "total": 400, "counts": {"Random assignment recorded": 279,
        "Judge already assigned": 70, "Method unclear": 51},
        "linked": 277, "changed": 67,
    }
    assert court["overall"]["representation"] == {"Filing by decision date": 100, "No filing by then": 200}
    assert court["overall"]["nationality"] == {"China": 90, "Peru": 210}
    assert court["overall"]["requests"] == {"Asylum": 60, "Withholding of removal": 60,
        "Cancellation of removal": 60, "No request on file by then": 180}
    assert court["overall"]["absent_pct"] == 20
    assert court["judges"]["A"]["listed"] == 340
    assert court["judges"]["A"]["pending"] == 100
    assert court["judges"]["B"]["absent_pct"] is None
    assert court["terms"]["all"]["Trump"] == {"n": 180, "orders": 70, "judges": 2}
    assert court["terms"]["both"] == {
        "Biden": {"n": 120, "orders": 60, "judges": 1},
        "Trump": {"n": 120, "orders": 70, "judges": 1},
    }


def test_published_context_matches_the_decisions_and_hides_small_counts():
    baseline = json.loads(Path(SNAPSHOT).read_text(encoding="utf-8"))
    data = json.loads(CONTEXT_PATH.read_text(encoding="utf-8"))
    dates = json.loads(APPOINTMENTS.read_text(encoding="utf-8"))
    assert baseline["cutoff"] == data["cutoff"]
    assert baseline["courts"].keys() == data["courts"].keys()
    floor = DEFAULT_MIN_GROUP_SIZE
    for code, court in data["courts"].items():
        original = baseline["courts"][code]
        assert court["overall"]["n"] == original["matched"]["decisions"]
        assert sum(row["orders"] for row in court["terms"]["all"].values()) == original["matched"]["removal"]
        assert sum(court["assignment"]["counts"].values()) == court["assignment"]["total"]
        assert court["assignment"]["changed"] <= court["assignment"]["linked"] <= court["overall"]["n"]
        assert {name: p["n"] for name, p in court["judges"].items()} == {
            row["judge"]: row["decisions"] for row in original["judges"]
        }
        for judge, row in court["judges"].items():
            assert dates[judge]["start"] <= row["last_month"]
            assert dates[judge]["source"].startswith(("https://www.justice.gov/", "https://tracreports.org/"))
            assert set(row) <= {"n", "absent_pct", "listed", "pending", "last_month",
                                "nationality", "representation", "requests"}
            for field in ("listed", "pending"):
                if field in row:
                    assert row[field] >= floor
            for topic in ("representation", "requests", "nationality"):
                for n in row.get(topic, {}).values():
                    assert floor <= n <= row["n"]
                    assert n == row["n"] or row["n"] - n >= floor


def test_positive_small_shares_do_not_appear_as_zero():
    fig = context_bars("Assignment", {"First record": {"Already assigned": (0.0004, "144")}})
    assert fig.data[0].text[0] == "<0.1%"


def test_context_views_render_offline_and_preserve_the_court():
    app = AppTest.from_string("from app.pages_impl import page_judges\npage_judges()").run(timeout=30)
    app.selectbox[0].set_value("NEW").run(timeout=30)
    for view, options in [
        ("C", ["representation", "attendance", "nationality", "requests"]),
        ("A", []), ("P", ["All matched decisions", "Same judges in both periods"]),
        ("W", ["listed", "pending", "n"]), ("O", []),
    ]:
        app.get("button_group")[0].set_value([view]).run(timeout=30)
        assert not app.exception
        assert app.selectbox[0].value == "NEW"
        assert len(app.get("plotly_chart")) == 1
        for option in options:
            app.selectbox[1].set_value(option).run(timeout=30)
            assert not app.exception
            assert len(app.get("plotly_chart")) == 1
        if view == "P":
            assert any("same 11 judges" in p.value for p in app.caption)
            assert all("Recent Arrivals" not in p.value for p in app.markdown)


def test_clicking_the_open_view_again_keeps_it_open():
    app = AppTest.from_string("from app.pages_impl import page_judges\npage_judges()").run(timeout=30)
    for view, heading in [("W", "How do caseloads and experience compare?"), ("A", "Were cases assigned at random?")]:
        app.get("button_group")[0].set_value([view]).run(timeout=30)
        for _ in range(2):
            app.get("button_group")[0].set_value([]).run(timeout=30)
            assert not app.exception
            assert app.get("button_group")[0].value == view
            assert [h.value for h in app.subheader] == [heading]


def test_the_second_term_runs_through_the_data_cutoff(tmp_path, monkeypatch):
    for name in (Path(SNAPSHOT), CONTEXT_PATH):
        data = json.loads(name.read_text(encoding="utf-8")) | {"cutoff": "2027-03-15"}
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(pages_impl, "_repo_root", lambda: tmp_path)
    app = AppTest.from_string("from app.pages_impl import page_judges\npage_judges()").run(timeout=30)
    app.get("button_group")[0].set_value(["P"]).run(timeout=30)
    assert not app.exception
    assert any("January 20, 2025 through March 15, 2027." in p.value for p in app.caption)
