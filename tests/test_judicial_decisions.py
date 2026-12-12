"""Test the public judge totals without downloading EOIR data."""

import json
from pathlib import Path

import duckdb
import pandas as pd
from streamlit.testing.v1 import AppTest

from evaluation.constants import COURT_LABELS, DEFAULT_MIN_GROUP_SIZE
from evaluation.judicial_decisions import OUTCOMES, SNAPSHOT, build_snapshot, publish_counts


def test_match_requires_one_unambiguous_completion_hearing(tmp_path):
    def local(pid, code="X", other=None, closed="2025-02-01"):
        return dict(proceeding_id=pid, case_id=pid+1000, court_code="NYC", dec_code=code, other_comp=other,
                    absentia="Y" if pid <= 55 else "N", filing_date="2023-02-01",
                    completion_date=closed, as_of="2026-01-01")

    # 120 orders, 60 grants, 60 dismissals, 60 terminations, 50 other decisions.
    rows = [local(i, code) for i, code in enumerate("X"*120 + "R"*60 + "U"*60 + "T"*60 + "V"*50, 1)]
    rows.extend(local(i) for i in range(351, 363))
    rows.extend([local(363, None, "T"), local(364, closed=None), local(365, closed="2027-02-01"),
                 local(366, closed="2021-02-01"), local(367, "X", "C")])
    csv = tmp_path / "analysis.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA eoir")
        con.execute("""
            CREATE TABLE eoir.lu_judge AS SELECT * FROM (VALUES
                ('A', 'Example, Avery'), ('A', 'Example, Avery'), ('B', 'Another, Sam'),
                ('C', 'Conflict, Pat'), ('C', 'Second, Alex'), ('D', '<All Judges>')
            ) t(JUDGE_CODE, JUDGE_NAME)
        """)
        con.execute("""
            CREATE TABLE eoir.proceedings AS
            SELECT proceeding_id AS IDNPROCEEDING, case_id AS IDNCASE, court_code AS BASE_CITY_CODE,
                   'RMV' AS CASE_TYPE, filing_date AS OSC_DATE, completion_date AS COMP_DATE,
                   dec_code, absentia, CASE proceeding_id WHEN 351 THEN 'C' WHEN 352 THEN 'D'
                   WHEN 353 THEN 'E' ELSE 'A' END AS IJ_CODE, 'B' AS PREV_IJ_CODE
            FROM read_csv(?)
        """, [str(csv)])
        con.execute("""
            CREATE TABLE eoir.schedule AS SELECT IDNPROCEEDING, IDNCASE, BASE_CITY_CODE, IJ_CODE,
                   COMP_DATE AS ADJ_DATE, '8B' AS ADJ_RSN
            FROM eoir.proceedings WHERE IDNPROCEEDING != 354;
            UPDATE eoir.schedule SET ADJ_RSN='8A' WHERE IDNPROCEEDING=355;
            UPDATE eoir.schedule SET IJ_CODE='B' WHERE IDNPROCEEDING=356;
            UPDATE eoir.schedule SET BASE_CITY_CODE='NEW' WHERE IDNPROCEEDING=357;
            UPDATE eoir.schedule SET ADJ_DATE='2025-02-02' WHERE IDNPROCEEDING=358;
            UPDATE eoir.schedule SET IDNCASE=0 WHERE IDNPROCEEDING=359;
            INSERT INTO eoir.schedule SELECT * FROM eoir.schedule WHERE IDNPROCEEDING=360;
            INSERT INTO eoir.schedule SELECT * REPLACE ('B' AS IJ_CODE, '01' AS ADJ_RSN)
                FROM eoir.schedule WHERE IDNPROCEEDING=361;
            UPDATE eoir.proceedings SET DEC_CODE='U' WHERE IDNPROCEEDING=362
        """)
        result = build_snapshot(con, csv)
    assert result["courts"] == {
        "NYC": {"eligible": dict(decisions=362, removal=132, absent=55, relief=60, dismissed=60, terminated=60),
                "matched": dict(decisions=350, removal=120, absent=55, relief=60, dismissed=60, terminated=60),
                "judges": [
            {"judge": "Example, Avery", "decisions": 350, "removal": 120, "absent": 55,
             "relief": 60, "dismissed": 60, "terminated": 60}
        ]}
    }


def test_small_counts_and_complements_stay_out_of_the_download():
    row = dict(judge="Example, Avery", decisions=49, removal=49, absent=0,
               relief=0, dismissed=0, terminated=0)
    assert publish_counts(row) is None
    row.update(decisions=255, removal=160, absent=130, relief=90, dismissed=4, terminated=1)
    # Revealing all of 160, 90 and 255 would disclose a group of five.
    assert publish_counts(row) == {"judge": "Example, Avery", "decisions": 255, "removal": 160}
    row.update(decisions=205, removal=180, absent=140, relief=25, dismissed=0, terminated=0)
    assert publish_counts(row) == {"judge": "Example, Avery", "decisions": 205}
    row.update(decisions=305, removal=150, absent=50, relief=50)
    assert publish_counts(row)["absent"] == 50


def test_public_file_has_only_large_aggregates_and_no_case_keys():
    result = json.loads(Path(SNAPSHOT).read_text(encoding="utf-8"))
    assert set(result) == {"start", "cutoff", "minimum", "courts"}
    assert set(result["courts"]) == set(COURT_LABELS)
    assert result["minimum"] == DEFAULT_MIN_GROUP_SIZE
    for court in result["courts"].values():
        assert set(court) == {"matched", "eligible", "judges"}
        judges = court["judges"]
        assert len({j["judge"] for j in judges}) == len(judges) > 0
        for key in OUTCOMES:
            shown = sum(j.get(key, 0) for j in judges)
            assert 0 < shown <= court["matched"][key] <= court["eligible"][key]
        for row in judges:
            assert set(row) <= set(OUTCOMES) | {"judge"}
            assert all(DEFAULT_MIN_GROUP_SIZE <= n <= row["decisions"] for k, n in row.items() if k != "judge")
            assert row.get("absent", 0) <= row.get("removal", 0)
            remainder = row["decisions"] - sum(row.get(k, 0) for k in ("removal", "relief", "dismissed", "terminated"))
            assert remainder == 0 or remainder >= DEFAULT_MIN_GROUP_SIZE


def test_page_sorts_the_selected_court_by_count_or_share_and_shows_coverage():
    data = json.loads(Path(SNAPSHOT).read_text(encoding="utf-8"))
    at = AppTest.from_string("from app.pages_impl import page_judges\npage_judges()").run(timeout=30)
    for code, court in data["courts"].items():
        at.selectbox[0].set_value(code).run(timeout=30)
        for metric in OUTCOMES:
            at.selectbox[1].set_value(metric).run(timeout=30)
            assert not at.exception
            assert len(at.dataframe[0].value) == len(court["judges"])
            figures = at.get("plotly_chart")
            assert len(figures) == 1
            trace = json.loads(figures[0].proto.spec)["data"][0]
            expected = {r["judge"]: r for r in court["judges"] if metric in r}
            assert trace["x"] == sorted((r[metric] for r in expected.values()), reverse=True)[:10]
            assert all(expected[name][metric] == n for name, n in zip(trace["y"], trace["x"]))
            coverage = f"{court['matched'][metric]:,} of {court['eligible'][metric]:,}"
            assert any(coverage in paragraph.value for paragraph in at.markdown)
        at.selectbox[1].set_value("removal").run(timeout=30)
        at.radio[0].set_value("Percentage of each judge’s decisions").run(timeout=30)
        at.checkbox[0].check().run(timeout=30)
        assert not at.exception
        chart = json.loads(at.get("plotly_chart")[0].proto.spec)
        trace = chart["data"][0]
        rates = [r["removal"] / r["decisions"] for r in court["judges"] if "removal" in r]
        assert trace["x"] == sorted(rates, reverse=True)
        assert all(" of " in label for label in chart["layout"]["yaxis"]["ticktext"])
        at.checkbox[0].uncheck().run(timeout=30)
        at.radio[0].set_value("Number of decisions").run(timeout=30)
