"""The deployment checkout can render the dashboard from published results."""

import gzip
import json
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

from streamlit.testing.v1 import AppTest

from app import pages_impl
from app.dashboard_snapshot import SNAPSHOT_PATH, read_snapshot
from evaluation.constants import COURT_LABELS
from evaluation.court_stories import COURT_STORIES, STORY_HEADING, STORY_NOTE


def test_dashboard_runs_from_snapshot_without_local_analysis(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / SNAPSHOT_PATH
    bundled = tmp_path / SNAPSHOT_PATH
    bundled.parent.mkdir(parents=True)
    copyfile(source, bundled)
    monkeypatch.setattr(pages_impl, "_repo_root", lambda: tmp_path)
    snapshot = read_snapshot(bundled)

    for page in ("cohort", "groups", "filing_year", "outcomes", "nationality", "baselines", "model"):
        at = AppTest.from_string(f"from app.pages_impl import page_{page}\npage_{page}()").run(timeout=30)
        assert not at.exception
        assert not at.error
        assert at.get("plotly_chart")
        # Any other drag mode stops a phone from scrolling when a swipe starts on a chart.
        assert all(json.loads(chart.proto.spec)["layout"]["dragmode"] is False for chart in at.get("plotly_chart"))
        if page == "cohort":
            assert at.metric[0].value == f"{snapshot['report']['analysis_rows']:,}"
            assert any(heading.value == STORY_HEADING for heading in at.subheader)
            captions = "\n".join(caption.value for caption in at.caption)
            assert STORY_NOTE in captions
            assert len(COURT_STORIES) == len(COURT_LABELS)
            assert {story.court for story in COURT_STORIES} == set(COURT_LABELS)
            for story in COURT_STORIES:
                assert any(story.account == paragraph.value for paragraph in at.markdown)
                assert story.sources and COURT_LABELS[story.court] in captions
                assert all(url.startswith("https://") and url in captions for _, url in story.sources)
        if page == "groups":
            assert any("45.5%" in p.value and "83.4%" in p.value for p in at.markdown)
            assert set(pages_impl.JUDGE_DIRECTORIES) == set(COURT_LABELS)
            for code, url in pages_impl.JUDGE_DIRECTORIES.items():
                assert url.startswith("https://www.justice.gov/eoir/")
                assert any(f"[{COURT_LABELS[code]}]({url})" in p.value for p in at.markdown)
            at.radio[0].set_value("Custody status").run(timeout=30)
            assert not at.exception
            assert not at.error
            assert any("fewer than 20 proceedings" in caption.value for caption in at.caption)
            assert any("69.3%" in p.value and "86.5%" in p.value for p in at.markdown)
            chart = json.loads(at.get("plotly_chart")[0].proto.spec)
            detained_hover = [
                trace["hovertemplate"] for trace in chart["data"]
                if trace.get("name") == "Detained" and trace.get("mode") == "markers"
            ]
            assert len(detained_hover) == 2
            assert "9,334 under observation" in detained_hover[0]
            assert "5,229 under observation" in detained_hover[1]
            displayed = at.dataframe[0].value.set_index("Group")
            assert displayed.loc["Detained", "Median months to completion"] == (
                "Insufficient follow-up for a stable estimate"
            )
        if page == "filing_year":
            volume = json.loads(at.get("plotly_chart")[1].proto.spec)
            assert volume["data"][0]["y"] == ["2022", "2023", "2024"]
        if page == "outcomes":
            at.radio[0].set_value("Released custody group").run(timeout=30)
            assert not at.exception
            assert at.get("plotly_chart")
        if page == "nationality":
            assert all(heading.value != STORY_HEADING for heading in at.subheader)
            assert all(caption.value != STORY_NOTE for caption in at.caption)
            assert any("Ecuador" in p.value and "151,476" in p.value for p in at.markdown)
        if page == "baselines":
            assert any("634" in p.value and "4,620" in p.value for p in at.markdown)
            assert "Gap in percentage points" in at.dataframe[1].value
            bars = json.loads(at.get("plotly_chart")[1].proto.spec)
            assert [trace["type"] for trace in bars["data"]] == ["bar", "bar"]
            assert bars["layout"]["barmode"] == "group"
        if page == "model":
            assert not at.info
            assert at.get("imgs")
            assert any("73.7%" in p.value and "70.2%" in p.value for p in at.markdown)


def test_a_damaged_bundle_shows_a_message_instead_of_a_traceback(tmp_path, monkeypatch):
    bundled = tmp_path / SNAPSHOT_PATH
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(gzip.compress(b"{}")[:10] + b"\xff" * 20)
    monkeypatch.setattr(pages_impl, "_repo_root", lambda: tmp_path)
    at = AppTest.from_string("from app.pages_impl import page_cohort\npage_cohort()").run(timeout=30)
    assert not at.exception
    assert "Could not read the bundled dashboard results" in at.error[0].value


def test_the_published_dashboard_starts_without_the_modeling_packages():
    check = "import sys, app.pages_impl; print(sorted({'duckdb', 'lifelines', 'matplotlib', 'scipy'} & set(sys.modules)))"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", check], cwd=root, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
