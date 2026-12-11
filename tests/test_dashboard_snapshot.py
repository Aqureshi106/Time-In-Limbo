"""The deployment checkout can render the dashboard from published results."""

import json
from pathlib import Path
from shutil import copyfile

from streamlit.testing.v1 import AppTest

from app import pages_impl
from app.dashboard_snapshot import SNAPSHOT_PATH, read_snapshot
from evaluation.nationality import STORY_LABEL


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
        if page == "cohort":
            assert at.metric[0].value == f"{snapshot['report']['analysis_rows']:,}"
            assert any(heading.value == "What the wait can feel like" for heading in at.subheader)
            assert sum(caption.value == STORY_LABEL for caption in at.caption) == 5
        if page == "groups":
            at.radio[0].set_value("Custody status").run(timeout=30)
            assert not at.exception
            assert not at.error
            assert any("fewer than 20 proceedings" in caption.value for caption in at.caption)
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
        if page == "outcomes":
            at.radio[0].set_value("Released custody group").run(timeout=30)
            assert not at.exception
            assert at.get("plotly_chart")
        if page == "nationality":
            assert all(heading.value != "What the wait can feel like" for heading in at.subheader)
            assert all(caption.value != STORY_LABEL for caption in at.caption)
        if page == "model":
            assert not at.info
            assert at.get("imgs")
