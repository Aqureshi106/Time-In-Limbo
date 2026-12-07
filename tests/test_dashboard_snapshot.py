"""The deployment checkout can render the dashboard from published results."""

from pathlib import Path
from shutil import copyfile

from streamlit.testing.v1 import AppTest

from app import pages_impl
from app.dashboard_snapshot import SNAPSHOT_PATH, read_snapshot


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
        if page == "outcomes":
            at.radio[0].set_value("Released custody group").run(timeout=30)
            assert not at.exception
            assert at.get("plotly_chart")
        if page == "model":
            assert not at.info
            assert at.get("imgs")
