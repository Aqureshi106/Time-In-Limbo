"""Group-level dashboard. Run from the repo root:

python3 -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.pages_impl import (
    page_baselines,
    page_cohort,
    page_filing_year,
    page_groups,
    page_model,
    page_nationality,
    page_outcomes,
)

st.set_page_config(page_title="Time in Limbo", layout="wide")
st.html(Path(__file__).with_name("dashboard.css"))

navigation = st.navigation(
    {
        "": [st.Page(page_cohort, title="Overview", default=True)],
        "Explore": [
            st.Page(page_groups, title="Group duration"),
            st.Page(page_filing_year, title="Filing year"),
            st.Page(page_outcomes, title="How cases end"),
            st.Page(page_nationality, title="Nationality"),
        ],
        "Model evaluation": [
            st.Page(page_baselines, title="Baseline check"),
            st.Page(page_model, title="Survival model"),
        ],
    }
)
navigation.run()
