"""Shared definitions for the evaluation and dashboard slice."""

# Working floor from the team note. Not confirmed with the TA yet.
# Cells below this size are omitted from every published table and chart.
DEFAULT_MIN_GROUP_SIZE = 50

# Later filings are the holdout. Earlier filings fit the baselines.
DEFAULT_CUTOFF = "2025-01-01"

# Days since filing. Used for "still open" checks, not for individual prediction.
HORIZONS = (365, 730)

COURT_LABELS = {
    "NYC": "NYC (26 Federal Plaza)",
    "NEW": "NEW (Newark)",
    "NYB": "NYB (Broadway, Manhattan)",
    "NYV": "NYV (Varick, Manhattan)",
}

# Wide keeps all three Manhattan courts. Narrow drops Broadway and Varick.
ANALYSIS_CSV = "nyc_rmv_2022_2026_wide_analysis.csv"
NATIONALITY_CHART_LIMIT = 8

def limits_statement(min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> str:
    return (
        "These pages describe groups of public EOIR removal proceedings. "
        "They do not predict an individual outcome, name or rank judges, or offer legal advice. "
        "Pending proceedings, and proceedings closed only because they changed venue or transferred, "
        "stay in the analysis as censored records. "
        f"Any group with fewer than {min_group_size} proceedings is omitted. "
        "That size floor is the working default and is not yet confirmed with the TA. "
        "Nationality is a group description, not a baseline input. "
        "Court, custody, and nationality differences can reflect policy and scheduling, "
        "so the figures are associations, not causes."
    )


LIMITS_STATEMENT = limits_statement()

DATASET_PATHS = {
    "Wide (Federal Plaza, Broadway, Varick, and Newark)": ANALYSIS_CSV,
}
