"""Shared definitions for the evaluation and dashboard slice."""

# Provisional until the team confirms a threshold with the TA.
# Cells below this size are omitted from every published table and chart.
DEFAULT_MIN_GROUP_SIZE = 50

# Later filings are the holdout. Earlier filings fit the baselines.
DEFAULT_CUTOFF = "2025-01-01"

# Days since filing. Used for "still open" checks, not for individual prediction.
HORIZONS = (365, 730)

COURT_LABELS = {
    "NYC": "NYC (Manhattan and Brooklyn)",
    "NEW": "NEW (Newark)",
    "NYB": "NYB (Bronx)",
    "NYV": "NYV (Fishers Island and nearby)",
}

def limits_statement(min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> str:
    return (
        "These pages describe groups of public EOIR removal proceedings. "
        "They do not predict an individual outcome, name or rank judges, or offer legal advice. "
        "Proceedings that are still open stay in the analysis as censored records; they are not dropped. "
        f"Any group with fewer than {min_group_size} proceedings is omitted. "
        "Court and custody differences can reflect charging, detention, and scheduling policy, "
        "so the figures are associations, not causes."
    )


LIMITS_STATEMENT = limits_statement()

DATASET_PATHS = {
    "Narrow (Manhattan, Brooklyn, Newark)": "nyc_rmv_2022_2026_narrow.csv",
    "Wide (adds Bronx and nearby)": "nyc_rmv_2022_2026_wide.csv",
}
