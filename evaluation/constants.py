"""Shared definitions for the evaluation and dashboard slice."""

# Minimum number of proceedings for a published group.
DEFAULT_MIN_GROUP_SIZE = 50

# Minimum number under observation at a displayed point on a custody curve.
CUSTODY_MIN_AT_RISK = 20

# Later filings are the holdout. Earlier filings fit the baselines.
DEFAULT_CUTOFF = "2025-01-01"

# Days since filing. Used for "still open" checks, not for individual prediction.
HORIZONS = (365, 730)
DAYS_PER_MONTH = 365 / 12

# Window for the restricted mean: the average days a proceeding stayed open
# within its first three years. Unlike the median, it exists even when most
# of a group is still open. Filings from 2022 through late 2023 were followed
# for the full window.
RESTRICTED_MEAN_DAYS = 1095

COURT_LABELS = {
    "NYC": "26 Federal Plaza",
    "NEW": "Newark",
    "NYB": "290 Broadway",
    "NYV": "201 Varick Street",
}

JUDGE_DIRECTORIES = {
    "NYC": "https://www.justice.gov/eoir/new-york-federal-plaza-immigration-court",
    "NYB": "https://www.justice.gov/eoir/new-york-broadway-immigration-court",
    "NYV": "https://www.justice.gov/eoir/new-york-varick-immigration-court",
    "NEW": "https://www.justice.gov/eoir/newark-immigration-court",
}

# The survival model writes here (`python -m model.survival_model`).
MODEL_OUTPUT_DIR = "outputs/model"

# Wide keeps all three Manhattan courts. Narrow drops Broadway and Varick.
ANALYSIS_CSV = "nyc_rmv_2022_2026_wide_analysis.csv"
NATIONALITY_CHART_LIMIT = 8


def limits_statement(min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> str:
    return (
        "The charts describe groups of removal proceedings in public immigration court records. "
        "They cannot predict a person’s outcome or establish what caused a delay. "
        "We follow pending cases through the last day of data and cases that move courts up to the move. "
        f"We hide groups with fewer than {min_group_size} proceedings. "
        "The Cox model can include nationality and language. The simple estimates use neither. "
        "Court schedules, policies and the types of cases each court handles can all affect the comparisons. "
        "This dashboard provides general information and does not give legal advice."
    )


LIMITS_STATEMENT = limits_statement()

DATASET_PATHS = {
    "Wide (Federal Plaza, Broadway, Varick, and Newark)": ANALYSIS_CSV,
}
