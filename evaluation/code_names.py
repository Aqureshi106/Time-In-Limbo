"""Full names for the raw extract's nationality and language codes.

The raw extract (`nyc_rmv_2022_2026_wide.csv`) stores EOIR codes such as `EC`
and `SP`. The analysis table stores the full names (`ECUADOR`, `SPANISH`) for
the same proceedings. Joining the two on `proceeding_id` gives the lookup. A
code can show more than one name across rows, because the two files were
pulled from different snapshots, so each code takes its most common name.

`code_names.csv` is the saved lookup, so the dashboard does not need either
extract to label the model's hazard ratios. Rebuild it with:

    python -m evaluation.code_names
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import pandas as pd

from evaluation.constants import ANALYSIS_CSV

RAW_CSV = "nyc_rmv_2022_2026_wide.csv"
LOOKUP_PATH = Path(__file__).with_name("code_names.csv")
FIELDS = ("nationality", "language")
_SMALL_WORDS = {"of", "and", "the", "de", "del", "da", "la"}


def display_name(name: str) -> str:
    """'DEMOCRATIC REPUBLIC OF CONGO' -> 'Democratic Republic of Congo'. Mixed case is kept."""

    name = str(name).strip()
    if not name.isupper():
        return name
    words = name.lower().split(" ")
    return " ".join(
        word if index and word in _SMALL_WORDS else word[:1].upper() + word[1:]
        for index, word in enumerate(words)
    )


def build_lookup(raw: pd.DataFrame, analysis: pd.DataFrame) -> pd.DataFrame:
    """One row per field and code: the code's most common full name and how often it agrees."""

    joined = raw.merge(analysis, on="proceeding_id", suffixes=("_code", "_name"))
    tables = []
    for field in FIELDS:
        pairs = joined[[f"{field}_code", f"{field}_name"]].copy()
        pairs.columns = ["code", "name"]
        pairs = pairs.loc[pairs["code"].str.strip().ne("") & pairs["name"].str.strip().ne("")]
        counts = pairs.groupby(["code", "name"]).size().rename("rows").reset_index()
        counts["share"] = counts["rows"] / counts.groupby("code")["rows"].transform("sum")
        top = counts.sort_values(["rows", "name"], ascending=[False, True]).drop_duplicates("code")
        top.insert(0, "field", field)
        tables.append(top)
    lookup = pd.concat(tables, ignore_index=True).sort_values(["field", "code"]).reset_index(drop=True)
    lookup["share"] = lookup["share"].round(3)
    return lookup[["field", "code", "name", "share"]]


@lru_cache(maxsize=1)
def _lookup() -> dict[tuple[str, str], str]:
    if not LOOKUP_PATH.exists():
        return {}
    table = pd.read_csv(LOOKUP_PATH, dtype=str, keep_default_na=False)
    return {(row.field, row.code): row.name for row in table.itertuples(index=False)}


def code_name(field: str, code: str) -> str:
    """The full name for a code, title-cased. Unknown codes and names pass through title-cased."""

    return display_name(_lookup().get((field, str(code).strip()), code))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rebuild the nationality and language code lookup.")
    parser.add_argument("--raw", default=RAW_CSV)
    parser.add_argument("--analysis", default=ANALYSIS_CSV)
    parser.add_argument("--out", default=str(LOOKUP_PATH))
    args = parser.parse_args(argv)
    columns = ["proceeding_id", *FIELDS]
    read = lambda path: pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns)  # noqa: E731
    lookup = build_lookup(read(args.raw), read(args.analysis))
    lookup.to_csv(args.out, index=False)
    for field in FIELDS:
        part = lookup.loc[lookup["field"] == field]
        print(f"{field}: {len(part)} codes, {int((part['share'] < 0.9).sum())} with under 90% agreement")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
