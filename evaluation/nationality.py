"""Nationality volume and fictional vignettes for the published cohort.

The bundled geometry is Natural Earth's public-domain 1:50m Admin 0 map units
(v5.1.2), with coordinates rounded to three decimals and the UK and Palestine
map units combined. See the GeoJSON's source URL for the original data.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import unicodedata

import pandas as pd
import plotly.graph_objects as go

from evaluation.code_names import code_name


STORY_LABEL = "Fictional illustration"
STORY_NOTE = "Each story uses invented people and events to show how waiting can affect daily life."

_GEOMETRY_PATH = Path(__file__).with_name("world_map.geojson.gz")
_LABEL_ALIASES = {
    "BURMA MYANMAR": "MMR",
    "COMORO ISLANDS": "COM",
    "CZECH REPUBLIC": "CZE",
    "DEMOCRATIC REPUBLIC OF CONGO": "COD",
    "GUINEA BISSAU": "GNB",
    "IVORY COAST COTE D IVOIRE": "CIV",
    "KIRGHIZIA KYRGYZSTAN": "KGZ",
    "MACEDONIA": "MKD",
    "MOLDAVIA MOLDOVA": "MDA",
    "ST LUCIA": "LCA",
    "ST VINCENT AND THE GRENADINES": "VCT",
    "TAJIKISTAN TADZHIK": "TJK",
    "TURKIYE": "TUR",
}
_VOLUME_THRESHOLDS = (500, 5_000, 25_000, 75_000)
_VOLUME_LABELS = ("No count", "<500", "500–4,999", "5k–24,999", "25k–74,999", "75k+")
_VOLUME_COLORS = ("#e5e7eb", "#cbe5f0", "#8bbdd5", "#5091ba", "#286891", "#153d60")

_STORIES = {
    "ECUADOR": (
        "Lucía",
        "When Lucía’s daughter brings home a new school calendar, Lucía clips it beside her hearing "
        "notice. A whole school year has passed since she first put the notice on the fridge.",
    ),
    "VENEZUELA": (
        "Daniel",
        "Daniel writes his hearing date on the same calendar as his work shifts. When the date "
        "moves, he has to ask for another day off and find someone who can give him a ride.",
    ),
    "COLOMBIA": (
        "Camila",
        "On moving day, Camila packs her case papers last so she can find them first. Once the "
        "boxes are inside, she sits on the floor and checks how to update her mailing address.",
    ),
    "PERU": (
        "Mateo",
        "A friend asks Mateo to sign up for an evening class. He looks at the dates, checks his "
        "hearing notice again, and signs up for the class while the case is still open.",
    ),
    "CHINA": (
        "Mei",
        "Mei opens her calendar to plan her mother’s birthday call. Seeing an old reminder to "
        "organize her case papers, she realizes her case was already open on her mother’s last birthday.",
    ),
}


def _normalized(label: str) -> str:
    unaccented = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[A-Z0-9]+", unaccented.upper()))


@lru_cache(maxsize=1)
def _world_map() -> tuple[dict, dict[str, str]]:
    with gzip.open(_GEOMETRY_PATH, "rt", encoding="utf-8") as source:
        collection = json.load(source)
    names = {
        _normalized(name): feature["id"]
        for feature in collection["features"]
        for name in feature["properties"]["names"]
    }
    return collection, names | _LABEL_ALIASES


def fictional_stories(table: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Return fictional cases for the authored nationalities in the five largest groups."""
    if table.empty:
        return []
    stories = []
    for row in table.nlargest(5, "n").itertuples(index=False):
        nationality = code_name("nationality", row.label)
        sketch = _STORIES.get(_normalized(nationality))
        if sketch:
            name, story = sketch
            stories.append((name, nationality, story))
    return stories


def _map_outline(features: list[dict], color: str, label: str | None = None) -> go.Scatter:
    longitude = []
    latitude = []
    for feature in features:
        for polygon in feature["geometry"]["coordinates"]:
            for ring in polygon:
                x, y = zip(*ring)
                longitude.extend([*x, None])
                latitude.extend([*y, None])
    return go.Scatter(
        x=longitude,
        y=latitude,
        fill="toself",
        fillcolor=color,
        mode="lines",
        line=dict(color="#ffffff", width=0.45),
        hoveron="fills",
        hoverinfo="name" if label else "skip",
        name=label,
        showlegend=False,
    )


def nationality_volume_map(table: pd.DataFrame) -> tuple[go.Figure | None, pd.DataFrame]:
    """Map a summary filtered by the disclosure floor and return unmapped published rows."""
    groups = table[["label", "n"]].copy()
    if groups.empty:
        return None, groups

    geometry, locations = _world_map()
    groups["label"] = groups["label"].map(lambda label: code_name("nationality", label))
    groups["location"] = groups["label"].map(lambda label: locations.get(_normalized(label)))
    unmapped = groups.loc[groups["location"].isna(), ["label", "n"]].sort_values("n", ascending=False)
    unmapped["label"] = unmapped["label"].replace(
        {"Unknown Nationality": "Unknown nationality", "Stateless - Alien Unable To Name A Country": "Stateless"}
    )
    mapped = groups.dropna(subset=["location"])
    if mapped.empty:
        return None, unmapped

    counts = mapped.groupby("location")["n"].sum().to_dict()
    names = mapped.groupby("location")["label"].agg(lambda labels: " / ".join(sorted(set(labels)))).to_dict()
    features = geometry["features"]
    uncolored = [feature for feature in features if feature["id"] not in counts]
    figure = go.Figure(_map_outline(uncolored, _VOLUME_COLORS[0]))
    for feature in features:
        key = feature["id"]
        if key in counts:
            band = bisect_right(_VOLUME_THRESHOLDS, counts[key]) + 1
            label = f"{names[key]}<br>{counts[key]:,} proceedings"
            figure.add_trace(_map_outline([feature], _VOLUME_COLORS[band], label))

    colorscale = [
        (stop / len(_VOLUME_COLORS), color)
        for index, color in enumerate(_VOLUME_COLORS)
        for stop in (index, index + 1)
    ]
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            hoverinfo="skip",
            showlegend=False,
            marker=dict(
                color=[0],
                cmin=-0.5,
                cmax=len(_VOLUME_COLORS) - 0.5,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.02,
                    yanchor="top",
                    len=0.94,
                    thickness=12,
                    outlinewidth=0,
                    tickvals=list(range(len(_VOLUME_COLORS))),
                    ticktext=_VOLUME_LABELS,
                ),
            ),
        )
    )
    figure.update_layout(
        title=dict(text="Case volume by nationality", x=0.02, xanchor="left"),
        xaxis=dict(visible=False, range=[-180, 180], constrain="domain"),
        yaxis=dict(visible=False, range=[-60, 85], scaleanchor="x", constrain="domain"),
        dragmode="pan",
        hovermode="closest",
        hoverlabel=dict(namelength=-1),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=490,
        margin=dict(l=16, r=16, t=48, b=52),
    )
    return figure, unmapped
