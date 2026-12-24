"""Nationality volume for the published cohort.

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

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from evaluation.charts import TOOLBAR
from evaluation.code_names import code_name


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
_VOLUME_LABELS = ("No count", "Under 500", "500–4,999", "5,000–24,999", "25,000–74,999", "75,000+")
_VOLUME_COLORS = ("#e5e7eb", "#cbe5f0", "#8bbdd5", "#5091ba", "#286891", "#153d60")


def _normalized(label: str) -> str:
    unaccented = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[A-Z0-9]+", unaccented.upper()))


@lru_cache(maxsize=1)
def _world_map() -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Return each map unit's outline, and the unit that every country name belongs to.

    A NaN row ends each ring so that Plotly starts a new shape. Single precision
    keeps the file's three decimals in half the space of double precision.
    """
    with gzip.open(_GEOMETRY_PATH, "rt", encoding="utf-8") as source:
        features = json.load(source)["features"]
    ring_end = [[np.nan, np.nan]]
    outlines = {
        feature["id"]: np.concatenate(
            [part for polygon in feature["geometry"]["coordinates"] for ring in polygon for part in (ring, ring_end)],
            dtype="float32",
        )
        for feature in features
    }
    names = {
        _normalized(name): feature["id"]
        for feature in features
        for name in feature["properties"]["names"]
    }
    return outlines, names | _LABEL_ALIASES


def _map_outline(outlines: list[np.ndarray], color: str, label: str | None = None) -> go.Scatter:
    points = np.concatenate(outlines)
    return go.Scatter(
        x=points[:, 0],
        y=points[:, 1],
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

    outlines, locations = _world_map()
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
    uncolored = [outline for key, outline in outlines.items() if key not in counts]
    figure = go.Figure(_map_outline(uncolored, _VOLUME_COLORS[0]))
    for key, outline in outlines.items():
        if key in counts:
            band = bisect_right(_VOLUME_THRESHOLDS, counts[key]) + 1
            label = f"{names[key]}<br>{counts[key]:,} proceedings"
            figure.add_trace(_map_outline([outline], _VOLUME_COLORS[band], label))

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
        title=dict(text="Cases by recorded nationality", x=0.02, xanchor="left"),
        xaxis=dict(visible=False, range=[-180, 180], constrain="domain"),
        yaxis=dict(visible=False, range=[-60, 85], scaleanchor="x", constrain="domain"),
        dragmode=False,  # Lets a phone scroll the page when a swipe starts on the map.
        modebar=TOOLBAR,
        hovermode="closest",
        hoverlabel=dict(namelength=-1),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=490,
        margin=dict(l=16, r=16, t=48, b=52),
    )
    return figure, unmapped
