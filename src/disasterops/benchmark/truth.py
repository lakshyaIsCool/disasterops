"""Reference answers from hand labels and raw records.

This module deliberately imports nothing from the agents, so a shared bug cannot make a wrong
answer look right. Flood truth is the Sen1Floods11 hand labels, damage truth is xBD, topic truth
is the HumAID annotators, and river truth is the raw daily series.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import gumbel_r

DAMAGE = ("no_damage", "minor", "major", "destroyed")
PIXELS = 512


class Truth:
    def __init__(self, scenario: str, artifacts: Path, benchmark: Path):
        self.scenario = scenario
        self.folder = artifacts / "scenarios" / scenario
        self.labels_folder = benchmark / "truth"
        self.incident = self._read("incident.json")
        self.as_of = datetime.fromisoformat(self.incident["as_of"])
        self.names = {s["id"]: s["name"] for s in self.incident["sectors"]}

    def _read(self, name: str) -> Any:
        return json.loads((self.folder / name).read_text("utf-8"))

    # --- Water ---------------------------------------------------------------------------

    @cached_property
    def floodwater(self) -> np.ndarray:
        """Hand-labelled floodwater outside permanent water, one mask per sector."""
        with np.load(self.labels_folder / f"{self.scenario}-flood.npz") as z:
            labels, order = z["labels"], list(z["sectors"])
        assert order == list(self.names), "label order must follow the sector list"
        return (labels == 1) & ~self._rasters["permanent"]

    @cached_property
    def _rasters(self) -> dict[str, np.ndarray]:
        with np.load(self.folder / "rasters.npz") as z:
            return {k: z[k] for k in ("permanent", "population", "cloudy")}

    def flooded_km2(self) -> dict[str, float]:
        return {s: float(m.sum()) / 10_000 for s, m in zip(self.names, self.floodwater, strict=True)}

    def people(self) -> dict[str, float]:
        """Residents in labelled water, spreading each population cell evenly over its pixels."""
        out = {}
        for sector, mask, grid in zip(self.names, self.floodwater, self._rasters["population"], strict=True):
            cell = np.arange(PIXELS) * grid.shape[0] // PIXELS
            rows, cols = np.meshgrid(cell, cell, indexing="ij")
            per_cell = Counter(cell.tolist())
            size = np.array([per_cell[i] for i in range(grid.shape[0])])
            out[sector] = float((mask * grid[rows, cols] / (size[rows] * size[cols])).sum())
        return out

    def _pixel(self, index: int, lon: float, lat: float) -> tuple[int, int] | None:
        west, south, east, north = self.incident["sectors"][index]["bounds"]
        col, row = int((lon - west) / (east - west) * PIXELS), int((north - lat) / (north - south) * PIXELS)
        inside = west <= lon < east and south < lat <= north
        return (min(row, PIXELS - 1), min(col, PIXELS - 1)) if inside else None

    def buildings(self) -> dict[str, int]:
        points = self._read("buildings.json")
        out = {}
        for i, sector in enumerate(self.names):
            spots = (self._pixel(i, lon, lat) for lon, lat in points)
            out[sector] = sum(bool(self.floodwater[i][p]) for p in spots if p)
        return out

    def is_wet(self, lon: float, lat: float) -> bool:
        """True when a point lies in labelled floodwater or permanent water."""
        for i in range(len(self.names)):
            if p := self._pixel(i, lon, lat):
                return bool(self.floodwater[i][p] or self._rasters["permanent"][i][p])
        return False

    # --- Damage and posts ------------------------------------------------------------------

    def damage(self) -> dict[str, dict[str, int]]:
        raw = json.loads((self.labels_folder / f"{self.scenario}-damage.json").read_text("utf-8"))
        return {tile: {name: grades.count(i) for i, name in enumerate(DAMAGE)} for tile, grades in raw.items()}

    def topics(self) -> Counter[str]:
        """Human topic labels per distinct post published by the report time."""
        human = json.loads((self.labels_folder / f"{self.scenario}-posts.json").read_text("utf-8"))
        groups: dict[str, list[str]] = defaultdict(list)
        for post in self._read("posts.json"):
            if datetime.fromisoformat(post["at"]) <= self.as_of:
                text = re.sub(r"https?://\S+|@\w+", " ", post["text"].lower())
                groups[" ".join(w for w in re.findall(r"[a-z0-9]+", text) if w != "rt")].append(human[post["id"]])
        return Counter(Counter(labels).most_common(1)[0][0] for labels in groups.values())

    # --- Rivers and rain -------------------------------------------------------------------

    def gauges(self) -> dict[str, dict[str, Any]]:
        return {g["river"]: g for g in self._read("gauges.json")}

    def series(self, river: str, name: str) -> dict[str, float]:
        """Daily readings up to the report time."""
        last = self.as_of.date().isoformat()
        return {day: float(v) for day, v in self.gauges()[river][name] if day <= last}

    def peak(self, river: str) -> float:
        return max(self.series(river, "discharge").values())

    def trend(self, river: str) -> str:
        values = list(self.series(river, "discharge").values())
        change = values[-1] / values[-3] - 1
        return "rising" if change > 0.03 else "falling" if change < -0.03 else "steady"

    def flood_level(self, river: str, years: int) -> float:
        """Return level from a maximum-likelihood Gumbel fit. The agents use the method of moments."""
        return float(gumbel_r.ppf(1 - 1 / years, *gumbel_r.fit(list(self.gauges()[river]["annual_maxima"].values()))))

    def wettest_three_days(self, river: str) -> float:
        rain = list(self.series(river, "rainfall").values())
        return max(sum(rain[i : i + 3]) for i in range(len(rain) - 2))
