"""Load a scenario pack, optionally with streams removed or posts added (for drills and tests)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from disasterops.config import get_settings

STREAMS = ("sar", "optical", "vhr", "social", "hydrology", "population", "roads")


@dataclass(frozen=True)
class Sector:
    id: str
    name: str
    index: int
    bounds: tuple[float, float, float, float] | None

    @property
    def polygon(self) -> dict[str, Any] | None:
        if self.bounds is None:
            return None
        w, s, e, n = self.bounds
        return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


@dataclass(frozen=True)
class ScenarioPack:
    id: str
    folder: Path
    incident: dict[str, Any]
    sectors: tuple[Sector, ...]
    gauges: list[dict[str, Any]] | None
    posts: list[dict[str, Any]] | None
    sar: np.ndarray | None = None
    optical: np.ndarray | None = None
    cloudy: np.ndarray | None = None
    permanent: np.ndarray | None = None
    population: np.ndarray | None = None
    roads: dict[str, Any] | None = None
    facilities: list[dict[str, Any]] = field(default_factory=list)
    buildings: np.ndarray | None = None
    places: list[dict[str, Any]] = field(default_factory=list)
    tiles: list[dict[str, Any]] | None = None

    @property
    def as_of(self) -> datetime:
        return datetime.fromisoformat(self.incident["as_of"])

    def imagery(self, kind: str) -> dict[str, Any] | None:
        return self.incident["imagery"].get(kind)

    def acquired(self, kind: str) -> datetime:
        meta = self.imagery(kind)
        if meta is None:
            raise LookupError(f"no {kind} imagery")
        return datetime.fromisoformat(meta["acquired"])

    def without(self, *streams: str) -> ScenarioPack:
        """A copy with some data streams missing, as happens when a feed fails."""
        if unknown := set(streams) - set(STREAMS):
            raise ValueError(f"unknown streams {sorted(unknown)}")
        changes: dict[str, Any] = {}
        imagery = dict(self.incident["imagery"])
        for stream in streams:
            if stream in ("sar", "optical", "vhr"):
                imagery[stream] = None
                changes[{"sar": "sar", "optical": "optical", "vhr": "tiles"}[stream]] = None
            else:
                changes[{"social": "posts", "hydrology": "gauges"}.get(stream, stream)] = None
        return replace(self, incident={**self.incident, "imagery": imagery}, **changes)

    def with_posts(self, extra: list[dict[str, Any]]) -> ScenarioPack:
        return replace(self, posts=sorted([*(self.posts or []), *extra], key=lambda p: p["at"]))

    def at(self, moment: datetime) -> ScenarioPack:
        return replace(self, incident={**self.incident, "as_of": moment.isoformat()})


def scenario_dir() -> Path:
    return get_settings().artifact_dir / "scenarios"


def list_scenarios() -> list[dict[str, Any]]:
    return [json.loads(p.read_text("utf-8")) for p in sorted(scenario_dir().glob("*/incident.json"), reverse=True)]


@lru_cache(maxsize=2)
def load_pack(scenario_id: str) -> ScenarioPack:
    known = {p.parent.name: p.parent for p in scenario_dir().glob("*/incident.json")}
    if scenario_id not in known:
        raise KeyError(f"unknown scenario {scenario_id!r}")
    folder = known[scenario_id]

    def read(name: str) -> Any:
        path = folder / f"{name}.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    incident = read("incident")
    arrays: dict[str, Any] = {}
    if (folder / "rasters.npz").exists():
        with np.load(folder / "rasters.npz") as data:
            arrays = {k: data[k] for k in data.files}
    buildings = read("buildings")
    return ScenarioPack(
        id=scenario_id,
        folder=folder,
        incident=incident,
        sectors=tuple(
            Sector(s["id"], s["name"], i, tuple(s["bounds"]) if s["bounds"] else None)
            for i, s in enumerate(incident["sectors"])
        ),
        gauges=read("gauges"),
        posts=read("posts"),
        roads=read("roads"),
        facilities=read("facilities") or [],
        buildings=np.array(buildings, dtype=np.float64) if buildings else None,
        places=read("places") or [],
        tiles=read("tiles"),
        **arrays,
    )
