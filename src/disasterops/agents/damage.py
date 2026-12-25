"""Damage Assessment Agent: grade buildings only when the imagery can support it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from disasterops.agents.awareness import Awareness
from disasterops.agents.context import RunContext
from disasterops.agents.intake import Intake
from disasterops.geo.extent import SectorExtent, points_in
from disasterops.ml.damage import CLASSES, CROP
from disasterops.schemas import EvidenceKind, Trust

AGENT = "damage_assessment"
MAX_RESOLUTION_M = 1.0
MAX_SEVERE_SPREAD = 0.5
UNGRADED = (
    "Building damage grades",
    "The damage model has not been shown to work on a flood like this one. For the severe grades its ranges cover "
    "more than half of the buildings, so a count would mislead",
    "A field survey, or graded images from a similar flood",
)


@dataclass
class TileDamage:
    tile: str
    buildings: int
    counts: dict[str, tuple[float, float, float]]
    evidence: str


@dataclass
class DamageResult:
    method: str = "none"
    graded: bool = False  # Whether the ranges are narrow enough for the grades to mean anything.
    tiles: list[TileDamage] = field(default_factory=list)
    buildings_in_water: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)


def severe_spread(facts: dict[str, Any]) -> float:
    """Average width of the major and destroyed ranges, as a share of the buildings in a tile."""
    widths = (facts[f"{name}_high"] - facts[f"{name}_low"] for name in ("major", "destroyed"))
    return sum(widths) / 2 / max(facts["buildings"], 1)


def classify_tile(ctx: RunContext, tile: dict[str, Any]) -> np.ndarray:
    """Class probabilities for every mapped building in one very-high-resolution tile."""
    from PIL import Image

    half = CROP // 2
    pad = ((half, half), (half, half), (0, 0))
    before, after = (
        np.pad(
            np.asarray(Image.open(ctx.pack.folder / "tiles" / f"{tile['id']}-{when}.jpg").convert("RGB")),
            pad,
            mode="reflect",
        )
        for when in ("pre", "post")
    )
    spots = [(row, col) for row, col, _ in tile["buildings"]]
    crops = [np.stack([im[r : r + CROP, c : c + CROP] for r, c in spots]) for im in (before, after)]
    return ctx.models.damage.probabilities(*crops)


def count_buildings(ctx: RunContext, extents: list[SectorExtent]) -> dict[str, tuple[int, int, int]]:
    assert ctx.pack.buildings is not None
    return {
        e.sector.id: tuple(points_in(m, ctx.pack.buildings, e.sector) for m in (e.inner, e.best, e.outer))  # type: ignore[misc]
        for e in extents
    }


def run(ctx: RunContext, intake: Intake, awareness: Awareness) -> DamageResult:
    out = DamageResult()
    meta = ctx.pack.imagery("vhr")
    if intake.has_vhr and ctx.pack.tiles and meta and meta["resolution_m"] <= MAX_RESOLUTION_M:
        out.method = "vhr"
        all_facts = []
        for tile in ctx.pack.tiles:
            p = ctx.tools.call(AGENT, "damage.classify", note=tile["id"], tile=tile)
            counts = {name: ctx.models.damage.count_interval(p, i) for i, name in enumerate(CLASSES)}
            facts = {"buildings": len(p)}
            for name, (value, low, high) in counts.items():
                facts |= {name: value, f"{name}_low": low, f"{name}_high": high}
            all_facts.append(facts)
            evidence = ctx.store.add(
                EvidenceKind.BUILDING_DAMAGE,
                source_id=f"xbd:{tile['source']}",
                title=f"Building damage, tile {tile['id'][1:]}",
                observed_at=ctx.pack.acquired("vhr"),
                confidence=round(1 - min(0.9, severe_spread(facts)), 3),
                trust=Trust.DERIVED,
                payload={
                    "facts": facts,
                    "sector": tile["id"],
                    "model": "ConvNeXt features with a linear head, xBD",
                    "buildings": [
                        [row, col, int(q.argmax()), round(float(q.max()), 3)]
                        for (row, col, _), q in zip(tile["buildings"], p, strict=True)
                    ],
                },
            )
            out.tiles.append(TileDamage(tile["id"], len(p), counts, evidence.id))
            out.evidence.append(evidence.id)
        out.graded = all(severe_spread(facts) <= MAX_SEVERE_SPREAD for facts in all_facts)
        if not out.graded:
            ctx.findings.refuse(*UNGRADED, out.evidence[:1])
        return out

    if awareness.extents and ctx.pack.buildings is not None:
        out.method = "water_contact"
        out.buildings_in_water = ctx.tools.call(AGENT, "exposure.buildings", extents=awareness.extents)
        for extent in awareness.extents:
            low, best, high = out.buildings_in_water[extent.sector.id]
            evidence = ctx.store.add(
                EvidenceKind.FACILITIES,
                source_id=f"osm-buildings:{extent.sector.id}",
                title=f"Mapped buildings standing in water, {extent.sector.name}",
                observed_at=ctx.pack.acquired("sar"),
                confidence=0.6,
                trust=Trust.DERIVED,
                geometry=extent.sector.polygon,
                payload={
                    "facts": {"buildings": best, "buildings_low": low, "buildings_high": high},
                    "sector": extent.sector.id,
                    "note": "OpenStreetMap building coverage is incomplete, so true counts may be higher.",
                },
                parents=(awareness.extent_evidence[extent.sector.id],),
            )
            out.evidence.append(evidence.id)
    ctx.findings.refuse(
        "Building damage grades",
        "The available images are 10 metres per pixel. They can show that a building stands in water, not "
        "how badly it is damaged."
        if awareness.extents
        else "There is no imagery that shows buildings.",
        "Images better than 1 metre per pixel from before and after the flood",
        list(awareness.extent_evidence.values())[:1],
    )
    return out
