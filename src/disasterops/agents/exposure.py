"""Population Exposure Agent: people living inside the mapped water, and in buildings that stand in it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from disasterops.agents.awareness import Awareness
from disasterops.agents.context import RunContext
from disasterops.agents.intake import Intake
from disasterops.geo.extent import SectorExtent, population_in, residents_of_buildings
from disasterops.schemas import EvidenceKind, Trust

AGENT = "population_exposure"


@dataclass
class ExposureResult:
    sectors: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    evidence: dict[str, str] = field(default_factory=dict)
    in_buildings: tuple[float, float, float] | None = None
    mapped_percent: float = 0.0  # Residents who have a mapped building, out of all residents.
    building_evidence: str = ""

    @property
    def total(self) -> tuple[float, float, float]:
        """Summing the sector bounds assumes the errors all go the same way, so it errs wide."""
        columns = zip(*self.sectors.values(), strict=True) if self.sectors else ((0.0,), (0.0,), (0.0,))
        low, best, high = (float(sum(c)) for c in columns)
        return low, best, high


def count_people(ctx: RunContext, extents: list[SectorExtent]) -> dict[str, tuple[float, float, float]]:
    assert ctx.pack.population is not None
    grid = ctx.pack.population
    return {
        e.sector.id: tuple(population_in(m, grid[e.sector.index]) for m in (e.inner, e.best, e.outer))  # type: ignore[misc]
        for e in extents
    }


def count_in_buildings(ctx: RunContext, extents: list[SectorExtent]) -> tuple[tuple[float, float, float], float]:
    """People in buildings that stand in water, and the percentage of residents with a mapped building."""
    assert ctx.pack.population is not None and ctx.pack.buildings is not None
    totals, mapped, residents = np.zeros(3), 0.0, 0.0
    for e in extents:
        grid = ctx.pack.population[e.sector.index]
        wet, covered = residents_of_buildings((e.inner, e.best, e.outer), grid, ctx.pack.buildings, e.sector)
        totals += wet
        mapped += covered
        residents += float(grid.sum())
    low, best, high = totals.tolist()
    return (low, best, high), 100 * mapped / max(residents, 1.0)


def run(ctx: RunContext, intake: Intake, awareness: Awareness) -> ExposureResult:
    out = ExposureResult()
    if not awareness.extents or not intake.has_population:
        ctx.findings.refuse(
            "Number of people exposed",
            "There is no flood map to compare with where people live"
            if not awareness.extents
            else "There is no population grid",
            "A mapped flood extent" if not awareness.extents else "A population grid such as WorldPop",
        )
        return out
    out.sectors = ctx.tools.call(AGENT, "exposure.population", extents=awareness.extents)
    assert ctx.pack.population is not None
    for extent in awareness.extents:
        low, best, high = out.sectors[extent.sector.id]
        evidence = ctx.store.add(
            EvidenceKind.POPULATION,
            source_id=f"worldpop-2017:{extent.sector.id}",
            title=f"People in flooded area, {extent.sector.name}",
            observed_at=ctx.pack.acquired("sar"),
            confidence=0.65,
            trust=Trust.DERIVED,
            geometry=extent.sector.polygon,
            payload={
                "facts": {
                    "people": best,
                    "people_low": low,
                    "people_high": high,
                    "residents": float(ctx.pack.population[extent.sector.index].sum()),
                },
                "sector": extent.sector.id,
                "note": "WorldPop is a modelled estimate of residents. Its own error is not part of the range.",
            },
            parents=(awareness.extent_evidence[extent.sector.id],),
        )
        out.evidence[extent.sector.id] = evidence.id
    if ctx.pack.buildings is not None:
        (low, best, high), percent = ctx.tools.call(AGENT, "exposure.homes", extents=awareness.extents)
        if percent:
            out.in_buildings, out.mapped_percent = (low, best, high), percent
            out.building_evidence = ctx.store.add(
                EvidenceKind.POPULATION,
                source_id="worldpop-2017:buildings",
                title="People in buildings that stand in water",
                observed_at=ctx.pack.acquired("sar"),
                confidence=0.5,
                trust=Trust.DERIVED,
                payload={
                    "facts": {
                        "people": best,
                        "people_low": low,
                        "people_high": high,
                        "residents_with_mapped_building_percent": round(percent, 1),
                    },
                    "method": "The residents of each population cell are shared equally between its mapped buildings.",
                    "note": "OpenStreetMap building coverage is incomplete, so the true number may be higher.",
                },
                parents=tuple(out.evidence.values()),
            ).id
    return out
