"""Situation Awareness Agent: decide whether thresholds are crossed and map the water."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np

from disasterops.agents.context import RunContext
from disasterops.agents.intake import Intake
from disasterops.geo.extent import SectorExtent, sector_extent
from disasterops.schemas import EvidenceKind, Severity, Trust

AGENT = "situation_awareness"
RETURN_YEARS = (2, 5, 20)
HEAVY_RAIN_3_DAY_MM = 100.0
OBSERVED_FLOOD_SHARE = 0.01
SERIOUS_AFFECTED = 1000
MANY_POSTS = 50
EULER = 0.5772156649


def return_levels(annual_maxima: list[float], years: tuple[int, ...] = RETURN_YEARS) -> dict[int, float]:
    """Flood levels from a Gumbel fit (method of moments) to yearly peak flow."""
    values = np.asarray(annual_maxima, dtype=float)
    if values.size < 10:
        raise ValueError("at least 10 years are needed to estimate return levels")
    scale = values.std(ddof=1) * np.sqrt(6) / np.pi
    location = values.mean() - EULER * scale
    return {t: float(location - scale * np.log(-np.log(1 - 1 / t))) for t in years}


@dataclass
class GaugeState:
    id: str
    river: str
    place: str
    latest: float
    peak: float
    peak_day: str
    trend: str
    rain_3_day: float
    rain_3_day_end: str
    levels: dict[int, float]
    exceeded: int
    evidence: list[str]


@dataclass
class Awareness:
    alert_level: str = "Green"
    triggered: bool = False
    reasons: list[str] = field(default_factory=list)
    gauges: list[GaugeState] = field(default_factory=list)
    extents: list[SectorExtent] = field(default_factory=list)
    extent_evidence: dict[str, str] = field(default_factory=dict)
    optical_evidence: str | None = None


def gauge_state(gauge: dict[str, Any], levels: dict[int, float], evidence: list[str]) -> GaugeState:
    flow, rain = gauge["discharge"], [v for _, v in gauge["rainfall"]]
    peak_day, peak = max(flow, key=lambda item: item[1])
    change = flow[-1][1] - flow[-3][1]
    trend = "rising" if change > 0.03 * flow[-3][1] else "falling" if change < -0.03 * flow[-3][1] else "steady"
    sums = np.convolve(rain, np.ones(3), "valid")
    at = int(sums.argmax())
    return GaugeState(
        id=gauge["id"],
        river=gauge["river"],
        place=gauge["place"],
        latest=flow[-1][1],
        peak=peak,
        peak_day=peak_day,
        trend=trend,
        rain_3_day=float(sums[at]),
        rain_3_day_end=gauge["rainfall"][at + 2][0],
        levels=levels,
        exceeded=max((t for t, v in levels.items() if peak >= v), default=0),
        evidence=evidence,
    )


def segment(ctx: RunContext) -> list[SectorExtent]:
    """Run the flood model on every sector and convert the output into calibrated extents."""
    pack = ctx.pack
    assert pack.sar is not None and pack.permanent is not None
    chips = [np.where(chip == -990, np.nan, chip / 10).astype(np.float32) for chip in pack.sar]
    probabilities = ctx.models.flood.probabilities(chips)
    return [
        sector_extent(sector, p, np.isfinite(chip[0]), permanent, ctx.models.flood.calibration)
        for sector, p, chip, permanent in zip(pack.sectors, probabilities, chips, pack.permanent, strict=True)
    ]


def optical_compare(ctx: RunContext, extents: list[SectorExtent]) -> list[dict[str, Any]]:
    """Compare radar and optical water share over the cloud-free part of each sector."""
    pack = ctx.pack
    assert pack.optical is not None and pack.cloudy is not None
    rows = []
    for extent in extents:
        i = extent.sector.index
        clear = extent.valid & ~pack.cloudy[i]
        share = float(clear.mean())
        if share < 0.4:
            rows.append({"sector": extent.sector.id, "clear": share, "comparable": False})
            continue
        water = ~extent.permanent & clear
        seen = float((pack.optical[i] & water).sum() / clear.sum())
        low, best, high = (float((m & clear).sum() / clear.sum()) for m in (extent.inner, extent.best, extent.outer))
        rows.append(
            {
                "sector": extent.sector.id,
                "clear": share,
                "comparable": True,
                "optical": seen,
                "low": low,
                "best": best,
                "high": high,
            }
        )
    return rows


def run(ctx: RunContext, intake: Intake) -> Awareness:
    out = Awareness()
    rank = 0
    for gauge in intake.gauges:
        maxima = list(gauge["annual_maxima"].values())
        levels = ctx.tools.call(AGENT, "hydrology.return_levels", note=gauge["id"], annual_maxima=maxima)
        state = gauge_state(gauge, levels, list(intake.gauge_evidence[gauge["id"]]))
        out.gauges.append(state)
        if state.exceeded:
            rank = max(rank, {2: 1, 5: 2, 20: 3}[state.exceeded])
            out.reasons.append(f"{state.river} near {state.place} passed its {state.exceeded}-year flood level")
        if state.rain_3_day >= HEAVY_RAIN_3_DAY_MM:
            rank = max(rank, 1)
            out.reasons.append(f"{state.rain_3_day:.0f} mm of rain fell in three days near {state.place}")

    if intake.has_sar:
        out.extents = ctx.tools.call(AGENT, "flood.segment", note=f"{len(ctx.pack.sectors)} sectors")
        for extent in out.extents:
            low, best, high = extent.flooded_share()
            km2 = extent.flooded_km2()
            evidence = ctx.store.add(
                EvidenceKind.FLOOD_EXTENT,
                source_id=f"sentinel-1:{ctx.pack.id}:{extent.sector.id}",
                title=f"Radar flood extent, {extent.sector.name}",
                observed_at=ctx.pack.acquired("sar"),
                confidence=round(1 - min(0.9, high - low), 3),
                trust=Trust.DERIVED,
                geometry=extent.sector.polygon,
                payload={
                    "facts": {
                        "flooded_km2": km2[1],
                        "flooded_km2_low": km2[0],
                        "flooded_km2_high": km2[2],
                        "flooded_share": best,
                    },
                    "sector": extent.sector.id,
                    "model": "FloodNet (ConvNeXt), Sen1Floods11",
                },
            )
            out.extent_evidence[extent.sector.id] = evidence.id
        # Confirmed means the whole interval is above the limit; suggested means the best estimate is.
        confirmed, suggested = (sum(e.flooded_share()[i] >= OBSERVED_FLOOD_SHARE for e in out.extents) for i in (0, 1))
        if confirmed:
            rank = max(rank, 2)
            out.reasons.append(f"Radar confirms floodwater in {confirmed} of {len(out.extents)} sectors")
        elif suggested:
            rank = max(rank, 1)
            out.reasons.append(f"Radar suggests floodwater in {suggested} of {len(out.extents)} sectors")
        if intake.has_optical:
            _check_optical(ctx, out)
        _check_staleness(ctx, out)
    elif intake.has_vhr:
        rank = max(rank, 2)
        out.reasons.append("Post-event imagery was tasked for this incident")
        ctx.findings.refuse(
            "Flood extent",
            "There is no radar or optical water image for this incident",
            "A Sentinel-1 pass over the area",
        )
    else:
        ctx.findings.refuse("Flood extent", "No satellite image is available", "A Sentinel-1 pass over the area")

    official = next((r for r in intake.official if r.get("deaths") or r.get("affected", 0) >= SERIOUS_AFFECTED), None)
    if official:
        rank = max(rank, 2)
        toll = (
            f"{official['deaths']:,} deaths" if official.get("deaths") else f"{official['affected']:,} people affected"
        )
        published = official["published"]
        out.reasons.append(f"The official report of {published.day} {published:%B} counts {toll}")
        # Independent agreement: an image, an official report and the public point the same way.
        seen = any(e.flooded_share()[1] >= OBSERVED_FLOOD_SHARE for e in out.extents)
        if seen and len(intake.posts) >= MANY_POSTS:
            rank = 3
            out.reasons.append("Radar, an official report and public posts agree on widespread flooding")
    if official and out.gauges and not any(g.exceeded for g in out.gauges):
        ctx.findings.conflict(
            "river_model_missed_event",
            Severity.CRITICAL,
            "The river model shows no flood, but other sources do",
            f"All {len(out.gauges)} modelled rivers stay below their 2-year flood level, yet an official report counts "
            f"{official.get('deaths', 0)} deaths. Global river and rainfall models often miss short storms in "
            "small basins. "
            "Do not use these river readings to stand down.",
            [official["id"], *(g.evidence[0] for g in out.gauges)],
        )
    out.alert_level = ("Green", "Yellow", "Orange", "Red")[rank]
    out.triggered = rank >= 2
    ctx.audit.append(
        "alert.evaluated",
        actor=AGENT,
        run_id=ctx.run_id,
        level=out.alert_level,
        triggered=out.triggered,
        reasons=out.reasons,
    )
    return out


def _check_optical(ctx: RunContext, out: Awareness) -> None:
    rows = ctx.tools.call(AGENT, "flood.optical_compare", extents=out.extents)
    usable = [r for r in rows if r["comparable"]]
    evidence = ctx.store.add(
        EvidenceKind.OPTICAL_EXTENT,
        source_id=f"sentinel-2:{ctx.pack.id}",
        title="Optical water check against radar",
        observed_at=ctx.pack.acquired("optical"),
        confidence=0.6,
        trust=Trust.DERIVED,
        payload={"facts": {"sectors_compared": len(usable), "sectors_cloudy": len(rows) - len(usable)}, "rows": rows},
    )
    out.optical_evidence = evidence.id
    names = {s.id: s.name for s in ctx.pack.sectors}
    for row in usable:
        gap = max(row["low"] - row["optical"], row["optical"] - row["high"])
        if gap > 0.03:
            more = "more" if row["optical"] > row["high"] else "less"
            ctx.findings.conflict(
                "sensor_disagreement",
                Severity.WARNING if gap > 0.08 else Severity.INFO,
                f"Radar and optical disagree in {names[row['sector']]}",
                f"Optical shows {more} floodwater ({row['optical']:.0%}) than the radar range "
                f"({row['low']:.0%} to {row['high']:.0%}). "
                "The images are from different days and cloud or wet rice fields can cause this.",
                [out.extent_evidence[row["sector"]], evidence.id],
                sector=row["sector"],
            )


def _check_staleness(ctx: RunContext, out: Awareness) -> None:
    """Warn when rivers kept rising after the image that the flood map is based on."""
    taken = ctx.pack.acquired("sar")
    rose = []
    for gauge, state in zip(ctx.results["intake"].gauges, out.gauges, strict=True):
        before = [v for d, v in gauge["discharge"] if d <= taken.date().isoformat()]
        after = [v for d, v in gauge["discharge"] if d > taken.date().isoformat()]
        if before and after and max(after) > before[-1] * 1.1:
            rose.append((state, before[-1], max(after)))
    if rose:
        changes = "; ".join(f"{s.river} near {s.place} from {a:.0f} to {b:.0f}" for s, a, b in rose)
        ctx.findings.conflict(
            "imagery_out_of_date",
            Severity.WARNING,
            f"{len(rose)} of {len(out.gauges)} rivers rose after the radar image",
            f"Flow in cubic metres per second since the image date: {changes}. "
            "Treat the flood map as a lower limit near these rivers.",
            [*(s.evidence[0] for s, _, _ in rose), next(iter(out.extent_evidence.values()))],
        )
    if ctx.as_of - taken > timedelta(days=5):
        ctx.findings.refuse(
            "Current flood extent", "The latest radar image is more than five days old", "A new Sentinel-1 pass"
        )
