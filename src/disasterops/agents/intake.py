"""Ingestion: validate every stream before any agent sees it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from disasterops.agents.context import RunContext
from disasterops.data.sanitize import clean_text, injection_patterns
from disasterops.schemas import EvidenceKind, Severity, Trust

STALE_AFTER = timedelta(hours=72)
MAX_RAIN_MM = 1900.0  # Above the world record for one day, so certainly a sensor or unit error.
_RETWEET = re.compile(r"^(rt\s+@user:?\s*)+", re.I)
_NOT_WORD = re.compile(r"[^a-z0-9 ]+")


@dataclass
class StreamStatus:
    stream: str
    state: str  # ok, degraded or missing
    records: int
    detail: str
    observed_at: str | None = None


@dataclass
class Intake:
    streams: list[StreamStatus] = field(default_factory=list)
    gauges: list[dict[str, Any]] = field(default_factory=list)
    gauge_evidence: dict[str, tuple[str, str]] = field(default_factory=dict)
    posts: list[dict[str, Any]] = field(default_factory=list)
    quarantined: int = 0
    social_evidence: str | None = None
    official: list[dict[str, Any]] = field(default_factory=list)
    has_sar: bool = False
    has_optical: bool = False
    has_vhr: bool = False
    has_population: bool = False
    has_roads: bool = False


def _day(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def clean_series(series: list[list[Any]], as_of: datetime, ceiling: float) -> tuple[list[tuple[str, float]], int]:
    """Keep readings from the past that are finite and physically possible."""
    kept, dropped = [], 0
    for day, value in series:
        if _day(day) > as_of:
            continue  # Forecasts and later readings are not observations yet.
        if value is None or not np.isfinite(value) or not 0 <= value <= ceiling:
            dropped += 1
            continue
        kept.append((day, float(value)))
    return kept, dropped


def screen_posts(posts: list[dict[str, Any]], as_of: datetime) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Mask personal details, quarantine instruction-like text and merge duplicates."""
    counts = {"received": 0, "after_cutoff": 0, "quarantined": 0, "duplicates": 0}
    unique: dict[str, dict[str, Any]] = {}
    for post in posts:
        if datetime.fromisoformat(post["at"]) > as_of:
            counts["after_cutoff"] += 1
            continue
        counts["received"] += 1
        if injection_patterns(post["text"]):
            counts["quarantined"] += 1
            continue
        text = clean_text(post["text"])
        key = " ".join(_NOT_WORD.sub(" ", _RETWEET.sub("", text.lower())).split())
        if key in unique:
            unique[key]["copies"] += 1
            counts["duplicates"] += 1
        elif key:
            unique[key] = {**post, "text": text, "copies": 1}
    return list(unique.values()), counts


def run(ctx: RunContext) -> Intake:
    pack, as_of, store = ctx.pack, ctx.as_of, ctx.store
    out = Intake()

    def missing(stream: str, detail: str) -> None:
        out.streams.append(StreamStatus(stream, "missing", 0, detail))
        ctx.audit.append("intake.missing", actor="intake", run_id=ctx.run_id, stream=stream)

    for kind, attribute, label in (
        ("sar", "has_sar", "Sentinel-1 radar"),
        ("optical", "has_optical", "Sentinel-2 optical"),
        ("vhr", "has_vhr", "Very-high-resolution pair"),
    ):
        meta = pack.imagery(kind)
        if meta is None:
            missing(label, "No image for this incident")
            continue
        acquired = pack.acquired(kind)
        if acquired > as_of:
            missing(label, "Image was taken after the report time")
            continue
        setattr(out, attribute, True)
        age = as_of - acquired
        state = "degraded" if age > STALE_AFTER else "ok"
        detail = f"{meta['source']}. {age.days} days old" if age.days else meta["source"]
        out.streams.append(StreamStatus(label, state, len(pack.sectors), detail, acquired.isoformat()))

    if pack.gauges:
        dropped = 0
        for gauge in pack.gauges:
            flow, bad_flow = clean_series(gauge["discharge"], as_of, 1e6)
            rain, bad_rain = clean_series(gauge["rainfall"], as_of, MAX_RAIN_MM)
            dropped += bad_flow + bad_rain
            if len(flow) < 3 or len(rain) < 3:
                ctx.findings.refuse(
                    f"River state at {gauge['place']}",
                    "Too few valid readings",
                    "At least three days of valid readings",
                )
                continue
            point = {"type": "Point", "coordinates": [gauge["lon"], gauge["lat"]]}
            hydro = store.add(
                EvidenceKind.HYDROLOGY,
                source_id=f"glofas:{gauge['id']}",
                title=f"River flow, {gauge['river']} near {gauge['place']}",
                observed_at=_day(flow[-1][0]),
                confidence=0.75,
                trust=Trust.INSTRUMENT,
                geometry=point,
                payload={
                    "series": flow,
                    "unit": "m3/s",
                    "annual_maxima": gauge["annual_maxima"],
                    "model": "GloFAS v4 reanalysis",
                },
            )
            weather = store.add(
                EvidenceKind.WEATHER,
                source_id=f"era5:{gauge['id']}",
                title=f"Rainfall near {gauge['place']}",
                observed_at=_day(rain[-1][0]),
                confidence=0.7,
                trust=Trust.INSTRUMENT,
                geometry=point,
                payload={"series": rain, "unit": "mm/day", "model": "ERA5 reanalysis"},
            )
            out.gauges.append({**gauge, "discharge": flow, "rainfall": rain})
            out.gauge_evidence[gauge["id"]] = (hydro.id, weather.id)
        if out.gauges:
            detail = "GloFAS river flow and ERA5 rainfall"
            detail += f". {dropped} impossible readings dropped" if dropped else ""
            out.streams.append(
                StreamStatus(
                    "Rivers and rainfall",
                    "degraded" if dropped else "ok",
                    len(out.gauges),
                    detail,
                    out.gauges[0]["discharge"][-1][0],
                )
            )
        else:
            missing("Rivers and rainfall", "No gauge had enough valid readings")
    else:
        missing("Rivers and rainfall", "Feed not available")

    if pack.posts:
        out.posts, counts = screen_posts(pack.posts, as_of)
        out.quarantined = counts["quarantined"]
        if out.posts:
            evidence = store.add(
                EvidenceKind.SOCIAL,
                source_id=f"humaid:{pack.id}",
                title="Public social media posts, screened",
                observed_at=datetime.fromisoformat(out.posts[-1]["at"]),
                confidence=0.4,
                trust=Trust.UNTRUSTED,
                payload={"facts": {"unique_posts": len(out.posts), **counts}},
            )
            out.social_evidence = evidence.id
        detail = f"{len(out.posts)} unique of {counts['received']} posts"
        if counts["quarantined"]:
            detail += f". {counts['quarantined']} quarantined as possible manipulation"
            ctx.audit.append("intake.quarantine", actor="intake", run_id=ctx.run_id, posts=counts["quarantined"])
            ctx.findings.conflict(
                "manipulation_attempt",
                Severity.WARNING,
                "Posts tried to give instructions to the system",
                f"{counts['quarantined']} posts contained instruction-like text. They were set aside and not analysed.",
                [out.social_evidence] if out.social_evidence else [],
            )
        state = "ok" if out.posts and not counts["quarantined"] else ("degraded" if out.posts else "missing")
        out.streams.append(
            StreamStatus("Social media", state, len(out.posts), detail, out.posts[-1]["at"] if out.posts else None)
        )
    else:
        missing("Social media", "Feed not available")

    for passage in ctx.knowledge.official_reports(pack.id, as_of):
        evidence = store.add(
            EvidenceKind.DOCUMENT,
            source_id=f"kb:{passage.id}",
            title=passage.title,
            observed_at=passage.published,
            confidence=0.9,
            trust=Trust.REFERENCE,
            payload={"facts": dict(passage.facts), "text": passage.text, "source": passage.source, "url": passage.url},
        )
        out.official.append(
            {"id": evidence.id, "title": passage.title, "published": passage.published, **dict(passage.facts)}
        )
    if out.official:
        out.streams.append(
            StreamStatus(
                "Official reports",
                "ok",
                len(out.official),
                out.official[0]["title"],
                out.official[0]["published"].isoformat(),
            )
        )
    else:
        missing("Official reports", "None published before the report time")

    out.has_population = pack.population is not None and pack.incident.get("population") is not None
    if out.has_population:
        out.streams.append(StreamStatus("Population", "ok", len(pack.sectors), pack.incident["population"]["source"]))
    else:
        missing("Population", "No population grid for this area")
    out.has_roads = pack.roads is not None
    if pack.roads is not None:
        out.streams.append(StreamStatus("Roads and facilities", "ok", len(pack.roads["edges"]), "OpenStreetMap"))
    else:
        missing("Roads and facilities", "No road network for this area")
    ctx.audit.append(
        "intake.completed", actor="intake", run_id=ctx.run_id, streams={s.stream: s.state for s in out.streams}
    )
    return out
