"""Humanitarian Signal Agent: what the public reports, treated as untrusted input."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from disasterops.agents.context import RunContext
from disasterops.agents.intake import Intake
from disasterops.ml.social import CLASSES
from disasterops.schemas import EvidenceKind, Severity, Trust

AGENT = "humanitarian_signal"
NEED_CLASSES = (
    "requests_or_urgent_needs",
    "injured_or_dead_people",
    "missing_or_found_people",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
)
LABELS = {
    "caution_and_advice": "Warnings and advice",
    "displaced_people_and_evacuations": "Displaced people",
    "infrastructure_and_utility_damage": "Damage to buildings and services",
    "injured_or_dead_people": "Injuries and deaths",
    "missing_or_found_people": "Missing or found people",
    "not_humanitarian": "Not relevant",
    "other_relevant_information": "Other relevant information",
    "requests_or_urgent_needs": "Urgent needs",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering and donations",
    "sympathy_and_support": "Sympathy and support",
}
_NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+)"
_DEATHS = (
    re.compile(
        _NUMBER + r"\s+(?:people\s+|persons\s+)?(?:are\s+|were\s+|have\s+|been\s+)*(?:dead|deaths?|killed|died|die)\b",
        re.I,
    ),
    re.compile(r"\b(?:death\s+toll|toll)\b[^.\d]{0,60}?" + _NUMBER, re.I),
)
_MISSING = re.compile(_NUMBER + r"\s+(?:people\s+|persons\s+)?(?:are\s+|still\s+)*missing\b", re.I)
_YEAR = range(1990, 2031)


@dataclass
class NeedCount:
    category: str
    label: str
    value: int
    lower: int
    upper: int


@dataclass
class HumanitarianResult:
    posts: int = 0
    counts: list[NeedCount] = field(default_factory=list)
    casualties: dict[str, dict[int, int]] = field(default_factory=dict)
    places: list[dict[str, Any]] = field(default_factory=list)
    evidence: str | None = None


def casualty_figures(posts: list[dict[str, Any]]) -> dict[str, dict[int, int]]:
    """Figures for deaths and missing people, with how many unique posts state each one."""
    found: dict[str, Counter[int]] = {"deaths": Counter(), "missing": Counter()}
    for post in posts:
        text = post["text"]
        for key, patterns in (("deaths", _DEATHS), ("missing", (_MISSING,))):
            values = {int(m.group(1).replace(",", "")) for p in patterns for m in p.finditer(text)}
            for value in values:
                if value > 0 and value not in _YEAR:
                    found[key][value] += 1
    return {k: dict(sorted(v.items())) for k, v in found.items()}


def locate(ctx: RunContext, posts: list[dict[str, Any]], categories: list[str]) -> list[dict[str, Any]]:
    """Match towns named in posts that report needs. Posts carry no coordinates of their own."""
    towns = [p for p in ctx.pack.places if p["place"] in ("city", "town") and len(p["name"]) >= 5]
    if not towns:
        return []
    patterns = [(t, re.compile(rf"\b{re.escape(t['name'])}", re.I)) for t in towns]
    hits: Counter[int] = Counter()
    for post, category in zip(posts, categories, strict=True):
        if category in ("not_humanitarian", "sympathy_and_support"):
            continue
        for i, (_, pattern) in enumerate(patterns):
            if pattern.search(post["text"]):
                hits[i] += 1
    out = []
    for i, count in hits.most_common(12):
        town = towns[i]
        covered = any(
            s.bounds and s.bounds[0] <= town["lon"] <= s.bounds[2] and s.bounds[1] <= town["lat"] <= s.bounds[3]
            for s in ctx.pack.sectors
        )
        out.append({"name": town["name"], "lat": town["lat"], "lon": town["lon"], "posts": count, "covered": covered})
    return out


def run(ctx: RunContext, intake: Intake) -> HumanitarianResult:
    out = HumanitarianResult(posts=len(intake.posts))
    if len(intake.posts) < ctx.settings.min_social_reports:
        ctx.findings.refuse(
            "Needs reported by the public",
            f"Only {len(intake.posts)} usable posts were found",
            f"At least {ctx.settings.min_social_reports} independent posts, or a field report",
        )
        return out
    texts = [p["text"] for p in intake.posts]
    probabilities, sets = ctx.tools.call(AGENT, "social.classify", note=f"{len(texts)} posts", texts=texts)
    guess = probabilities.argmax(axis=1)
    alone = sets.sum(axis=1) == 1
    for i, category in enumerate(CLASSES):
        value = int((guess == i).sum())
        lower, upper = int((alone & sets[:, i]).sum()), int(sets[:, i].sum())
        out.counts.append(NeedCount(category, LABELS[category], value, min(lower, value), max(upper, value)))
    out.casualties = ctx.tools.call(AGENT, "social.casualties", posts=intake.posts)
    out.places = ctx.tools.call(AGENT, "social.locate", posts=intake.posts, categories=[CLASSES[g] for g in guess])

    examples = {}
    for category in NEED_CLASSES:
        index = CLASSES.index(category)
        best = [int(i) for i in np.argsort(-probabilities[:, index])[:3] if guess[i] == index]
        examples[category] = [{"at": intake.posts[i]["at"], "text": intake.posts[i]["text"]} for i in best]
    facts: dict[str, Any] = {"posts": len(texts)}
    for c in out.counts:
        facts |= {c.category: c.value, f"{c.category}_low": c.lower, f"{c.category}_high": c.upper}
    for key, figures in out.casualties.items():
        if figures:
            facts |= {f"reported_{key}_low": min(figures), f"reported_{key}_high": max(figures)}
    evidence = ctx.store.add(
        EvidenceKind.SOCIAL,
        source_id=f"social-classifier:{ctx.pack.id}",
        title="Needs reported in public posts",
        observed_at=datetime.fromisoformat(intake.posts[-1]["at"]),
        confidence=round(float(probabilities.max(axis=1).mean()) * 0.6, 3),
        trust=Trust.UNTRUSTED,
        payload={
            "facts": facts,
            "casualty_figures": out.casualties,
            "places": out.places,
            "examples": examples,
            "model": "MiniLM fine-tuned on HumAID",
        },
        parents=(intake.social_evidence,) if intake.social_evidence else (),
    )
    out.evidence = evidence.id
    _check_casualties(ctx, intake, out)
    _check_coverage(ctx, out)
    return out


def _check_casualties(ctx: RunContext, intake: Intake, out: HumanitarianResult) -> None:
    deaths = {v: n for v, n in out.casualties.get("deaths", {}).items() if v >= 10}
    official = next((r for r in intake.official if r.get("deaths")), None)
    if len(deaths) < 2 or max(deaths) < 1.2 * min(deaths):
        return
    evidence = [out.evidence or ""]
    detail = f"Posts give {len(deaths)} different death tolls, from {min(deaths):,} to {max(deaths):,}. "
    if official:
        evidence.append(official["id"])
        detail += f"The latest official report counts {official['deaths']:,}, and this report quotes that figure."
    else:
        detail += "No official figure was available at the report time, so none is stated."
        ctx.findings.refuse(
            "Number of deaths",
            "Public posts disagree and no official figure was available",
            "A report from the disaster agency",
            evidence[:1],
        )
    ctx.findings.conflict(
        "casualty_figures_disagree", Severity.WARNING, "Reported death tolls disagree", detail, evidence
    )


def _check_coverage(ctx: RunContext, out: HumanitarianResult) -> None:
    if not out.places:
        if not ctx.pack.places:
            ctx.findings.refuse(
                "Where needs are reported",
                "Posts carry no coordinates and no place list covers this area",
                "Geotagged reports",
            )
        return
    gaps = [p for p in out.places if not p["covered"] and p["posts"] >= 2]
    if gaps:
        names = ", ".join(p["name"] for p in gaps[:5])
        ctx.findings.conflict(
            "reports_outside_imagery",
            Severity.WARNING,
            "People report needs where there is no image",
            f"Posts name {names}, which the radar sectors do not cover. No image does not mean no flooding.",
            [out.evidence or ""],
        )
