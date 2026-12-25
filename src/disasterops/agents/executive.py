"""Executive Agent: reconcile the specialists' findings into one report."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from disasterops.agents.allocation import AllocationResult, PlanOption, cite_policies, supplies_for
from disasterops.agents.awareness import Awareness
from disasterops.agents.context import RunContext
from disasterops.agents.damage import DamageResult
from disasterops.agents.exposure import ExposureResult
from disasterops.agents.humanitarian import NEED_CLASSES, HumanitarianResult
from disasterops.agents.intake import Intake
from disasterops.llm import LlmUnavailable
from disasterops.ml.damage import CLASSES as DAMAGE_CLASSES
from disasterops.schemas import Action, Claim, ClaimStatus, Conflict, Estimate, Severity, SituationReport
from disasterops.verification.verify import check_claim, check_narrative, check_report

log = logging.getLogger(__name__)
AGENT = "executive"
DAMAGE_WORDS = {
    "no_damage": "no visible damage",
    "minor": "minor damage",
    "major": "major damage",
    "destroyed": "destroyed",
}


def count(value: float) -> str:
    """Whole numbers with separators, rounded to three significant digits when large."""
    whole = round(value)
    if whole >= 1000:
        step = 10 ** (len(str(whole)) - 3)
        whole = round(whole / step) * step
    return f"{whole:,}"


def area(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def day(moment: datetime) -> str:
    return f"{moment.day} {moment:%B %Y}"


def listing(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class Draft:
    """Collects claims and numbers them in reading order."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, section: str, text: str, evidence: list[str], estimate: Estimate | None = None) -> None:
        self.claims.append(
            Claim(
                id=f"C{len(self.claims) + 1}",
                section=section,
                text=text,
                evidence_ids=list(dict.fromkeys(evidence)),
                estimate=estimate,
            )
        )


def _total(ctx: RunContext, title: str, facts: dict[str, Any], parents: list[str], kind) -> str:
    """Store a sum as its own evidence, so a total is as traceable as its parts."""
    from disasterops.schemas import Trust

    return ctx.store.add(
        kind,
        source_id="sum-of-sectors",
        title=title,
        observed_at=max(e.observed_at for e in (ctx.store.get(p) for p in parents) if e),
        confidence=0.6,
        trust=Trust.DERIVED,
        payload={"facts": facts, "method": "Sum of sector values. Bounds are summed too, so the range is wide."},
        parents=tuple(parents),
    ).id


def write_claims(
    ctx: RunContext,
    intake: Intake,
    awareness: Awareness,
    damage: DamageResult,
    needs: HumanitarianResult,
    exposure: ExposureResult,
    plan: AllocationResult,
) -> list[Claim]:
    from disasterops.schemas import EvidenceKind

    draft = Draft()
    level = ctx.settings.interval_level
    if intake.official:
        o = intake.official[0]
        parts = [
            f"{o[k]:,} {word}"
            for k, word in (
                ("affected", "people affected"),
                ("displaced", "displaced"),
                ("deaths", "deaths"),
                ("missing", "missing"),
            )
            if o.get(k)
        ]
        draft.add(
            "Situation", f"The latest official report, dated {day(o['published'])}, counts {listing(parts)}.", [o["id"]]
        )

    if awareness.extents:
        parents = [awareness.extent_evidence[e.sector.id] for e in awareness.extents]
        low, best, high = (sum(e.flooded_km2()[i] for e in awareness.extents) for i in range(3))
        total = _total(
            ctx,
            "Total mapped floodwater",
            {"km2": best, "km2_low": low, "km2_high": high, "sectors": len(parents)},
            parents,
            EvidenceKind.FLOOD_EXTENT,
        )
        draft.add(
            "Flood extent",
            f"Radar images from {day(ctx.pack.acquired('sar'))} show about {area(best)} square kilometres of "
            "floodwater outside "
            f"permanent water across {len(parents)} sectors (range {area(low)} to {area(high)}).",
            [total],
            Estimate(
                value=best,
                lower=low,
                upper=high,
                level=level,
                unit="km2",
                method="Conformal interval per sector, summed",
            ),
        )
        worst = sorted(awareness.extents, key=lambda e: -e.flooded_km2()[1])[:3]
        for e in worst[:1]:
            low, best, high = e.flooded_km2()
            draft.add(
                "Flood extent",
                f"The largest mapped flood is in {e.sector.name}, with about {area(best)} square kilometres "
                f"(range {area(low)} to {area(high)}).",
                [awareness.extent_evidence[e.sector.id]],
                Estimate(
                    value=best,
                    lower=low,
                    upper=high,
                    level=level,
                    unit="km2",
                    method="Conformalised quantile regression",
                ),
            )

    if exposure.sectors:
        low, best, high = exposure.total
        parents = list(exposure.evidence.values())
        total = _total(
            ctx,
            "Total people in flooded areas",
            {"people": best, "people_low": low, "people_high": high},
            parents,
            EvidenceKind.POPULATION,
        )
        draft.add(
            "People exposed",
            f"About {count(best)} people live inside the mapped flood area (range {count(low)} to {count(high)}).",
            [total],
            Estimate(
                value=best,
                lower=low,
                upper=high,
                level=level,
                unit="people",
                method="Flood interval mapped onto WorldPop, summed",
            ),
        )
        for sector_id, (low, best, high) in sorted(exposure.sectors.items(), key=lambda kv: -kv[1][1])[:3]:
            name = next(s.name for s in ctx.pack.sectors if s.id == sector_id)
            draft.add(
                "People exposed",
                f"In {name}, about {count(best)} people live inside the flood area (range {count(low)} to "
                f"{count(high)}).",
                [exposure.evidence[sector_id]],
                Estimate(
                    value=best,
                    lower=low,
                    upper=high,
                    level=level,
                    unit="people",
                    method="Flood interval mapped onto WorldPop",
                ),
            )

        if exposure.in_buildings:
            low, best, high = exposure.in_buildings
            draft.add(
                "People exposed",
                f"Buildings are mapped for {exposure.mapped_percent:.0f}% of the residents. Among these, "
                f"about {count(best)} people live in buildings that stand in floodwater (range {count(low)} to "
                f"{count(high)}).",
                [exposure.building_evidence],
                Estimate(
                    value=best,
                    lower=low,
                    upper=high,
                    level=level,
                    unit="people",
                    method="Flood interval mapped onto buildings and WorldPop",
                ),
            )

    if damage.method == "vhr" and damage.graded:
        for index, name in enumerate(DAMAGE_CLASSES):
            low, best, high = (sum(t.counts[name][i] for t in damage.tiles) for i in (1, 0, 2))
            facts = {
                "buildings": best,
                "low": low,
                "high": high,
                "assessed": sum(t.buildings for t in damage.tiles),
                "tiles": len(damage.tiles),
            }
            total = _total(
                ctx, f"Buildings with {DAMAGE_WORDS[name]}", facts, damage.evidence, EvidenceKind.BUILDING_DAMAGE
            )
            lead = (
                f"Of {facts['assessed']:,} buildings assessed in {facts['tiles']} image tiles, about"
                if index == 0
                else "About"
            )
            verb = "are" if name == "destroyed" else "have"
            draft.add(
                "Building damage",
                f"{lead} {count(best)} buildings {verb} {DAMAGE_WORDS[name]} (range {count(low)} to {count(high)}).",
                [total],
                Estimate(
                    value=best,
                    lower=low,
                    upper=high,
                    level=level,
                    unit="buildings",
                    method="Conformal count interval per tile, summed",
                ),
            )
    elif damage.method == "vhr":
        facts = {"buildings": sum(t.buildings for t in damage.tiles), "tiles": len(damage.tiles)}
        total = _total(ctx, "Buildings in the images", facts, damage.evidence, EvidenceKind.BUILDING_DAMAGE)
        draft.add(
            "Building damage",
            f"The images show {facts['buildings']:,} mapped buildings in {facts['tiles']} tiles. Their damage could "
            "not be graded reliably and needs a field survey.",
            [total],
        )
    elif damage.buildings_in_water and damage.evidence:
        low, best, high = (sum(v[i] for v in damage.buildings_in_water.values()) for i in range(3))
        total = _total(
            ctx,
            "Total mapped buildings in water",
            {"buildings": best, "low": low, "high": high},
            damage.evidence,
            EvidenceKind.FACILITIES,
        )
        draft.add(
            "Building damage",
            f"About {count(best)} mapped buildings stand in floodwater (range {count(low)} to {count(high)}). "
            "Their damage has not been graded.",
            [total],
            Estimate(
                value=best,
                lower=low,
                upper=high,
                level=level,
                unit="buildings",
                method="Flood interval mapped onto OpenStreetMap",
            ),
        )

    if needs.evidence:
        by_name = {c.category: c for c in needs.counts}
        for category in NEED_CLASSES:
            c = by_name[category]
            if c.value:
                draft.add(
                    "Reported needs",
                    f"{count(c.value)} of {count(needs.posts)} public posts mention {c.label.lower()} (range "
                    f"{count(c.lower)} to {count(c.upper)}, unverified).",
                    [needs.evidence],
                    Estimate(
                        value=c.value,
                        lower=c.lower,
                        upper=c.upper,
                        level=level,
                        unit="posts",
                        method="Conformal prediction sets",
                    ),
                )

    for g in sorted(awareness.gauges, key=lambda g: -g.exceeded)[:2]:
        if g.exceeded:
            fact = _gauge_fact(ctx, g)
            draft.add(
                "Rivers and rainfall",
                f"The modelled flow of the {g.river} near {g.place} peaked at {count(g.peak)} cubic metres per second, "
                f"above its {g.exceeded}-year flood level of {count(g.levels[g.exceeded])}, and is now {g.trend}.",
                [fact],
            )
    if awareness.gauges and not any(g.exceeded for g in awareness.gauges):
        g = max(awareness.gauges, key=lambda g: g.peak / g.levels[2])
        draft.add(
            "Rivers and rainfall",
            f"The river model puts the {g.river} near {g.place} at {count(g.peak)} cubic metres per second, "
            "below its 2-year flood level of "
            f"{count(g.levels[2])}. Other sources contradict this.",
            [_gauge_fact(ctx, g)],
        )

    option = plan.option()
    if option and plan.evidence:
        draft.claims += plan_claims(option, plan, start=len(draft.claims) + 1)
    return draft.claims


def _gauge_fact(ctx: RunContext, g) -> str:
    from disasterops.schemas import EvidenceKind, Trust

    parent = ctx.store.get(g.evidence[0])
    assert parent is not None
    return ctx.store.add(
        EvidenceKind.HYDROLOGY,
        source_id=f"return-levels:{g.id}",
        title=f"Flood levels, {g.river} near {g.place}",
        observed_at=parent.observed_at,
        confidence=0.6,
        trust=Trust.DERIVED,
        payload={
            "facts": {
                "peak": g.peak,
                "latest": g.latest,
                **{f"level_{t}_year": v for t, v in g.levels.items()},
                "years_2": 2,
                "years_5": 5,
                "years_20": 20,
            }
        },
        parents=(parent.id,),
    ).id


def plan_claims(option: PlanOption, plan: AllocationResult, start: int) -> list[Claim]:
    assert plan.evidence is not None
    need = sum(d.people for d in plan.demand)
    supplies = supplies_for(option.people)
    return [
        Claim(
            id=f"C{start}",
            section="Shelter plan",
            text=f"Plan {option.id} shelters {option.people:,} of {need:,} people expected to need it, in "
            f"{len(option.sites)} buildings. "
            f"The average trip takes {option.minutes:.0f} minutes and the average chance that a route is open "
            f"is {option.reliability * 100:.0f}%.",
            evidence_ids=[plan.evidence],
        ),
        Claim(
            id=f"C{start + 1}",
            section="Shelter plan",
            text=f"For {supplies['water_days']} days this needs {supplies['water_litres']:,} litres of water, "
            f"{supplies['toilets']} toilets and "
            f"{supplies['floor_m2']:,} square metres of floor space.",
            evidence_ids=[
                plan.evidence,
                *{plan.policies[k] for k in ("space", "water", "toilets") if k in plan.policies},
            ],
        ),
    ]


def plan_actions(option: PlanOption, plan: AllocationResult) -> list[Action]:
    """One action per shelter, plus supplies. All of them wait for approval."""
    assert plan.evidence is not None
    rules = [plan.policies[k] for k in ("site", "opening", "authority") if k in plan.policies]
    actions = [
        Action(
            id=f"A-{site['id']}",
            kind="open_shelter",
            title=f"Open {site['name']} as a shelter",
            detail=f"Receive people from {listing(sorted({r['name'] for r in site['routes']}))}. Confirm capacity "
            "and access before anyone travels.",
            quantity=site["people"],
            unit="people",
            location={"lat": site["lat"], "lon": site["lon"]},
            policy_refs=rules,
            evidence_ids=[plan.evidence, *([plan.assumption] if plan.assumption else [])],
        )
        for site in option.sites
    ]
    supplies = supplies_for(option.people)
    actions.append(
        Action(
            id="A-water",
            kind="deliver_supplies",
            title="Deliver drinking water to the open shelters",
            detail=f"Enough for {supplies['water_days']} days. Also place {supplies['toilets']} toilets and "
            f"{supplies['taps']} taps.",
            quantity=supplies["water_litres"],
            unit="litres",
            policy_refs=[plan.policies[k] for k in ("water", "toilets", "authority") if k in plan.policies],
            evidence_ids=[plan.evidence],
        )
    )
    return actions


def other_actions(
    ctx: RunContext, plan: AllocationResult, needs: HumanitarianResult, damage: DamageResult
) -> list[Action]:
    """Requests that close the gaps found in this run, each tied to the finding behind it."""
    rules = cite_policies(
        ctx,
        AGENT,
        {
            "gap": "posts report needs in places without satellite coverage",
            "stale": "river flow has risen since the satellite image was taken",
            "field": "send field teams to buildings graded major or destroyed",
            "warning": "content of a public warning message",
        },
        {e.source_id.removeprefix("kb:"): e.id for e in ctx.store.all() if e.source_id.startswith("kb:")},
    )
    actions = []
    kinds: dict[str, Conflict] = {}
    for conflict in ctx.findings.conflicts:
        kinds.setdefault(conflict.kind, conflict)
    if c := kinds.get("reports_outside_imagery"):
        names = [p["name"] for p in needs.places if not p["covered"]][:5]
        actions.append(
            Action(
                id="A-imagery",
                kind="request_information",
                title="Check the places outside the imagery",
                detail=f"Ask for new images or a ground check in {listing(names)}.",
                policy_refs=[rules["gap"]] if "gap" in rules else [],
                evidence_ids=[i for i in c.evidence_ids if i],
            )
        )
    if c := kinds.get("imagery_out_of_date"):
        actions.append(
            Action(
                id="A-newpass",
                kind="request_information",
                title="Request a newer radar image",
                detail="Rivers kept rising after the current image was taken.",
                policy_refs=[rules["stale"]] if "stale" in rules else [],
                evidence_ids=c.evidence_ids,
            )
        )
    if damage.method == "vhr" and not damage.graded:
        actions.append(
            Action(
                id="A-field",
                kind="field_assessment",
                title=f"Send field teams to survey damage in all {len(damage.tiles)} image tiles",
                detail="The images alone could not say which tile is worst.",
                policy_refs=[rules["field"]] if "field" in rules else [],
                evidence_ids=damage.evidence,
            )
        )
    elif damage.method == "vhr":
        worst = max(damage.tiles, key=lambda t: t.counts["major"][0] + t.counts["destroyed"][0])
        actions.append(
            Action(
                id="A-field",
                kind="field_assessment",
                title=f"Send a field team to tile {worst.tile[1:]} first",
                detail="It has the most buildings graded major or destroyed.",
                policy_refs=[rules["field"]] if "field" in rules else [],
                evidence_ids=[worst.evidence],
            )
        )
    return actions


def template_summary(claims: list[Claim]) -> str:
    """First claim of each section, each followed by its citation."""
    seen: set[str] = set()
    parts = []
    for claim in claims:
        if claim.section in seen or claim.status is ClaimStatus.UNSUPPORTED:
            continue
        seen.add(claim.section)
        parts.append(f"{claim.text.rstrip('.')} [{claim.id}].")
    return " ".join(parts)


def write_summary(ctx: RunContext, claims: list[Claim]) -> tuple[str, str]:
    """Use the language model's wording only when it passes the same checks as everything else."""
    verified = [c for c in claims if c.status is ClaimStatus.VERIFIED]
    if ctx.settings.llm_provider != "none" and verified:
        try:
            text = ctx.tools.call(AGENT, "narrative.draft", claims=verified)
            problems = check_narrative(text, verified)
            if not problems:
                return text, ctx.settings.llm_provider
            ctx.audit.append("narrative.rejected", actor=AGENT, run_id=ctx.run_id, problems=problems[:5])
        except LlmUnavailable as exc:
            ctx.audit.append("narrative.unavailable", actor=AGENT, run_id=ctx.run_id, reason=str(exc))
    return template_summary(claims), "template"


def run(ctx: RunContext) -> SituationReport:
    r = ctx.results
    claims = [
        check_claim(c, ctx.store.get)
        for c in write_claims(
            ctx, r["intake"], r["awareness"], r["damage"], r["humanitarian"], r["exposure"], r["allocation"]
        )
    ]
    summary, source = write_summary(ctx, claims)
    plan: AllocationResult = r["allocation"]
    option = plan.option()
    actions = (plan_actions(option, plan) if option else []) + other_actions(ctx, plan, r["humanitarian"], r["damage"])
    order = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
    report = SituationReport(
        run_id=ctx.run_id,
        incident_id=ctx.pack.id,
        title=ctx.pack.incident["title"],
        as_of=ctx.as_of,
        alert_level=r["awareness"].alert_level,
        summary=summary,
        claims=claims,
        conflicts=sorted(ctx.findings.conflicts, key=lambda c: order[c.severity]),
        refusals=ctx.findings.refusals,
        actions=actions,
        plan_id=option.id if option else None,
        narrative_source=source,
    )
    return check_report(report, ctx.store.get)
