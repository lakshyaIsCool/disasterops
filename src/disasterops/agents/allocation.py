"""Resource Allocation Agent: shelter plans as a trade-off, not a single answer.

NSGA-II searches assignments of people to shelters and routes against three goals that
pull in different directions: travel time, the chance the route is open, and the share of
people served. The result is a Pareto front. The agent marks one balanced plan, and the
incident commander can pick another.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from disasterops.agents.awareness import Awareness
from disasterops.agents.context import RunContext
from disasterops.agents.exposure import ExposureResult
from disasterops.agents.intake import Intake
from disasterops.geo.extent import to_pixels
from disasterops.geo.network import RoadNetwork, Route
from disasterops.schemas import EvidenceKind, Trust

AGENT = "resource_allocation"
SHELTER_SOURCE = "openstreetmap:shelter-candidates"
SHELTER_KINDS = {"school": 300, "college": 400, "community_centre": 150}
FLOOR_M2 = 3.5
WATER_LITRES = 15
PEOPLE_PER_TOILET = 20
PEOPLE_PER_TAP = 250
WATER_DAYS = 3
SITE_RANGE = (4, 20)
SPARE_ROOM = 1.25
MAX_ROUTE_KM = 30
NEAREST = 6
MAX_GROUPS = 60
DEFAULT_DISPLACED_SHARE = 0.1


@dataclass
class Demand:
    sector: str
    name: str
    people: int
    lon: float
    lat: float


@dataclass
class Shelter:
    id: str
    name: str
    kind: str
    capacity: int
    lon: float
    lat: float


@dataclass
class PlanOption:
    id: str
    minutes: float
    reliability: float
    coverage: float
    people: int
    sites: list[dict[str, Any]]
    recommended: bool = False


@dataclass
class AllocationResult:
    demand: list[Demand] = field(default_factory=list)
    options: list[PlanOption] = field(default_factory=list)
    baseline: dict[str, float] | None = None
    recommended: str | None = None
    evidence: str | None = None
    assumption: str | None = None
    policies: dict[str, str] = field(default_factory=dict)
    supplies: dict[str, int] = field(default_factory=dict)

    def option(self, plan_id: str | None = None) -> PlanOption | None:
        wanted = plan_id or self.recommended
        return next((o for o in self.options if o.id == wanted), None)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def site_limit(people: int, capacity: np.ndarray) -> int:
    """How many shelters may open: room for everyone with a quarter spare, within what teams can staff."""
    low, high = SITE_RANGE
    return int(np.clip(math.ceil(people * SPARE_ROOM / np.median(capacity)), low, high))


class Problem:
    """People in groups of roughly equal size; each group picks a shelter and a route, or none.

    Gene 0 leaves the group unserved. Gene ``1 + 2k + r`` sends it to its k-th shelter by the
    fastest (r=0) or the most reliable (r=1) route.
    """

    def __init__(
        self,
        sizes: np.ndarray,
        shelter: np.ndarray,
        minutes: np.ndarray,
        reliability: np.ndarray,
        capacity: np.ndarray,
        max_sites: int | None = None,
    ):
        self.sizes, self.capacity = sizes, capacity
        self.max_sites = max_sites or site_limit(int(sizes.sum()), capacity)
        groups, choices = shelter.shape
        self.shelter = np.concatenate([np.full((groups, 1), -1), shelter], axis=1)
        self.minutes = np.concatenate([np.zeros((groups, 1)), minutes], axis=1)
        self.reliability = np.concatenate([np.zeros((groups, 1)), reliability], axis=1)
        self.choices = choices + 1

    def repair(self, genes: np.ndarray) -> np.ndarray:
        """Drop groups that overflow a shelter, need too many sites or have no route."""
        genes = genes.copy()
        n, groups = genes.shape
        rows = np.arange(n)
        left = np.tile(self.capacity.astype(float), (n, 1))
        opened = np.zeros_like(left, dtype=bool)
        for g in range(groups):
            site = self.shelter[g, genes[:, g]]
            want = site >= 0
            index = np.where(want, site, 0)
            is_open = opened[rows, index]
            ok = want & (left[rows, index] >= self.sizes[g]) & (is_open | (opened.sum(axis=1) < self.max_sites))
            genes[~ok, g] = 0
            left[rows[ok], index[ok]] -= self.sizes[g]
            opened[rows[ok], index[ok]] = True
        return genes

    def objectives(self, genes: np.ndarray) -> np.ndarray:
        """Mean minutes, mean chance of a blocked route and unserved share, all to be minimised."""
        pick = np.arange(genes.shape[1])
        served = genes > 0
        weight = served * self.sizes
        total = np.maximum(weight.sum(axis=1), 1e-9)
        minutes = (self.minutes[pick, genes] * weight).sum(axis=1) / total
        blocked = ((1 - self.reliability[pick, genes]) * weight).sum(axis=1) / total
        unserved = 1 - weight.sum(axis=1) / self.sizes.sum()
        nobody = ~served.any(axis=1)
        return np.column_stack([np.where(nobody, 1e3, minutes), np.where(nobody, 1.0, blocked), unserved])


def optimise(
    problem: Problem, seed: int = 7, population: int = 120, generations: int = 120
) -> tuple[np.ndarray, np.ndarray]:
    """Run NSGA-II and return the non-dominated genes and their objectives."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem as PymooProblem
    from pymoo.core.repair import Repair
    from pymoo.operators.crossover.ux import UniformCrossover
    from pymoo.operators.mutation.rm import ChoiceRandomMutation
    from pymoo.optimize import minimize

    groups = len(problem.sizes)

    class Wrapped(PymooProblem):
        def __init__(self) -> None:
            super().__init__(n_var=groups, n_obj=3, xl=0, xu=problem.choices - 1, vtype=int)

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = problem.objectives(x.astype(int))

    class Feasible(Repair):
        def _do(self, _problem, x, **kwargs):
            return problem.repair(x.astype(int))

    class IntegerMutation(ChoiceRandomMutation):
        """Replace a gene with a random valid choice."""

        def _do(self, _problem, x, random_state=None, **kwargs):
            rng = random_state or np.random.default_rng()
            change = rng.random(x.shape) < 1.5 / groups
            return np.where(change, rng.integers(0, problem.choices, x.shape), x)

    rng = np.random.default_rng(seed)
    start = rng.integers(0, problem.choices, (population, groups))
    start[0], start[1] = greedy(problem, "minutes"), greedy(problem, "reliability")
    result = minimize(
        Wrapped(),
        NSGA2(
            pop_size=population,
            sampling=problem.repair(start),
            crossover=UniformCrossover(prob=0.9),
            mutation=IntegerMutation(),
            repair=Feasible(),
            eliminate_duplicates=True,
        ),
        ("n_gen", generations),
        seed=seed,
    )
    genes, scores = np.atleast_2d(result.X).astype(int), np.atleast_2d(result.F)
    return genes, scores


def greedy(problem: Problem, goal: str) -> np.ndarray:
    """The obvious baseline: every group takes its best option while space lasts."""
    table = problem.minutes if goal == "minutes" else -problem.reliability
    genes = np.zeros(len(problem.sizes), dtype=int)
    left = problem.capacity.astype(float).copy()
    opened: set[int] = set()
    for g in range(len(problem.sizes)):
        for choice in np.argsort(table[g, 1:]) + 1:
            site = problem.shelter[g, choice]
            if site >= 0 and left[site] >= problem.sizes[g] and (site in opened or len(opened) < problem.max_sites):
                genes[g], left[site] = choice, left[site] - problem.sizes[g]
                opened.add(int(site))
                break
    return genes


def non_dominated(scores: np.ndarray) -> np.ndarray:
    better = (scores[:, None] <= scores[None]).all(-1) & (scores[:, None] < scores[None]).any(-1)
    return np.flatnonzero(~better.any(axis=0))


def balanced(scores: np.ndarray, weights: tuple[float, float, float] = (0.25, 0.3, 0.45)) -> int:
    """TOPSIS: closest to the best value on every goal and furthest from the worst.

    Ranges use fixed scales (one hour, certain blockage, nobody served), so the choice does
    not depend on which extreme plans happen to be on the front.
    """
    scaled = np.clip(scores / np.array([60.0, 1.0, 1.0]), 0, 1) * np.array(weights)
    to_best = np.linalg.norm(scaled, axis=1)
    to_worst = np.linalg.norm(np.array(weights) - scaled, axis=1)
    return int(np.argmax(to_worst / (to_best + to_worst)))


def find_demand(ctx: RunContext, awareness: Awareness, exposure: ExposureResult, share: float) -> list[Demand]:
    """People expected to need shelter per sector, planned on the upper bound."""
    assert ctx.pack.population is not None
    out = []
    for extent in awareness.extents:
        people = math.ceil(exposure.sectors[extent.sector.id][2] * share)
        if people < 5:
            continue
        grid = ctx.pack.population[extent.sector.index]
        cells = grid.shape[0]
        index = np.minimum((np.arange(extent.outer.shape[0]) * cells) // extent.outer.shape[0], cells - 1)
        flat = (index[:, None] * cells + index[None, :]).ravel()
        wet = (
            np.bincount(flat, weights=extent.outer.ravel().astype(float), minlength=cells * cells).reshape(cells, cells)
            * grid
        )
        rows, cols = np.indices(grid.shape)
        assert extent.sector.bounds is not None
        west, south, east, north = extent.sector.bounds
        lon = west + ((cols + 0.5) * wet).sum() / wet.sum() / cells * (east - west)
        lat = north - ((rows + 0.5) * wet).sum() / wet.sum() / cells * (north - south)
        out.append(Demand(extent.sector.id, extent.sector.name, people, float(lon), float(lat)))
    return out


def find_shelters(ctx: RunContext, awareness: Awareness) -> list[Shelter]:
    """Public buildings at least 100 m from any place where water cannot be ruled out."""
    from scipy.ndimage import binary_dilation

    sites = [f for f in ctx.pack.facilities if f["kind"] in SHELTER_KINDS]
    if not sites:
        return []
    lonlat = np.array([[f["lon"], f["lat"]] for f in sites])
    unsafe = np.zeros(len(sites), dtype=bool)
    for extent in awareness.extents:
        rows, cols, inside = to_pixels(lonlat, extent.sector)
        if inside.any():
            near = binary_dilation(extent.caution, iterations=10)
            unsafe[inside] |= near[rows[inside], cols[inside]]
    return [
        Shelter(f["id"], f["name"], f["kind"], SHELTER_KINDS[f["kind"]], f["lon"], f["lat"])
        for f, bad in zip(sites, unsafe, strict=True)
        if not bad
    ]


def plan_routes(
    network: RoadNetwork, demand: list[Demand], shelters: list[Shelter]
) -> list[list[tuple[int, Route, Route]]]:
    """For each demand point, its nearest reachable shelters with a fast and a reliable route."""
    here = np.array([[d.lon, d.lat] for d in demand])
    there = np.array([[s.lon, s.lat] for s in shelters])
    start, _ = network.nearest(here)
    end, gap = network.nearest(there)
    scale = np.array([np.cos(np.radians(here[:, 1].mean())), 1]) * 111.32
    distance = np.linalg.norm((here[:, None] - there[None]) * scale, axis=2)
    distance[:, gap > 0.5] = np.inf
    wanted = sorted({int(j) for row in distance for j in np.argsort(row)[: NEAREST * 3] if np.isfinite(row[j])})
    fast = network.routes(start, end[wanted], "time")
    safe = network.routes(start, end[wanted], "reliability")
    table = []
    for i in range(len(demand)):
        rows = [
            (j, fast[i][k], safe[i][k])
            for k, j in enumerate(wanted)
            if fast[i][k] is not None and safe[i][k] is not None and safe[i][k].km <= MAX_ROUTE_KM  # type: ignore[union-attr]
        ]
        rows.sort(key=lambda r: min(r[1].minutes, r[2].minutes))  # type: ignore[union-attr]
        table.append(rows[:NEAREST])
    return table  # type: ignore[return-value]


def build_problem(demand: list[Demand], table: list[list[tuple[int, Route, Route]]], shelters: list[Shelter]):
    """Split demand into groups and lay the options out as arrays."""
    size = max(20, math.ceil(sum(d.people for d in demand) / MAX_GROUPS * 1.3))
    sizes, owner = [], []
    for i, d in enumerate(demand):
        parts = max(1, round(d.people / size))
        sizes += [d.people // parts + (1 if p < d.people % parts else 0) for p in range(parts)]
        owner += [i] * parts
    shape = (len(sizes), NEAREST * 2)
    site, minutes, reliability = np.full(shape, -1), np.full(shape, 1e3), np.zeros(shape)
    for g, i in enumerate(owner):
        for k, (j, fast, safe) in enumerate(table[i]):
            for r, route in enumerate((fast, safe)):
                site[g, 2 * k + r], minutes[g, 2 * k + r], reliability[g, 2 * k + r] = (
                    j,
                    route.minutes,
                    route.reliability,
                )
    capacity = np.array([s.capacity for s in shelters])
    return Problem(np.array(sizes), site, minutes, reliability, capacity), owner


def describe(genes, scores, problem: Problem, owner, demand, table, shelters, name: str) -> PlanOption:
    """Turn genes back into sites, people and drawn routes."""
    sites: dict[int, dict[str, Any]] = {}
    for g, gene in enumerate(genes):
        if gene == 0:
            continue
        i, k, r = owner[g], (gene - 1) // 2, (gene - 1) % 2
        j, *routes = table[i][k]
        s = shelters[j]
        entry = sites.setdefault(j, {**asdict(s), "people": 0, "routes": {}})
        people = int(problem.sizes[g])
        entry["people"] += people
        key = f"{demand[i].sector}-{r}"
        leg = entry["routes"].setdefault(
            key,
            {
                "sector": demand[i].sector,
                "name": demand[i].name,
                "people": 0,
                "minutes": round(routes[r].minutes, 1),
                "km": round(routes[r].km, 1),
                "reliability": round(routes[r].reliability, 3),
                "choice": "reliable" if r else "fast",
                "path": [[round(x, 5), round(y, 5)] for x, y in routes[r].path],
            },
        )
        leg["people"] += people
    ordered = sorted(sites.values(), key=lambda s: -s["people"])
    for s in ordered:
        s["routes"] = list(s["routes"].values())
    return PlanOption(
        id=name,
        minutes=float(scores[0]),
        reliability=float(1 - scores[1]),
        coverage=float(1 - scores[2]),
        people=sum(s["people"] for s in ordered),
        sites=ordered,
    )


def supplies_for(people: int) -> dict[str, int]:
    return {
        "people": people,
        "floor_m2": math.ceil(people * FLOOR_M2),
        "water_litres": people * WATER_LITRES * WATER_DAYS,
        "water_days": WATER_DAYS,
        "toilets": math.ceil(people / PEOPLE_PER_TOILET),
        "taps": math.ceil(people / PEOPLE_PER_TAP),
    }


def pick_representatives(scores: np.ndarray, count: int = 12) -> list[int]:
    """Spread a readable number of plans over the front, always keeping the balanced one."""
    chosen = [balanced(scores)]
    scaled = (scores - scores.min(0)) / np.maximum(np.ptp(scores, axis=0), 1e-9)
    while len(chosen) < min(count, len(scores)):
        gap = np.linalg.norm(scaled[:, None] - scaled[chosen][None], axis=2).min(axis=1)
        if gap.max() < 0.02:
            break
        chosen.append(int(gap.argmax()))
    return chosen


POLICY_QUESTIONS = {
    "space": "covered living space per person in a shelter",
    "water": "litres of water per person per day in a shelter",
    "toilets": "people per toilet in a shelter",
    "site": "which buildings to choose as shelters outside the flood extent",
    "opening": "order of opening shelters, travel time and route reliability",
    "roads": "roads that cross mapped floodwater",
    "authority": "who can approve an evacuation or a resource movement",
}


def cite_policies(ctx: RunContext, agent: str, questions: dict[str, str], known: dict[str, str]) -> dict[str, str]:
    """Look up the rule behind each decision and store the passage as evidence."""
    out = {}
    by_passage: dict[str, str] = dict(known)
    for key, question in questions.items():
        hits = ctx.tools.call(agent, "knowledge.search", note=question, query=question, k=1, kinds={"standard", "sop"})
        if not hits:
            continue
        passage = hits[0].passage
        if passage.id not in by_passage:
            evidence = ctx.store.add(
                EvidenceKind.DOCUMENT,
                source_id=f"kb:{passage.id}",
                title=f"{passage.title}: {passage.heading}",
                observed_at=min(passage.published, ctx.as_of),
                confidence=0.95 if not passage.project_authored else 0.7,
                trust=Trust.REFERENCE,
                payload={
                    "text": passage.text,
                    "source": passage.source,
                    "url": passage.url,
                    "project_authored": passage.project_authored,
                },
            )
            by_passage[passage.id] = evidence.id
        out[key] = by_passage[passage.id]
    return out


def record_shelters(ctx: RunContext, shelters: list[Shelter], parents: tuple[str, ...]) -> None:
    """Keep the list of possible shelters, so that a person can ask which ones are near a place."""
    ctx.store.add(
        EvidenceKind.FACILITIES,
        source_id=SHELTER_SOURCE,
        title="Public buildings outside the mapped water",
        observed_at=ctx.as_of,
        confidence=0.4,
        trust=Trust.DERIVED,
        payload={
            "facts": {"buildings": len(shelters)} | {k: sum(s.kind == k for s in shelters) for k in SHELTER_KINDS},
            "sites": [{"name": s.name, "kind": s.kind, "lon": s.lon, "lat": s.lat} for s in shelters],
            "note": "Taken from OpenStreetMap. Nobody has confirmed that these buildings are open or suitable.",
        },
        parents=parents,
    )


def run(ctx: RunContext, intake: Intake, awareness: Awareness, exposure: ExposureResult) -> AllocationResult:
    out = AllocationResult()
    if not exposure.sectors or not intake.has_roads:
        ctx.findings.refuse(
            "Shelter and supply plan",
            "People cannot be matched to shelters without an exposure estimate and a road network",
            "A mapped flood extent, a population grid and roads",
        )
        return out
    out.policies = cite_policies(ctx, AGENT, POLICY_QUESTIONS, {})
    official = next((r for r in intake.official if r.get("displaced") and r.get("affected")), None)
    share = official["displaced"] / official["affected"] if official else DEFAULT_DISPLACED_SHARE
    out.demand = find_demand(ctx, awareness, exposure, share)
    shelters = find_shelters(ctx, awareness)
    if shelters:
        record_shelters(ctx, shelters, tuple(awareness.extent_evidence.values()))
    if not out.demand or not shelters:
        ctx.findings.refuse(
            "Shelter and supply plan",
            "No sector needs shelter or no safe public building was found",
            "Field confirmation",
        )
        return out
    assumption = ctx.store.add(
        EvidenceKind.ASSUMPTION,
        source_id="planning-assumptions",
        title="Planning assumptions",
        observed_at=ctx.as_of,
        confidence=0.4,
        trust=Trust.OPERATOR,
        payload={
            "facts": {
                "displaced_share_percent": share * 100,
                "max_sites": site_limit(sum(d.people for d in out.demand), np.array([s.capacity for s in shelters])),
                "water_days": WATER_DAYS,
                **SHELTER_KINDS,
            },
            "note": "Share of exposed people who need shelter"
            + (" follows the ratio in the latest official report" if official else " is a default")
            + ". Shelter capacity by building type is a placeholder until a team confirms it. "
            "Roads outside the imagery carry a small assumed chance of being blocked.",
        },
        parents=(official["id"],) if official else (),
    )
    out.assumption = assumption.id
    table = ctx.tools.call(
        AGENT,
        "roads.routes",
        note=f"{len(out.demand)} origins",
        demand=out.demand,
        shelters=shelters,
        extents=awareness.extents,
    )
    unreachable = [d.name for d, row in zip(out.demand, table, strict=True) if not row]
    if unreachable:
        ctx.findings.refuse(
            f"Road access to {', '.join(unreachable[:4])}",
            f"No mapped road reaches a shelter within {MAX_ROUTE_KM} km",
            "A local access check, boats or air support",
            [assumption.id],
        )
    problem, owner = build_problem(out.demand, table, shelters)
    genes, scores = ctx.tools.call(AGENT, "plan.optimise", note=f"{len(problem.sizes)} groups", problem=problem)
    keep = non_dominated(scores)
    genes, scores = genes[keep], scores[keep]
    chosen = pick_representatives(scores)
    best = chosen[0]
    for i in sorted(chosen, key=lambda i: scores[i][2]):
        option = describe(
            genes[i], scores[i], problem, owner, out.demand, table, shelters, f"P{len(out.options) + 1:02d}"
        )
        option.recommended = i == best
        out.options.append(option)
        if option.recommended:
            out.recommended = option.id
    nearest = problem.objectives(greedy(problem, "minutes")[None])[0]
    out.baseline = {
        "minutes": float(nearest[0]),
        "reliability": float(1 - nearest[1]),
        "coverage": float(1 - nearest[2]),
    }
    plan = out.option()
    assert plan is not None
    out.supplies = supplies_for(plan.people)
    evidence = ctx.store.add(
        EvidenceKind.PLAN,
        source_id="nsga2",
        title="Shelter plan options",
        observed_at=ctx.as_of,
        confidence=0.5,
        trust=Trust.DERIVED,
        payload={
            "facts": {
                **plan_facts(plan, sum(d.people for d in out.demand)),
                "options": len(out.options),
                **{f"supply_{k}": v for k, v in out.supplies.items()},
                "baseline_minutes": out.baseline["minutes"],
                "baseline_reliability_percent": out.baseline["reliability"] * 100,
            },
            "options": [{k: v for k, v in asdict(o).items() if k != "sites"} for o in out.options],
        },
        parents=(
            assumption.id,
            *sorted(set(out.policies.values())),
            *(exposure.evidence[d.sector] for d in out.demand),
        ),
    )
    out.evidence = evidence.id
    return out


def plan_facts(plan: PlanOption, demand: int) -> dict[str, float]:
    return {
        "people_served": plan.people,
        "people_in_need": demand,
        "sites": len(plan.sites),
        "coverage_percent": plan.coverage * 100,
        "minutes": plan.minutes,
        "reliability_percent": plan.reliability * 100,
        **{f"site_{i}_people": s["people"] for i, s in enumerate(plan.sites)},
        **{f"site_{i}_capacity": s["capacity"] for i, s in enumerate(plan.sites)},
    }
