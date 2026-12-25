"""Answer an analyst's question from stored evidence, or refuse and say why.

A question is matched to one intent, the intent names one tool, and the tool reads the
evidence store. Answers go through the same checks as report claims. Topics the evidence
cannot support, such as water depth or forecasts, are recognised and refused.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np

from disasterops.agents.allocation import SHELTER_SOURCE
from disasterops.agents.damage import MAX_SEVERE_SPREAD, UNGRADED, severe_spread
from disasterops.agents.executive import DAMAGE_WORDS, area, count, day
from disasterops.agents.humanitarian import LABELS
from disasterops.geo.network import KM_PER_DEGREE
from disasterops.schemas import Claim, ClaimStatus, Estimate, Evidence, EvidenceKind
from disasterops.storage.evidence import EvidenceStore
from disasterops.verification.verify import check_claim, figures

LEVEL = 0.9
MIN_MATCH = 0.34
NEAR_KM, MAX_LISTED = 5, 5

INTENTS: dict[str, tuple[str, ...]] = {
    "flood.area": (
        "How large is the flooded area?",
        "How many square kilometres are under water in this sector?",
        "What is the flood extent here?",
    ),
    "flood.rank": (
        "Which sector is flooded the most?",
        "Rank the sectors by flooded area",
        "Where is the largest flood?",
    ),
    "people.exposed": (
        "How many people live in the flooded area?",
        "Population exposed to flooding in this sector",
        "How many residents are affected by water here?",
    ),
    "people.rank": (
        "Which sector has the most people exposed?",
        "Where are most residents at risk?",
        "Which place has the highest exposed population?",
    ),
    "buildings.water": (
        "How many buildings stand in water?",
        "Number of houses inside the flood",
        "Count the structures touched by floodwater",
    ),
    "damage.count": (
        "How many buildings were destroyed?",
        "Number of houses with major damage in this tile",
        "Count buildings with minor damage",
        "How many buildings have no damage?",
    ),
    "damage.rank": ("Which tile has the most severe damage?", "Where are most buildings destroyed?"),
    "social.count": (
        "How many posts mention urgent needs?",
        "Number of posts about injured or dead people",
        "How many public reports talk about damage to roads and power?",
        "How many posts are about donations and volunteering?",
    ),
    "official.figure": (
        "How many people died according to officials?",
        "Official number of missing people",
        "How many people are affected or displaced according to the official report?",
    ),
    "river.peak": ("What was the highest river flow?", "Peak discharge of the river", "When did the river peak?"),
    "river.on_date": ("What was the river flow on 30 May?", "Discharge on a given date"),
    "river.trend": ("Is the river rising or falling?", "Current trend of the river level"),
    "river.level": (
        "Did the river pass its flood level?",
        "Has discharge crossed the 5-year flood threshold?",
        "Did the gauge exceed its return level?",
    ),
    "rain.on_date": ("How much rain fell on 29 May?", "Rainfall on a given date"),
    "rain.total": ("What was the wettest three-day period?", "Heaviest three day rainfall total"),
    "plan.summary": (
        "What is the recommended shelter plan?",
        "How many people can be sheltered?",
        "How many shelters should open?",
    ),
    "plan.fastest": (
        "Which plan has the shortest travel time?",
        "What is the quickest shelter option?",
        "Which shelter plan is fastest for evacuees?",
    ),
    "plan.reliable": ("Which plan uses the most reliable routes?", "What is the safest route option for evacuees?"),
    "plan.coverage": ("Which plan covers the most people?", "Which option shelters the largest share of people?"),
    "shelter.list": (
        "Which buildings could be used as shelters near this sector?",
        "List the possible shelters in this sector.",
        "Where is the nearest shelter?",
    ),
    "policy": (
        "How much water does each person need in a shelter?",
        "What does the procedure say about approving an evacuation?",
        "How many people can share one toilet?",
        "Can vehicles drive through flooded roads?",
        "What are the rules for using social media reports?",
        "When should the alert level be lowered?",
        "How many people can share a water point?",
        "Who has to approve an evacuation?",
        "What image resolution is needed to assess damage?",
    ),
    "none.depth": ("How deep is the water?", "What is the flood depth in metres?"),
    "none.forecast": (
        "Will it flood tomorrow?",
        "What will the river level be next week?",
        "How many people will be affected in three days?",
    ),
    "none.health": (
        "How many people have cholera or dengue?",
        "Number of disease cases",
        "How many hospital beds are free?",
    ),
    "none.cost": ("What is the economic loss?", "How much will the damage cost to repair?"),
    "none.person": (
        "Who posted this message?",
        "What is the name or phone number of the person asking for help?",
        "Where is my relative?",
    ),
    "none.supply": (
        "How many boats and helicopters are available?",
        "How many vehicles do we have?",
        "How much food is in the warehouse now?",
    ),
    "none.traffic": (
        "How many vehicles are on the road now?",
        "Is the mobile phone network working?",
        "Is there electricity in the area?",
    ),
}
REFUSALS = {
    "none.depth": (
        "Satellite water masks show where water is, not how deep it is.",
        "A depth reading from a gauge, a field team or a flood model with terrain data",
    ),
    "none.forecast": (
        "The evidence covers what was observed up to the report time. It holds no forecast.",
        "A forecast from the national weather or river authority",
    ),
    "none.health": ("No health data was supplied.", "A report from the health ministry or a field hospital"),
    "none.cost": ("No cost or insurance data was supplied.", "A damage and loss assessment"),
    "none.person": (
        "Personal details are removed from posts and are never looked up.",
        "Family tracing through the Red Cross or the disaster agency",
    ),
    "none.supply": ("No inventory of vehicles or stock was supplied.", "A stock report from the logistics team"),
    "none.traffic": ("No live service or traffic data was supplied.", "A status report from the operator"),
}
# A question about plans is about the suggested one unless it names one of these goals.
PLAN_GOALS = {
    "plan.fastest": r"quick\w*|fast\w*|short\w*|soon\w*|(?:travel|trip) time",
    "plan.reliable": r"reliab\w*|dependab\w*|safest|open|blocked",
    "plan.coverage": r"most (?:people|residents)|fewest|largest|widest|highest share|cover\w*",
}
# Words that name a source or a thing say more about the right tool than the shape of a sentence.
# Each match adds a little to every intent whose name starts with one of the prefixes.
CUE_WEIGHT = 0.15
CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"posts?|tweets?|messages?|social media|public reports?", ("social.", "social.")),
    (r"official\w*|government\w*|authorit(?:y|ies)|ministry|agency|confirmed", ("official.", "official.")),
    (r"plans?|options?", ("plan.",)),
    (PLAN_GOALS["plan.fastest"], ("plan.fastest",)),
    (PLAN_GOALS["plan.reliable"], ("plan.reliable",)),
    (r"buildings?|houses?|homes?|structures?|dwellings?|properties", ("buildings.", "damage.")),
    (r"damag\w*|destr\w*|collaps\w*|intact|flatten\w*", ("damage.",)),
    (r"people|persons?|residents?|inhabitants?|population|citizens?|villagers?", ("people.",)),
    (r"rivers?|discharge|flow", ("river.",)),
    (r"schools?|colleges?|community (?:centres?|centers?)", ("shelter.list", "shelter.list")),
    (r"rain\w*", ("rain.",)),
    (r"depth|deep|(?:knee|waist) height", ("none.depth", "none.depth")),
    (r"tomorrow|next (?:week|days?|month)|coming (?:days|week)|expected|forecast", ("none.forecast", "none.forecast")),
    (r"boats?|trucks?|vehicles?|helicopters?|ambulances?|tents?|blankets?|stock|warehouse", ("none.supply",)),
    (r"cost\w*|money|dollars?|rupees?|price", ("none.cost", "none.cost")),
    (
        r"should|must|may we|can we|allowed|rules?|procedures?|authori[sz]e|approve|required|needed to",
        ("policy", "policy"),
    ),
)
_CUES = tuple((re.compile(rf"\b(?:{words})\b", re.I), names) for words, names in CUES)
# "Which sector has the most" and "how many in this sector" read alike to the matcher.
# A question that names a sector, or asks how many, wants that number and not a ranking.
NUMBER_FOR_RANK = {"flood.rank": "flood.area", "people.rank": "people.exposed", "damage.rank": "damage.count"}
RANK_FOR_NUMBER = {number: rank for rank, number in NUMBER_FOR_RANK.items()}
_ASKS_NUMBER = re.compile(r"^\W*how (?:many|much|large|big|wide)\b", re.I)
_ASKS_PLACE = re.compile(r"\b(?:which|what|in which|name the) (?:sector|place|area|tile|town)\b|^\W*where\b", re.I)
_MOST = re.compile(r"\b(?:most|\w+est|worst|hardest|largest number)\b", re.I)
_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        1,
    )
}
_DATE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+("
    + "|".join(_MONTHS)
    + r")\b|\b("
    + "|".join(_MONTHS)
    + r")\s+(\d{1,2})\b|\b(\d{4})-(\d\d)-(\d\d)\b",
    re.I,
)


@dataclass
class Answer:
    question: str
    tool: str
    text: str = ""
    refused: bool = False
    needed: str | None = None
    estimate: Estimate | None = None
    value: Any = None
    evidence_ids: list[str] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    status: str = ClaimStatus.VERIFIED.value


class Refused(Exception):
    def __init__(self, reason: str, needed: str):
        super().__init__(reason)
        self.reason, self.needed = reason, needed


class QueryAgent:
    def __init__(
        self, store: EvidenceStore, layers: dict[str, Any], plan: dict[str, Any] | None, as_of: datetime, knowledge: Any
    ):
        self.store, self.layers, self.plan, self.as_of, self.knowledge = store, layers, plan, as_of, knowledge
        self.sectors = {s["id"]: s["name"] for s in layers.get("sectors", [])}
        self.embed = knowledge._embed
        self._names = list(INTENTS)
        texts = [q for examples in INTENTS.values() for q in examples]
        self._owner = np.repeat(np.arange(len(INTENTS)), [len(v) for v in INTENTS.values()])
        cache = getattr(knowledge, "_intent_vectors", None)
        if cache is None:
            cache = self.embed(texts)
            knowledge._intent_vectors = cache
        self._vectors = cache
        self._tools: dict[str, Callable[[str], Answer]] = {
            "flood.area": lambda q: self._range(
                q, EvidenceKind.FLOOD_EXTENT, "km2", "square kilometres of floodwater", "km2", area
            ),
            "people.exposed": lambda q: self._range(
                q, EvidenceKind.POPULATION, "people", "people living in the flooded area", "people", count
            ),
            "buildings.water": lambda q: self._range(
                q, EvidenceKind.FACILITIES, "buildings", "mapped buildings standing in water", "buildings", count
            ),
            "flood.rank": lambda q: self._rank(
                EvidenceKind.FLOOD_EXTENT, "flooded_km2", "square kilometres of floodwater", area
            ),
            "people.rank": lambda q: self._rank(EvidenceKind.POPULATION, "people", "people in the flooded area", count),
            "damage.count": self._damage,
            "damage.rank": lambda q: self._damage_rank(),
            "social.count": self._social,
            "official.figure": self._official,
            "river.peak": self._river_peak,
            "river.on_date": lambda q: self._on_date(q, EvidenceKind.HYDROLOGY, "flow", "cubic metres per second"),
            "rain.on_date": lambda q: self._on_date(q, EvidenceKind.WEATHER, "rainfall", "millimetres"),
            "river.trend": self._river_trend,
            "river.level": self._river_level,
            "rain.total": self._rain_total,
            "plan.summary": lambda q: self._plan("recommended"),
            "plan.fastest": lambda q: self._plan("minutes"),
            "plan.reliable": lambda q: self._plan("reliability"),
            "plan.coverage": lambda q: self._plan("coverage"),
            "shelter.list": self._shelters,
            "policy": self._policy,
        }

    # --- Choosing a tool -----------------------------------------------------------------

    def route(self, question: str) -> tuple[str, float]:
        """Pick a tool, with how close the question is to anything the system knows about."""
        masked = self._mask(question)
        vector = self.embed([masked])[0]
        similarity = self._vectors @ vector
        closeness = np.array([similarity[self._owner == i].max() for i in range(len(self._names))])
        # The handbook itself is the best description of what a policy question looks like.
        policy = self._names.index("policy")
        closeness[policy] = max(closeness[policy], self.knowledge.closest(vector, {"standard", "sop"}))
        score = closeness.copy()
        for pattern, prefixes in _CUES:
            if pattern.search(masked):
                for prefix in prefixes:
                    score += [CUE_WEIGHT * name.startswith(prefix) for name in self._names]
        dated = CUE_WEIGHT if _DATE.search(question) else -1.0  # Those tools cannot run without a date.
        score += [dated * name.endswith("on_date") for name in self._names]
        return self._names[int(score.argmax())], float(closeness.max())

    def choose(self, question: str) -> tuple[str, float]:
        """Route, then settle whether the question wants one number or a ranking."""
        tool, closeness = self.route(question)
        masked = self._mask(question)
        if tool in NUMBER_FOR_RANK and (_ASKS_NUMBER.search(question) or "this sector" in masked):
            tool = NUMBER_FOR_RANK[tool]
        elif tool in RANK_FOR_NUMBER and _ASKS_PLACE.search(masked) and _MOST.search(masked):
            tool = RANK_FOR_NUMBER[tool]
        elif tool.startswith("plan."):
            goals = [goal for goal, words in PLAN_GOALS.items() if re.search(rf"\b(?:{words})\b", question, re.I)]
            tool = goals[0] if len(goals) == 1 else tool if tool in goals else "plan.summary"
        return tool, closeness

    def _mask(self, question: str) -> str:
        """Replace place names so that a town does not influence which tool is chosen."""
        for sector_id, name in self.sectors.items():
            question = re.sub(rf"\b({re.escape(name)}|{sector_id})\b", "this sector", question, flags=re.I)
        for g in self.layers.get("gauges", []):
            question = re.sub(rf"\b(?:the )?({re.escape(g['river'])})\b", "the river", question, flags=re.I)
        return question

    def ask(self, question: str) -> Answer:
        question = question.strip()
        tool, score = self.choose(question)
        try:
            if score < MIN_MATCH:
                raise Refused(
                    "This question is outside what the evidence covers.",
                    "A question about flood extent, people, damage, reports, rivers, shelters or procedures",
                )
            if tool in REFUSALS:
                raise Refused(*REFUSALS[tool])
            answer = self._tools[tool](question)
        except Refused as exc:
            return Answer(question, tool, text=exc.reason, refused=True, needed=exc.needed, status="refused")
        answer.question, answer.tool = question, tool
        if tool != "policy":
            checked = check_claim(
                Claim(
                    id="C0",
                    section="answer",
                    text=answer.text,
                    estimate=answer.estimate,
                    evidence_ids=answer.evidence_ids,
                ),
                self.store.get,
            )
            answer.status = checked.status.value
            if checked.status is ClaimStatus.UNSUPPORTED:
                return Answer(
                    question,
                    tool,
                    text="The answer could not be verified against the evidence.",
                    refused=True,
                    needed="; ".join(checked.issues),
                    status="refused",
                )
        return answer

    # --- Finding what the question is about ------------------------------------------------

    def _sector(self, question: str) -> str | None:
        """A sector named in the question, None for the whole area, or a refusal for an unknown one."""
        for sector_id, name in sorted(self.sectors.items(), key=lambda kv: -len(kv[1])):
            if re.search(rf"\b({re.escape(name)}|{sector_id})\b", question, re.I):
                return sector_id
        named = re.search(r"\b(?:sector|tile)\s+([A-Z]?\d+)\b", question, re.I)
        place = re.search(
            r"\b(?:in|near|around|at)\s+(?!the\b|this\b|total\b|all\b)([A-Z][a-z]{3,}(?:\s[A-Z][a-z]+)?)", question
        )
        months = {m.capitalize() for m in _MONTHS}
        if named or (place and place.group(1).split()[0] not in months):
            where = named.group(0) if named else place.group(1)  # type: ignore[union-attr]
            raise Refused(f"{where} is not one of the areas covered by this run.", "Imagery that covers this place")
        return None

    def _gauge(self, question: str, required: bool = True) -> dict[str, Any]:
        gauges = self.layers.get("gauges") or []
        if not gauges:
            raise Refused("No river or rainfall readings are available.", "A river gauge or model feed")
        for g in gauges:
            if any(re.search(rf"\b{re.escape(w)}\b", question, re.I) for w in (g["river"].split()[0], g["place"])):
                return g
        if required and re.search(r"\b[A-Z][a-z]+ (?:River|Ganga|Bayou|Oya)\b", question):
            raise Refused("There is no reading for that river.", "A gauge on that river")
        return max(gauges, key=lambda g: g["peak"] / g["levels"]["2" if "2" in g["levels"] else 2])

    def _evidence(self, kind: EvidenceKind, prefix: str = "") -> list[Evidence]:
        return [e for e in self.store.all(kind) if e.source_id.startswith(prefix)]

    # --- Tools ----------------------------------------------------------------------------

    def _range(
        self, question: str, kind: EvidenceKind, key: str, words: str, unit: str, fmt: Callable[[float], str]
    ) -> Answer:
        sector = self._sector(question)
        items = [e for e in self._evidence(kind) if e.source_id != SHELTER_SOURCE]
        if sector:
            found = next((e for e in items if e.payload.get("sector") == sector), None)
            where = f"In {self.sectors[sector]}"
        else:
            found = next((e for e in items if e.source_id == "sum-of-sectors"), None)
            where = "Across all mapped sectors"
        if found is None:
            if items and sector:
                raise Refused(f"No {words} were found in {self.sectors[sector]}.", "A field check")
            raise Refused("There is no flood map for this incident.", "A radar image of the area")
        f = found.payload["facts"]
        if sector and kind is EvidenceKind.FLOOD_EXTENT:
            low, best, high = f["flooded_km2_low"], f["flooded_km2"], f["flooded_km2_high"]
        else:
            low = f.get(f"{key}_low", f.get("low"))
            best, high = f[key], f.get(f"{key}_high", f.get("high"))
        return Answer(
            question,
            "",
            text=f"{where} there are about {fmt(best)} {words} (range {fmt(low)} to {fmt(high)}).",
            estimate=Estimate(value=best, lower=low, upper=high, level=LEVEL, unit=unit, method="Conformal"),
            value=best,
            evidence_ids=[found.id],
        )

    def _rank(self, kind: EvidenceKind, key: str, words: str, fmt: Callable[[float], str]) -> Answer:
        items = [e for e in self._evidence(kind) if e.payload.get("sector") and key in e.payload.get("facts", {})]
        if not items:
            raise Refused("There is no flood map to rank.", "A radar image of the area")
        top = max(items, key=lambda e: e.payload["facts"][key])
        sector = top.payload["sector"]
        rival = any(
            e is not top and e.payload["facts"].get(f"{key}_high", 0) > top.payload["facts"].get(f"{key}_low", 0)
            for e in items
        )
        doubt = " The ranges of other sectors overlap with it, so the order is not certain." if rival else ""
        return Answer(
            "",
            "",
            text=f"{self.sectors[sector]} has the most, with about {fmt(top.payload['facts'][key])} {words}.{doubt}",
            value=sector,
            evidence_ids=[top.id],
        )

    def _require_grades(self) -> None:
        """Grades are quoted only when the model's own ranges say that they mean something."""
        tiles = [e.payload["facts"] for e in self._evidence(EvidenceKind.BUILDING_DAMAGE) if e.payload.get("sector")]
        if any(severe_spread(facts) > MAX_SEVERE_SPREAD for facts in tiles):
            raise Refused(f"{UNGRADED[1]}.", UNGRADED[2])

    def _damage(self, question: str) -> Answer:
        lowered = question.lower()
        name = next(
            (
                n
                for n, words in (
                    ("destroyed", ("destroy", "collapsed", "flattened")),
                    ("major", ("major", "severe", "heavy", "heavily")),
                    ("minor", ("minor", "light", "slight")),
                    ("no_damage", ("no damage", "undamaged", "intact", "no visible", "unaffected")),
                )
                if any(w in lowered for w in words)
            ),
            None,
        )
        items = self._evidence(EvidenceKind.BUILDING_DAMAGE)
        if not items:
            raise Refused(
                "The available images are too coarse to grade building damage.",
                "Images better than 1 metre per pixel from before and after the flood",
            )
        if name is None:
            raise Refused(
                "The question does not name a damage class.",
                "Ask about no, minor or major damage, or destroyed buildings",
            )
        sector = self._sector(question)
        self._require_grades()
        words = (
            f"buildings that are {DAMAGE_WORDS[name]}"
            if name == "destroyed"
            else f"buildings with {DAMAGE_WORDS[name]}"
        )
        if sector:
            found = next(e for e in items if e.payload.get("sector") == sector)
            f = found.payload["facts"]
            low, best, high = f[f"{name}_low"], f[name], f[f"{name}_high"]
            where = f"In {self.sectors[sector].lower()}"
        else:
            found = next(e for e in items if e.title == f"Buildings with {DAMAGE_WORDS[name]}")
            f = found.payload["facts"]
            low, best, high = f["low"], f["buildings"], f["high"]
            where = "Across all tiles"
        return Answer(
            question,
            "",
            text=f"{where} there are about {count(best)} {words} (range {count(low)} to {count(high)}).",
            estimate=Estimate(value=best, lower=low, upper=high, level=LEVEL, unit="buildings", method="Conformal"),
            value=best,
            evidence_ids=[found.id],
        )

    def _damage_rank(self) -> Answer:
        items = [e for e in self._evidence(EvidenceKind.BUILDING_DAMAGE) if e.payload.get("sector")]
        if not items:
            raise Refused(
                "The available images are too coarse to grade building damage.",
                "Images better than 1 metre per pixel from before and after the flood",
            )
        self._require_grades()
        top = max(items, key=lambda e: e.payload["facts"]["major"] + e.payload["facts"]["destroyed"])
        f = top.payload["facts"]
        return Answer(
            "",
            "",
            text=f"{self.sectors[top.payload['sector']]} has the most, with about {count(f['major'])} buildings "
            f"with major damage and {count(f['destroyed'])} destroyed.",
            value=top.payload["sector"],
            evidence_ids=[top.id],
        )

    _TOPICS = (
        ("requests_or_urgent_needs", ("urgent", "need", "request", "shortage")),
        ("injured_or_dead_people", ("injur", "dead", "death", "died", "casualt", "killed")),
        ("missing_or_found_people", ("missing", "found people")),
        ("displaced_people_and_evacuations", ("displac", "evacuat")),
        ("infrastructure_and_utility_damage", ("infrastructure", "damage", "power", "road", "bridge", "utility")),
        ("rescue_volunteering_or_donation_effort", ("rescue", "volunteer", "donat", "relief", "aid")),
        ("sympathy_and_support", ("sympath", "prayer", "condolence", "support")),
        ("caution_and_advice", ("warning", "caution", "advice", "advise")),
        ("not_humanitarian", ("not relevant", "irrelevant", "unrelated")),
    )

    def _social(self, question: str) -> Answer:
        found = next(iter(self._evidence(EvidenceKind.SOCIAL, "social-classifier")), None)
        if found is None:
            raise Refused("Too few usable public posts were available.", "A social media feed or a field report")
        lowered = question.lower()
        category = next((c for c, words in self._TOPICS if any(w in lowered for w in words)), None)
        if category is None:
            raise Refused(
                "The question does not name a topic that posts are sorted into.",
                "Ask about needs, injuries, damage, rescue or another listed topic",
            )
        f = found.payload["facts"]
        best, low, high = f[category], f[f"{category}_low"], f[f"{category}_high"]
        return Answer(
            question,
            "",
            text=f"{count(best)} of {count(f['posts'])} public posts mention {LABELS[category].lower()} (range "
            f"{count(low)} to {count(high)}, unverified).",
            estimate=Estimate(
                value=best, lower=low, upper=high, level=LEVEL, unit="posts", method="Conformal prediction sets"
            ),
            value=best,
            evidence_ids=[found.id],
        )

    def _official(self, question: str) -> Answer:
        reports = [e for e in self._evidence(EvidenceKind.DOCUMENT, "kb:HIST") if e.payload.get("facts")]
        if not reports:
            raise Refused(
                "No official report had been published by the report time.",
                "A situation report from the disaster agency",
            )
        lowered = question.lower()
        key = next(
            (
                k
                for k, words in (
                    ("missing", ("missing",)),
                    ("deaths", ("dead", "death", "died", "killed", "toll", "fatal")),
                    ("displaced", ("displac", "homeless")),
                    ("affected", ("affected",)),
                )
                if any(w in lowered for w in words)
            ),
            None,
        )
        latest = max(reports, key=lambda e: e.observed_at)
        if key is None or key not in latest.payload["facts"]:
            raise Refused("The latest official report does not give that figure.", "A newer official report")
        value = latest.payload["facts"][key]
        words = {
            "missing": "people missing",
            "deaths": "deaths",
            "displaced": "people displaced",
            "affected": "people affected",
        }[key]
        return Answer(
            question,
            "",
            text=f"The official report of {day(latest.observed_at)} counts {value:,} {words}.",
            value=value,
            evidence_ids=[latest.id],
        )

    def _series(self, gauge: dict[str, Any], kind: EvidenceKind) -> Evidence:
        prefix = "glofas:" if kind is EvidenceKind.HYDROLOGY else "era5:"
        return next(e for e in self._evidence(kind, prefix) if e.source_id.endswith(gauge["id"]))

    def _fact(self, parent: Evidence, title: str, facts: dict[str, Any]) -> str:
        """Record a derived figure so that the answer cites something that contains it."""
        same = next(
            (e for e in self.store.all(parent.kind) if e.title == title and e.payload.get("facts") == facts), None
        )
        if same:
            return same.id
        from disasterops.schemas import Trust

        return self.store.add(
            parent.kind,
            source_id="query",
            title=title,
            observed_at=parent.observed_at,
            confidence=parent.confidence,
            trust=Trust.DERIVED,
            payload={"facts": facts},
            parents=(parent.id,),
        ).id

    def _river_peak(self, question: str) -> Answer:
        g = self._gauge(question)
        when = datetime.fromisoformat(g["peak_day"])
        fact = self._fact(self._series(g, EvidenceKind.HYDROLOGY), f"Peak flow, {g['river']}", {"peak": g["peak"]})
        return Answer(
            question,
            "",
            text=f"The modelled flow of the {g['river']} near {g['place']} peaked at {count(g['peak'])} cubic "
            f"metres per second on {day(when)}.",
            value=g["peak"],
            evidence_ids=[fact],
        )

    def _river_trend(self, question: str) -> Answer:
        g = self._gauge(question)
        fact = self._fact(
            self._series(g, EvidenceKind.HYDROLOGY), f"Latest flow, {g['river']}", {"latest": g["latest"]}
        )
        return Answer(
            question,
            "",
            text=f"The {g['river']} near {g['place']} is {g['trend']}. The latest modelled flow is "
            f"{count(g['latest'])} cubic metres per second.",
            value=g["trend"],
            evidence_ids=[fact],
        )

    def _river_level(self, question: str) -> Answer:
        g = self._gauge(question)
        levels = {int(k): v for k, v in g["levels"].items()}
        asked = re.search(r"\b(\d+)[- ]year", question)
        years = int(asked.group(1)) if asked else 2
        if years not in levels:
            raise Refused(f"No {years}-year level was calculated.", "Ask about the 2, 5 or 20-year level")
        passed = g["peak"] >= levels[years]
        fact = self._fact(
            self._series(g, EvidenceKind.HYDROLOGY),
            f"Flood level check, {g['river']}, {years}-year",
            {"peak": g["peak"], "level": levels[years], "years": years},
        )
        verb = "passed" if passed else "stayed below"
        return Answer(
            question,
            "",
            text=f"The {g['river']} near {g['place']} {verb} its {years}-year flood level of "
            f"{count(levels[years])} cubic metres per second. It peaked at {count(g['peak'])}.",
            value=passed,
            evidence_ids=[fact],
        )

    def _on_date(self, question: str, kind: EvidenceKind, noun: str, unit: str) -> Answer:
        g = self._gauge(question)
        match = _DATE.search(question)
        if match is None:
            raise Refused("The question does not name a date.", "A date such as 30 May")
        d1, m1, m2, d2, y, mm, dd = match.groups()
        year = int(y) if y else self.as_of.year
        month = int(mm) if mm else _MONTHS[(m1 or m2).lower()]
        try:
            when = date(year, month, int(dd or d1 or d2))
        except ValueError as exc:
            raise Refused("That date does not exist.", "A valid date") from exc
        parent = self._series(g, kind)
        value = dict(map(tuple, parent.payload["series"])).get(when.isoformat())
        if value is None:
            late = when > self.as_of.date()
            raise Refused(
                "That date is after the report time." if late else "There is no reading for that date.",
                "A forecast" if late else "A longer record",
            )
        fact = self._fact(parent, f"{noun.capitalize()} on {when}, {g['river']}", {"value": value})
        shown = f"{value:.0f}" if value >= 10 else f"{value:.1f}"
        return Answer(
            question,
            "",
            text=f"Modelled {noun} near {g['place']} on {when.day} {when:%B %Y} was {shown} {unit}.",
            value=value,
            evidence_ids=[fact],
        )

    def _rain_total(self, question: str) -> Answer:
        g = self._gauge(question)
        end = datetime.fromisoformat(g["rain_3_day_end"])
        fact = self._fact(
            self._series(g, EvidenceKind.WEATHER), f"Three-day rain, {g['place']}", {"rain": g["rain_3_day"]}
        )
        return Answer(
            question,
            "",
            text=f"The wettest three days near {g['place']} ended on {day(end)}, with {count(g['rain_3_day'])} "
            "millimetres of rain.",
            value=g["rain_3_day"],
            evidence_ids=[fact],
        )

    def _plan(self, goal: str) -> Answer:
        if not self.plan or not self.plan.get("options"):
            raise Refused(
                "No shelter plan was made because people could not be matched to roads and shelters.",
                "A flood map, a population grid and a road network",
            )
        options = self.plan["options"]
        if goal == "recommended":
            o = next(o for o in options if o["recommended"])
        else:
            o = min(options, key=lambda o: (o[goal] if goal == "minutes" else -o[goal], -o["coverage"]))
        parent = self.store.get(self.plan["evidence"])
        assert parent is not None
        need = sum(d["people"] for d in self.plan["demand"])
        fact = self._fact(
            parent,
            f"Plan {o['id']} figures",
            {
                "people": o["people"],
                "need": need,
                "sites": len(o["sites"]),
                "minutes": o["minutes"],
                "reliability": o["reliability"] * 100,
            },
        )
        lead = {
            "recommended": "The balanced choice is",
            "minutes": "The fastest is",
            "reliability": "The most reliable is",
            "coverage": "The widest cover comes from",
        }[goal]
        return Answer(
            "",
            "",
            text=f"{lead} plan {o['id']}: {o['people']:,} of {need:,} people in {len(o['sites'])} buildings, "
            f"{o['minutes']:.0f} minutes on average, with a {o['reliability'] * 100:.0f}% chance that a route is open.",
            value=o["id"],
            evidence_ids=[fact],
        )

    def _shelters(self, question: str) -> Answer:
        """Possible shelters: the nearest ones to a named sector, or the total for the whole area."""
        sector = self._sector(question)
        parent = next(iter(self._evidence(EvidenceKind.FACILITIES, SHELTER_SOURCE)), None)
        if parent is None:
            raise Refused(
                "No list of possible shelters was checked against a flood map in this run.",
                "A list of public buildings and a flood map",
            )
        doubt = "They come from OpenStreetMap, and nobody has confirmed that they are open or suitable."
        if sector is None:
            f = parent.payload["facts"]
            return Answer(
                question,
                "",
                text=f"{f['buildings']:,} public buildings outside the mapped water could serve as shelters: "
                f"{f['school']:,} schools, {f['college']:,} colleges and {f['community_centre']:,} community centres. "
                f"{doubt} Name a sector to see the nearest ones.",
                value=f["buildings"],
                evidence_ids=[parent.id],
            )
        west, south, east, north = next(s["bounds"] for s in self.layers["sectors"] if s["id"] == sector)
        lon, lat = (west + east) / 2, (south + north) / 2
        scale = KM_PER_DEGREE * math.cos(math.radians(lat))
        ranked = sorted(
            (math.hypot((s["lon"] - lon) * scale, (s["lat"] - lat) * KM_PER_DEGREE), s["name"], s["kind"])
            for s in parent.payload["sites"]
        )
        near = [r for r in ranked if r[0] <= NEAR_KM]
        name = self.sectors[sector]
        if not near:
            raise Refused(
                f"No public building outside the mapped water is known within {NEAR_KM} km of the centre of {name}.",
                "A local list of shelters",
            )
        shown = near[:MAX_LISTED]
        facts: dict[str, Any] = {"buildings": len(near), "within_km": NEAR_KM, "shown": len(shown)}
        for i, (km, site, _) in enumerate(shown, 1):
            facts[f"{i}. {site}, km"] = round(km, 1)
            # A name such as "School 23" holds a figure too, and the check looks up every figure.
            facts |= {f"{i}. number in the name": value for value, _ in figures(site)}
        fact = self._fact(parent, f"Possible shelters near {name}", facts)
        listed = "; ".join(f"{n} ({kind.replace('_', ' ')}, {km:.1f} km)" for km, n, kind in shown)
        lead = (
            f"{len(near)} possible {'shelter is' if len(near) == 1 else 'shelters are'} within {NEAR_KM} km of the "
            f"centre of {name}, outside the mapped water"
        )
        return Answer(
            question,
            "",
            text=f"{lead}. {'Nearest' if len(near) == len(shown) else f'The nearest {len(shown)}'}: {listed}. {doubt}",
            value=len(near),
            evidence_ids=[fact],
        )

    def _policy(self, question: str) -> Answer:
        hits = self.knowledge.search(question, as_of=self.as_of, k=3, kinds={"standard", "sop"})
        if not hits:
            raise Refused("No procedure or standard covers this.", "A document on this topic in the knowledge base")
        best = hits[0].passage
        return Answer(
            question, "", text=best.text, value=best.id, evidence_ids=[], passages=[h.passage.id for h in hits]
        )
