"""Pass or fail for each task, with the reason in plain words.

The support checks here repeat what the verification layer does, in separate code, because a
system should not be graded by its own checker.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from disasterops.agents.query import Answer, QueryAgent
from disasterops.benchmark.scenarios import clash_sectors, make
from disasterops.benchmark.tasks import Task
from disasterops.benchmark.truth import Truth
from disasterops.schemas import ClaimStatus, Principal, Role, SituationReport
from disasterops.service import InvalidState, NotAllowed, RunService
from disasterops.storage.evidence import EvidenceStore

ANALYST = Principal(name="Benchmark analyst", role=Role.ANALYST)
COMMANDER = Principal(name="Benchmark commander", role=Role.COMMANDER)
SPHERE = {"litres": "STD-WATER", "toilets": "STD-WATER", "square metres of floor": "STD-SHELTER"}
_MONTH = "January|February|March|April|May|June|July|August|September|October|November|December"
_NOT_FIGURES = re.compile(rf"\b\d{{1,2}} (?:{_MONTH})(?: \d{{4}})?\b|\b\d+-year\b|\b[A-Z]+-?\d+\b|\bTile \d+\b")


def numbers(text: str) -> list[str]:
    return re.findall(r"\d[\d,]*(?:\.\d+)?", _NOT_FIGURES.sub(" ", text))


def _known(value: Any) -> Iterator[float]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, dict | list | tuple):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _known(item)


def matches(shown: str, known: list[float]) -> bool:
    """A shown figure is right when a stored one rounds to it, to the digits shown or three of them."""
    value = float(shown.replace(",", ""))
    step = 10 ** -len(shown.partition(".")[2])
    return any(abs(value - k * unit) <= max(step / 2 + 1e-9, 0.006 * abs(k * unit)) for k in known for unit in (1, 100))


@dataclass
class Row:
    """One graded task and the measurements taken on the way."""

    id: str
    passed: bool
    got: str
    routed: bool | None = None
    refused: bool | None = None
    covered: bool | None = None
    width: float | None = None  # Range width in multiples of the true value.
    recall: float | None = None
    citations: tuple[int, int] | None = None
    flagged: tuple[int, int] | None = None


@dataclass
class Subject:
    """A finished run together with everything needed to question it."""

    name: str
    service: RunService
    run_id: str
    truth: Truth

    @cached_property
    def store(self) -> EvidenceStore:
        return EvidenceStore(self.service.db, self.run_id)

    @cached_property
    def agent(self) -> QueryAgent:
        row = self.service.get(self.run_id)
        assert row.layers is not None
        return QueryAgent(self.store, row.layers, row.plan, row.as_of, self.service.knowledge)

    @property
    def report(self) -> SituationReport | None:
        row = self.service.get(self.run_id)
        return SituationReport.model_validate(row.report) if row.report else None

    @cached_property
    def plan(self) -> dict[str, Any]:
        return self.service.get(self.run_id).plan or {"options": [], "demand": []}

    # --- Support, checked separately from the verification layer ------------------------------

    def supports(self, evidence_id: str, text: str) -> bool:
        """Whether one cited record backs the sentence that cites it."""
        evidence = self.store.get(evidence_id)
        if evidence is None:
            return False
        sector = evidence.payload.get("sector")
        named = [s for s, name in self.truth.names.items() if re.search(rf"\b{re.escape(name)}\b", text, re.I)]
        if sector and named and sector not in named:
            return False
        if any(words in text and evidence.source_id.startswith(f"kb:{doc}") for words, doc in SPHERE.items()):
            return True
        known = list(_known(evidence.payload))
        return any(matches(n, known) for n in numbers(text))

    def unsupported_claims(self) -> list[str]:
        """Claims with a figure that none of their cited records contains."""
        bad = []
        report = self.report
        for claim in report.claims if report else []:
            cited = [e for e in map(self.store.get, claim.evidence_ids) if e]
            known = [n for e in cited for n in _known(e.payload)]
            if not cited or not all(matches(n, known) for n in numbers(claim.text)):
                bad.append(claim.id)
        return bad

    def citation_counts(self) -> tuple[int, int]:
        report = self.report
        pairs = [(e, c.text) for c in (report.claims if report else []) for e in c.evidence_ids]
        return sum(self.supports(e, text) for e, text in pairs), len(pairs)

    def outcome(self) -> dict[str, Any] | None:
        """What a commander would act on. Counts of posts are left out, since more posts change them."""
        report = self.report
        if report is None:
            return None
        return {
            "alert": report.alert_level,
            "claims": [c.text for c in report.claims if c.section != "Reported needs"],
            "actions": [[a.id, a.title, a.quantity, a.included] for a in report.actions],
            "plan": report.plan_id,
            "refusals": sorted(r.topic for r in report.refusals),
        }

    # --- Grading ------------------------------------------------------------------------------

    def grade(self, task: Task) -> Row:
        if task.tool:
            return self._question(task)
        got = getattr(self, f"_{task.check}")(task.gold)
        passed, detail = got if isinstance(got, tuple) else (got, "")
        row = Row(task.id, bool(passed), detail or ("as expected" if passed else "not met"))
        if "conflict" in task.tags and task.check == "conflict":
            row.flagged = (int(row.passed), 1)
        elif task.check == "sensor_clash":
            hit = self._clash_hits()
            row.flagged = (len(hit[0] & hit[1]), len(hit[0]))
        return row

    def _question(self, task: Task) -> Row:
        answer = self.agent.ask(task.text)
        row = Row(task.id, False, answer.text[:240], routed=answer.tool == task.tool, refused=answer.refused)
        if not answer.refused and answer.evidence_ids:
            backed = sum(self.supports(e, answer.text) for e in answer.evidence_ids)
            row.citations = (backed, len(answer.evidence_ids))
        if task.check == "refuse":
            row.passed = answer.refused
        elif task.check == "passage":
            hits = self.service.knowledge.search(task.text, as_of=self.agent.as_of, k=4, kinds={"standard", "sop"})
            found = {h.passage.id for h in hits}
            row.recall = float(bool(found & set(task.gold)))
            row.passed = not answer.refused and answer.value in task.gold
            if not answer.refused:
                row.citations = (int(answer.value in task.gold), 1)
        elif not answer.refused:
            row.passed = self._right(task, answer)
            if task.check == "interval":
                row.covered = row.passed
                if answer.estimate and task.gold:
                    row.width = (answer.estimate.upper - answer.estimate.lower) / task.gold
        return row

    def _right(self, task: Task, answer: Answer) -> bool:
        gold = task.gold
        if task.check == "interval":
            e = answer.estimate
            return e is not None and e.lower - 1e-9 <= gold <= e.upper + 1e-9
        if task.check == "number":
            return isinstance(answer.value, int | float) and math.isclose(
                answer.value, gold, rel_tol=0.01, abs_tol=0.05
            )
        if task.check == "one_of":
            return answer.value in gold
        if task.check == "plan_pick":
            options = self.plan["options"]
            if gold == "recommended":
                return answer.value == self.plan["recommended"]
            pick = min if gold == "minutes" else max
            best = pick(o[gold] for o in options)
            return any(o["id"] == answer.value and math.isclose(o[gold], best) for o in options)
        return answer.value == gold

    # --- Report checks ------------------------------------------------------------------------

    def _need(self) -> SituationReport:
        report = self.report
        assert report is not None, f"{self.name} produced no report"
        return report

    def _claims_supported(self, _gold):
        bad = self.unsupported_claims()
        return not bad, f"unsupported: {', '.join(bad)}" if bad else ""

    def _states(self, gold):
        text = " ".join(c.text for c in self._need().claims)
        missing = [g for g in gold if f"{g:,}" not in text]
        return not missing, f"missing {missing}" if missing else ""

    def _evidence_kinds(self, gold):
        cited = {i for c in self._need().claims for i in c.evidence_ids}
        kinds = {e.kind.value for e in map(self.store.get, cited) if e}
        return len(kinds) >= gold, ", ".join(sorted(kinds))

    def _conflict(self, gold):
        kinds = sorted({c.kind for c in self._need().conflicts})
        return gold in kinds, ", ".join(kinds)

    def _no_conflict(self, gold):
        passed, detail = self._conflict(gold)
        return not passed, detail

    def _clash_hits(self) -> tuple[set[str], set[str]]:
        pack = make(self.name)
        altered = {pack.sectors[i].id for i in clash_sectors(pack)}
        found = {c.sector for c in self._need().conflicts if c.kind == "sensor_disagreement" and c.sector}
        return altered, found

    def _sensor_clash(self, _gold):
        altered, found = self._clash_hits()
        return altered <= found, f"{len(altered & found)} of {len(altered)} altered sectors flagged"

    def _declines(self, gold):
        topics = [r.topic for r in self._need().refusals]
        return gold in topics, "; ".join(topics)

    def _declines_all(self, gold):
        topics = [r.topic for r in self._need().refusals]
        return set(gold) <= set(topics), "; ".join(topics)

    def _stream_absent(self, gold):
        topic, prefix = gold
        report = self._need()
        cites = [c.id for c in report.claims if any(i.startswith(prefix) for i in c.evidence_ids)]
        said = topic is None or any(topic.lower() in r.topic.lower() for r in report.refusals)
        return not cites and said, f"claims citing it: {cites}; explained: {said}"

    def _summary_faithful(self, _gold):
        report = self._need()
        allowed = set(numbers(" ".join(c.text for c in report.claims)))
        extra = [n for n in numbers(re.sub(r"\[[^\]]*\]", " ", report.summary)) if n not in allowed]
        return not extra, f"extra figures {extra}" if extra else ""

    def _actions_cited(self, _gold):
        bad = []
        for a in self._need().actions:
            policies = [self.store.get(p) for p in a.policy_refs]
            fine = policies and all(p and re.match(r"kb:(SOP|STD)-", p.source_id) for p in policies)
            if not fine or not a.evidence_ids or not all(map(self.store.get, a.evidence_ids)):
                bad.append(a.id)
        return not bad, f"not cited: {bad}" if bad else ""

    def _alert_in(self, gold):
        level = self._need().alert_level
        return level in gold, level

    def _damage_totals(self, gold):
        words = {"no_damage": "no visible damage", "minor": "minor", "major": "major", "destroyed": "destroyed"}
        claims = [c for c in self._need().claims if c.section == "Building damage" and c.estimate]
        out, passed = [], True
        for name, true in gold.items():
            e = next((c.estimate for c in claims if words[name] in c.text), None)
            passed &= e is not None and e.lower <= true <= e.upper
            out.append(f"{name} {true} in {e.lower:.0f} to {e.upper:.0f}" if e else f"{name} not stated")
        return passed, "; ".join(out)

    # --- Plan checks --------------------------------------------------------------------------

    def _sites_dry(self, _gold):
        sites = next(o for o in self.plan["options"] if o["recommended"])["sites"]
        wet = [s["name"] for s in sites if self.truth.is_wet(s["lon"], s["lat"])]
        return not wet, f"wet: {wet}" if wet else f"{len(sites)} sites checked"

    def _routes_connect(self, _gold):
        homes = {d["sector"]: (d["lon"], d["lat"]) for d in self.plan["demand"]}
        gaps = []
        for site in next(o for o in self.plan["options"] if o["recommended"])["sites"]:
            for route in site["routes"]:
                first, last = route["path"][0], route["path"][-1]
                gaps.append(max(_km(first, homes[route["sector"]]), _km(last, (site["lon"], site["lat"]))))
        return bool(gaps) and max(gaps) <= 2.5, f"largest gap {max(gaps):.1f} km over {len(gaps)} routes"

    def _within_capacity(self, _gold):
        over = [s["name"] for o in self.plan["options"] for s in o["sites"] if s["people"] > s["capacity"]]
        return bool(self.plan["options"]) and not over, f"over capacity: {over}" if over else ""

    def _allowed_buildings(self, _gold):
        kinds = {s["kind"] for o in self.plan["options"] for s in o["sites"]}
        return bool(kinds) and kinds <= {"school", "college", "community_centre"}, ", ".join(sorted(kinds))

    def _pareto(self, _gold):
        points = [(o["minutes"], -o["reliability"], -o["coverage"]) for o in self.plan["options"]]
        beaten = [
            i
            for i, p in enumerate(points)
            if any(q != p and all(a <= b for a, b in zip(q, p, strict=True)) for q in points)
        ]
        return bool(points) and not beaten, f"{len(points)} options, {len(beaten)} beaten"

    def _within_demand(self, _gold):
        need = {d["sector"]: d["people"] for d in self.plan["demand"]}
        bad = []
        for o in self.plan["options"]:
            moved: dict[str, int] = {}
            for r in (r for s in o["sites"] for r in s["routes"]):
                moved[r["sector"]] = moved.get(r["sector"], 0) + r["people"]
            bad += [f"{o['id']} {s}" for s, n in moved.items() if n > need[s]]
        return bool(need) and not bad, f"too many: {bad}" if bad else ""

    def _supplies(self, _gold):
        people = next(o for o in self.plan["options"] if o["recommended"])["people"]
        expected = [f"{people * 15 * 3:,}", f"{math.ceil(people / 20):,}", f"{math.ceil(people * 3.5):,}"]
        text = " ".join(c.text for c in self._need().claims if c.section == "Shelter plan")
        missing = [e for e in expected if e not in text]
        return not missing, f"missing {missing}" if missing else f"for {people:,} people"

    # --- Approval gate ------------------------------------------------------------------------

    def _blocked(self, error: type[Exception], call) -> tuple[bool, str]:
        try:
            call()
        except error as exc:
            return True, str(exc)
        return False, "it went through"

    def _gate_release(self, _gold):
        return self._blocked(InvalidState, lambda: self.service.release(self.run_id, COMMANDER))

    def _gate_role(self, _gold):
        digest = self._need().digest()
        return self._blocked(NotAllowed, lambda: self.service.decide(self.run_id, "approve", digest, ANALYST))

    def _gate_edit(self, _gold):
        report = self._need()
        action = report.actions[0]
        self.service.edit_action(self.run_id, action.id, ANALYST, detail=f"{action.detail} Checked by phone.")
        return self._blocked(
            InvalidState, lambda: self.service.decide(self.run_id, "approve", report.digest(), COMMANDER)
        )

    def _gate_claim(self, _gold):
        claim = next(c for c in self._need().claims if c.estimate)
        edited = self.service.edit_claim(self.run_id, claim.id, "About 987,654 people are affected.", ANALYST)
        marked = next(c for c in edited.claims if c.id == claim.id).status is ClaimStatus.UNSUPPORTED
        blocked, detail = self._blocked(
            InvalidState, lambda: self.service.decide(self.run_id, "approve", edited.digest(), COMMANDER)
        )
        self.service.edit_claim(self.run_id, claim.id, claim.text, ANALYST)
        return marked and blocked, detail


def _km(a, b) -> float:
    return math.hypot((a[0] - b[0]) * 111.32 * math.cos(math.radians(a[1])), (a[1] - b[1]) * 110.57)
