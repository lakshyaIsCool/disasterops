"""What an agent is allowed to touch: evidence, audit log and a fixed set of tools.

Agents never call models or data directly. Every call goes through :class:`ToolBox`,
which checks a per-agent allow list, enforces a call budget and writes the call to the
audit log.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from disasterops.config import Settings
from disasterops.data.pack import ScenarioPack
from disasterops.schemas import Conflict, Refusal, Severity
from disasterops.storage.audit import AuditLog
from disasterops.storage.evidence import EvidenceStore


class ToolDenied(PermissionError):
    """An agent asked for a tool outside its allow list."""


class BudgetExceeded(RuntimeError):
    """An agent used up its tool calls for this run."""


PERMISSIONS: dict[str, frozenset[str]] = {
    "situation_awareness": frozenset({"hydrology.return_levels", "flood.segment", "flood.optical_compare"}),
    "damage_assessment": frozenset({"damage.classify", "exposure.buildings"}),
    "humanitarian_signal": frozenset({"social.classify", "social.locate", "social.casualties"}),
    "population_exposure": frozenset({"exposure.population", "exposure.homes"}),
    "resource_allocation": frozenset({"roads.routes", "plan.optimise", "knowledge.search"}),
    "executive": frozenset({"knowledge.search", "narrative.draft"}),
    "analyst_query": frozenset({"knowledge.search"}),
}
DEFAULT_BUDGET = 24


class ToolBox:
    def __init__(self, audit: AuditLog, run_id: str, budget: int = DEFAULT_BUDGET):
        self._tools: dict[str, Callable[..., Any]] = {}
        self._audit, self._run_id, self._budget = audit, run_id, budget
        self._used: Counter[str] = Counter()
        self._lock = threading.Lock()
        self.trace: list[tuple[str, str]] = []

    def register(self, name: str, function: Callable[..., Any]) -> None:
        self._tools[name] = function

    def call(self, agent: str, tool: str, /, note: str = "", **arguments: Any) -> Any:
        if tool not in PERMISSIONS.get(agent, frozenset()):
            self._audit.append("tool.denied", actor=agent, run_id=self._run_id, tool=tool)
            raise ToolDenied(f"{agent} may not use {tool}")
        with self._lock:
            self._used[agent] += 1
            over = self._used[agent] > self._budget
            self.trace.append((agent, tool))
        if over:
            self._audit.append("tool.budget_exceeded", actor=agent, run_id=self._run_id, tool=tool)
            raise BudgetExceeded(f"{agent} exceeded {self._budget} tool calls")
        started = time.perf_counter()
        try:
            result = self._tools[tool](**arguments)
        except Exception as exc:
            self._audit.append("tool.failed", actor=agent, run_id=self._run_id, tool=tool, error=type(exc).__name__)
            raise
        elapsed = round((time.perf_counter() - started) * 1000)
        self._audit.append("tool.called", actor=agent, run_id=self._run_id, tool=tool, ms=elapsed, note=note)
        return result


class Models(Protocol):
    """Loads each model on first use; tests replace this with stubs."""

    @property
    def flood(self) -> Any: ...
    @property
    def damage(self) -> Any: ...
    @property
    def social(self) -> Any: ...


@dataclass
class Findings:
    """Conflicts and refusals collected from every agent, numbered in the order raised."""

    conflicts: list[Conflict] = field(default_factory=list)
    refusals: list[Refusal] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def conflict(
        self,
        kind: str,
        severity: Severity,
        summary: str,
        detail: str,
        evidence_ids: list[str],
        sector: str | None = None,
    ) -> None:
        with self._lock:
            self.conflicts.append(
                Conflict(
                    id=f"X-{len(self.conflicts) + 1:02d}",
                    kind=kind,
                    severity=severity,
                    summary=summary,
                    detail=detail,
                    evidence_ids=evidence_ids,
                    sector=sector,
                )
            )

    def refuse(self, topic: str, reason: str, needed: str, evidence_ids: list[str] | None = None) -> None:
        with self._lock:
            self.refusals.append(Refusal(topic=topic, reason=reason, needed=needed, evidence_ids=evidence_ids or []))


@dataclass
class RunContext:
    run_id: str
    pack: ScenarioPack
    settings: Settings
    store: EvidenceStore
    audit: AuditLog
    tools: ToolBox
    models: Models
    knowledge: Any
    findings: Findings = field(default_factory=Findings)
    results: dict[str, Any] = field(default_factory=dict)

    @property
    def as_of(self) -> datetime:
        return self.pack.as_of
