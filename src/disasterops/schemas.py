"""Domain types shared by every layer.

The rule these types enforce: a number can only reach a report as an
:class:`Estimate` inside a :class:`Claim`, and a claim lists the evidence it rests on.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_json(value: Any) -> str:
    """Serialise deterministically so equal content always hashes equally."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class EvidenceKind(StrEnum):
    FLOOD_EXTENT = "flood_extent"
    OPTICAL_EXTENT = "optical_extent"
    BUILDING_DAMAGE = "building_damage"
    SOCIAL = "social"
    WEATHER = "weather"
    HYDROLOGY = "hydrology"
    POPULATION = "population"
    ROADS = "roads"
    FACILITIES = "facilities"
    DOCUMENT = "document"
    PLAN = "plan"
    ASSUMPTION = "assumption"


class Trust(StrEnum):
    """How far a source can be relied on before corroboration."""

    INSTRUMENT = "instrument"
    REFERENCE = "reference"
    DERIVED = "derived"
    UNTRUSTED = "untrusted"
    OPERATOR = "operator"


class Evidence(BaseModel):
    """One immutable, attributable piece of information."""

    model_config = ConfigDict(frozen=True)

    id: str
    run_id: str
    kind: EvidenceKind
    source_id: str
    title: str
    observed_at: datetime
    ingested_at: datetime = Field(default_factory=utcnow)
    confidence: float = Field(ge=0, le=1)
    trust: Trust
    payload: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, Any] | None = None
    parents: tuple[str, ...] = ()
    digest: str = ""


class Estimate(BaseModel):
    """A quantity with its uncertainty. ``value`` is never shown without the bounds."""

    value: float
    lower: float
    upper: float
    level: float = Field(gt=0, lt=1)
    unit: str
    method: str

    @model_validator(mode="after")
    def _ordered(self) -> Estimate:
        if not self.lower <= self.value <= self.upper:
            raise ValueError(f"estimate out of order: {self.lower} <= {self.value} <= {self.upper}")
        return self


class ClaimStatus(StrEnum):
    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    OVERRIDE = "override"


class Claim(BaseModel):
    id: str
    section: str
    text: str
    estimate: Estimate | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    status: ClaimStatus = ClaimStatus.UNSUPPORTED
    issues: list[str] = Field(default_factory=list)
    override_reason: str | None = None


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Conflict(BaseModel):
    id: str
    kind: str
    severity: Severity
    summary: str
    detail: str
    evidence_ids: list[str]
    sector: str | None = None


class Refusal(BaseModel):
    """A question the system declines to answer, and what would change that."""

    topic: str
    reason: str
    needed: str
    evidence_ids: list[str] = Field(default_factory=list)


class Action(BaseModel):
    """One recommended operation. Never leaves the system without human approval."""

    id: str
    kind: str
    title: str
    detail: str
    quantity: int | None = None
    unit: str | None = None
    location: dict[str, Any] | None = None
    policy_refs: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    included: bool = True


class SituationReport(BaseModel):
    run_id: str
    incident_id: str
    title: str
    as_of: datetime
    alert_level: str
    summary: str
    claims: list[Claim]
    conflicts: list[Conflict]
    refusals: list[Refusal]
    actions: list[Action]
    plan_id: str | None = None
    narrative_source: str = "template"

    def digest(self) -> str:
        """Hash of everything an approver signs off on."""
        return content_hash(self.model_dump(mode="json"))


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    MONITORING = "monitoring"
    AWAITING_APPROVAL = "awaiting_approval"
    CHANGES_REQUESTED = "changes_requested"
    REJECTED = "rejected"
    APPROVED = "approved"
    DISSEMINATED = "disseminated"
    FAILED = "failed"


class Role(StrEnum):
    ANALYST = "analyst"
    COMMANDER = "commander"


class Principal(BaseModel):
    name: str
    role: Role
