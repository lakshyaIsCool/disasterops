"""Runs, edits, approval and release. This is the only place a report can change state.

The rules that matter:

* Only a commander can approve, reject or release.
* An approval names the exact content it covers by hash. Any later edit voids it.
* A report with an unsupported claim cannot be approved.
* Release checks the approval again, against the report as stored at that moment.
"""

from __future__ import annotations

import base64
import io
import logging
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from sqlalchemy import select

from disasterops.agents import allocation, executive
from disasterops.agents.context import RunContext, ToolBox
from disasterops.agents.graph import STEPS, execute
from disasterops.config import Settings
from disasterops.data.pack import ScenarioPack, load_pack
from disasterops.ml.registry import ModelRegistry
from disasterops.schemas import ClaimStatus, Principal, Role, RunStatus, SituationReport, utcnow
from disasterops.storage.audit import AuditLog
from disasterops.storage.db import ApprovalRow, Database, RunRow
from disasterops.storage.evidence import EvidenceStore
from disasterops.verification.verify import check_claim, check_narrative

log = logging.getLogger(__name__)
EDITABLE = {RunStatus.AWAITING_APPROVAL, RunStatus.CHANGES_REQUESTED, RunStatus.APPROVED}


class NotAllowed(PermissionError):
    """The person's role does not permit this."""


class InvalidState(RuntimeError):
    """The run is not in a state where this is possible."""


class NotFound(LookupError):
    pass


def require(principal: Principal, role: Role) -> None:
    if principal.role is not role:
        raise NotAllowed(f"Only a {role.value} can do this")


class RunService:
    def __init__(self, settings: Settings, db: Database, models: Any = None, knowledge: Any = None):
        self.settings, self.db = settings, db
        self.audit = AuditLog(db)
        self.models = models or ModelRegistry(settings.artifact_dir / "models")
        self._knowledge = knowledge
        self._knowledge_lock = threading.Lock()
        self._state_lock = threading.RLock()
        # One run at a time: each one holds several models and image stacks in memory.
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="run")

    @property
    def knowledge(self):
        with self._knowledge_lock:
            if self._knowledge is None:
                from disasterops.retrieval.index import KnowledgeBase

                self._knowledge = KnowledgeBase(self.settings.knowledge_dir)
            return self._knowledge

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def recover(self) -> int:
        """Mark runs that a restart interrupted as failed, so none looks active forever."""
        with self.db.session() as session:
            rows = list(session.scalars(select(RunRow).where(RunRow.status.in_([RunStatus.QUEUED, RunStatus.RUNNING]))))
            for row in rows:
                row.status, row.error = RunStatus.FAILED, "The server stopped during this run. Start it again."
        for row in rows:
            self.audit.append("run.interrupted", actor="system", run_id=row.id)
        return len(rows)

    # --- Running ------------------------------------------------------------------------

    def start(self, incident_id: str, principal: Principal, without: tuple[str, ...] = (), wait: bool = False) -> str:
        try:
            pack = load_pack(incident_id)
        except KeyError as exc:
            raise NotFound(str(exc)) from exc
        if without:
            pack = pack.without(*without)
        run_id = self.create(pack, principal, without)
        future = self._pool.submit(self._guarded, run_id, pack)
        if wait:
            future.result()
        return run_id

    def create(self, pack: ScenarioPack, principal: Principal, without: tuple[str, ...] = ()) -> str:
        run_id = f"R{utcnow():%y%m%d}-{secrets.token_hex(3)}"
        steps = [{"id": key, "label": label, "state": "waiting", "seconds": None} for key, label in STEPS]
        with self.db.session() as session:
            session.add(
                RunRow(
                    id=run_id,
                    incident_id=pack.id,
                    status=RunStatus.QUEUED,
                    as_of=pack.as_of,
                    created_by=principal.name,
                    steps=steps,
                )
            )
        self.audit.append("run.created", actor=principal.name, run_id=run_id, incident=pack.id, without=list(without))
        return run_id

    def context(self, run_id: str, pack: ScenarioPack) -> RunContext:
        return RunContext(
            run_id=run_id,
            pack=pack,
            settings=self.settings,
            store=EvidenceStore(self.db, run_id),
            audit=self.audit,
            tools=ToolBox(self.audit, run_id),
            models=self.models,
            knowledge=self.knowledge,
        )

    def _guarded(self, run_id: str, pack: ScenarioPack) -> None:
        try:
            self.execute(run_id, pack)
        except Exception as exc:
            log.exception("run %s failed", run_id)
            self._update(run_id, status=RunStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            self.audit.append("run.failed", actor="system", run_id=run_id, error=type(exc).__name__)

    def execute(self, run_id: str, pack: ScenarioPack) -> RunContext:
        """Run the workflow to the approval gate. It cannot go any further on its own."""
        self._update(run_id, status=RunStatus.RUNNING)
        ctx = self.context(run_id, pack)

        def progress(step: str, state: str, seconds: float | None) -> None:
            with self._state_lock, self.db.session() as session:
                row = session.get(RunRow, run_id)
                assert row is not None
                row.steps = [
                    {**s, "state": state, "seconds": round(seconds, 1) if seconds is not None else None}
                    if s["id"] == step
                    else s
                    for s in row.steps
                ]

        results = execute(ctx, progress)
        report: SituationReport | None = results.get("executive")
        if report is None:
            self._update(run_id, status=RunStatus.MONITORING, layers=build_layers(ctx))
            self.audit.append(
                "run.monitoring", actor="situation_awareness", run_id=run_id, level=results["awareness"].alert_level
            )
            return ctx
        self._update(
            run_id,
            status=RunStatus.AWAITING_APPROVAL,
            report=report.model_dump(mode="json"),
            report_digest=report.digest(),
            plan=results["allocation"].as_dict() if results["allocation"].options else None,
            layers=build_layers(ctx),
        )
        self.audit.append(
            "report.submitted", actor="executive", run_id=run_id, digest=report.digest(), claims=len(report.claims)
        )
        return ctx

    # --- Reading ------------------------------------------------------------------------

    def _update(self, run_id: str, **values: Any) -> None:
        with self._state_lock, self.db.session() as session:
            row = session.get(RunRow, run_id)
            if row is None:
                raise NotFound(run_id)
            for key, value in values.items():
                setattr(row, key, value)

    def get(self, run_id: str) -> RunRow:
        with self.db.session() as session:
            row = session.get(RunRow, run_id)
        if row is None:
            raise NotFound(f"No run {run_id}")
        return row

    def recent(self, limit: int = 50) -> list[RunRow]:
        with self.db.session() as session:
            return [*session.scalars(select(RunRow).order_by(RunRow.created_at.desc()).limit(limit))]

    def report(self, run_id: str) -> SituationReport:
        row = self.get(run_id)
        if row.report is None:
            raise InvalidState("This run has no report")
        return SituationReport.model_validate(row.report)

    def approvals(self, run_id: str) -> list[dict[str, Any]]:
        with self.db.session() as session:
            rows = session.scalars(select(ApprovalRow).where(ApprovalRow.run_id == run_id).order_by(ApprovalRow.id))
            return [
                {
                    "decision": r.decision,
                    "digest": r.report_digest,
                    "by": r.decided_by,
                    "role": r.role,
                    "comment": r.comment,
                    "at": r.decided_at.isoformat(),
                }
                for r in rows
            ]

    # --- Editing ------------------------------------------------------------------------

    def _editable(self, run_id: str) -> tuple[RunRow, SituationReport]:
        row = self.get(run_id)
        if RunStatus(row.status) not in EDITABLE or row.report is None:
            raise InvalidState(f"A report that is {row.status.replace('_', ' ')} cannot be edited")
        return row, SituationReport.model_validate(row.report)

    def _save_edit(
        self,
        run_id: str,
        before: SituationReport,
        after: SituationReport,
        principal: Principal,
        what: str,
        **detail: Any,
    ):
        """Store an edited report. If its content changed, any approval stops counting."""
        if before.digest() == after.digest():
            return after
        was_approved = self.get(run_id).status == RunStatus.APPROVED
        self._update(
            run_id,
            report=after.model_dump(mode="json"),
            report_digest=after.digest(),
            status=RunStatus.AWAITING_APPROVAL,
        )
        self.audit.append(what, actor=principal.name, run_id=run_id, digest=after.digest(), **detail)
        if was_approved:
            self.audit.append(
                "approval.voided", actor="system", run_id=run_id, reason="The report changed after approval"
            )
        return after

    def edit_action(
        self,
        run_id: str,
        action_id: str,
        principal: Principal,
        *,
        included: bool | None = None,
        quantity: int | None = None,
        detail: str | None = None,
    ) -> SituationReport:
        with self._state_lock:
            _, report = self._editable(run_id)
            action = next((a for a in report.actions if a.id == action_id), None)
            if action is None:
                raise NotFound(f"No action {action_id}")
            changes: dict[str, Any] = {}
            if included is not None:
                changes["included"] = included
            if quantity is not None:
                if quantity < 0:
                    raise ValueError("Quantity cannot be negative")
                if action.kind == "open_shelter":
                    self._check_capacity(run_id, action_id, quantity)
                changes["quantity"] = quantity
            if detail is not None:
                changes["detail"] = detail.strip()
            edited = report.model_copy(
                update={"actions": [a.model_copy(update=changes) if a.id == action_id else a for a in report.actions]}
            )
            return self._save_edit(
                run_id, report, edited, principal, "action.edited", action=action_id, changes=changes
            )

    def _check_capacity(self, run_id: str, action_id: str, quantity: int) -> None:
        plan = self.get(run_id).plan or {}
        for option in plan.get("options", []):
            for site in option["sites"]:
                if f"A-{site['id']}" == action_id and quantity > site["capacity"]:
                    raise ValueError(f"{site['name']} holds {site['capacity']} people")

    def edit_claim(
        self, run_id: str, claim_id: str, text: str, principal: Principal, reason: str | None = None
    ) -> SituationReport:
        """Change a claim's wording. New figures need evidence, or a commander's stated reason."""
        with self._state_lock:
            _, report = self._editable(run_id)
            claim = next((c for c in report.claims if c.id == claim_id), None)
            if claim is None:
                raise NotFound(f"No claim {claim_id}")
            store = EvidenceStore(self.db, run_id)
            checked = check_claim(claim.model_copy(update={"text": text.strip(), "override_reason": None}), store.get)
            if checked.status is ClaimStatus.UNSUPPORTED and reason:
                require(principal, Role.COMMANDER)
                checked = checked.model_copy(update={"status": ClaimStatus.OVERRIDE, "override_reason": reason.strip()})
            claims = [checked if c.id == claim_id else c for c in report.claims]
            edited = _refresh_summary(report.model_copy(update={"claims": claims}))
            return self._save_edit(
                run_id,
                report,
                edited,
                principal,
                "claim.edited",
                claim=claim_id,
                status=checked.status.value,
                reason=reason,
            )

    def choose_plan(self, run_id: str, plan_id: str, principal: Principal) -> SituationReport:
        """Swap in another plan from the Pareto front and rebuild what depends on it."""
        with self._state_lock:
            row, report = self._editable(run_id)
            if row.plan is None:
                raise InvalidState("This run has no shelter plan")
            plan = _load_plan(row.plan)
            option = plan.option(plan_id)
            if option is None:
                raise NotFound(f"No plan {plan_id}")
            if plan_id == report.plan_id:
                return report
            store = EvidenceStore(self.db, run_id)
            assert plan.evidence is not None
            parent = store.get(plan.evidence)
            assert parent is not None
            chosen = store.add(
                parent.kind,
                source_id=f"plan-choice:{plan_id}",
                title=f"Plan {plan_id}, chosen by {principal.name}",
                observed_at=parent.observed_at,
                confidence=parent.confidence,
                trust=parent.trust,
                payload={
                    "facts": {
                        **allocation.plan_facts(option, sum(d.people for d in plan.demand)),
                        **{f"supply_{k}": v for k, v in allocation.supplies_for(option.people).items()},
                    }
                },
                parents=(plan.evidence,),
            )
            plan.evidence = chosen.id
            kept = [c for c in report.claims if c.section != "Shelter plan"]
            fresh = [check_claim(c, store.get) for c in executive.plan_claims(option, plan, start=len(kept) + 1)]
            others = [a for a in report.actions if a.kind not in ("open_shelter", "deliver_supplies")]
            edited = _refresh_summary(
                report.model_copy(
                    update={
                        "claims": kept + fresh,
                        "actions": executive.plan_actions(option, plan) + others,
                        "plan_id": plan_id,
                    }
                )
            )
            return self._save_edit(run_id, report, edited, principal, "plan.chosen", plan=plan_id)

    # --- Deciding -----------------------------------------------------------------------

    def decide(self, run_id: str, decision: str, digest: str, principal: Principal, comment: str = "") -> str:
        """Record a commander's decision on one exact version of the report."""
        require(principal, Role.COMMANDER)
        target = {
            "approve": RunStatus.APPROVED,
            "reject": RunStatus.REJECTED,
            "request_changes": RunStatus.CHANGES_REQUESTED,
        }.get(decision)
        if target is None:
            raise ValueError(f"Unknown decision {decision}")
        if target is not RunStatus.APPROVED and not comment.strip():
            raise ValueError("Give a reason so the team knows what to fix")
        with self._state_lock:
            row = self.get(run_id)
            if row.status not in (RunStatus.AWAITING_APPROVAL, RunStatus.CHANGES_REQUESTED):
                raise InvalidState(f"This report is {row.status.replace('_', ' ')}")
            report = self.report(run_id)
            if digest != report.digest():
                raise InvalidState("The report changed after you opened it. Review the new version.")
            if target is RunStatus.APPROVED and (
                bad := [c.id for c in report.claims if c.status is ClaimStatus.UNSUPPORTED]
            ):
                raise InvalidState(f"Fix or override unsupported claims first: {', '.join(bad)}")
            with self.db.session() as session:
                session.add(
                    ApprovalRow(
                        run_id=run_id,
                        decision=decision,
                        report_digest=digest,
                        decided_by=principal.name,
                        role=principal.role.value,
                        comment=comment.strip(),
                    )
                )
            self._update(run_id, status=target)
            self.audit.append(
                f"decision.{decision}", actor=principal.name, run_id=run_id, digest=digest, comment=comment.strip()
            )
            return target

    def release(self, run_id: str, principal: Principal) -> dict[str, Any]:
        """Release an approved report. This is a drill system, so nothing is sent outside it."""
        require(principal, Role.COMMANDER)
        with self._state_lock:
            row = self.get(run_id)
            report = self.report(run_id)
            approval = next((a for a in reversed(self.approvals(run_id)) if a["decision"] == "approve"), None)
            if row.status != RunStatus.APPROVED or approval is None or approval["digest"] != report.digest():
                self.audit.append("release.blocked", actor=principal.name, run_id=run_id, status=row.status)
                raise InvalidState("Only the exact version a commander approved can be released")
            self._update(run_id, status=RunStatus.DISSEMINATED)
            self.audit.append(
                "report.released",
                actor=principal.name,
                run_id=run_id,
                digest=report.digest(),
                actions=[a.id for a in report.actions if a.included],
            )
        return {"digest": approval["digest"], "approved_by": approval["by"], "released_at": utcnow().isoformat()}


def _refresh_summary(report: SituationReport) -> SituationReport:
    """Rebuild the summary when it no longer matches the claims it cites."""
    if check_narrative(report.summary, report.claims):
        return report.model_copy(
            update={"summary": executive.template_summary(report.claims), "narrative_source": "template"}
        )
    # The template repeats claim text, so it must follow every wording change.
    if report.narrative_source == "template":
        return report.model_copy(update={"summary": executive.template_summary(report.claims)})
    return report


def _load_plan(data: dict[str, Any]) -> allocation.AllocationResult:
    return allocation.AllocationResult(
        **{
            **data,
            "demand": [allocation.Demand(**d) for d in data["demand"]],
            "options": [allocation.PlanOption(**o) for o in data["options"]],
        }
    )


# --- Map layers -------------------------------------------------------------------------


def _mask_png(extent) -> str:
    """Three nested masks as one transparent image.

    The web page tells the kinds of water apart by these four opacities and applies its own colours.
    """
    from PIL import Image

    rgba = np.zeros((*extent.outer.shape, 4), np.uint8)
    for mask, colour in (
        (extent.outer, (111, 168, 214, 120)),
        (extent.best, (43, 116, 184, 180)),
        (extent.inner, (18, 66, 122, 215)),
    ):
        rgba[mask] = colour
    rgba[extent.permanent] = (150, 168, 184, 150)
    buffer = io.BytesIO()
    Image.fromarray(rgba).resize((256, 256), Image.Resampling.NEAREST).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_layers(ctx: RunContext) -> dict[str, Any]:
    """Everything the map draws, computed once at the end of the run."""
    r, pack = ctx.results, ctx.pack
    aware, people = r.get("awareness"), r.get("exposure")
    sectors = []
    for sector in pack.sectors:
        entry: dict[str, Any] = {"id": sector.id, "name": sector.name, "bounds": sector.bounds}
        if aware and aware.extents:
            extent = aware.extents[sector.index]
            low, best, high = extent.flooded_km2()
            entry |= {
                "km2": [low, best, high],
                "mask": _mask_png(extent),
                "evidence": [aware.extent_evidence[sector.id]],
            }
        if people and sector.id in people.sectors:
            entry["people"] = list(people.sectors[sector.id])
            entry["evidence"].append(people.evidence[sector.id])
        sectors.append(entry)
    layers: dict[str, Any] = {"bounds": pack.incident["bounds"], "sectors": sectors}
    if r.get("intake"):
        layers["streams"] = [s.__dict__ for s in r["intake"].streams]
    if aware:
        layers["gauges"] = [
            {**g.__dict__, "series": next(x["discharge"] for x in r["intake"].gauges if x["id"] == g.id)}
            for g in aware.gauges
        ]
        layers["gauge_points"] = [
            {"id": g["id"], "river": g["river"], "lat": g["lat"], "lon": g["lon"]} for g in r["intake"].gauges
        ]
        layers["reasons"] = aware.reasons
    if r.get("humanitarian"):
        layers["places"] = r["humanitarian"].places
        layers["needs"] = [c.__dict__ for c in r["humanitarian"].counts]
    if r.get("network") is not None:
        network = r["network"]
        keep = np.flatnonzero(np.isin(network.kind, ["trunk", "primary", "secondary"]) | network.flooded)
        layers["roads"] = [
            {"k": str(network.kind[i]), "f": bool(network.flooded[i]), "p": np.round(network.lines[i], 4).tolist()}
            for i in keep
        ]
    if r.get("damage") and r["damage"].tiles:
        layers["damage_graded"] = r["damage"].graded
        layers["tiles"] = [
            {"id": t.tile, "buildings": t.buildings, "counts": t.counts, "evidence": t.evidence}
            for t in r["damage"].tiles
        ]
    return layers
