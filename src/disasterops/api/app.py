"""HTTP API. Thin on purpose: every rule lives in the service layer."""

# No postponed annotations here: FastAPI must be able to resolve the local ``Who`` alias.
import json
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from disasterops import __version__
from disasterops.agents.query import QueryAgent
from disasterops.config import Settings, get_settings
from disasterops.data.pack import STREAMS, ScenarioPack, list_scenarios, load_pack
from disasterops.schemas import Principal, Role
from disasterops.service import InvalidState, NotAllowed, NotFound, RunService
from disasterops.storage.db import Database, RunRow
from disasterops.storage.evidence import EvidenceStore

log = logging.getLogger(__name__)
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
    "worker-src 'self' blob:; connect-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


class StartRun(BaseModel):
    incident_id: str = Field(max_length=64)
    without: list[Literal["sar", "optical", "vhr", "social", "hydrology", "population", "roads"]] = Field(
        default_factory=list, max_length=len(STREAMS)
    )


class EditAction(BaseModel):
    included: bool | None = None
    quantity: int | None = Field(None, ge=0, le=100_000_000)
    detail: str | None = Field(None, max_length=600)


class EditClaim(BaseModel):
    text: str = Field(min_length=3, max_length=600)
    reason: str | None = Field(None, max_length=400)


class ChoosePlan(BaseModel):
    plan_id: str = Field(max_length=8)


class Decision(BaseModel):
    decision: Literal["approve", "reject", "request_changes"]
    digest: str = Field(min_length=64, max_length=64)
    comment: str = Field("", max_length=1000)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


def summary(row: RunRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "incident_id": row.incident_id,
        "status": row.status,
        "as_of": row.as_of.isoformat(),
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat(),
        "steps": row.steps,
        "error": row.error,
        "alert_level": (row.report or {}).get("alert_level"),
    }


def create_app(settings: Settings | None = None, service: RunService | None = None) -> FastAPI:
    settings = settings or get_settings()
    if settings.analyst_token is None or settings.commander_token is None:
        raise RuntimeError("Access tokens are not set. Run 'disasterops init' first.")
    tokens = {
        settings.analyst_token.get_secret_value(): Principal(name="Duty analyst", role=Role.ANALYST),
        settings.commander_token.get_secret_value(): Principal(name="Incident commander", role=Role.COMMANDER),
    }
    if len(tokens) != 2:
        raise RuntimeError("The analyst and commander tokens must be different")
    if service is None:
        db = Database(settings.database_url)
        db.create_all()
        service = RunService(settings, db)
    runs = service

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if stopped := runs.recover():
            log.warning("%d interrupted runs were marked as failed", stopped)
        yield
        runs.close()

    app = FastAPI(title="DisasterOps", version=__version__, lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=2000)
    bearer = HTTPBearer(auto_error=False)

    def principal(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Principal:
        given = credentials.credentials.encode() if credentials else b""
        for token, who in tokens.items():
            if secrets.compare_digest(given, token.encode()):
                return who
        raise HTTPException(401, "Sign in with a valid access token", {"WWW-Authenticate": "Bearer"})

    Who = Annotated[Principal, Depends(principal)]

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith(("/docs", "/openapi")):
            response.headers["Content-Security-Policy"] = CSP
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def problem(status: int):
        async def handler(_request: Request, exc: Exception):
            return JSONResponse({"detail": str(exc)}, status)

        return handler

    for error, status in ((NotFound, 404), (NotAllowed, 403), (InvalidState, 409), (ValueError, 422)):
        app.add_exception_handler(error, problem(status))

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        return JSONResponse({"detail": f"{first['loc'][-1]}: {first['msg']}"}, 422)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "database": "postgis" if runs.db.is_postgres else "sqlite"}

    @app.get("/api/session")
    def session(who: Who) -> Principal:
        return who

    @app.get("/api/incidents")
    def incidents(_: Who) -> list[dict[str, Any]]:
        return [
            {k: i[k] for k in ("id", "title", "country", "hazard", "as_of", "imagery", "attribution")}
            | {"sectors": len(i["sectors"])}
            for i in list_scenarios()
        ]

    @app.get("/api/runs")
    def list_runs(_: Who) -> list[dict[str, Any]]:
        return [summary(r) for r in runs.recent()]

    @app.post("/api/runs", status_code=202)
    def start_run(body: StartRun, who: Who) -> dict[str, str]:
        return {"id": runs.start(body.incident_id, who, tuple(body.without))}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, _: Who) -> dict[str, Any]:
        row = runs.get(run_id)
        return summary(row) | {
            "report": row.report,
            "digest": row.report_digest,
            "plan": row.plan,
            "layers": row.layers,
            "approvals": runs.approvals(run_id),
        }

    @app.get("/api/runs/{run_id}/status")
    def get_status(run_id: str, _: Who) -> dict[str, Any]:
        return summary(runs.get(run_id))

    @app.get("/api/runs/{run_id}/evidence")
    def evidence(run_id: str, _: Who) -> list[dict[str, Any]]:
        runs.get(run_id)
        return [
            e.model_dump(mode="json", exclude={"payload", "geometry"}) for e in EvidenceStore(runs.db, run_id).all()
        ]

    @app.get("/api/runs/{run_id}/evidence/{evidence_id}")
    def evidence_item(run_id: str, evidence_id: str, _: Who) -> dict[str, Any]:
        chain = EvidenceStore(runs.db, run_id).lineage(evidence_id)
        if not chain:
            raise NotFound(f"No evidence {evidence_id}")
        return {
            "item": chain[0].model_dump(mode="json"),
            "lineage": [e.model_dump(mode="json", exclude={"payload", "geometry"}) for e in chain[1:]],
        }

    @app.patch("/api/runs/{run_id}/actions/{action_id}")
    def edit_action(run_id: str, action_id: str, body: EditAction, who: Who):
        report = runs.edit_action(run_id, action_id, who, **body.model_dump())
        return {"report": report, "digest": report.digest()}

    @app.patch("/api/runs/{run_id}/claims/{claim_id}")
    def edit_claim(run_id: str, claim_id: str, body: EditClaim, who: Who):
        report = runs.edit_claim(run_id, claim_id, body.text, who, body.reason)
        return {"report": report, "digest": report.digest()}

    @app.put("/api/runs/{run_id}/plan")
    def choose_plan(run_id: str, body: ChoosePlan, who: Who):
        report = runs.choose_plan(run_id, body.plan_id, who)
        return {"report": report, "digest": report.digest()}

    @app.post("/api/runs/{run_id}/decision")
    def decide(run_id: str, body: Decision, who: Who) -> dict[str, str]:
        return {"status": runs.decide(run_id, body.decision, body.digest, who, body.comment)}

    @app.post("/api/runs/{run_id}/release")
    def release(run_id: str, who: Who) -> dict[str, Any]:
        return runs.release(run_id, who)

    @app.post("/api/runs/{run_id}/ask")
    def ask(run_id: str, body: Question, who: Who):
        row = runs.get(run_id)
        if row.layers is None:
            raise InvalidState("Wait for the run to finish before asking questions")
        agent = QueryAgent(EvidenceStore(runs.db, run_id), row.layers, row.plan, row.as_of, runs.knowledge)
        answer = agent.ask(body.question)
        runs.audit.append("query.answered", actor=who.name, run_id=run_id, tool=answer.tool, refused=answer.refused)
        return answer

    @app.get("/api/runs/{run_id}/audit")
    def run_audit(run_id: str, _: Who) -> list[dict[str, Any]]:
        return runs.audit.entries(run_id)

    @app.get("/api/audit")
    def audit(_: Who, limit: Annotated[int, Query(ge=1, le=1000)] = 200) -> list[dict[str, Any]]:
        return runs.audit.entries(limit=limit)

    @app.get("/api/audit/verify")
    def verify_audit(_: Who) -> dict[str, Any]:
        return runs.audit.verify()

    @app.get("/api/evaluation")
    def evaluation(_: Who) -> dict[str, Any]:
        path = settings.benchmark_dir / "results" / "latest.json"
        return {
            "models": runs.models.metrics() if hasattr(runs.models, "metrics") else {},
            "benchmark": json.loads(path.read_text("utf-8")) if path.exists() else None,
        }

    def pack_or_404(incident_id: str) -> ScenarioPack:
        try:
            return load_pack(incident_id)
        except KeyError as exc:
            raise NotFound("No such incident") from exc

    @app.get("/api/incidents/{incident_id}/tiles/{tile}/{when}")
    def tile(incident_id: str, tile: str, when: Literal["pre", "post"], _: Who) -> FileResponse:
        pack = pack_or_404(incident_id)
        if tile not in {t["id"] for t in pack.tiles or []}:
            raise NotFound("No such tile")
        return FileResponse(pack.folder / "tiles" / f"{tile}-{when}.jpg", media_type="image/jpeg")

    @app.get("/api/incidents/{incident_id}/basemap")
    def basemap(incident_id: str, _: Who) -> FileResponse:
        path = pack_or_404(incident_id).folder / "basemap.json"
        if not path.is_file():
            raise NotFound("This incident has no map")
        return FileResponse(path, media_type="application/json")

    dist = settings.web_dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str) -> FileResponse:
        """Serve the built interface; unknown paths get the app shell so links can be shared."""
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        wanted = (dist / path).resolve()
        if path and wanted.is_file() and wanted.is_relative_to(dist):
            return FileResponse(wanted)
        if (dist / "index.html").is_file():
            return FileResponse(dist / "index.html")
        raise HTTPException(404, "The interface is not built. Run 'npm run build' in web/.")

    return app
