"""Database engine and tables. PostGIS in production, SQLite for a single machine."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, ClassVar

from shapely import from_wkb
from shapely.geometry import mapping, shape
from sqlalchemy import JSON, DateTime, Engine, Float, Integer, String, Text, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator, UserDefinedType

from disasterops.schemas import utcnow


class PostgisGeometry(UserDefinedType):
    """A plain geometry column. GeoAlchemy's own type cannot be wrapped in a TypeDecorator."""

    cache_ok = True

    def get_col_spec(self, **_kw) -> str:
        return "geometry(Geometry, 4326)"


class GeoJson(TypeDecorator):
    """Store GeoJSON as a PostGIS geometry, or as JSON text on SQLite."""

    impl = Text
    cache_ok = True

    def load_dialect_impl(self, dialect):
        return dialect.type_descriptor(PostgisGeometry() if dialect.name == "postgresql" else Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return f"SRID=4326;{shape(value).wkt}" if dialect.name == "postgresql" else json.dumps(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":  # The driver returns hexadecimal WKB.
            return json.loads(json.dumps(mapping(from_wkb(value))))
        return json.loads(value)


class UtcDateTime(TypeDecorator):
    """SQLite drops time zones; put UTC back when reading."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value: datetime | None, dialect):
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {dict[str, Any]: JSON, list[Any]: JSON, datetime: UtcDateTime}


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    incident_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    as_of: Mapped[datetime]
    created_by: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
    steps: Mapped[list[Any]] = mapped_column(default=list)
    report: Mapped[dict[str, Any] | None]
    report_digest: Mapped[str | None] = mapped_column(String(64))
    plan: Mapped[dict[str, Any] | None]
    layers: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)


class EvidenceRow(Base):
    __tablename__ = "evidence"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    source_id: Mapped[str] = mapped_column(String(200))
    title: Mapped[str] = mapped_column(Text)
    observed_at: Mapped[datetime]
    ingested_at: Mapped[datetime]
    confidence: Mapped[float] = mapped_column(Float)
    trust: Mapped[str] = mapped_column(String(16))
    payload: Mapped[dict[str, Any]]
    geometry: Mapped[dict[str, Any] | None] = mapped_column(GeoJson)
    parents: Mapped[list[Any]]
    digest: Mapped[str] = mapped_column(String(64))


class ApprovalRow(Base):
    __tablename__ = "approvals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    decision: Mapped[str] = mapped_column(String(32))
    report_digest: Mapped[str] = mapped_column(String(64))
    decided_by: Mapped[str] = mapped_column(String(80))
    role: Mapped[str] = mapped_column(String(16))
    comment: Mapped[str] = mapped_column(Text, default="")
    decided_at: Mapped[datetime] = mapped_column(default=utcnow)


class AuditRow(Base):
    __tablename__ = "audit_log"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    at: Mapped[str] = mapped_column(String(40))
    run_id: Mapped[str | None] = mapped_column(String(32), index=True)
    actor: Mapped[str] = mapped_column(String(80))
    event: Mapped[str] = mapped_column(String(64), index=True)
    detail: Mapped[dict[str, Any]]
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)


SQLITE_GUARDS = [
    """CREATE TRIGGER IF NOT EXISTS audit_no_{op_l} BEFORE {op} ON audit_log
       BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END""",
    """CREATE TRIGGER IF NOT EXISTS evidence_no_{op_l} BEFORE {op} ON evidence
       BEGIN SELECT RAISE(ABORT, 'evidence is immutable'); END""",
]
POSTGRES_GUARD_FUNCTION = """CREATE OR REPLACE FUNCTION forbid_change() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END; $$ LANGUAGE plpgsql"""


class Database:
    """Owns the engine and hands out short transactions."""

    def __init__(self, url: str):
        self.url = url
        self.is_postgres = url.startswith("postgresql")
        options: dict[str, Any] = {"pool_pre_ping": True}
        if not self.is_postgres:
            options["connect_args"] = {"check_same_thread": False, "timeout": 30}
        self.engine: Engine = create_engine(url, **options)
        if not self.is_postgres:
            event.listen(self.engine, "connect", self._sqlite_pragmas)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @staticmethod
    def _sqlite_pragmas(connection, _record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    def create_all(self) -> None:
        with self.engine.begin() as connection:
            if self.is_postgres:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
            Base.metadata.create_all(connection)
            if self.is_postgres:
                connection.execute(
                    text("CREATE INDEX IF NOT EXISTS ix_evidence_geometry ON evidence USING GIST (geometry)")
                )
                connection.execute(text(POSTGRES_GUARD_FUNCTION))
                for table in ("audit_log", "evidence"):
                    connection.execute(text(f"DROP TRIGGER IF EXISTS {table}_append_only ON {table}"))
                    connection.execute(
                        text(
                            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
                            "FOR EACH ROW EXECUTE FUNCTION forbid_change()"
                        )
                    )
            else:
                for template in SQLITE_GUARDS:
                    for op in ("UPDATE", "DELETE"):
                        connection.execute(text(template.format(op=op, op_l=op.lower())))

    @contextmanager
    def session(self) -> Iterator[Session]:
        with self._sessions.begin() as session:
            yield session

    def dispose(self) -> None:
        self.engine.dispose()
