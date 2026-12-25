"""The shared evidence store: write once, read many, traceable to its sources."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

from geoalchemy2 import functions as geo
from shapely.geometry import box, shape
from sqlalchemy import func, select

from disasterops.schemas import Evidence, EvidenceKind, Trust, content_hash
from disasterops.storage.db import Database, EvidenceRow

PREFIX = {
    EvidenceKind.FLOOD_EXTENT: "SAR",
    EvidenceKind.OPTICAL_EXTENT: "OPT",
    EvidenceKind.BUILDING_DAMAGE: "DMG",
    EvidenceKind.SOCIAL: "SOC",
    EvidenceKind.WEATHER: "WX",
    EvidenceKind.HYDROLOGY: "HYD",
    EvidenceKind.POPULATION: "POP",
    EvidenceKind.ROADS: "ROAD",
    EvidenceKind.FACILITIES: "FAC",
    EvidenceKind.DOCUMENT: "DOC",
    EvidenceKind.PLAN: "PLAN",
    EvidenceKind.ASSUMPTION: "ASM",
}


class UnknownEvidence(KeyError):
    """A lineage link points at evidence that does not exist."""


def _to_model(row: EvidenceRow) -> Evidence:
    return Evidence(
        id=row.id,
        run_id=row.run_id,
        kind=EvidenceKind(row.kind),
        source_id=row.source_id,
        title=row.title,
        observed_at=row.observed_at,
        ingested_at=row.ingested_at,
        confidence=row.confidence,
        trust=Trust(row.trust),
        payload=row.payload,
        geometry=row.geometry,
        parents=tuple(row.parents),
        digest=row.digest,
    )


class EvidenceStore:
    """Evidence for one run."""

    def __init__(self, db: Database, run_id: str):
        self._db = db
        self.run_id = run_id
        self._lock = threading.Lock()

    def add(
        self,
        kind: EvidenceKind,
        *,
        source_id: str,
        title: str,
        observed_at: datetime,
        confidence: float,
        trust: Trust,
        payload: dict[str, Any] | None = None,
        geometry: dict[str, Any] | None = None,
        parents: tuple[str, ...] = (),
    ) -> Evidence:
        if observed_at.tzinfo is None:
            raise ValueError("observed_at must carry a time zone")
        with self._lock, self._db.session() as session:
            known = set(
                session.scalars(
                    select(EvidenceRow.id).where(EvidenceRow.run_id == self.run_id, EvidenceRow.id.in_(parents))
                )
            )
            if missing := set(parents) - known:
                raise UnknownEvidence(f"unknown parents {sorted(missing)}")
            count = session.scalar(
                select(func.count())
                .select_from(EvidenceRow)
                .where(EvidenceRow.run_id == self.run_id, EvidenceRow.kind == kind.value)
            )
            body = {"kind": kind.value, "source_id": source_id, "observed_at": observed_at, "payload": payload or {}}
            evidence = Evidence(
                id=f"{PREFIX[kind]}-{(count or 0) + 1:03d}",
                run_id=self.run_id,
                kind=kind,
                source_id=source_id,
                title=title,
                observed_at=observed_at,
                confidence=confidence,
                trust=trust,
                payload=payload or {},
                geometry=geometry,
                parents=parents,
                digest=content_hash({**body, "geometry": geometry, "parents": list(parents)}),
            )
            session.add(EvidenceRow(**{**evidence.model_dump(), "parents": list(parents)}))
            return evidence

    def get(self, evidence_id: str) -> Evidence | None:
        with self._db.session() as session:
            row = session.get(EvidenceRow, (self.run_id, evidence_id))
            return _to_model(row) if row else None

    def all(self, kind: EvidenceKind | None = None) -> list[Evidence]:
        query = select(EvidenceRow).where(EvidenceRow.run_id == self.run_id).order_by(EvidenceRow.ingested_at)
        if kind:
            query = query.where(EvidenceRow.kind == kind.value)
        with self._db.session() as session:
            return [_to_model(row) for row in session.scalars(query)]

    def ids(self) -> set[str]:
        with self._db.session() as session:
            return set(session.scalars(select(EvidenceRow.id).where(EvidenceRow.run_id == self.run_id)))

    def within(self, west: float, south: float, east: float, north: float) -> list[Evidence]:
        """Evidence whose geometry touches a bounding box, using the spatial index on PostGIS."""
        if self._db.is_postgres:
            query = select(EvidenceRow).where(
                EvidenceRow.run_id == self.run_id,
                geo.ST_Intersects(EvidenceRow.geometry, geo.ST_MakeEnvelope(west, south, east, north, 4326)),
            )
            with self._db.session() as session:
                return [_to_model(row) for row in session.scalars(query)]
        area = box(west, south, east, north)
        return [e for e in self.all() if e.geometry and shape(e.geometry).intersects(area)]

    def lineage(self, evidence_id: str) -> list[Evidence]:
        """The evidence itself followed by everything it was derived from."""
        everything = {e.id: e for e in self.all()}
        ordered: list[Evidence] = []
        queue, seen = [evidence_id], set()
        while queue:
            current = queue.pop(0)
            if current in seen or current not in everything:
                continue
            seen.add(current)
            ordered.append(everything[current])
            queue.extend(everything[current].parents)
        return ordered
