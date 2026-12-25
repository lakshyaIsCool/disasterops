"""Append-only, hash-chained audit log.

Each entry's hash covers its content and the previous hash, so changing, removing or
reordering any past entry breaks every hash after it. The database also rejects
updates and deletes. Someone with full control of the database could still rewrite the
whole chain, so export the head hash somewhere else if that matters to you.
"""

from __future__ import annotations

import threading
from typing import Any

from sqlalchemy import func, select, text

from disasterops.schemas import content_hash, utcnow
from disasterops.storage.db import AuditRow, Database

GENESIS = "0" * 64
_ADVISORY_LOCK = 7_261_041


def _entry_hash(row: AuditRow) -> str:
    return content_hash(
        {
            "seq": row.seq,
            "at": row.at,
            "run_id": row.run_id,
            "actor": row.actor,
            "event": row.event,
            "detail": row.detail,
            "prev_hash": row.prev_hash,
        }
    )


class AuditLog:
    def __init__(self, db: Database):
        self._db = db
        self._lock = threading.Lock()

    def append(self, event: str, *, actor: str, run_id: str | None = None, **detail: Any) -> str:
        """Write one entry and return its hash."""
        with self._lock, self._db.session() as session:
            if self._db.is_postgres:
                session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _ADVISORY_LOCK})
            last = session.scalars(select(AuditRow).order_by(AuditRow.seq.desc()).limit(1)).first()
            row = AuditRow(
                seq=(last.seq + 1) if last else 1,
                at=utcnow().isoformat(),
                run_id=run_id,
                actor=actor,
                event=event,
                detail=detail,
                prev_hash=last.hash if last else GENESIS,
                hash="",
            )
            row.hash = _entry_hash(row)
            session.add(row)
            return row.hash

    def entries(self, run_id: str | None = None, limit: int = 500, after: int = 0) -> list[dict[str, Any]]:
        query = select(AuditRow).where(AuditRow.seq > after).order_by(AuditRow.seq.desc()).limit(limit)
        if run_id:
            query = query.where(AuditRow.run_id == run_id)
        with self._db.session() as session:
            rows = list(session.scalars(query))
        return [
            {
                "seq": r.seq,
                "at": r.at,
                "run_id": r.run_id,
                "actor": r.actor,
                "event": r.event,
                "detail": r.detail,
                "prev_hash": r.prev_hash,
                "hash": r.hash,
            }
            for r in reversed(rows)
        ]

    def verify(self) -> dict[str, Any]:
        """Recompute the whole chain and report the first entry that does not match."""
        previous, expected_seq, count = GENESIS, 1, 0
        with self._db.session() as session:
            total = session.scalar(select(func.count()).select_from(AuditRow)) or 0
            for row in session.scalars(select(AuditRow).order_by(AuditRow.seq)).yield_per(1000):
                if row.seq != expected_seq or row.prev_hash != previous or row.hash != _entry_hash(row):
                    return {"intact": False, "entries": total, "broken_at": row.seq, "head": None}
                previous, expected_seq, count = row.hash, expected_seq + 1, count + 1
        return {"intact": True, "entries": count, "broken_at": None, "head": previous}
