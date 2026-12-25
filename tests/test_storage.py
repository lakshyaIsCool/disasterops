from datetime import UTC, datetime

import pytest
from sqlalchemy import text

from disasterops.schemas import EvidenceKind, Trust
from disasterops.storage.audit import AuditLog
from disasterops.storage.evidence import EvidenceStore, UnknownEvidence

NOW = datetime(2017, 6, 1, tzinfo=UTC)


def add(store, title="Item", parents=(), geometry=None, kind=EvidenceKind.SOCIAL):
    return store.add(
        kind,
        source_id="s",
        title=title,
        observed_at=NOW,
        confidence=0.5,
        trust=Trust.UNTRUSTED,
        payload={"facts": {"n": 1}},
        parents=parents,
        geometry=geometry,
    )


def square(x: float, y: float) -> dict:
    ring = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]
    return {"type": "Polygon", "coordinates": [ring]}


def test_ids_are_readable_and_counted_per_kind(db):
    store = EvidenceStore(db, "R1")
    assert [add(store).id, add(store).id, add(store, kind=EvidenceKind.PLAN).id] == ["SOC-001", "SOC-002", "PLAN-001"]
    assert store.get("SOC-001").observed_at == NOW


def test_runs_do_not_see_each_other(db):
    add(EvidenceStore(db, "R1"))
    assert EvidenceStore(db, "R2").all() == []


def test_lineage_walks_back_to_the_sources(db):
    store = EvidenceStore(db, "R1")
    a = add(store)
    b = add(store, parents=(a.id,))
    c = add(store, parents=(b.id, a.id))
    assert [e.id for e in store.lineage(c.id)] == [c.id, b.id, a.id]


def test_unknown_parent_is_refused(db):
    with pytest.raises(UnknownEvidence):
        add(EvidenceStore(db, "R1"), parents=("SAR-404",))


def test_time_without_zone_is_refused(db):
    with pytest.raises(ValueError, match="time zone"):
        EvidenceStore(db, "R1").add(
            EvidenceKind.SOCIAL,
            source_id="s",
            title="t",
            observed_at=datetime(2017, 6, 1),
            confidence=1,
            trust=Trust.DERIVED,
        )


def test_spatial_search(db):
    store = EvidenceStore(db, "R1")
    near = add(store, "near", geometry=square(80, 6))
    add(store, "far", geometry=square(90, 6))
    add(store, "nowhere")
    assert [e.id for e in store.within(80.5, 6.5, 80.6, 6.6)] == [near.id]
    assert store.get(near.id).geometry["type"] == "Polygon"


@pytest.mark.parametrize("statement", ["UPDATE {t} SET {c} = 'x'", "DELETE FROM {t}"])
@pytest.mark.parametrize(("table", "column"), [("evidence", "title"), ("audit_log", "actor")])
def test_database_refuses_to_change_history(db, statement, table, column):
    add(EvidenceStore(db, "R1"))
    AuditLog(db).append("test", actor="a")
    with pytest.raises(Exception, match=r"append-only|immutable"), db.engine.begin() as connection:
        connection.execute(text(statement.format(t=table, c=column)))


def test_audit_chain_verifies_and_filters(db):
    log = AuditLog(db)
    for i in range(5):
        log.append("event", actor="a", run_id=f"R{i % 2}", n=i)
    assert log.verify()["intact"]
    assert [e["detail"]["n"] for e in log.entries("R1")] == [1, 3]


@pytest.mark.parametrize(
    "tamper",
    [
        "UPDATE audit_log SET detail = '{\"n\": 99}' WHERE seq = 3",
        "UPDATE audit_log SET actor = 'someone else' WHERE seq = 3",
        "DELETE FROM audit_log WHERE seq = 3",
    ],
)
def test_tampering_is_found_even_with_the_triggers_removed(db, tamper):
    log = AuditLog(db)
    for i in range(5):
        log.append("event", actor="a", n=i)
    with db.engine.begin() as connection:
        if db.is_postgres:
            connection.execute(text("DROP TRIGGER audit_log_append_only ON audit_log"))
        else:
            for op in ("update", "delete"):
                connection.execute(text(f"DROP TRIGGER audit_no_{op}"))
        connection.execute(text(tamper))
    result = log.verify()
    assert not result["intact"]
    assert result["broken_at"] in (3, 4)
