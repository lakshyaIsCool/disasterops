import pytest
from fastapi.testclient import TestClient

from disasterops.api.app import create_app
from disasterops.config import Settings
from tests.conftest import ANALYST

A = {"Authorization": "Bearer test-analyst"}
C = {"Authorization": "Bearer test-commander"}


@pytest.fixture
def client(finished, settings):
    service, run_id, _ = finished
    with TestClient(create_app(settings, service)) as client:
        client.run_id = run_id
        yield client


def test_every_data_route_needs_a_token(client):
    paths = client.app.openapi()["paths"]
    checked = 0
    for path, methods in paths.items():
        if path == "/api/health":
            continue
        for method in methods:
            url = path.format(
                run_id="R", evidence_id="E", action_id="A", claim_id="C", incident_id="I", tile="T", when="pre"
            )
            response = client.request(method.upper(), url, json={})
            assert response.status_code == 401, (method, path)
            checked += 1
    assert checked >= 18


def test_a_wrong_token_is_refused(client):
    assert client.get("/api/runs", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_the_approval_flow_over_http(client):
    url = f"/api/runs/{client.run_id}"
    run = client.get(url, headers=A).json()
    assert run["status"] == "awaiting_approval"
    body = {"decision": "approve", "digest": run["digest"]}
    assert client.post(f"{url}/decision", json=body, headers=A).status_code == 403
    assert client.post(f"{url}/release", headers=C).status_code == 409
    action = run["report"]["actions"][0]["id"]
    edited = client.patch(f"{url}/actions/{action}", json={"included": False}, headers=A).json()
    assert edited["digest"] != run["digest"]
    assert client.post(f"{url}/decision", json=body, headers=C).status_code == 409
    body["digest"] = edited["digest"]
    assert client.post(f"{url}/decision", json=body, headers=C).json() == {"status": "approved"}
    assert client.post(f"{url}/release", headers=C).status_code == 200
    assert client.get(url, headers=A).json()["status"] == "disseminated"
    assert client.get("/api/audit/verify", headers=A).json()["intact"]


def test_evidence_and_lineage(client):
    url = f"/api/runs/{client.run_id}/evidence"
    items = client.get(url, headers=A).json()
    assert len(items) > 10
    people = next(e for e in items if e["kind"] == "population" and e["parents"])
    detail = client.get(f"{url}/{people['id']}", headers=A).json()
    assert detail["item"]["id"] == people["id"]
    assert people["parents"][0] in {e["id"] for e in detail["lineage"]}
    assert client.get(f"{url}/SAR-999", headers=A).status_code == 404


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("GET", "/api/runs/R-none", None, 404),
        ("POST", "/api/runs", {"incident_id": "nope"}, 404),
        ("POST", "/api/runs", {"incident_id": "x", "without": ["everything"]}, 422),
        ("GET", "/api/audit?limit=100000", None, 422),
        ("GET", "/api/incidents/..%2f..%2fsecret/tiles/T01/pre", None, 404),
        ("GET", "/api/nothing-here", None, 404),
    ],
)
def test_bad_requests_get_clear_errors(client, method, path, body, status):
    response = client.request(method, path, json=body, headers=C)
    assert response.status_code == status
    assert response.json()["detail"]


def test_static_files_cannot_escape_the_web_folder(client, settings):
    settings.web_dist.mkdir(parents=True)
    (settings.web_dist / "index.html").write_text("shell", encoding="utf-8")
    (settings.web_dist.parent / "secret.txt").write_text("secret", encoding="utf-8")
    assert client.get("/%2e%2e/secret.txt").text == "shell"
    assert client.get("/runs/123").text == "shell"


def test_security_headers(client):
    headers = client.get("/api/health").headers
    assert "default-src 'self'" in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["cache-control"] == "no-store"


def test_a_question_is_answered_and_audited(client):
    answer = client.post(
        f"/api/runs/{client.run_id}/ask", json={"question": "How deep is the water?"}, headers=A
    ).json()
    assert answer["refused"]
    assert client.get(f"/api/runs/{client.run_id}/audit", headers=A).json()[-1]["event"] == "query.answered"


def test_the_server_refuses_to_start_without_two_different_tokens(settings, service):
    with pytest.raises(RuntimeError, match="not set"):
        create_app(Settings(_env_file=None), service)
    same = settings.model_copy(update={"commander_token": settings.analyst_token})
    with pytest.raises(RuntimeError, match="different"):
        create_app(same, service)
    assert ANALYST.role.value == "analyst"


def test_the_base_map_is_served_only_for_known_incidents(client, settings):
    folder = settings.artifact_dir / "scenarios" / "demo"
    folder.mkdir(parents=True)
    (folder / "incident.json").write_text('{"id": "demo"}', encoding="utf-8")
    for incident in ("demo", "nowhere", ".."):
        assert client.get(f"/api/incidents/{incident}/basemap", headers=A).status_code == 404
