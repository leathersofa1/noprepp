"""
Agent registry CRUD endpoint tests.
"""

import json
import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend.app import app
from src.backend.modules import agent_registry as registry_module


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_REGISTRY = PROJECT_ROOT / "data" / "agent_registry.json"


def _valid_agent_payload(agent_id: str = "test-agent-crud") -> dict:
    return {
        "agent_id": agent_id,
        "display_name": "Test CRUD Agent",
        "provider": "openai",
        "model_id": "gpt-test-crud-1",
        "pricing": {
            "input_per_million": 0.11,
            "output_per_million": 0.22,
        },
        "capabilities": {
            "code_generation": 0.8,
            "testing": 0.7,
        },
    }


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def temp_registry_file(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        registry_copy = Path(tmpdir) / "agent_registry.json"
        shutil.copy2(REAL_REGISTRY, registry_copy)
        monkeypatch.setattr(registry_module, "REGISTRY_FILE", registry_copy)
        yield registry_copy


def test_list_agents_returns_registry(client, temp_registry_file):
    expected = registry_module.load_registry(str(temp_registry_file))
    res = client.get("/api/agents")
    assert res.status_code == 200
    body = res.json()
    assert isinstance(body, list)
    assert len(body) == len(expected)


def test_add_agent_success(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-add")
    res = client.post("/api/agents", json=payload)
    assert res.status_code == 201
    assert res.json()["agent_id"] == "test-agent-add"

    listed = client.get("/api/agents").json()
    assert any(a["agent_id"] == "test-agent-add" for a in listed)


def test_add_agent_missing_required_field(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-missing")
    payload.pop("agent_id")
    res = client.post("/api/agents", json=payload)
    assert res.status_code in (400, 422)


def test_add_agent_duplicate_id(client, temp_registry_file):
    payload = _valid_agent_payload("claude-opus-4-6")
    res = client.post("/api/agents", json=payload)
    assert res.status_code == 409


def test_add_agent_invalid_capability_score(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-bad-score")
    payload["capabilities"]["code_generation"] = 1.5
    res = client.post("/api/agents", json=payload)
    assert res.status_code in (400, 422)


def test_add_agent_negative_pricing(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-negative-pricing")
    payload["pricing"]["output_per_million"] = -0.1
    res = client.post("/api/agents", json=payload)
    assert res.status_code in (400, 422)


def test_update_agent_success(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-update")
    create_res = client.post("/api/agents", json=payload)
    assert create_res.status_code == 201

    res = client.put(
        "/api/agents/test-agent-update",
        json={"display_name": "Updated Agent Name", "latency_estimate_ms": 1200},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["display_name"] == "Updated Agent Name"
    assert body["latency_estimate_ms"] == 1200


def test_update_agent_capabilities_merge(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-cap-merge")
    create_res = client.post("/api/agents", json=payload)
    assert create_res.status_code == 201

    res = client.put(
        "/api/agents/test-agent-cap-merge",
        json={"capabilities": {"new_skill": 0.8}},
    )
    assert res.status_code == 200
    caps = res.json()["capabilities"]
    assert "new_skill" in caps
    assert "code_generation" in caps
    assert "testing" in caps


def test_update_agent_not_found(client, temp_registry_file):
    res = client.put("/api/agents/not-real-agent", json={"display_name": "Nope"})
    assert res.status_code == 404


def test_update_agent_invalid_score(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-update-invalid")
    create_res = client.post("/api/agents", json=payload)
    assert create_res.status_code == 201

    res = client.put(
        "/api/agents/test-agent-update-invalid",
        json={"capabilities": {"code_generation": -0.2}},
    )
    assert res.status_code in (400, 422)


def test_delete_agent_success(client, temp_registry_file):
    payload = _valid_agent_payload("test-agent-delete")
    create_res = client.post("/api/agents", json=payload)
    assert create_res.status_code == 201

    res = client.delete("/api/agents/test-agent-delete")
    assert res.status_code == 200
    assert res.json()["agent_id"] == "test-agent-delete"

    listed = client.get("/api/agents").json()
    assert not any(a["agent_id"] == "test-agent-delete" for a in listed)


def test_delete_agent_not_found(client, temp_registry_file):
    res = client.delete("/api/agents/not-real-agent")
    assert res.status_code == 404


def test_crud_persists_to_file(client, temp_registry_file):
    agent_id = "test-agent-file-persist"
    payload = _valid_agent_payload(agent_id)
    create_res = client.post("/api/agents", json=payload)
    assert create_res.status_code == 201

    registry_after_add = json.loads(temp_registry_file.read_text(encoding="utf-8"))
    assert any(a["agent_id"] == agent_id for a in registry_after_add)

    delete_res = client.delete(f"/api/agents/{agent_id}")
    assert delete_res.status_code == 200

    registry_after_delete = json.loads(temp_registry_file.read_text(encoding="utf-8"))
    assert not any(a["agent_id"] == agent_id for a in registry_after_delete)
