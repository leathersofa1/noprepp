"""
Tests for Session 16 API endpoints: Explain Mode + Dial Configuration.

Tests the explain/ranking, explain/plan, and project dial endpoints.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from src.backend.database import Base, get_db
from src.backend.app import app


# ── In-memory test database ──

TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_db():
    """Create fresh tables for each test, drop after."""
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)
    app.dependency_overrides.pop(get_db, None)


client = TestClient(app)


# ── Helper ──

def _create_user_and_project(budget_cap=None):
    """Create a user and project, return (user_id, project_id)."""
    user_res = client.post("/api/users", json={"skill_level": "beginner"})
    user_id = user_res.json()["user_id"]
    proj_data = {"name": "Test Project", "user_id": user_id}
    if budget_cap is not None:
        proj_data["budget_cap"] = budget_cap
    proj_res = client.post("/api/projects", json=proj_data)
    return user_id, proj_res.json()["project_id"]


# ── Explain Ranking Endpoint ──

class TestExplainRankingEndpoint:

    def test_basic_ranking_explanation(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "balanced",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["chosen_agent"] is not None
        assert "reasoning" in data
        assert len(data["reasoning"]) > 0

    def test_budget_mode(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "budget",
        })
        data = res.json()
        assert data["mode"] == "budget"
        assert data["weights_used"]["cost"] > 0.5

    def test_quality_mode(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "quality",
        })
        data = res.json()
        assert data["mode"] == "quality"

    def test_custom_weights(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "custom",
            "custom_weights": {"capability": 0.1, "cost": 0.8, "speed": 0.1},
        })
        data = res.json()
        assert data["mode"] == "custom"

    def test_includes_alternatives(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "balanced",
        })
        data = res.json()
        assert "alternatives" in data
        assert len(data["alternatives"]) > 0

    def test_includes_dial_impact(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "balanced",
        })
        data = res.json()
        assert "dial_impact" in data
        assert "budget" in data["dial_impact"]


# ── Explain Plan Endpoint ──

class TestExplainPlanEndpoint:

    def test_basic_plan_explanation(self):
        res = client.post("/api/explain/plan", json={
            "tasks": [
                {
                    "description": "Generate API handler",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4.5",
                    "estimated_tokens": 2000,
                    "estimated_cost": 0.01,
                },
            ],
            "weight_mode": "balanced",
        })
        assert res.status_code == 200
        data = res.json()
        assert "plan_summary" in data
        assert "1 task" in data["plan_summary"]

    def test_multi_task_plan(self):
        res = client.post("/api/explain/plan", json={
            "tasks": [
                {
                    "description": "Write code",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4.5",
                    "estimated_tokens": 2000,
                    "estimated_cost": 0.02,
                },
                {
                    "description": "Write tests",
                    "task_type": "testing",
                    "recommended_agent": "claude-haiku-3.5",
                    "estimated_tokens": 1000,
                    "estimated_cost": 0.005,
                },
            ],
        })
        data = res.json()
        assert len(data["per_task"]) == 2

    def test_plan_with_budget_cap(self):
        res = client.post("/api/explain/plan", json={
            "tasks": [
                {
                    "description": "Expensive task",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4.5",
                    "estimated_tokens": 50000,
                    "estimated_cost": 1.50,
                },
            ],
            "budget_cap": 0.50,
        })
        data = res.json()
        assert any("exceed" in note.lower() for note in data["risk_notes"])

    def test_empty_plan(self):
        res = client.post("/api/explain/plan", json={
            "tasks": [],
        })
        data = res.json()
        assert "Empty plan" in data["plan_summary"]


# ── Project Dial Endpoints ──

class TestProjectDialEndpoints:

    def test_get_default_dial(self):
        _, project_id = _create_user_and_project()
        res = client.get(f"/api/projects/{project_id}/dial")
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "balanced"
        assert "weights" in data

    def test_set_dial_budget(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "budget",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "budget"
        assert data["weights"]["cost"] == pytest.approx(0.7, abs=0.01)

    def test_set_dial_quality(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "quality",
        })
        data = res.json()
        assert data["weights"]["capability"] == pytest.approx(0.8, abs=0.01)

    def test_set_dial_custom(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "custom",
            "custom_weights": {"capability": 0.4, "cost": 0.4, "speed": 0.2},
        })
        data = res.json()
        assert data["mode"] == "custom"
        assert abs(data["weights"]["capability"] - 0.4) < 0.01

    def test_set_dial_lock_weights(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "quality",
            "lock_weights": True,
        })
        data = res.json()
        assert data["lock_weights"] is True

    def test_get_dial_persisted(self):
        """Verify dial settings persist after set."""
        _, project_id = _create_user_and_project()
        client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "speed",
        })
        res = client.get(f"/api/projects/{project_id}/dial")
        data = res.json()
        assert data["mode"] == "speed"

    def test_dial_404_for_nonexistent_project(self):
        res = client.get("/api/projects/nonexistent/dial")
        assert res.status_code == 404

    def test_set_dial_404_for_nonexistent_project(self):
        res = client.put("/api/projects/nonexistent/dial", json={
            "mode": "budget",
        })
        assert res.status_code == 404

    def test_project_create_with_weight_config(self):
        """Verify weight_config accepted during project creation."""
        user_res = client.post("/api/users", json={"skill_level": "beginner"})
        user_id = user_res.json()["user_id"]
        res = client.post("/api/projects", json={
            "name": "Config Project",
            "user_id": user_id,
            "weight_config": {
                "mode": "quality",
                "lock_weights": True,
            },
        })
        assert res.status_code == 200
        data = res.json()
        assert data["weight_config"]["mode"] == "quality"

    def test_dial_returns_fitness_tracking_state(self):
        _, project_id = _create_user_and_project()
        client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "quality",
            "rule_fitness_tracking_enabled": True,
        })
        res = client.get(f"/api/projects/{project_id}/dial")
        assert res.status_code == 200
        data = res.json()
        assert data["rule_fitness_tracking_enabled"] is True

    def test_dial_set_fitness_tracking_explicit_on(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "budget",
            "rule_fitness_tracking_enabled": True,
        })
        assert res.status_code == 200
        assert res.json()["rule_fitness_tracking_enabled"] is True

        verify = client.get(f"/api/projects/{project_id}/dial")
        assert verify.status_code == 200
        assert verify.json()["rule_fitness_tracking_enabled"] is True

    def test_dial_set_fitness_tracking_explicit_off(self):
        _, project_id = _create_user_and_project()
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "quality",
            "rule_fitness_tracking_enabled": False,
        })
        assert res.status_code == 200
        assert res.json()["rule_fitness_tracking_enabled"] is False

        verify = client.get(f"/api/projects/{project_id}/dial")
        assert verify.status_code == 200
        assert verify.json()["rule_fitness_tracking_enabled"] is False

    def test_dial_set_fitness_tracking_auto(self):
        _, project_id = _create_user_and_project()
        client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "quality",
            "rule_fitness_tracking_enabled": True,
        })
        res = client.put(f"/api/projects/{project_id}/dial", json={
            "rule_fitness_tracking_enabled": None,
        })
        assert res.status_code == 200
        assert "rule_fitness_tracking_enabled" not in res.json()

        verify = client.get(f"/api/projects/{project_id}/dial")
        assert verify.status_code == 200
        assert "rule_fitness_tracking_enabled" not in verify.json()

    def test_dial_preserves_other_fields(self):
        _, project_id = _create_user_and_project()
        before = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "speed",
            "lock_weights": True,
        })
        assert before.status_code == 200

        res = client.put(f"/api/projects/{project_id}/dial", json={
            "rule_fitness_tracking_enabled": False,
        })
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == "speed"
        assert data["lock_weights"] is True
        assert data["weights"] == before.json()["weights"]
        assert data["rule_fitness_tracking_enabled"] is False


# ── Enhanced Rank Endpoint ──

class TestEnhancedRankEndpoint:

    def test_rank_still_works(self):
        """Existing rank endpoint unchanged."""
        res = client.get("/api/agents/rank", params={
            "task_type": "code_generation",
            "mode": "balanced",
        })
        assert res.status_code == 200
        data = res.json()
        assert len(data) > 0
        assert "weights_used" in data[0]
