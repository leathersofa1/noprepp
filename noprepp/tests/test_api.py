"""
NOPREPP — API Endpoint Tests

Tests: FastAPI routes, database operations, end-to-end flows.
Uses in-memory SQLite via dependency override to avoid filesystem issues.
"""

import os
import sys
import json
import pytest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from src.backend.database import Base, get_db
from src.backend.app import app, RATE_LIMIT_CONFIGS, clear_rate_limit_store


# ── In-memory test database ──
# StaticPool ensures all connections share the same in-memory database.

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
    clear_rate_limit_store()
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)
    app.dependency_overrides.pop(get_db, None)
    clear_rate_limit_store()


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthCheck:
    def test_health_returns_ok(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["version"] == "0.9.25"


class TestUserEndpoints:
    def test_create_user(self, client):
        res = client.post("/api/users", json={
            "skill_level": "beginner",
            "quality_default": "balanced",
        })
        assert res.status_code == 200
        data = res.json()
        assert "user_id" in data
        assert data["skill_level"] == "beginner"

    def test_get_user(self, client):
        # Create first
        create_res = client.post("/api/users", json={"skill_level": "intermediate"})
        user_id = create_res.json()["user_id"]

        # Get
        res = client.get(f"/api/users/{user_id}")
        assert res.status_code == 200
        assert res.json()["user_id"] == user_id

    def test_get_nonexistent_user(self, client):
        res = client.get("/api/users/nonexistent-id")
        assert res.status_code == 404

    def test_calibrate_user(self, client):
        # Create user
        create_res = client.post("/api/users", json={})
        user_id = create_res.json()["user_id"]

        # Calibrate
        res = client.post(f"/api/users/{user_id}/calibrate", json={
            "answers": [
                {"question_id": 1, "answer": "advanced"},
                {"question_id": 2, "answer": "advanced"},
                {"question_id": 3, "answer": "intermediate"},
            ]
        })
        assert res.status_code == 200
        data = res.json()
        assert data["skill_level"] == "advanced"


class TestProjectEndpoints:
    def test_create_project(self, client):
        # Need a user first
        user_res = client.post("/api/users", json={})
        user_id = user_res.json()["user_id"]

        res = client.post("/api/projects", json={
            "name": "My Expense Tracker",
            "user_id": user_id,
            "budget_cap": 5.0,
        })
        assert res.status_code == 200
        data = res.json()
        assert data["name"] == "My Expense Tracker"
        assert data["budget_cap"] == 5.0

    def test_create_project_invalid_user(self, client):
        res = client.post("/api/projects", json={
            "name": "Test",
            "user_id": "nonexistent",
        })
        assert res.status_code == 404

    def test_get_project(self, client):
        user_res = client.post("/api/users", json={})
        user_id = user_res.json()["user_id"]
        proj_res = client.post("/api/projects", json={
            "name": "Test", "user_id": user_id,
        })
        project_id = proj_res.json()["project_id"]

        res = client.get(f"/api/projects/{project_id}")
        assert res.status_code == 200
        assert res.json()["name"] == "Test"


class TestBrainEndpoints:
    def test_plan_request(self, client):
        res = client.post("/api/brain/plan", json={
            "user_message": "I want to build an expense tracker",
        })
        assert res.status_code == 200
        data = res.json()
        assert "meta_prompt" in data
        assert "instructions" in data
        assert "expense tracker" in data["meta_prompt"]

    def test_plan_request_includes_planning_preferences(self, client):
        user_res = client.post("/api/users", json={})
        user_id = user_res.json()["user_id"]
        project_res = client.post("/api/projects", json={
            "name": "Expense Tracker",
            "user_id": user_id,
        })
        project_id = project_res.json()["project_id"]

        res = client.post("/api/brain/plan", json={
            "user_message": "I want to build an expense tracker",
            "project_id": project_id,
            "planning_preferences": {
                "mode": "budget",
                "budget_min": 10.0,
                "budget_cap": 25.0,
            },
        })
        assert res.status_code == 200
        prompt = res.json()["meta_prompt"]
        assert "ORCHESTRATION PREFERENCES" in prompt
        assert "budget" in prompt.lower()
        assert "25.0" in prompt

    def test_plan_with_empty_message(self, client):
        res = client.post("/api/brain/plan", json={
            "user_message": "",
        })
        # Should still return a prompt (brain handles empty via clarification)
        assert res.status_code == 200


class TestSecurityHardening:
    def test_cors_allows_localhost_origin_only(self, client):
        res = client.options(
            "/api/execute",
            headers={
                "Origin": "http://127.0.0.1:8000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    def test_cors_rejects_unknown_origin(self, client):
        res = client.options(
            "/api/execute",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in res.headers

    def test_auto_rejects_oversized_user_message(self, client):
        res = client.post("/api/auto", json={
            "user_message": "x" * 5001,
            "project_id": "proj-1",
            "user_id": "user-1",
        })
        assert res.status_code == 422

    @patch("src.backend.app.build_execution_plan")
    def test_execute_sanitizes_internal_errors(self, mock_build, client):
        mock_build.side_effect = RuntimeError("boom /tmp/secret-path")

        res = client.post("/api/execute", json={
            "plan": {
                "project_summary": "Test",
                "tasks": [],
            },
            "project_id": "proj-1",
            "user_id": "user-1",
        })
        assert res.status_code == 500
        detail = res.json()["detail"]
        assert detail == "Failed to build execution plan."
        assert "boom" not in detail
        assert "/tmp" not in detail

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_execute_rate_limit_returns_429(self, mock_dispatch, client):
        from src.backend.modules.api_adapter import AdapterResponse

        original = RATE_LIMIT_CONFIGS["execute"]
        RATE_LIMIT_CONFIGS["execute"] = {
            "window_seconds": 60,
            "ip_limit": 1,
            "user_limit": 1,
        }
        mock_dispatch.return_value = AdapterResponse(
            success=True,
            content="print('ok')",
            provider="anthropic",
            model_id="claude-sonnet-4-5",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            latency_ms=10,
        )

        payload = {
            "plan": {
                "project_summary": "Test",
                "tasks": [
                    {
                        "description": "Write hello world",
                        "task_type": "code_generation",
                        "recommended_agent": "claude-sonnet-4-5",
                        "estimated_tokens": 50,
                        "estimated_cost": 0.01,
                        "dependencies": [],
                        "reasoning": "test",
                    }
                ],
            },
            "project_id": "proj-1",
            "user_id": "user-1",
        }

        try:
            first = client.post("/api/execute", json=payload)
            second = client.post("/api/execute", json=payload)
        finally:
            RATE_LIMIT_CONFIGS["execute"] = original

        assert first.status_code == 200
        assert second.status_code == 429


class TestTaskPromptEndpoint:
    def test_task_prompt_basic(self, client):
        res = client.post("/api/brain/task-prompt", json={
            "task_description": "Build the expense input form",
            "task_type": "code_generation",
            "agent_id": "claude-sonnet-4-5",
        })
        assert res.status_code == 200
        data = res.json()
        assert "prompt" in data
        assert "expense input form" in data["prompt"]

    def test_task_prompt_with_enriched_context(self, client):
        res = client.post("/api/brain/task-prompt", json={
            "task_description": "Build the expense input form",
            "task_type": "code_generation",
            "agent_id": "claude-sonnet-4-5",
            "user_original_request": "I want a tool that tracks my daily expenses",
            "plan_summary": "Project: Daily expense tracker\nTasks:\n  1. Data model\n  2. Input form ← YOU ARE HERE",
        })
        assert res.status_code == 200
        data = res.json()
        prompt = data["prompt"]
        assert "tracks my daily expenses" in prompt
        assert "YOU ARE HERE" in prompt

    def test_task_prompt_includes_previous_context(self, client):
        res = client.post("/api/brain/task-prompt", json={
            "task_description": "Add chart visualization",
            "task_type": "code_generation",
            "agent_id": "gemini-3-1-pro",
            "task_context": "Task 1 result: Created Expense model with fields: date, amount, category, description",
            "user_original_request": "Track my expenses and show where my money goes",
        })
        assert res.status_code == 200
        prompt = res.json()["prompt"]
        assert "Expense model" in prompt
        assert "where my money goes" in prompt


class TestAgentEndpoints:
    def test_list_agents(self, client):
        res = client.get("/api/agents")
        assert res.status_code == 200
        data = res.json()
        assert isinstance(data, list)
        assert len(data) >= 7

    def test_rank_agents(self, client):
        res = client.get("/api/agents/rank?task_type=code_generation&quality=thorough")
        assert res.status_code == 200
        data = res.json()
        assert isinstance(data, list)
        assert len(data) > 0
        assert "agent_id" in data[0]


class TestCalibrationEndpoint:
    def test_get_questions(self, client):
        res = client.get("/api/calibration/questions")
        assert res.status_code == 200
        data = res.json()
        assert len(data) == 3


class TestFrontendPages:
    def test_home_page_loads(self, client):
        res = client.get("/")
        assert res.status_code == 200
        assert "NOPREPP" in res.text

    def test_calibration_page_loads(self, client):
        res = client.get("/calibration")
        assert res.status_code == 200
        assert "Profile recalibration" in res.text

    def test_onboarding_page_loads(self, client):
        res = client.get("/onboarding")
        assert res.status_code == 200
        assert "Command center guide" in res.text
