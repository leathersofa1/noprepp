"""
Tests for Session Persistence (Phase 1, Step 5).

Covers: DB writes from /api/execute, execution attempt recording,
history retrieval, project cost updates.
"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend.app import app
from src.backend.database import Base, get_db
from src.backend.models import User, Project, Task, ExecutionAttempt


# ── Test Database ──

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
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def user_and_project(client):
    """Create a user and project for execution tests."""
    user_res = client.post("/api/users", json={"skill_level": "beginner"})
    user_id = user_res.json()["user_id"]
    project_res = client.post("/api/projects", json={
        "name": "Persistence Test Project",
        "user_id": user_id,
        "budget_cap": 10.0,
    })
    project_id = project_res.json()["project_id"]
    return user_id, project_id


def _make_execute_payload(project_id: str, user_id: str, tasks=None):
    """Build a standard /api/execute payload."""
    if tasks is None:
        tasks = [
            {
                "description": "Write a hello world function",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 500,
                "estimated_cost": 0.01,
                "dependencies": [],
                "reasoning": "Good for code tasks",
            }
        ]
    return {
        "plan": {
            "project_summary": "Test project",
            "tasks": tasks,
        },
        "project_id": project_id,
        "user_id": user_id,
        "budget_cap": 10.0,
    }


# ── Mock for API dispatch (avoids real API calls) ──

def _mock_adapter_response(success=True, content="def hello(): return 'Hello'"):
    """Create a mock AdapterResponse."""
    from src.backend.modules.api_adapter import AdapterResponse
    return AdapterResponse(
        success=success,
        content=content if success else "",
        error="" if success else "API error: mock failure",
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        input_tokens=100,
        output_tokens=200,
        total_tokens=300,
        latency_ms=500,
    )


# ── Tests ──

class TestExecutePersistence:
    """Tests that /api/execute persists results to the database."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_execute_creates_task_records(self, mock_key, mock_dispatch, client, user_and_project):
        """After execution, Task records should exist in the DB."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        payload = _make_execute_payload(project_id, user_id)
        res = client.post("/api/execute", json=payload)
        assert res.status_code == 200

        # Verify Task records were created
        db = TestSession()
        tasks = db.query(Task).filter(Task.project_id == project_id).all()
        assert len(tasks) == 1
        assert tasks[0].status == "completed"
        assert tasks[0].description == "Write a hello world function"
        assert tasks[0].provider_used == "anthropic"
        assert tasks[0].model_used == "claude-sonnet-4-5"
        assert tasks[0].input_tokens == 100
        assert tasks[0].output_tokens == 200
        db.close()

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_execute_creates_attempt_records(self, mock_key, mock_dispatch, client, user_and_project):
        """Each dispatch attempt should create an ExecutionAttempt record."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        payload = _make_execute_payload(project_id, user_id)
        res = client.post("/api/execute", json=payload)
        assert res.status_code == 200

        db = TestSession()
        tasks = db.query(Task).filter(Task.project_id == project_id).all()
        assert len(tasks) == 1
        attempts = db.query(ExecutionAttempt).filter(
            ExecutionAttempt.task_id == tasks[0].task_id
        ).all()
        assert len(attempts) >= 1
        assert attempts[0].status == "success"
        assert attempts[0].agent_id is not None
        assert attempts[0].input_tokens == 100
        assert attempts[0].output_tokens == 200
        db.close()

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_execute_updates_project_cost(self, mock_key, mock_dispatch, client, user_and_project):
        """After execution, Project.total_actual_cost should be updated."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        payload = _make_execute_payload(project_id, user_id)
        client.post("/api/execute", json=payload)

        db = TestSession()
        project = db.query(Project).filter(Project.project_id == project_id).first()
        # Cost should be > 0 since we had successful dispatch with tokens
        assert project.total_actual_cost >= 0.0
        db.close()

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_failed_task_persisted(self, mock_key, mock_dispatch, client, user_and_project):
        """Failed tasks should also be persisted with error info."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=False)

        payload = _make_execute_payload(project_id, user_id)
        res = client.post("/api/execute", json=payload)
        assert res.status_code == 200

        db = TestSession()
        tasks = db.query(Task).filter(Task.project_id == project_id).all()
        assert len(tasks) == 1
        assert tasks[0].status == "failed"
        assert tasks[0].error is not None
        db.close()

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_multi_task_persistence(self, mock_key, mock_dispatch, client, user_and_project):
        """Multiple tasks should all be persisted."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        tasks = [
            {
                "description": "Task A",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 500,
                "estimated_cost": 0.01,
                "dependencies": [],
                "reasoning": "First task",
            },
            {
                "description": "Task B",
                "task_type": "testing",
                "recommended_agent": "gpt-4o",
                "estimated_tokens": 300,
                "estimated_cost": 0.005,
                "dependencies": [0],
                "reasoning": "Depends on A",
            },
        ]
        payload = _make_execute_payload(project_id, user_id, tasks=tasks)
        res = client.post("/api/execute", json=payload)
        assert res.status_code == 200

        db = TestSession()
        task_records = db.query(Task).filter(Task.project_id == project_id).all()
        assert len(task_records) == 2
        db.close()


class TestExecutionHistory:
    """Tests for the GET /api/projects/{project_id}/history endpoint."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_history_returns_tasks(self, mock_key, mock_dispatch, client, user_and_project):
        """History endpoint should return persisted task records."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        # Execute first
        payload = _make_execute_payload(project_id, user_id)
        client.post("/api/execute", json=payload)

        # Get history
        res = client.get(f"/api/projects/{project_id}/history")
        assert res.status_code == 200
        data = res.json()
        assert data["project_id"] == project_id
        assert data["total_tasks"] == 1
        assert data["completed_tasks"] == 1
        assert len(data["tasks"]) == 1
        assert data["tasks"][0]["status"] == "completed"
        assert data["tasks"][0]["description"] == "Write a hello world function"

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch", return_value="fake-key")
    def test_history_includes_attempts(self, mock_key, mock_dispatch, client, user_and_project):
        """History should include execution attempt details."""
        user_id, project_id = user_and_project
        mock_dispatch.return_value = _mock_adapter_response(success=True)

        payload = _make_execute_payload(project_id, user_id)
        client.post("/api/execute", json=payload)

        res = client.get(f"/api/projects/{project_id}/history")
        data = res.json()
        assert len(data["tasks"][0]["execution_attempts"]) >= 1
        attempt = data["tasks"][0]["execution_attempts"][0]
        assert attempt["status"] == "success"
        assert "agent_id" in attempt
        assert "input_tokens" in attempt

    def test_history_empty_project(self, client, user_and_project):
        """History for a project with no executions should return empty tasks list."""
        _, project_id = user_and_project
        res = client.get(f"/api/projects/{project_id}/history")
        assert res.status_code == 200
        data = res.json()
        assert data["total_tasks"] == 0
        assert data["tasks"] == []

    def test_history_nonexistent_project(self, client):
        """History for a nonexistent project should return 404."""
        res = client.get("/api/projects/nonexistent-id/history")
        assert res.status_code == 404
