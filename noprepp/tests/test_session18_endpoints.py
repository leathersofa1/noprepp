"""
Endpoint integration tests for Session 18 — Skill Adaptation.

Tests all new API endpoints:
- GET /api/users/{user_id}/profile
- GET /api/profiles
- POST /api/users/{user_id}/gate-check
- POST /api/users/{user_id}/adapt-prompt
- POST /api/users/{user_id}/adapt-explanation
- POST /api/users/{user_id}/learning-event
- GET /api/users/{user_id}/progression
- PUT /api/users/{user_id}/level
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend.app import app
from src.backend.database import Base, get_db


# ── Test Database Setup ──

TEST_ENGINE = create_engine(
    "sqlite://",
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


def _create_user(skill_level="beginner"):
    """Helper: create a test user."""
    resp = client.post("/api/users", json={"skill_level": skill_level})
    assert resp.status_code == 200
    return resp.json()["user_id"]


# ── Test: GET /api/profiles ──

class TestListProfiles:
    """Tests for the profiles listing endpoint."""

    def test_returns_all_three_profiles(self):
        resp = client.get("/api/profiles")
        assert resp.status_code == 200
        data = resp.json()
        assert "beginner" in data
        assert "intermediate" in data
        assert "advanced" in data

    def test_profile_structure(self):
        resp = client.get("/api/profiles")
        data = resp.json()
        beginner = data["beginner"]
        assert "prompt" in beginner
        assert "gates" in beginner
        assert "explanation" in beginner
        assert "terminology" in beginner
        assert "warnings" in beginner


# ── Test: GET /api/users/{user_id}/profile ──

class TestUserProfile:
    """Tests for the user adaptation profile endpoint."""

    def test_beginner_profile(self):
        uid = _create_user("beginner")
        resp = client.get(f"/api/users/{uid}/profile")
        assert resp.status_code == 200
        data = resp.json()
        assert data["adaptation"]["skill_level"] == "beginner"
        assert data["adaptation"]["profile"]["skill_level"] == "beginner"
        assert "progression" in data
        assert "log_summary" in data

    def test_advanced_profile(self):
        uid = _create_user("advanced")
        resp = client.get(f"/api/users/{uid}/profile")
        data = resp.json()
        assert data["adaptation"]["skill_level"] == "advanced"

    def test_nonexistent_user_404(self):
        resp = client.get("/api/users/nonexistent/profile")
        assert resp.status_code == 404


# ── Test: POST /api/users/{user_id}/gate-check ──

class TestGateCheck:
    """Tests for the gate check endpoint."""

    def test_beginner_plan_approval_required(self):
        uid = _create_user("beginner")
        resp = client.post(f"/api/users/{uid}/gate-check", json={
            "action": "plan_approval",
        })
        assert resp.status_code == 200
        assert resp.json()["requires_confirmation"] is True

    def test_advanced_plan_approval_not_required(self):
        uid = _create_user("advanced")
        resp = client.post(f"/api/users/{uid}/gate-check", json={
            "action": "plan_approval",
        })
        assert resp.json()["requires_confirmation"] is False

    def test_cost_gate_with_amount(self):
        uid = _create_user("intermediate")
        resp = client.post(f"/api/users/{uid}/gate-check", json={
            "action": "cost_confirmation",
            "estimated_cost": 0.10,  # below $0.50 threshold
        })
        assert resp.json()["requires_confirmation"] is False

    def test_nonexistent_user_404(self):
        resp = client.post("/api/users/nonexistent/gate-check", json={
            "action": "plan_approval",
        })
        assert resp.status_code == 404


# ── Test: POST /api/users/{user_id}/adapt-prompt ──

class TestAdaptPrompt:
    """Tests for the prompt adaptation endpoint."""

    def test_beginner_adds_context(self):
        uid = _create_user("beginner")
        resp = client.post(f"/api/users/{uid}/adapt-prompt", json={
            "prompt": "Write a function",
            "task_type": "code_generation",
            "agent_name": "Claude",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "[CONTEXT:" in data["adapted_prompt"]
        assert data["profile_used"] == "beginner"

    def test_advanced_no_change(self):
        uid = _create_user("advanced")
        resp = client.post(f"/api/users/{uid}/adapt-prompt", json={
            "prompt": "Write a function",
        })
        data = resp.json()
        assert data["adapted_prompt"] == "Write a function"


# ── Test: POST /api/users/{user_id}/adapt-explanation ──

class TestAdaptExplanation:
    """Tests for the explanation adaptation endpoint."""

    def test_beginner_full_detail(self):
        uid = _create_user("beginner")
        resp = client.post(f"/api/users/{uid}/adapt-explanation", json={
            "explanation": {
                "reasoning": "Quality focused choice",
                "chosen_agent": "claude-sonnet",
            },
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "reasoning" in data["adapted_explanation"]

    def test_advanced_minimal(self):
        uid = _create_user("advanced")
        resp = client.post(f"/api/users/{uid}/adapt-explanation", json={
            "explanation": {
                "reasoning": "Best agent. Many factors.",
                "chosen_agent": "claude-sonnet",
                "alternatives": [{"agent": "gpt-5"}],
                "capability_score": 0.95,
            },
        })
        data = resp.json()
        assert "alternatives" not in data["adapted_explanation"]


# ── Test: POST /api/users/{user_id}/learning-event ──

class TestLearningEvent:
    """Tests for the learning event recording endpoint."""

    def test_record_event(self):
        uid = _create_user()
        resp = client.post(f"/api/users/{uid}/learning-event", json={
            "event_type": "task_completed",
            "payload": {"task_id": "t1"},
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["event_recorded"] == "task_completed"
        assert data["log_size"] == 1

    def test_multiple_events_accumulate(self):
        uid = _create_user()
        for i in range(5):
            client.post(f"/api/users/{uid}/learning-event", json={
                "event_type": "task_completed",
            })
        resp = client.post(f"/api/users/{uid}/learning-event", json={
            "event_type": "plan_approved",
        })
        assert resp.json()["log_size"] == 6

    def test_nonexistent_user_404(self):
        resp = client.post("/api/users/nonexistent/learning-event", json={
            "event_type": "task_completed",
        })
        assert resp.status_code == 404


# ── Test: GET /api/users/{user_id}/progression ──

class TestProgression:
    """Tests for the progression check endpoint."""

    def test_new_user_no_change(self):
        uid = _create_user("beginner")
        resp = client.get(f"/api/users/{uid}/progression")
        assert resp.status_code == 200
        data = resp.json()
        assert data["level_change_recommended"] is False
        assert data["current_level"] == "beginner"

    def test_progression_after_activity(self):
        uid = _create_user("beginner")
        # Record enough activity to trigger level-up signal
        for _ in range(10):
            client.post(f"/api/users/{uid}/learning-event", json={
                "event_type": "task_completed",
            })
        for _ in range(5):
            client.post(f"/api/users/{uid}/learning-event", json={
                "event_type": "gate_skipped",
            })
        resp = client.get(f"/api/users/{uid}/progression")
        data = resp.json()
        assert data["level_change_recommended"] is True
        assert data["suggested_level"] == "intermediate"


# ── Test: PUT /api/users/{user_id}/level ──

class TestLevelChange:
    """Tests for the level change endpoint."""

    def test_change_beginner_to_intermediate(self):
        uid = _create_user("beginner")
        resp = client.put(f"/api/users/{uid}/level", json={
            "new_level": "intermediate",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["old_level"] == "beginner"
        assert data["new_level"] == "intermediate"
        assert data["profile"]["skill_level"] == "intermediate"

    def test_same_level_no_change(self):
        uid = _create_user("beginner")
        resp = client.put(f"/api/users/{uid}/level", json={
            "new_level": "beginner",
        })
        data = resp.json()
        assert data["message"] == "No change needed."

    def test_invalid_level_400(self):
        uid = _create_user("beginner")
        resp = client.put(f"/api/users/{uid}/level", json={
            "new_level": "expert",
        })
        assert resp.status_code == 400

    def test_level_change_persists(self):
        uid = _create_user("beginner")
        client.put(f"/api/users/{uid}/level", json={"new_level": "advanced"})
        # Verify user is now advanced
        resp = client.get(f"/api/users/{uid}/profile")
        assert resp.json()["adaptation"]["skill_level"] == "advanced"

    def test_level_change_recorded_in_log(self):
        uid = _create_user("beginner")
        client.put(f"/api/users/{uid}/level", json={"new_level": "intermediate"})
        # Check learning log has the event
        resp = client.get(f"/api/users/{uid}/profile")
        log_summary = resp.json()["log_summary"]
        assert log_summary["total_entries"] >= 1


# ── Test: Existing Endpoints Unaffected ──

class TestExistingEndpointsUnchanged:
    """Verify Session 18 changes don't break existing endpoints."""

    def test_health_check(self):
        resp = client.get("/api/health")
        assert resp.status_code == 200

    def test_create_user_still_works(self):
        resp = client.post("/api/users", json={"skill_level": "beginner"})
        assert resp.status_code == 200
        assert "user_id" in resp.json()

    def test_calibrate_still_works(self):
        uid = _create_user()
        resp = client.post(f"/api/users/{uid}/calibrate", json={
            "answers": [
                {"question_id": 1, "answer": "intermediate"},
                {"question_id": 2, "answer": "intermediate"},
                {"question_id": 3, "answer": "beginner"},
            ],
        })
        assert resp.status_code == 200
        assert resp.json()["skill_level"] == "intermediate"
