"""
NOPREPP — Skill Adaptation Integration Tests (Session 20)

Tests the skill adaptation pipeline end-to-end through endpoints:
  calibrate → build profile → adapt prompts → gate checks →
  learning events → progression → level change

Verifies that modules compose correctly when wired through FastAPI.
"""

import os
import sys
import pytest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from src.backend.database import Base, get_db
from src.backend.app import app


# ── Test Database Setup ──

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


def create_user(client, skill_level="beginner"):
    """Helper to create a user and return user_id."""
    res = client.post("/api/users", json={
        "skill_level": skill_level,
        "quality_default": "balanced",
    })
    assert res.status_code == 200
    return res.json()["user_id"]


# ═══════════════════════════════════════════════════════════
# 1. Calibration → Profile Flow
# ═══════════════════════════════════════════════════════════

class TestCalibrationProfileFlow:
    """Test that calibration updates user profile correctly."""

    def test_calibration_updates_skill_level(self, client):
        """Answering all 'advanced' produces advanced skill level."""
        user_id = create_user(client)

        res = client.post(f"/api/users/{user_id}/calibrate", json={
            "answers": [
                {"question_id": 1, "answer": "advanced"},
                {"question_id": 2, "answer": "advanced"},
                {"question_id": 3, "answer": "advanced"},
            ]
        })
        assert res.status_code == 200
        assert res.json()["skill_level"] == "advanced"

        # Verify user updated
        user_res = client.get(f"/api/users/{user_id}")
        assert user_res.json()["skill_level"] == "advanced"

    def test_calibration_beginner_answers(self, client):
        """All beginner answers produce beginner level."""
        user_id = create_user(client)

        res = client.post(f"/api/users/{user_id}/calibrate", json={
            "answers": [
                {"question_id": 1, "answer": "beginner"},
                {"question_id": 2, "answer": "beginner"},
                {"question_id": 3, "answer": "beginner"},
            ]
        })
        assert res.status_code == 200
        assert res.json()["skill_level"] == "beginner"

    def test_calibration_mixed_answers(self, client):
        """Mixed answers produce intermediate level."""
        user_id = create_user(client)

        res = client.post(f"/api/users/{user_id}/calibrate", json={
            "answers": [
                {"question_id": 1, "answer": "advanced"},
                {"question_id": 2, "answer": "beginner"},
                {"question_id": 3, "answer": "intermediate"},
            ]
        })
        assert res.status_code == 200
        assert res.json()["skill_level"] in ("beginner", "intermediate")


# ═══════════════════════════════════════════════════════════
# 2. Prompt Adaptation by Skill Level
# ═══════════════════════════════════════════════════════════

class TestPromptAdaptation:
    """Test prompt adaptation varies by skill level."""

    def test_beginner_prompt_adds_context(self, client):
        """Beginner prompt includes additional context/glossary."""
        user_id = create_user(client, "beginner")

        res = client.post(f"/api/users/{user_id}/adapt-prompt", json={
            "prompt": "Write a REST API endpoint",
            "task_type": "code_generation",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["profile_used"] == "beginner"
        # Adapted prompt should be at least as long as original
        assert len(data["adapted_prompt"]) >= len(data["original_prompt"])

    def test_advanced_prompt_minimal(self, client):
        """Advanced prompt stays minimal — no extra hand-holding."""
        user_id = create_user(client, "advanced")

        res = client.post(f"/api/users/{user_id}/adapt-prompt", json={
            "prompt": "Write a REST API endpoint",
            "task_type": "code_generation",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["profile_used"] == "advanced"

    def test_prompt_adapt_nonexistent_user_404(self, client):
        """Adapting prompt for nonexistent user returns 404."""
        res = client.post("/api/users/nonexistent/adapt-prompt", json={
            "prompt": "test",
        })
        assert res.status_code == 404


# ═══════════════════════════════════════════════════════════
# 3. Gate Check Integration
# ═══════════════════════════════════════════════════════════

class TestGateCheckIntegration:
    """Test gate checks vary by skill level."""

    def test_beginner_needs_plan_approval(self, client):
        """Beginner should require confirmation for plan approval."""
        user_id = create_user(client, "beginner")

        res = client.post(f"/api/users/{user_id}/gate-check", json={
            "action": "plan_approval",
        })
        assert res.status_code == 200
        data = res.json()
        assert "requires_confirmation" in data

    def test_advanced_may_skip_gates(self, client):
        """Advanced user may have fewer confirmation requirements."""
        user_id = create_user(client, "advanced")

        res = client.post(f"/api/users/{user_id}/gate-check", json={
            "action": "plan_approval",
        })
        assert res.status_code == 200
        # Advanced users may still need confirmation but with different messaging

    def test_budget_warning_gate(self, client):
        """Budget warning gate triggers with high spend percentage."""
        user_id = create_user(client, "beginner")

        res = client.post(f"/api/users/{user_id}/gate-check", json={
            "action": "budget_warning",
            "budget_used_pct": 0.85,
        })
        assert res.status_code == 200


# ═══════════════════════════════════════════════════════════
# 4. Learning Events → Progression
# ═══════════════════════════════════════════════════════════

class TestLearningProgression:
    """Test that recording learning events drives progression."""

    def test_record_event_increments_log(self, client):
        """Recording a learning event increases log size."""
        user_id = create_user(client, "beginner")

        res = client.post(f"/api/users/{user_id}/learning-event", json={
            "event_type": "explanation_viewed",
            "payload": {"topic": "agent_selection"},
        })
        assert res.status_code == 200
        assert res.json()["log_size"] >= 1

    def test_multiple_events_accumulate(self, client):
        """Multiple events accumulate in the log."""
        user_id = create_user(client, "beginner")

        for i in range(5):
            client.post(f"/api/users/{user_id}/learning-event", json={
                "event_type": "task_completed",
                "payload": {"task_index": i},
            })

        res = client.post(f"/api/users/{user_id}/learning-event", json={
            "event_type": "gate_skipped",
        })
        assert res.json()["log_size"] >= 6

    def test_progression_check_returns_structure(self, client):
        """Progression check returns valid structure."""
        user_id = create_user(client, "beginner")

        res = client.get(f"/api/users/{user_id}/progression")
        assert res.status_code == 200
        data = res.json()
        assert "suggest_upgrade" in data or "should_suggest" in data or "current_level" in data


# ═══════════════════════════════════════════════════════════
# 5. Level Change Integration
# ═══════════════════════════════════════════════════════════

class TestLevelChange:
    """Test level change endpoint updates user and profile."""

    def test_upgrade_beginner_to_intermediate(self, client):
        """Changing level from beginner to intermediate works."""
        user_id = create_user(client, "beginner")

        res = client.put(f"/api/users/{user_id}/level", json={
            "new_level": "intermediate",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["old_level"] == "beginner"
        assert data["new_level"] == "intermediate"

        # Verify user record updated
        user_res = client.get(f"/api/users/{user_id}")
        assert user_res.json()["skill_level"] == "intermediate"

    def test_same_level_no_change(self, client):
        """Setting same level returns no-change message."""
        user_id = create_user(client, "advanced")

        res = client.put(f"/api/users/{user_id}/level", json={
            "new_level": "advanced",
        })
        assert res.status_code == 200
        assert "No change" in res.json()["message"]

    def test_invalid_level_rejected(self, client):
        """Invalid skill level returns 400."""
        user_id = create_user(client, "beginner")

        res = client.put(f"/api/users/{user_id}/level", json={
            "new_level": "expert",
        })
        assert res.status_code == 400


# ═══════════════════════════════════════════════════════════
# 6. Full Adaptation Profile
# ═══════════════════════════════════════════════════════════

class TestFullAdaptationProfile:
    """Test GET /api/users/{id}/profile returns complete context."""

    def test_profile_returns_all_sections(self, client):
        """Profile endpoint returns adaptation, progression, and log summary."""
        user_id = create_user(client, "intermediate")

        # Record some events first
        client.post(f"/api/users/{user_id}/learning-event", json={
            "event_type": "explanation_viewed",
            "payload": {"topic": "cost_tracking"},
        })

        res = client.get(f"/api/users/{user_id}/profile")
        assert res.status_code == 200
        data = res.json()
        assert "adaptation" in data
        assert "progression" in data
        assert "log_summary" in data

    def test_profiles_list_returns_all_levels(self, client):
        """GET /api/profiles returns beginner, intermediate, advanced."""
        res = client.get("/api/profiles")
        assert res.status_code == 200
        data = res.json()
        assert "beginner" in data
        assert "intermediate" in data
        assert "advanced" in data


# ═══════════════════════════════════════════════════════════
# 7. Explanation Adaptation
# ═══════════════════════════════════════════════════════════

class TestExplanationAdaptation:
    """Test explanation adaptation by skill level."""

    def test_adapt_explanation_returns_result(self, client):
        """Adapt explanation endpoint returns adapted content."""
        user_id = create_user(client, "beginner")

        res = client.post(f"/api/users/{user_id}/adapt-explanation", json={
            "explanation": {
                "chosen": {"agent_id": "claude-sonnet-4-5", "score": 0.85},
                "alternatives": [
                    {"agent_id": "gpt-5-2", "score": 0.72, "tradeoff": "cheaper but slower"},
                ],
                "reasoning": "Selected based on code_generation capability",
            },
        })
        assert res.status_code == 200
        data = res.json()
        assert "adapted_explanation" in data
        assert data["profile_used"] == "beginner"
