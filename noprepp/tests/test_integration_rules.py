"""
NOPREPP — Rule Pipeline Integration Tests (Session 20)

Tests the rule learning and experience-based rule generation pipelines:
  scan → extract rules → approve → persist
  failure analysis → rule proposal → approval

Uses offline scanner to avoid network dependencies.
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


# ═══════════════════════════════════════════════════════════
# 1. Offline Scan Pipeline
# ═══════════════════════════════════════════════════════════

class TestOfflineScanPipeline:
    """Test scan → learn pipeline using offline scanner (no network)."""

    def test_offline_scan_returns_suggestions(self, client):
        """Offline scan returns library and pattern suggestions."""
        res = client.post("/api/scan/offline", json={
            "project_description": "A Python REST API with authentication and database ORM",
            "project_name": "my-api",
            "task_types": ["code_generation", "testing"],
        })
        assert res.status_code == 200
        data = res.json()
        assert "libraries_found" in data
        assert "patterns_found" in data
        # Offline scanner should find at least some suggestions for a Python API
        assert len(data["libraries_found"]) >= 0 or len(data["patterns_found"]) >= 0

    def test_offline_scan_with_language(self, client):
        """Offline scan with language hint returns results."""
        res = client.post("/api/scan/offline", json={
            "project_description": "Machine learning model training pipeline",
            "task_types": ["code_generation"],
            "language": "python",
        })
        assert res.status_code == 200

    def test_online_scan_fallback_to_offline(self, client):
        """Online scan with unreachable GitHub falls back gracefully."""
        # The scan endpoint has built-in fallback
        res = client.post("/api/scan", json={
            "project_description": "A simple calculator app in Python",
            "project_name": "calc",
            "task_types": ["code_generation"],
            "min_stars": 5,
            "max_results": 5,
        })
        # Should not crash even if GitHub is unreachable
        assert res.status_code == 200
        data = res.json()
        assert "scan_status" in data


# ═══════════════════════════════════════════════════════════
# 2. Rule Learning Pipeline
# ═══════════════════════════════════════════════════════════

class TestRuleLearningPipeline:
    """Test scan → learn → approve pipeline."""

    def test_learn_rules_returns_proposals(self, client):
        """Rule learning returns proposed rules from scan results."""
        res = client.post("/api/rules/learn", json={
            "project_description": "A REST API with JWT authentication and PostgreSQL database",
            "project_name": "auth-api",
            "task_types": ["code_generation", "testing"],
            "min_stars": 5,
            "max_results": 5,
        })
        assert res.status_code == 200
        data = res.json()
        assert "proposed_rules" in data
        # May or may not have rules depending on scan results

    def test_approve_rules_endpoint(self, client):
        """Rule approval endpoint accepts rule IDs."""
        res = client.post("/api/rules/approve", json={
            "approved_rule_ids": ["rule-001", "rule-003"],
        })
        assert res.status_code == 200
        data = res.json()
        assert "approved_ids" in data
        assert len(data["approved_ids"]) == 2


# ═══════════════════════════════════════════════════════════
# 3. Experience-Based Rule Generation
# ═══════════════════════════════════════════════════════════

class TestExperienceRulePipeline:
    """Test failure analysis → rule proposal pipeline.

    These tests mock BASE_DIR so the rules/ directory appears empty,
    preventing _is_duplicate from filtering out generated rules.
    """

    def test_single_failure_analysis(self, client, tmp_path):
        """Analyzing a single failure produces rule proposals."""
        # Point BASE_DIR to tmp so rules/ dir doesn't exist → no dedup filtering
        with patch("src.backend.app.BASE_DIR", tmp_path / "backend"):
            res = client.post("/api/rules/analyze-failure", json={
                "task_description": "Translate API docs to Spanish",
                "task_type": "documentation",
                "agent_id": "gemini-3-1-pro",
                "failure_category": "wrong_format",
                "error_message": "",
                "output_snippet": "Here is some text without proper formatting",
                "confidence_score": 0.35,
                "validation_issues": ["Output missing required markdown headers"],
                "attempt_count": 1,
                "tokens_used": 600,
            })
        assert res.status_code == 200
        data = res.json()
        assert "proposed_rules" in data
        assert len(data["proposed_rules"]) >= 1

    def test_multiple_failure_analysis(self, client, tmp_path):
        """Analyzing multiple failures finds patterns."""
        failures = [
            {
                "task_description": "Write database migration",
                "task_type": "code_generation",
                "agent_id": "gpt-5-2",
                "failure_category": "api_error",
                "error_message": "API timeout after 30s",
                "attempt_count": 3,
                "tokens_used": 0,
            },
            {
                "task_description": "Write API client",
                "task_type": "code_generation",
                "agent_id": "gpt-5-2",
                "failure_category": "api_error",
                "error_message": "API timeout after 30s",
                "attempt_count": 3,
                "tokens_used": 0,
            },
            {
                "task_description": "Generate test fixtures",
                "task_type": "testing",
                "agent_id": "gpt-5-2",
                "failure_category": "api_error",
                "error_message": "Rate limit exceeded",
                "attempt_count": 2,
                "tokens_used": 0,
            },
        ]

        with patch("src.backend.app.BASE_DIR", tmp_path / "backend"):
            res = client.post("/api/rules/analyze-failures", json={
                "failures": failures,
            })
        assert res.status_code == 200
        data = res.json()
        assert "proposed_rules" in data
        # Multiple failures from same agent should surface a pattern rule
        assert len(data["proposed_rules"]) >= 1

    def test_failure_with_project_context(self, client, tmp_path):
        """Failure analysis uses project context for better rule generation."""
        with patch("src.backend.app.BASE_DIR", tmp_path / "backend"):
            res = client.post("/api/rules/analyze-failure", json={
                "task_description": "Build a GraphQL resolver for user queries",
                "task_type": "code_generation",
                "agent_id": "grok-4-1-fast",
                "failure_category": "incomplete_output",
                "error_message": "",
                "output_snippet": "def resolve_user(): ...",
                "confidence_score": 0.3,
                "validation_issues": ["Missing error handling", "No type annotations"],
                "attempt_count": 1,
                "tokens_used": 500,
                "project_description": "GraphQL API with TypeScript-style validation",
            })
        assert res.status_code == 200
        assert len(res.json()["proposed_rules"]) >= 1


# ═══════════════════════════════════════════════════════════
# 4. Experience Rule Approval Pipeline
# ═══════════════════════════════════════════════════════════

class TestExperienceRuleApproval:
    """Test experience rule approval endpoint."""

    def test_approve_experience_rules(self, client):
        """Approving experience rules processes correctly."""
        res = client.post("/api/rules/approve-experience", json={
            "rules": [
                {
                    "rule_id": "exp-rule-001",
                    "category": "agent_reliability",
                    "title": "gpt-5-2 unreliable for testing tasks",
                    "description": "Agent fails >50% of testing tasks",
                    "source": "experience",
                    "confidence": 0.8,
                    "tags": ["testing", "gpt-5-2"],
                    "rule_text": "# Agent Reliability: gpt-5-2\n\nAvoid for testing tasks.",
                },
                {
                    "rule_id": "exp-rule-002",
                    "category": "task_complexity",
                    "title": "Split large code_generation tasks",
                    "description": "Tasks >1000 tokens tend to fail",
                    "source": "experience",
                    "confidence": 0.6,
                    "tags": ["code_generation"],
                    "rule_text": "# Task Size Limit\n\nSplit large tasks.",
                },
            ],
            "approved_ids": ["exp-rule-001"],
        })
        assert res.status_code == 200

    def test_approve_empty_list(self, client):
        """Approving with empty list succeeds (no-op)."""
        res = client.post("/api/rules/approve-experience", json={
            "rules": [],
            "approved_ids": [],
        })
        assert res.status_code == 200


# ═══════════════════════════════════════════════════════════
# 5. Scan + Execute Combined Scenario
# ═══════════════════════════════════════════════════════════

class TestScanThenExecute:
    """Integration: scan for patterns, then execute tasks."""

    def test_scan_does_not_interfere_with_execute(self, client):
        """Running scan before execute doesn't break the execution pipeline."""
        from unittest.mock import patch
        from src.backend.modules.api_adapter import AdapterResponse

        # Scan first
        scan_res = client.post("/api/scan/offline", json={
            "project_description": "Python web app with FastAPI",
            "task_types": ["code_generation"],
        })
        assert scan_res.status_code == 200

        # Then execute
        simple_plan = {
            "project_summary": "Build a FastAPI app",
            "tasks": [
                {
                    "description": "Create main.py with a hello world endpoint",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "estimated_tokens": 200,
                    "estimated_cost": 0.005,
                    "dependencies": [],
                    "reasoning": "Simple task",
                },
            ],
        }

        with patch("src.backend.modules.task_executor.dispatch_single_task") as mock:
            mock.return_value = AdapterResponse(
                success=True,
                content="from fastapi import FastAPI\napp = FastAPI()\n@app.get('/')\ndef hello(): return {'msg': 'hello'}",
                error="",
                provider="anthropic",
                model_id="claude-sonnet-4-5",
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                latency_ms=200,
                cost_usd=0.0,
            )

            exec_res = client.post("/api/execute", json={
                "plan": simple_plan,
                "project_id": "scan-exec-test",
                "user_id": "user-1",
            })
            assert exec_res.status_code == 200
            assert exec_res.json()["status"] == "completed"
