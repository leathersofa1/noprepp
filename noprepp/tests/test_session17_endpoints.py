"""
Tests for Session 17 API endpoints: Task Decomposition, Internet Scanner, Rule Learning.

Tests the /api/plan/preview, /api/plan/approve, /api/scan, /api/scan/offline,
/api/rules/learn, and /api/rules/approve endpoints.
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


# ── Helpers ──

def _sample_plan():
    """Return a sample plan for preview/approval tests."""
    return {
        "project_summary": "Build a REST API",
        "tasks": [
            {
                "description": "Generate API handler",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 2000,
                "estimated_cost": 0.02,
                "dependencies": [],
                "reasoning": "Strong code generation.",
            },
            {
                "description": "Write tests",
                "task_type": "testing",
                "recommended_agent": "claude-haiku-3-5",
                "estimated_tokens": 1000,
                "estimated_cost": 0.005,
                "dependencies": [0],
                "reasoning": "Cost-effective for testing.",
            },
        ],
    }


# ── Plan Preview Endpoint ──

class TestPlanPreviewEndpoint:

    def test_basic_preview(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["total_tasks"] == 2
        assert data["project_id"] == "test-proj"
        assert data["approval_status"] == "pending"
        assert "tasks" in data

    def test_preview_has_cost_estimates(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
        })
        data = res.json()
        assert data["total_cost_low"] > 0
        assert data["total_cost_high"] > data["total_cost_low"]

    def test_preview_with_budget_cap(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
            "budget_cap": 10.0,
        })
        data = res.json()
        assert data["budget_ok"] is True
        assert data["budget_cap"] == 10.0

    def test_preview_budget_exceeded(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
            "budget_cap": 0.001,
        })
        data = res.json()
        assert data["budget_ok"] is False

    def test_preview_has_risk_warnings(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
            "budget_cap": 0.001,
        })
        data = res.json()
        assert len(data["risk_warnings"]) > 0

    def test_preview_has_dependency_info(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
        })
        data = res.json()
        assert "dependency_chains" in data

    def test_preview_tasks_have_fallbacks(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
        })
        data = res.json()
        # At least first task should have fallback agents
        assert len(data["tasks"][0]["fallback_agents"]) > 0

    def test_preview_empty_plan(self):
        res = client.post("/api/plan/preview", json={
            "plan": {
                "project_summary": "Empty",
                "tasks": [],
            },
            "project_id": "test-proj",
        })
        data = res.json()
        assert data["total_tasks"] == 0
        assert "Empty plan" in data["plan_summary"]

    def test_preview_weight_mode(self):
        res = client.post("/api/plan/preview", json={
            "plan": _sample_plan(),
            "project_id": "test-proj",
            "weight_mode": "quality",
        })
        data = res.json()
        assert data["weight_mode"] == "quality"
        assert "quality" in data["plan_summary"].lower()


# ── Scan Offline Endpoint ──

class TestScanOfflineEndpoint:

    def test_basic_offline_scan(self):
        res = client.post("/api/scan/offline", json={
            "project_description": "Build a REST API with authentication and database",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["scan_status"] == "completed"
        assert "libraries_found" in data
        assert "patterns_found" in data

    def test_offline_scan_with_name(self):
        res = client.post("/api/scan/offline", json={
            "project_description": "Machine learning pipeline",
            "project_name": "ML Platform",
        })
        data = res.json()
        assert data["scan_status"] == "completed"

    def test_offline_scan_empty_description(self):
        res = client.post("/api/scan/offline", json={
            "project_description": "",
        })
        data = res.json()
        assert data["scan_status"] == "completed"

    def test_offline_scan_testing_project(self):
        res = client.post("/api/scan/offline", json={
            "project_description": "Automated testing framework",
            "task_types": ["testing"],
        })
        data = res.json()
        assert data["scan_status"] == "completed"


# ── Rule Learning Endpoint ──

class TestRuleLearningEndpoint:

    def test_learn_rules(self):
        res = client.post("/api/rules/learn", json={
            "project_description": "Build a REST API with authentication and database storage",
        })
        assert res.status_code == 200
        data = res.json()
        assert data["learning_status"] == "completed"
        assert "proposed_rules" in data
        # Should find at least security guardrail (authentication keyword)
        categories = [r["category"] for r in data["proposed_rules"]]
        assert "guardrail" in categories

    def test_learn_rules_with_detail(self):
        res = client.post("/api/rules/learn", json={
            "project_description": "Multi-agent AI orchestration platform with testing",
            "project_name": "NOPREPP",
            "task_types": ["code_generation", "testing"],
        })
        data = res.json()
        assert data["learning_status"] == "completed"
        # Each rule should have required fields
        for rule in data["proposed_rules"]:
            assert "rule_id" in rule
            assert "category" in rule
            assert "title" in rule
            assert "confidence" in rule

    def test_learn_rules_empty_description(self):
        res = client.post("/api/rules/learn", json={
            "project_description": "",
        })
        data = res.json()
        assert data["learning_status"] == "completed"


# ── Rule Approval Endpoint ──

class TestRuleApprovalEndpoint:

    def test_approve_rules(self):
        res = client.post("/api/rules/approve", json={
            "approved_rule_ids": ["proposed_1", "proposed_3"],
        })
        assert res.status_code == 200
        data = res.json()
        assert "approved_ids" in data
        assert len(data["approved_ids"]) == 2

    def test_approve_empty(self):
        res = client.post("/api/rules/approve", json={
            "approved_rule_ids": [],
        })
        assert res.status_code == 200


# ── Existing Endpoints Still Work ──

class TestExistingEndpointsUnchanged:

    def test_health_check(self):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"

    def test_explain_ranking_still_works(self):
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "balanced",
        })
        assert res.status_code == 200

    def test_scan_endpoint_exists(self):
        """Verify the online scan endpoint is registered."""
        res = client.post("/api/scan", json={
            "project_description": "test project",
        })
        # Should return 200 (may have empty results if GitHub unreachable)
        assert res.status_code == 200
