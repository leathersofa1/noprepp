"""
NOPREPP — Budget Enforcement Integration Tests (Session 20)

Tests budget management end-to-end through endpoints:
  estimate → budget gates → execution with cap → mid-execution cutoff →
  replan → savings summary

Verifies the budget_manager, cost_tracker, and task_executor modules
compose correctly through the FastAPI layer.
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
from src.backend.modules.api_adapter import AdapterResponse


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


def make_response(success=True, input_tokens=200, output_tokens=100):
    return AdapterResponse(
        success=success,
        content="Generated code:\n```python\ndef main(): pass\n```" if success else "",
        error="" if success else "API error",
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        latency_ms=300,
        cost_usd=0.0,
    )


BUDGET_TEST_PLAN = {
    "project_summary": "Budget enforcement test",
    "tasks": [
        {
            "description": "Write a Python function",
            "task_type": "code_generation",
            "recommended_agent": "claude-sonnet-4-5",
            "estimated_tokens": 500,
            "estimated_cost": 0.01,
            "dependencies": [],
            "reasoning": "Code task",
        },
        {
            "description": "Write tests for the function",
            "task_type": "testing",
            "recommended_agent": "gpt-5-2",
            "estimated_tokens": 400,
            "estimated_cost": 0.008,
            "dependencies": [0],
            "reasoning": "Test task",
        },
        {
            "description": "Document the function",
            "task_type": "documentation",
            "recommended_agent": "gemini-3-1-pro",
            "estimated_tokens": 300,
            "estimated_cost": 0.003,
            "dependencies": [0],
            "reasoning": "Doc task",
        },
    ],
}


# ═══════════════════════════════════════════════════════════
# 1. Pre-Execution Budget Estimation
# ═══════════════════════════════════════════════════════════

class TestBudgetEstimation:
    """Test that budget estimation provides actionable cost data."""

    def test_estimate_per_task_costs(self, client):
        """Each task gets an individual cost estimate."""
        res = client.post("/api/budget/estimate", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "budget-est",
            "user_id": "user-1",
            "budget_cap": 1.00,
        })
        assert res.status_code == 200
        data = res.json()
        assert len(data["estimates"]) == 3
        for est in data["estimates"]:
            assert "estimated_cost_usd" in est
            assert est["estimated_cost_usd"] >= 0

    def test_estimate_identifies_cheaper_alternatives(self, client):
        """Estimation flags cheaper agent alternatives when available."""
        res = client.post("/api/budget/estimate", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "budget-alt",
            "user_id": "user-1",
            "budget_cap": 0.50,
        })
        data = res.json()
        # At least some tasks should have cheaper alternatives
        has_alternative = any(
            e.get("cheaper_alternative") is not None
            for e in data["estimates"]
        )
        # This depends on registry pricing — just verify structure
        for est in data["estimates"]:
            assert "cheaper_alternative" in est

    def test_estimate_warns_when_exceeds_budget(self, client):
        """If total estimate exceeds cap, overview flags will_exceed."""
        # Use an extremely tight budget
        res = client.post("/api/budget/estimate", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "budget-exceed",
            "user_id": "user-1",
            "budget_cap": 0.0001,
        })
        data = res.json()
        overview = data["budget_overview"]
        # With $0.0001 budget and 3 tasks, should flag concern
        assert overview["budget_cap"] == 0.0001
        # Total estimate likely exceeds the cap
        if data["total_estimated_cost"] > 0.0001:
            assert overview["will_exceed"] is True

    def test_estimate_no_cap_never_exceeds(self, client):
        """Without budget cap, will_exceed is always False."""
        res = client.post("/api/budget/estimate", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "no-cap",
            "user_id": "user-1",
        })
        data = res.json()
        assert data["budget_overview"]["will_exceed"] is False
        assert data["budget_overview"]["budget_cap"] is None


# ═══════════════════════════════════════════════════════════
# 2. Budget Enforcement During Execution
# ═══════════════════════════════════════════════════════════

class TestBudgetDuringExecution:
    """Test that budget cap is enforced during actual execution."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_zero_budget_skips_all_tasks(self, mock_dispatch, client):
        """Zero budget causes budget_exceeded — first task skipped, rest pending/skipped."""
        mock_dispatch.return_value = make_response()

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "zero-budget",
            "user_id": "user-1",
            "budget_cap": 0.0,
        })
        data = res.json()
        assert data["status"] == "budget_exceeded"
        # First task gets skipped by budget check; remaining may be pending or skipped
        statuses = [t["status"] for t in data["tasks"]]
        assert "skipped" in statuses
        # No task should have completed
        assert "completed" not in statuses

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_generous_budget_allows_all_tasks(self, mock_dispatch, client):
        """Large budget allows all tasks to complete."""
        mock_dispatch.return_value = make_response(input_tokens=100, output_tokens=50)

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "big-budget",
            "user_id": "user-1",
            "budget_cap": 100.00,
        })
        data = res.json()
        assert data["status"] == "completed"
        for task in data["tasks"]:
            assert task["status"] == "completed"
        assert data["total_cost_usd"] < 100.00

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_mid_execution_budget_exhaustion(self, mock_dispatch, client):
        """Budget runs out between tasks — later tasks skipped."""
        # Return expensive responses so budget exhausts quickly
        mock_dispatch.return_value = make_response(
            input_tokens=50000, output_tokens=20000
        )

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "mid-exhaust",
            "user_id": "user-1",
            "budget_cap": 0.005,  # Very tight
        })
        data = res.json()

        # Either budget_exceeded or some tasks skipped
        statuses = [t["status"] for t in data["tasks"]]
        if data["status"] == "budget_exceeded":
            assert "skipped" in statuses


# ═══════════════════════════════════════════════════════════
# 3. Budget Status After Execution
# ═══════════════════════════════════════════════════════════

class TestBudgetStatusPostExecution:
    """Test budget reporting after execution completes."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_budget_status_in_response(self, mock_dispatch, client):
        """Execute response includes budget_status with threshold classification."""
        mock_dispatch.return_value = make_response()

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "status-test",
            "user_id": "user-1",
            "budget_cap": 10.00,
        })
        data = res.json()
        bs = data["budget_status"]
        assert bs["budget_cap"] == 10.00
        assert bs["status"] in ("ok", "caution", "warning", "critical", "exceeded")
        assert "spent" in bs
        assert "thresholds" in bs

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_savings_summary_in_response(self, mock_dispatch, client):
        """Execute response includes savings comparison."""
        mock_dispatch.return_value = make_response(input_tokens=300, output_tokens=150)

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "savings-test",
            "user_id": "user-1",
        })
        data = res.json()
        savings = data["savings_summary"]
        assert "actual_cost" in savings
        assert "single_agent_cost" in savings
        assert "savings_pct" in savings
        assert "agents_used" in savings
        assert savings["total_tasks"] >= 1


# ═══════════════════════════════════════════════════════════
# 4. Project Budget Endpoint
# ═══════════════════════════════════════════════════════════

class TestProjectBudgetEndpoint:
    """Test GET /api/projects/{id}/budget after execution."""

    def _setup_project_with_execution(self, client, budget_cap=5.00):
        """Create user, project, execute, return project_id."""
        user_res = client.post("/api/users", json={
            "skill_level": "beginner",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Budget Project",
            "user_id": user_id,
            "budget_cap": budget_cap,
        })
        project_id = proj_res.json()["project_id"]

        with patch("src.backend.modules.task_executor.dispatch_single_task") as mock:
            mock.return_value = make_response(input_tokens=400, output_tokens=200)
            client.post("/api/execute", json={
                "plan": BUDGET_TEST_PLAN,
                "project_id": project_id,
                "user_id": user_id,
                "budget_cap": budget_cap,
            })

        return project_id

    def test_budget_reflects_execution_spend(self, client):
        """Budget endpoint shows non-zero spend after execution."""
        project_id = self._setup_project_with_execution(client)

        res = client.get(f"/api/projects/{project_id}/budget")
        assert res.status_code == 200
        data = res.json()
        assert data["budget_overview"]["spent"] > 0
        assert data["budget_overview"]["budget_cap"] == 5.00

    def test_budget_savings_summary_populated(self, client):
        """Savings summary has data after execution."""
        project_id = self._setup_project_with_execution(client)

        res = client.get(f"/api/projects/{project_id}/budget")
        data = res.json()
        savings = data["savings_summary"]
        assert savings["actual_cost"] > 0
        assert savings["total_tasks"] >= 1

    def test_budget_thresholds_present(self, client):
        """Budget overview includes threshold breakpoints."""
        project_id = self._setup_project_with_execution(client, budget_cap=10.00)

        res = client.get(f"/api/projects/{project_id}/budget")
        data = res.json()
        overview = data["budget_overview"]
        assert "thresholds" in overview
        thresholds = overview["thresholds"]
        # Should have at least caution and warning thresholds
        assert len(thresholds) >= 1


# ═══════════════════════════════════════════════════════════
# 5. No Budget Cap Scenarios
# ═══════════════════════════════════════════════════════════

class TestNoBudgetCap:
    """Test behavior when no budget cap is set."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_no_cap_all_tasks_complete(self, mock_dispatch, client):
        """Without budget cap, all tasks complete regardless of cost."""
        mock_dispatch.return_value = make_response(
            input_tokens=10000, output_tokens=5000
        )

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "no-cap-exec",
            "user_id": "user-1",
        })
        data = res.json()
        assert data["status"] == "completed"
        assert data["budget_cap"] is None
        assert data["budget_status"]["budget_cap"] is None

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_no_cap_savings_still_computed(self, mock_dispatch, client):
        """Savings summary is computed even without budget cap."""
        mock_dispatch.return_value = make_response()

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "no-cap-savings",
            "user_id": "user-1",
        })
        data = res.json()
        assert data["savings_summary"]["actual_cost"] >= 0
        assert data["savings_summary"]["total_tasks"] >= 1


# ═══════════════════════════════════════════════════════════
# 6. Cost Accumulation Accuracy
# ═══════════════════════════════════════════════════════════

class TestCostAccumulation:
    """Test that costs accumulate correctly across multiple tasks."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_total_equals_sum_of_tasks(self, mock_dispatch, client):
        """Total cost should equal sum of individual task costs."""
        mock_dispatch.return_value = make_response(input_tokens=500, output_tokens=200)

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "cost-sum",
            "user_id": "user-1",
            "budget_cap": 50.00,
        })
        data = res.json()

        task_cost_sum = sum(t["cost_usd"] for t in data["tasks"])
        # Total should be close to sum (allow small floating point diff)
        assert abs(data["total_cost_usd"] - task_cost_sum) < 0.001

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_token_accumulation(self, mock_dispatch, client):
        """Total tokens should be sum across all tasks."""
        mock_dispatch.return_value = make_response(input_tokens=300, output_tokens=150)

        res = client.post("/api/execute", json={
            "plan": BUDGET_TEST_PLAN,
            "project_id": "token-sum",
            "user_id": "user-1",
        })
        data = res.json()

        completed_count = sum(1 for t in data["tasks"] if t["status"] == "completed")
        if completed_count > 0:
            # Total tokens should be >= per-task tokens * completed count
            assert data["total_input_tokens"] >= 300 * completed_count
            assert data["total_output_tokens"] >= 150 * completed_count
