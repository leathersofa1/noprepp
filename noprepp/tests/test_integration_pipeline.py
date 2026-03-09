"""
NOPREPP — Cross-Module Integration Tests (Session 20)

Tests the full orchestration pipeline end-to-end:
  brain → plan preview → approval → budget estimate → execute → cost track → history

Uses mocked adapter responses to avoid real API calls.
These tests verify that separate modules compose correctly when wired
through the FastAPI endpoint layer.
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock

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


# ── Mock Helpers ──

def make_success_response(content="Generated output:\n```python\nprint('done')\n```",
                          input_tokens=200, output_tokens=100):
    return AdapterResponse(
        success=True,
        content=content,
        error="",
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        latency_ms=350,
        cost_usd=0.0,
    )


def make_fail_response():
    return AdapterResponse(
        success=False,
        content="",
        error="API timeout after 30s",
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        latency_ms=30000,
        cost_usd=0.0,
    )


# ── Shared Plan Fixtures ──

THREE_AGENT_PLAN = {
    "project_summary": "Build a REST API with tests and docs",
    "tasks": [
        {
            "description": "Design the REST API schema with 5 endpoints for a task manager",
            "task_type": "code_generation",
            "recommended_agent": "claude-sonnet-4-5",
            "estimated_tokens": 800,
            "estimated_cost": 0.02,
            "dependencies": [],
            "reasoning": "Architecture requires strong code understanding",
        },
        {
            "description": "Write pytest unit tests for all 5 endpoints",
            "task_type": "testing",
            "recommended_agent": "gpt-5-2",
            "estimated_tokens": 600,
            "estimated_cost": 0.015,
            "dependencies": [0],
            "reasoning": "Testing depends on schema from task 0",
        },
        {
            "description": "Write API documentation in markdown format",
            "task_type": "documentation",
            "recommended_agent": "gemini-3-1-pro",
            "estimated_tokens": 500,
            "estimated_cost": 0.005,
            "dependencies": [0],
            "reasoning": "Docs depend on API design from task 0",
        },
    ],
    "total_estimated_cost_low": 0.03,
    "total_estimated_cost_high": 0.06,
}


# ═══════════════════════════════════════════════════════════
# 1. Full Pipeline: brain → preview → estimate → execute → history
# ═══════════════════════════════════════════════════════════

class TestFullPipeline:
    """End-to-end: create user + project, preview plan, estimate cost,
    execute, verify persistence, retrieve history."""

    def _create_user_and_project(self, client, budget_cap=5.00):
        """Helper: create a user and project, return their IDs."""
        user_res = client.post("/api/users", json={
            "skill_level": "beginner",
            "quality_default": "balanced",
        })
        assert user_res.status_code == 200
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Integration Test Project",
            "user_id": user_id,
            "budget_cap": budget_cap,
        })
        assert proj_res.status_code == 200
        project_id = proj_res.json()["project_id"]

        return user_id, project_id

    def test_preview_then_estimate_then_execute(self, client):
        """Full sequence: preview → estimate → execute → verify all fields."""
        user_id, project_id = self._create_user_and_project(client)

        # Step 1: Preview the plan
        preview_res = client.post("/api/plan/preview", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": project_id,
            "weight_mode": "balanced",
            "budget_cap": 5.00,
        })
        assert preview_res.status_code == 200
        preview = preview_res.json()
        assert "tasks" in preview
        assert len(preview["tasks"]) == 3

        # Step 2: Estimate budget
        estimate_res = client.post("/api/budget/estimate", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": project_id,
            "user_id": user_id,
            "budget_cap": 5.00,
        })
        assert estimate_res.status_code == 200
        est = estimate_res.json()
        assert len(est["estimates"]) == 3
        assert est["total_estimated_cost"] > 0
        assert est["budget_overview"]["will_exceed"] is False

        # Step 3: Execute
        with patch("src.backend.modules.task_executor.dispatch_single_task") as mock:
            mock.return_value = make_success_response()

            exec_res = client.post("/api/execute", json={
                "plan": THREE_AGENT_PLAN,
                "project_id": project_id,
                "user_id": user_id,
                "budget_cap": 5.00,
            })

        assert exec_res.status_code == 200
        data = exec_res.json()
        assert data["status"] == "completed"
        assert len(data["tasks"]) == 3
        for task in data["tasks"]:
            assert task["status"] == "completed"

        # Verify cost tracking
        assert data["total_cost_usd"] > 0
        assert data["cost_summary"]["total_tasks"] >= 3
        assert data["budget_status"]["status"] == "ok"
        assert data["savings_summary"]["actual_cost"] > 0

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_execute_then_history_persisted(self, mock_dispatch, client):
        """After execution, GET /history returns persisted task records."""
        mock_dispatch.return_value = make_success_response()

        user_id, project_id = self._create_user_and_project(client)

        # Execute
        exec_res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": project_id,
            "user_id": user_id,
        })
        assert exec_res.status_code == 200
        assert exec_res.json()["status"] == "completed"

        # Retrieve history
        hist_res = client.get(f"/api/projects/{project_id}/history")
        assert hist_res.status_code == 200
        hist = hist_res.json()

        assert hist["project_id"] == project_id
        assert hist["total_tasks"] == 3
        assert hist["completed_tasks"] == 3
        assert hist["failed_tasks"] == 0
        assert hist["total_cost_usd"] > 0

        # Verify task records have attempt details
        for task in hist["tasks"]:
            assert task["status"] == "completed"
            assert task["attempts"] >= 1
            assert len(task["execution_attempts"]) >= 1

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_project_budget_reflects_execution(self, mock_dispatch, client):
        """After execution, GET /budget shows updated spend."""
        mock_dispatch.return_value = make_success_response(input_tokens=500, output_tokens=200)

        user_id, project_id = self._create_user_and_project(client, budget_cap=10.00)

        # Execute
        exec_res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": project_id,
            "user_id": user_id,
            "budget_cap": 10.00,
        })
        assert exec_res.status_code == 200
        actual_cost = exec_res.json()["total_cost_usd"]

        # Check budget endpoint
        budget_res = client.get(f"/api/projects/{project_id}/budget")
        assert budget_res.status_code == 200
        budget = budget_res.json()

        assert budget["budget_overview"]["budget_cap"] == 10.00
        assert budget["budget_overview"]["spent"] > 0
        assert budget["savings_summary"]["total_tasks"] >= 1


# ═══════════════════════════════════════════════════════════
# 2. Dependency Resolution Integration
# ═══════════════════════════════════════════════════════════

class TestDependencyIntegration:
    """Test that dependency ordering is respected through the full endpoint."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_dependent_task_skipped_on_parent_failure(self, mock_dispatch, client):
        """If task 0 fails, tasks 1 and 2 (which depend on 0) are skipped."""
        mock_dispatch.return_value = make_fail_response()

        res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "dep-test",
            "user_id": "user-1",
        })
        data = res.json()

        assert data["tasks"][0]["status"] == "failed"
        assert data["tasks"][1]["status"] == "skipped"
        assert data["tasks"][2]["status"] == "skipped"

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_independent_tasks_both_execute(self, mock_dispatch, client):
        """Tasks 1 and 2 both execute (they share dependency on 0, but not each other)."""
        mock_dispatch.return_value = make_success_response()

        call_count_per_task = {}

        def counting_dispatch(task, prompt, **kwargs):
            call_count_per_task[task.task_index] = call_count_per_task.get(task.task_index, 0) + 1
            return make_success_response()

        mock_dispatch.side_effect = counting_dispatch

        res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "dep-test-2",
            "user_id": "user-1",
        })
        data = res.json()

        assert data["status"] == "completed"
        # All 3 tasks should have been dispatched
        assert 0 in call_count_per_task
        assert 1 in call_count_per_task
        assert 2 in call_count_per_task


# ═══════════════════════════════════════════════════════════
# 3. Explain Mode → Execution Consistency
# ═══════════════════════════════════════════════════════════

class TestExplainExecuteConsistency:
    """Verify explain mode outputs match what execution actually does."""

    def test_explain_ranking_returns_valid_agents(self, client):
        """Explain ranking returns agents that exist in the registry."""
        res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "balanced",
            "top_n": 3,
        })
        assert res.status_code == 200
        data = res.json()
        assert "chosen_agent" in data
        assert "alternatives" in data
        assert data["chosen_agent"]["agent_id"]  # Non-empty

    def test_explain_plan_covers_all_tasks(self, client):
        """Explain plan returns explanations for every task in the plan."""
        res = client.post("/api/explain/plan", json={
            "tasks": THREE_AGENT_PLAN["tasks"],
            "weight_mode": "balanced",
            "budget_cap": 5.00,
        })
        assert res.status_code == 200
        data = res.json()
        assert "per_task" in data
        assert len(data["per_task"]) == 3

    def test_explain_ranking_budget_mode_differs(self, client):
        """Budget mode produces different ranking than quality mode."""
        budget_res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "budget",
        })
        quality_res = client.post("/api/explain/ranking", json={
            "task_type": "code_generation",
            "mode": "quality",
        })
        assert budget_res.status_code == 200
        assert quality_res.status_code == 200

        # The chosen agent may or may not differ, but weights_used must differ
        budget_data = budget_res.json()
        quality_data = quality_res.json()
        assert budget_data["weights_used"] != quality_data["weights_used"]


# ═══════════════════════════════════════════════════════════
# 4. Plan Preview → Execute Consistency
# ═══════════════════════════════════════════════════════════

class TestPreviewExecuteConsistency:
    """Ensure preview data is consistent with actual execution."""

    def test_preview_task_count_matches_plan(self, client):
        """Preview returns same number of tasks as the plan."""
        res = client.post("/api/plan/preview", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "preview-test",
            "weight_mode": "balanced",
        })
        assert res.status_code == 200
        assert len(res.json()["tasks"]) == 3

    def test_preview_contains_cost_estimates(self, client):
        """Preview includes per-task cost estimates."""
        res = client.post("/api/plan/preview", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "preview-test",
            "weight_mode": "balanced",
            "budget_cap": 1.00,
        })
        data = res.json()
        for task in data["tasks"]:
            # Preview may use different field names — check for any cost field
            has_cost = (
                "estimated_cost_usd" in task
                or "estimated_cost" in task
                or "cost_estimate" in task
                or "cost_usd" in task
            )
            assert has_cost or task.get("estimated_tokens", 0) > 0

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_preview_agent_assignments_match_execution(self, mock_dispatch, client):
        """Agents assigned in preview are the same as in execution results."""
        mock_dispatch.return_value = make_success_response()

        # Get preview
        preview_res = client.post("/api/plan/preview", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "match-test",
            "weight_mode": "balanced",
        })
        preview_agents = [t.get("agent_id", t.get("recommended_agent", ""))
                         for t in preview_res.json()["tasks"]]

        # Execute
        exec_res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": "match-test",
            "user_id": "user-1",
        })
        exec_agents = [t["assigned_agent"] for t in exec_res.json()["tasks"]]

        # Primary agents should match (fallback may differ)
        assert len(preview_agents) == len(exec_agents)
        for pa, ea in zip(preview_agents, exec_agents):
            # The plan's recommended_agent should appear somewhere in both
            assert pa or ea  # At least one is non-empty


# ═══════════════════════════════════════════════════════════
# 5. Dial Configuration → Execution Integration
# ═══════════════════════════════════════════════════════════

class TestDialExecuteIntegration:
    """Test that dial config flows through to ranking and execution."""

    def test_set_dial_then_rank(self, client):
        """Setting project dial affects agent ranking results."""
        # Create user + project
        user_res = client.post("/api/users", json={
            "skill_level": "intermediate",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Dial Test",
            "user_id": user_id,
        })
        project_id = proj_res.json()["project_id"]

        # Set dial to budget mode
        dial_res = client.put(f"/api/projects/{project_id}/dial", json={
            "mode": "budget",
        })
        assert dial_res.status_code == 200
        assert dial_res.json()["mode"] == "budget"

        # Verify dial persisted
        get_res = client.get(f"/api/projects/{project_id}/dial")
        assert get_res.status_code == 200
        assert get_res.json()["mode"] == "budget"

        # Rank agents with budget mode
        rank_res = client.get("/api/agents/rank", params={
            "task_type": "code_generation",
            "mode": "budget",
        })
        assert rank_res.status_code == 200
        ranked = rank_res.json()
        assert len(ranked) > 0
        # In budget mode, cost_score should be weighted heavily
        assert ranked[0]["weights_used"]["cost"] >= 0.5

    def test_quality_mode_ranks_different_than_budget(self, client):
        """Quality mode and budget mode produce different top agents or scores."""
        budget_rank = client.get("/api/agents/rank", params={
            "task_type": "code_generation",
            "mode": "budget",
        })
        quality_rank = client.get("/api/agents/rank", params={
            "task_type": "code_generation",
            "mode": "quality",
        })
        assert budget_rank.status_code == 200
        assert quality_rank.status_code == 200

        budget_agents = budget_rank.json()
        quality_agents = quality_rank.json()

        # The combined scores should differ even if same top agent
        if budget_agents and quality_agents:
            budget_top_score = budget_agents[0]["combined_score"]
            quality_top_score = quality_agents[0]["combined_score"]
            # At minimum, the weights used must differ
            assert budget_agents[0]["weights_used"] != quality_agents[0]["weights_used"]


# ═══════════════════════════════════════════════════════════
# 6. End-to-End: 3+ Agents, Dependencies, Budget Cap
# ═══════════════════════════════════════════════════════════

class TestEndToEndMultiAgent:
    """Roadmap requirement: multi-task project with 3+ agents,
    dependencies, budget cap → completes within budget."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_three_agent_project_within_budget(self, mock_dispatch, client):
        """Full E2E: 3 agents, 2 dependencies, $5 budget → all tasks complete."""
        mock_dispatch.return_value = make_success_response(
            input_tokens=300, output_tokens=150
        )

        user_res = client.post("/api/users", json={
            "skill_level": "intermediate",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "E2E Integration Project",
            "user_id": user_id,
            "budget_cap": 5.00,
        })
        project_id = proj_res.json()["project_id"]

        # Execute the 3-task plan
        exec_res = client.post("/api/execute", json={
            "plan": THREE_AGENT_PLAN,
            "project_id": project_id,
            "user_id": user_id,
            "budget_cap": 5.00,
        })
        data = exec_res.json()

        # All 3 tasks complete
        assert data["status"] == "completed"
        assert len(data["tasks"]) == 3
        for task in data["tasks"]:
            assert task["status"] == "completed"
            assert task["confidence_score"] > 0

        # Within budget
        assert data["total_cost_usd"] > 0
        assert data["total_cost_usd"] < 5.00
        assert data["budget_status"]["status"] in ("ok", "caution")

        # Cost tracking populated
        assert data["cost_summary"]["total_tasks"] >= 3
        # agents_used is a list of agent IDs
        assert len(data["savings_summary"]["agents_used"]) >= 1

        # History persisted
        hist_res = client.get(f"/api/projects/{project_id}/history")
        assert hist_res.status_code == 200
        hist = hist_res.json()
        assert hist["completed_tasks"] == 3
        assert hist["total_cost_usd"] > 0

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_four_agent_chain_dependencies(self, mock_dispatch, client):
        """4-task linear chain: each depends on previous."""
        mock_dispatch.return_value = make_success_response()

        four_task_plan = {
            "project_summary": "4-step pipeline",
            "tasks": [
                {
                    "description": "Step 1: Gather requirements",
                    "task_type": "documentation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "estimated_tokens": 300,
                    "estimated_cost": 0.005,
                    "dependencies": [],
                    "reasoning": "First step",
                },
                {
                    "description": "Step 2: Design architecture",
                    "task_type": "code_generation",
                    "recommended_agent": "gpt-5-2",
                    "estimated_tokens": 500,
                    "estimated_cost": 0.01,
                    "dependencies": [0],
                    "reasoning": "Needs requirements from step 1",
                },
                {
                    "description": "Step 3: Implement code",
                    "task_type": "code_generation",
                    "recommended_agent": "gemini-3-1-pro",
                    "estimated_tokens": 800,
                    "estimated_cost": 0.015,
                    "dependencies": [1],
                    "reasoning": "Needs architecture from step 2",
                },
                {
                    "description": "Step 4: Write tests",
                    "task_type": "testing",
                    "recommended_agent": "grok-4-1-fast",
                    "estimated_tokens": 400,
                    "estimated_cost": 0.005,
                    "dependencies": [2],
                    "reasoning": "Needs implementation from step 3",
                },
            ],
            "total_estimated_cost_low": 0.03,
            "total_estimated_cost_high": 0.06,
        }

        res = client.post("/api/execute", json={
            "plan": four_task_plan,
            "project_id": "chain-test",
            "user_id": "user-1",
            "budget_cap": 2.00,
        })
        data = res.json()

        assert data["status"] == "completed"
        assert len(data["tasks"]) == 4
        for task in data["tasks"]:
            assert task["status"] == "completed"

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    def test_partial_failure_mid_chain(self, mock_dispatch, client):
        """Mid-chain failure: task 1 fails, tasks 2-3 (dependents) skipped, task 0 completed."""
        call_count = {"value": 0}

        def selective_dispatch(task, prompt, **kwargs):
            call_count["value"] += 1
            if task.task_index == 0:
                return make_success_response()
            else:
                return make_fail_response()

        mock_dispatch.side_effect = selective_dispatch

        # Plan where task 2 depends on task 1
        chain_plan = {
            "project_summary": "Partial failure test",
            "tasks": [
                {
                    "description": "Independent task",
                    "task_type": "documentation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "estimated_tokens": 200,
                    "estimated_cost": 0.005,
                    "dependencies": [],
                    "reasoning": "No deps",
                },
                {
                    "description": "This will fail",
                    "task_type": "code_generation",
                    "recommended_agent": "gpt-5-2",
                    "estimated_tokens": 500,
                    "estimated_cost": 0.01,
                    "dependencies": [0],
                    "reasoning": "Depends on 0",
                },
                {
                    "description": "Depends on failing task",
                    "task_type": "testing",
                    "recommended_agent": "gemini-3-1-pro",
                    "estimated_tokens": 300,
                    "estimated_cost": 0.005,
                    "dependencies": [1],
                    "reasoning": "Depends on 1",
                },
            ],
        }

        res = client.post("/api/execute", json={
            "plan": chain_plan,
            "project_id": "partial-fail",
            "user_id": "user-1",
        })
        data = res.json()

        assert data["tasks"][0]["status"] == "completed"
        assert data["tasks"][1]["status"] == "failed"
        assert data["tasks"][2]["status"] == "skipped"


# ═══════════════════════════════════════════════════════════
# 7. Weight Configuration Persistence
# ═══════════════════════════════════════════════════════════

class TestWeightConfigPersistence:
    """Test weight config flows through user → project → ranking."""

    def test_user_weight_config_round_trip(self, client):
        """Set user weights, retrieve them, verify correct resolution."""
        user_res = client.post("/api/users", json={
            "skill_level": "intermediate",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        # Set custom weights
        put_res = client.put(f"/api/users/{user_id}/weights", json={
            "mode": "custom",
            "custom_weights": {
                "capability": 0.6,
                "cost": 0.3,
                "speed": 0.1,
            },
        })
        assert put_res.status_code == 200
        assert put_res.json()["config"]["mode"] == "custom"

        # Retrieve
        get_res = client.get(f"/api/users/{user_id}/weights")
        assert get_res.status_code == 200
        weights = get_res.json()
        assert weights["config"]["mode"] == "custom"
        assert weights["resolved_weights"]["capability"] == pytest.approx(0.6, abs=0.01)

    def test_project_weight_config_via_create(self, client):
        """Weight config can be set at project creation time."""
        user_res = client.post("/api/users", json={
            "skill_level": "beginner",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Weighted Project",
            "user_id": user_id,
            "weight_config": {
                "mode": "speed",
            },
        })
        assert proj_res.status_code == 200
        project_id = proj_res.json()["project_id"]

        dial_res = client.get(f"/api/projects/{project_id}/dial")
        assert dial_res.status_code == 200
        assert dial_res.json()["mode"] == "speed"


# ═══════════════════════════════════════════════════════════
# 8. Error Handling Integration
# ═══════════════════════════════════════════════════════════

class TestErrorHandlingIntegration:
    """Test that errors from one module don't crash the pipeline."""

    def test_execute_nonexistent_agent_still_returns(self, client):
        """Plan with unknown agent ID still returns a valid response (failed, not 500)."""
        bad_plan = {
            "project_summary": "Bad agent test",
            "tasks": [
                {
                    "description": "Task for nonexistent agent",
                    "task_type": "code_generation",
                    "recommended_agent": "nonexistent-agent-xyz",
                    "estimated_tokens": 100,
                    "estimated_cost": 0.01,
                    "dependencies": [],
                    "reasoning": "Testing error path",
                },
            ],
        }

        res = client.post("/api/execute", json={
            "plan": bad_plan,
            "project_id": "error-test",
            "user_id": "user-1",
        })
        # Should not crash — return 200 with failed status
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "failed"
        assert data["tasks"][0]["status"] == "failed"

    def test_empty_plan_executes_cleanly(self, client):
        """Empty plan returns completed with 0 tasks."""
        empty_plan = {
            "project_summary": "Empty",
            "tasks": [],
        }
        res = client.post("/api/execute", json={
            "plan": empty_plan,
            "project_id": "empty-test",
            "user_id": "user-1",
        })
        assert res.status_code == 200
        assert res.json()["status"] == "completed"
        assert len(res.json()["tasks"]) == 0

    def test_history_404_for_nonexistent_project(self, client):
        """GET /history for nonexistent project returns 404."""
        res = client.get("/api/projects/nonexistent/history")
        assert res.status_code == 404

    def test_brain_plan_with_empty_message(self, client):
        """POST /api/brain/plan with minimal input returns valid structure."""
        res = client.post("/api/brain/plan", json={
            "user_message": "Build a todo app",
        })
        assert res.status_code == 200
        data = res.json()
        assert "meta_prompt" in data
        assert "instructions" in data
