"""
NOPREPP — Task Executor Tests

Tests: dependency resolution, budget enforcement, fallback chains,
execution plan building. Does NOT test actual API dispatch.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.task_executor import (
    resolve_execution_order,
    check_budget,
    build_fallback_chain,
    build_execution_plan,
    ExecutionPlan,
    TaskExecution,
    TaskStatus,
)


class TestDependencyResolution:
    """Test topological sort for task ordering."""

    def test_no_tasks(self):
        assert resolve_execution_order([]) == []

    def test_single_task(self):
        tasks = [{"description": "task 0", "dependencies": []}]
        assert resolve_execution_order(tasks) == [0]

    def test_sequential_dependencies(self):
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": [0]},
            {"description": "task 2", "dependencies": [1]},
        ]
        order = resolve_execution_order(tasks)
        assert order == [0, 1, 2]

    def test_parallel_then_dependent(self):
        """Tasks 0 and 1 independent, task 2 depends on both."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": []},
            {"description": "task 2", "dependencies": [0, 1]},
        ]
        order = resolve_execution_order(tasks)
        assert order.index(0) < order.index(2)
        assert order.index(1) < order.index(2)

    def test_diamond_dependency(self):
        """Task 3 depends on 1 and 2, which both depend on 0."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": [0]},
            {"description": "task 2", "dependencies": [0]},
            {"description": "task 3", "dependencies": [1, 2]},
        ]
        order = resolve_execution_order(tasks)
        assert order[0] == 0
        assert order[-1] == 3

    def test_circular_dependency_raises(self):
        tasks = [
            {"description": "task 0", "dependencies": [1]},
            {"description": "task 1", "dependencies": [0]},
        ]
        with pytest.raises(ValueError, match="Circular dependency"):
            resolve_execution_order(tasks)

    def test_self_dependency_raises(self):
        tasks = [
            {"description": "task 0", "dependencies": [0]},
        ]
        with pytest.raises(ValueError, match="Circular dependency"):
            resolve_execution_order(tasks)

    def test_missing_dependency_field(self):
        """Tasks without dependencies field treated as no dependencies."""
        tasks = [
            {"description": "task 0"},
            {"description": "task 1"},
        ]
        order = resolve_execution_order(tasks)
        assert set(order) == {0, 1}

    def test_five_task_chain(self):
        tasks = [
            {"description": f"task {i}", "dependencies": [i - 1] if i > 0 else []}
            for i in range(5)
        ]
        order = resolve_execution_order(tasks)
        assert order == [0, 1, 2, 3, 4]


class TestBudgetEnforcement:
    """Test budget checking logic."""

    def test_no_cap_always_allowed(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1")
        result = check_budget(plan, 1.0)
        assert result["allowed"] is True

    def test_within_budget(self):
        plan = ExecutionPlan(
            project_id="p1", user_id="u1",
            budget_cap=1.0, total_cost_usd=0.5,
        )
        result = check_budget(plan, 0.3)
        assert result["allowed"] is True

    def test_exceeds_budget(self):
        plan = ExecutionPlan(
            project_id="p1", user_id="u1",
            budget_cap=1.0, total_cost_usd=0.9,
        )
        result = check_budget(plan, 0.2)
        assert result["allowed"] is False
        assert "exceeds" in result["reason"].lower() or "remaining" in result["reason"].lower()

    def test_budget_exhausted(self):
        plan = ExecutionPlan(
            project_id="p1", user_id="u1",
            budget_cap=1.0, total_cost_usd=1.0,
        )
        result = check_budget(plan, 0.01)
        assert result["allowed"] is False
        assert "exhausted" in result["reason"].lower()

    def test_zero_cost_task_allowed(self):
        plan = ExecutionPlan(
            project_id="p1", user_id="u1",
            budget_cap=0.01, total_cost_usd=0.009,
        )
        result = check_budget(plan, 0.0)
        assert result["allowed"] is True


class TestFallbackChain:
    """Test cross-provider fallback chain building."""

    def test_primary_agent_in_chain(self):
        chain = build_fallback_chain("claude-sonnet-4-5", "code_generation")
        assert len(chain) >= 1
        assert chain[0]["agent_id"] == "claude-sonnet-4-5"

    def test_fallback_exists(self):
        chain = build_fallback_chain("claude-sonnet-4-5", "code_generation")
        assert len(chain) >= 2  # Should have at least one fallback

    def test_cross_provider_fallback(self):
        """Fallback chain should prefer different providers."""
        chain = build_fallback_chain("claude-sonnet-4-5", "code_generation")
        if len(chain) >= 2:
            providers = [a.get("provider") for a in chain]
            # At least 2 different providers
            assert len(set(providers)) >= 2

    def test_unknown_agent_returns_empty(self):
        chain = build_fallback_chain("nonexistent-agent", "code_generation")
        assert chain == []

    def test_chain_respects_max(self):
        chain = build_fallback_chain(
            "claude-opus-4-6", "code_generation", max_fallbacks=1
        )
        assert len(chain) <= 2  # Primary + 1 fallback


class TestRankingBasedFallback:
    """Test that fallback uses ranking engine with weight/budget awareness."""

    def test_all_fallbacks_cross_provider(self):
        """Every agent's first fallback should be from a different provider."""
        test_agents = [
            "claude-opus-4-6", "claude-sonnet-4-5", "claude-haiku-4-5",
            "gpt-5-2", "gpt-5-2-codex", "gpt-5-2-thinking",
            "gemini-3-1-pro",
        ]
        for agent_id in test_agents:
            chain = build_fallback_chain(agent_id, "code_generation")
            if len(chain) >= 2:
                assert chain[0]["provider"] != chain[1]["provider"], (
                    f"{agent_id}: first fallback {chain[1]['agent_id']} "
                    f"is same provider ({chain[1]['provider']})"
                )

    def test_budget_mode_fallback_prefers_cheap(self):
        """In budget mode, fallback agents should be cost-efficient."""
        chain = build_fallback_chain(
            "claude-opus-4-6", "code_generation", weight_vector="budget"
        )
        assert len(chain) >= 2
        # First fallback should NOT be another premium agent
        fallback_price = chain[1]["pricing"]["output_per_million"]
        primary_price = chain[0]["pricing"]["output_per_million"]
        assert fallback_price <= primary_price

    def test_quality_mode_fallback_prefers_capable(self):
        """In quality mode, fallback agents should have high capability."""
        chain = build_fallback_chain(
            "claude-opus-4-6", "architecture", weight_vector="quality"
        )
        assert len(chain) >= 2
        # Fallback should have decent architecture capability
        fallback_cap = chain[1]["capabilities"].get("architecture", 0)
        assert fallback_cap >= 0.7

    def test_weight_mode_changes_fallback_order(self):
        """Different weight modes should produce different fallback chains."""
        budget_chain = build_fallback_chain(
            "claude-sonnet-4-5", "code_generation", weight_vector="budget"
        )
        quality_chain = build_fallback_chain(
            "claude-sonnet-4-5", "code_generation", weight_vector="quality"
        )
        if len(budget_chain) >= 2 and len(quality_chain) >= 2:
            # The fallback agent should differ between modes
            assert budget_chain[1]["agent_id"] != quality_chain[1]["agent_id"], (
                "Budget and quality modes should pick different fallbacks"
            )

    def test_no_circular_fallback(self):
        """Chain should never contain the same agent twice."""
        chain = build_fallback_chain(
            "deepseek-v3-2", "code_generation", max_fallbacks=5
        )
        ids = [a["agent_id"] for a in chain]
        assert len(ids) == len(set(ids)), "Duplicate agents in fallback chain"

    def test_budget_remaining_influences_fallback(self):
        """Low remaining budget should shift fallback toward cheaper agents."""
        # Generous budget
        rich_chain = build_fallback_chain(
            "claude-sonnet-4-5", "code_generation",
            weight_vector="balanced",
            budget_remaining=100.0,
            budget_cap=100.0,
        )
        # Tight budget
        tight_chain = build_fallback_chain(
            "claude-sonnet-4-5", "code_generation",
            weight_vector="balanced",
            budget_remaining=0.05,
            budget_cap=1.0,
        )
        if len(rich_chain) >= 2 and len(tight_chain) >= 2:
            rich_fallback_cost = rich_chain[1]["pricing"]["output_per_million"]
            tight_fallback_cost = tight_chain[1]["pricing"]["output_per_million"]
            assert tight_fallback_cost <= rich_fallback_cost


class TestBuildExecutionPlan:
    """Test execution plan construction from brain plan."""

    def test_basic_plan(self):
        brain_plan = {
            "project_summary": "Test project",
            "tasks": [
                {
                    "description": "Write code",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                },
                {
                    "description": "Write tests",
                    "task_type": "testing",
                    "recommended_agent": "gpt-5-2",
                },
            ],
        }
        plan = build_execution_plan(brain_plan, "proj-1", "user-1", budget_cap=5.0)
        assert plan.project_id == "proj-1"
        assert plan.user_id == "user-1"
        assert len(plan.tasks) == 2
        assert plan.budget_cap == 5.0
        assert plan.tasks[0].task_type == "code_generation"
        assert plan.tasks[1].task_type == "testing"

    def test_empty_plan(self):
        brain_plan = {"project_summary": "Empty", "tasks": []}
        plan = build_execution_plan(brain_plan, "p1", "u1")
        assert len(plan.tasks) == 0

    def test_task_defaults(self):
        brain_plan = {
            "tasks": [{"description": "task", "task_type": "other", "recommended_agent": "x"}]
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        task = plan.tasks[0]
        assert task.status == TaskStatus.PENDING
        assert task.attempts == 0
        assert task.output == ""
        assert task.confidence_score == 0.0


class TestTaskStatus:
    """Test TaskStatus enum."""

    def test_all_statuses_exist(self):
        assert TaskStatus.PENDING.value == "pending"
        assert TaskStatus.DISPATCHED.value == "dispatched"
        assert TaskStatus.COMPLETED.value == "completed"
        assert TaskStatus.FAILED.value == "failed"
        assert TaskStatus.STUCK.value == "stuck"
        assert TaskStatus.SKIPPED.value == "skipped"
