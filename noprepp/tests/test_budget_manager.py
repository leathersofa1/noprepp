"""
NOPREPP — Budget Manager Tests

Tests: budget status computation, cost estimation, re-planning,
budget gate checks, state updates, savings summary, overview.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.budget_manager import (
    BudgetStatus,
    BudgetState,
    CostEstimate,
    CostSavingsSummary,
    BUDGET_THRESHOLDS,
    compute_budget_status,
    estimate_task_cost,
    estimate_plan_cost,
    replan_to_cheaper_agents,
    check_budget_gate,
    update_budget_state,
    compute_savings_summary,
    get_budget_overview,
)


@pytest.fixture
def registry():
    """Load the real agent registry."""
    from src.backend.modules.agent_registry import load_registry
    return load_registry()


@pytest.fixture
def sample_tasks():
    """Sample task list for testing."""
    return [
        {
            "description": "Write unit tests",
            "task_type": "code_generation",
            "recommended_agent": "claude-sonnet-4-5",
            "estimated_tokens": 4000,
            "dependencies": [],
        },
        {
            "description": "Generate documentation",
            "task_type": "documentation",
            "recommended_agent": "gpt-5-2",
            "estimated_tokens": 3000,
            "dependencies": [0],
        },
        {
            "description": "Review code",
            "task_type": "review",
            "recommended_agent": "claude-opus-4-5",
            "estimated_tokens": 2000,
            "dependencies": [0],
        },
    ]


class TestBudgetStatus:
    """Budget status computation from spend ratio."""

    def test_ok_when_no_cap(self):
        assert compute_budget_status(100.0, None) == BudgetStatus.OK

    def test_ok_when_zero_cap(self):
        assert compute_budget_status(0.0, 0.0) == BudgetStatus.OK

    def test_ok_under_50_pct(self):
        assert compute_budget_status(0.40, 1.00) == BudgetStatus.OK

    def test_caution_at_50_pct(self):
        assert compute_budget_status(0.50, 1.00) == BudgetStatus.CAUTION

    def test_caution_at_65_pct(self):
        assert compute_budget_status(0.65, 1.00) == BudgetStatus.CAUTION

    def test_warning_at_70_pct(self):
        assert compute_budget_status(0.70, 1.00) == BudgetStatus.WARNING

    def test_warning_at_85_pct(self):
        assert compute_budget_status(0.85, 1.00) == BudgetStatus.WARNING

    def test_critical_at_90_pct(self):
        assert compute_budget_status(0.90, 1.00) == BudgetStatus.CRITICAL

    def test_critical_at_99_pct(self):
        assert compute_budget_status(0.99, 1.00) == BudgetStatus.CRITICAL

    def test_exceeded_at_100_pct(self):
        assert compute_budget_status(1.00, 1.00) == BudgetStatus.EXCEEDED

    def test_exceeded_over_cap(self):
        assert compute_budget_status(1.50, 1.00) == BudgetStatus.EXCEEDED


class TestBudgetState:
    """BudgetState dataclass properties."""

    def test_remaining_with_cap(self):
        state = BudgetState(budget_cap=1.00, spent=0.30)
        assert state.remaining == pytest.approx(0.70)

    def test_remaining_without_cap(self):
        state = BudgetState(budget_cap=None, spent=0.30)
        assert state.remaining is None

    def test_remaining_clamps_to_zero(self):
        state = BudgetState(budget_cap=1.00, spent=1.50)
        assert state.remaining == 0.0

    def test_spent_pct(self):
        state = BudgetState(budget_cap=2.00, spent=0.50)
        assert state.spent_pct == 25.0

    def test_spent_pct_no_cap(self):
        state = BudgetState(budget_cap=None, spent=10.0)
        assert state.spent_pct == 0.0

    def test_will_exceed_true(self):
        state = BudgetState(budget_cap=1.00, spent=0.70, estimated_remaining_cost=0.50)
        assert state.will_exceed is True

    def test_will_exceed_false(self):
        state = BudgetState(budget_cap=1.00, spent=0.30, estimated_remaining_cost=0.20)
        assert state.will_exceed is False

    def test_will_exceed_no_cap(self):
        state = BudgetState(budget_cap=None, spent=0.30, estimated_remaining_cost=999.0)
        assert state.will_exceed is False


class TestCostEstimation:
    """Cost estimation from registry pricing."""

    def test_estimate_known_agent(self, registry):
        """Claude Sonnet 4.5: $3/M input, $15/M output."""
        cost = estimate_task_cost("claude-sonnet-4-5", 10000, registry)
        # 3000 input * $3/M + 7000 output * $15/M
        expected = (3000 / 1_000_000) * 3.0 + (7000 / 1_000_000) * 15.0
        assert cost == pytest.approx(expected, rel=1e-4)

    def test_estimate_cheap_agent(self, registry):
        """Mistral Nemo: $0.02/M input, $0.04/M output — very cheap."""
        cost = estimate_task_cost("mistral-nemo", 10000, registry)
        assert cost < 0.001  # Extremely cheap

    def test_estimate_unknown_agent_returns_default(self, registry):
        cost = estimate_task_cost("nonexistent-99", 5000, registry)
        assert cost == 0.05  # Default fallback

    def test_estimate_zero_tokens_uses_max_output(self, registry):
        cost = estimate_task_cost("claude-sonnet-4-5", 0, registry)
        assert cost > 0  # Should use default token count

    def test_estimate_plan_cost_returns_estimates(self, sample_tasks, registry):
        estimates = estimate_plan_cost(sample_tasks, registry)
        assert len(estimates) == 3
        assert all(isinstance(e, CostEstimate) for e in estimates)
        assert all(e.estimated_cost_usd >= 0 for e in estimates)

    def test_estimate_plan_cost_finds_cheaper_alternatives(self, registry):
        """Expensive agent should have a cheaper alternative."""
        tasks = [
            {
                "description": "test",
                "task_type": "code_generation",
                "recommended_agent": "claude-opus-4-5",  # Most expensive
                "estimated_tokens": 5000,
            }
        ]
        estimates = estimate_plan_cost(tasks, registry)
        assert len(estimates) == 1
        # Opus ($15/$75) is very expensive — cheaper alternatives exist
        assert estimates[0].cheaper_alternative is not None
        assert estimates[0].cheaper_cost_usd < estimates[0].estimated_cost_usd


class TestReplanning:
    """Re-planning to cheaper agents when budget is tight."""

    def test_replan_swaps_expensive_agents(self, registry):
        tasks = [
            {
                "description": "test task",
                "task_type": "code_generation",
                "recommended_agent": "claude-opus-4-5",
                "estimated_tokens": 10000,
            },
        ]
        # Very tight budget — Opus estimated at ~$0.534
        replanned = replan_to_cheaper_agents(tasks, budget_remaining=0.01, registry=registry)
        # Should have swapped to a cheaper agent
        assert replanned[0].get("recommended_agent") != "claude-opus-4-5" or \
               replanned[0].get("_replanned_from") is not None

    def test_replan_no_change_when_budget_ample(self, registry):
        tasks = [
            {
                "description": "test task",
                "task_type": "code_generation",
                "recommended_agent": "mistral-nemo",  # Very cheap
                "estimated_tokens": 1000,
            },
        ]
        replanned = replan_to_cheaper_agents(tasks, budget_remaining=100.0, registry=registry)
        # Should NOT have swapped — Nemo is already cheap
        assert replanned[0]["recommended_agent"] == "mistral-nemo"
        assert "_replanned_from" not in replanned[0]

    def test_replan_empty_tasks(self, registry):
        result = replan_to_cheaper_agents([], budget_remaining=1.0, registry=registry)
        assert result == []

    def test_replan_distributes_budget_equally(self, registry):
        """With 2 tasks and $0.10 budget, each gets $0.05."""
        tasks = [
            {
                "description": "task 1",
                "task_type": "code_generation",
                "recommended_agent": "gpt-5-2",  # Expensive
                "estimated_tokens": 5000,
            },
            {
                "description": "task 2",
                "task_type": "code_generation",
                "recommended_agent": "gpt-5-2",
                "estimated_tokens": 5000,
            },
        ]
        replanned = replan_to_cheaper_agents(tasks, budget_remaining=0.10, registry=registry)
        # Both tasks should be replanned to cheaper agents
        for t in replanned:
            est = estimate_task_cost(t["recommended_agent"], 5000, registry)
            assert est <= 0.06  # Each task should fit in ~$0.05 budget


class TestBudgetGate:
    """Budget gate check before task execution."""

    def test_no_cap_always_allowed(self):
        state = BudgetState(budget_cap=None, spent=0.0)
        result = check_budget_gate(state, 10.0)
        assert result["allowed"] is True
        assert result["action"] == "proceed"

    def test_budget_exhausted(self):
        state = BudgetState(budget_cap=1.00, spent=1.00)
        result = check_budget_gate(state, 0.05)
        assert result["allowed"] is False
        assert result["action"] == "halt"
        assert result["status"] == "exceeded"

    def test_task_exceeds_remaining(self):
        state = BudgetState(budget_cap=1.00, spent=0.90)
        result = check_budget_gate(state, 0.20)
        assert result["allowed"] is False
        assert result["action"] == "replan"

    def test_task_exceeds_after_replan_halts(self):
        state = BudgetState(budget_cap=1.00, spent=0.90, replanned=True)
        result = check_budget_gate(state, 0.20)
        assert result["allowed"] is False
        assert result["action"] == "halt"  # Already replanned, now halt

    def test_critical_suggests_replan(self):
        state = BudgetState(budget_cap=1.00, spent=0.92)
        result = check_budget_gate(state, 0.01)  # Fits, but critical
        assert result["allowed"] is True
        assert result["status"] == "critical"
        assert result["action"] == "replan"

    def test_critical_after_replan_proceeds(self):
        state = BudgetState(budget_cap=1.00, spent=0.92, replanned=True)
        result = check_budget_gate(state, 0.01)
        assert result["allowed"] is True
        assert result["action"] == "proceed"

    def test_warning_proceeds(self):
        state = BudgetState(budget_cap=1.00, spent=0.75)
        result = check_budget_gate(state, 0.05)
        assert result["allowed"] is True
        assert result["status"] == "warning"
        assert result["action"] == "proceed"

    def test_caution_proceeds(self):
        state = BudgetState(budget_cap=1.00, spent=0.55)
        result = check_budget_gate(state, 0.05)
        assert result["allowed"] is True
        assert result["status"] == "caution"

    def test_ok_proceeds(self):
        state = BudgetState(budget_cap=1.00, spent=0.10)
        result = check_budget_gate(state, 0.05)
        assert result["allowed"] is True
        assert result["status"] == "ok"


class TestUpdateBudgetState:
    """Budget state updates after task completion."""

    def test_updates_spent(self):
        state = BudgetState(budget_cap=1.00, spent=0.20)
        updated = update_budget_state(state, task_cost=0.05, tasks_remaining=3)
        assert updated.spent == pytest.approx(0.25)
        assert updated.tasks_completed == 1
        assert updated.tasks_remaining == 3

    def test_warning_message_on_critical(self):
        state = BudgetState(budget_cap=1.00, spent=0.85)
        updated = update_budget_state(state, task_cost=0.06, tasks_remaining=2)
        assert updated.status == BudgetStatus.CRITICAL
        assert updated.warning_message is not None
        assert "critical" in updated.warning_message.lower()

    def test_warning_message_on_warning(self):
        state = BudgetState(budget_cap=1.00, spent=0.65)
        updated = update_budget_state(state, task_cost=0.06, tasks_remaining=3)
        assert updated.status == BudgetStatus.WARNING
        assert updated.warning_message is not None

    def test_no_warning_when_ok(self):
        state = BudgetState(budget_cap=1.00, spent=0.10)
        updated = update_budget_state(state, task_cost=0.05, tasks_remaining=5)
        assert updated.status == BudgetStatus.OK
        assert updated.warning_message is None

    def test_exceeded_warning(self):
        state = BudgetState(budget_cap=1.00, spent=0.95)
        updated = update_budget_state(state, task_cost=0.06, tasks_remaining=1)
        assert updated.status == BudgetStatus.EXCEEDED
        assert "exceeded" in updated.warning_message.lower()


class TestSavingsSummary:
    """Post-execution cost savings computation."""

    def test_empty_results(self):
        summary = compute_savings_summary([])
        assert summary.actual_cost == 0.0
        assert summary.total_tasks == 0

    def test_computes_actual_cost(self, registry):
        results = [
            {"input_tokens": 1000, "output_tokens": 2000, "cost_usd": 0.05, "agent_id": "claude-sonnet-4-5"},
            {"input_tokens": 500, "output_tokens": 1000, "cost_usd": 0.01, "agent_id": "mistral-nemo"},
        ]
        summary = compute_savings_summary(results, registry)
        assert summary.actual_cost == pytest.approx(0.06)
        assert summary.total_tasks == 2
        assert len(summary.agents_used) == 2

    def test_savings_vs_expensive(self, registry):
        """Multi-agent cost should be less than all-expensive cost."""
        results = [
            {"input_tokens": 5000, "output_tokens": 10000, "cost_usd": 0.001, "agent_id": "mistral-nemo"},
        ]
        summary = compute_savings_summary(results, registry)
        # Using cheapest agent — savings should be positive
        assert summary.savings_vs_expensive > 0
        assert summary.savings_pct > 0
        assert summary.single_agent_cost > summary.actual_cost

    def test_cheapest_single_less_than_expensive(self, registry):
        results = [
            {"input_tokens": 1000, "output_tokens": 2000, "cost_usd": 0.05, "agent_id": "claude-sonnet-4-5"},
        ]
        summary = compute_savings_summary(results, registry)
        assert summary.cheapest_single_cost <= summary.single_agent_cost

    def test_avg_cost_per_task(self, registry):
        results = [
            {"input_tokens": 1000, "output_tokens": 2000, "cost_usd": 0.10},
            {"input_tokens": 1000, "output_tokens": 2000, "cost_usd": 0.20},
        ]
        summary = compute_savings_summary(results, registry)
        assert summary.avg_cost_per_task == pytest.approx(0.15)


class TestBudgetOverview:
    """Budget overview dict for API responses."""

    def test_overview_with_cap(self):
        overview = get_budget_overview(
            budget_cap=1.00, spent=0.30,
            tasks_completed=2, tasks_remaining=3,
        )
        assert overview["budget_cap"] == 1.00
        assert overview["spent"] == pytest.approx(0.30)
        assert overview["remaining"] == pytest.approx(0.70)
        assert overview["spent_pct"] == 30.0
        assert overview["status"] == "ok"
        assert "thresholds" in overview

    def test_overview_without_cap(self):
        overview = get_budget_overview(
            budget_cap=None, spent=0.30,
            tasks_completed=2, tasks_remaining=3,
        )
        assert overview["budget_cap"] is None
        assert overview["remaining"] is None
        assert overview["will_exceed"] is False

    def test_overview_thresholds(self):
        overview = get_budget_overview(
            budget_cap=10.00, spent=0.0,
            tasks_completed=0, tasks_remaining=5,
        )
        assert overview["thresholds"]["caution"] == pytest.approx(5.00)
        assert overview["thresholds"]["warning"] == pytest.approx(7.00)
        assert overview["thresholds"]["critical"] == pytest.approx(9.00)

    def test_overview_with_estimates(self):
        estimates = [
            CostEstimate(task_index=0, agent_id="a", estimated_cost_usd=0.10),
            CostEstimate(task_index=1, agent_id="b", estimated_cost_usd=0.20),
        ]
        overview = get_budget_overview(
            budget_cap=0.50, spent=0.10,
            tasks_completed=1, tasks_remaining=2,
            plan_estimates=estimates,
        )
        assert overview["estimated_total"] == pytest.approx(0.40)  # 0.10 + 0.10 + 0.20
        assert overview["will_exceed"] is False

    def test_overview_will_exceed(self):
        estimates = [
            CostEstimate(task_index=0, agent_id="a", estimated_cost_usd=0.50),
        ]
        overview = get_budget_overview(
            budget_cap=0.50, spent=0.30,
            tasks_completed=1, tasks_remaining=1,
            plan_estimates=estimates,
        )
        assert overview["will_exceed"] is True
