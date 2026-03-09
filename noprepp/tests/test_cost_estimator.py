"""
NOPREPP — Cost Estimator Tests

Tests: token estimates, cost ranges, plan-level estimates, edge cases.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.cost_estimator import (
    estimate_tokens, estimate_cost, estimate_plan_cost
)
from src.backend.modules.agent_registry import load_registry


class TestEstimateTokens:
    """Token estimation for individual tasks."""

    def test_returns_positive_values(self):
        result = estimate_tokens("code_generation")
        assert result["input_tokens"] > 0
        assert result["output_tokens"] > 0
        assert result["total_tokens"] == result["input_tokens"] + result["output_tokens"]

    def test_complex_tasks_more_tokens(self):
        simple = estimate_tokens("code_generation", "simple")
        complex_ = estimate_tokens("code_generation", "complex")
        assert complex_["total_tokens"] > simple["total_tokens"]

    def test_unknown_task_type_uses_default(self):
        result = estimate_tokens("alien_task_type")
        assert result["total_tokens"] > 0

    def test_all_known_task_types(self):
        task_types = ["code_generation", "debugging", "testing",
                      "documentation", "review", "design", "refactoring", "other"]
        for tt in task_types:
            result = estimate_tokens(tt)
            assert result["total_tokens"] > 0, f"Failed for task type: {tt}"


class TestEstimateCost:
    """Cost estimation for individual tasks."""

    def test_returns_cost_range(self):
        pricing = {"input_per_million": 3.0, "output_per_million": 15.0}
        result = estimate_cost("code_generation", pricing)
        assert "cost_low" in result
        assert "cost_mid" in result
        assert "cost_high" in result
        assert result["cost_low"] < result["cost_mid"] < result["cost_high"]

    def test_low_is_70_percent(self):
        pricing = {"input_per_million": 3.0, "output_per_million": 15.0}
        result = estimate_cost("code_generation", pricing)
        assert abs(result["cost_low"] - result["cost_mid"] * 0.7) < 0.0001

    def test_high_is_150_percent(self):
        pricing = {"input_per_million": 3.0, "output_per_million": 15.0}
        result = estimate_cost("code_generation", pricing)
        assert abs(result["cost_high"] - result["cost_mid"] * 1.5) < 0.0001

    def test_cheaper_agent_lower_cost(self):
        expensive = {"input_per_million": 15.0, "output_per_million": 75.0}
        cheap = {"input_per_million": 0.27, "output_per_million": 1.10}
        exp_result = estimate_cost("code_generation", expensive)
        cheap_result = estimate_cost("code_generation", cheap)
        assert cheap_result["cost_mid"] < exp_result["cost_mid"]

    def test_zero_pricing_returns_zero_cost(self):
        pricing = {"input_per_million": 0, "output_per_million": 0}
        result = estimate_cost("code_generation", pricing)
        assert result["cost_mid"] == 0.0


class TestEstimatePlanCost:
    """Plan-level cost estimation."""

    def test_multi_task_plan(self):
        registry = load_registry()
        tasks = [
            {"task_type": "code_generation", "recommended_agent": "claude-sonnet-4-5"},
            {"task_type": "testing", "recommended_agent": "claude-sonnet-4-5"},
            {"task_type": "documentation", "recommended_agent": "gemini-3-1-pro"},
        ]
        result = estimate_plan_cost(tasks, registry)
        assert result["total_low"] > 0
        assert result["total_high"] > result["total_low"]
        assert len(result["per_task"]) == 3

    def test_empty_plan_returns_zero(self):
        result = estimate_plan_cost([], [])
        assert result["total_low"] == 0.0
        assert result["total_high"] == 0.0
        assert result["per_task"] == []

    def test_unknown_agent_uses_default_pricing(self):
        tasks = [{"task_type": "code_generation", "recommended_agent": "nonexistent-agent"}]
        result = estimate_plan_cost(tasks, [])
        assert result["total_low"] > 0  # Should still produce an estimate
