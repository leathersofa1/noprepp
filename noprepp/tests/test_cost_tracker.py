"""
NOPREPP — Cost Tracker Tests

Tests: token tracking, cost entries, task/project summaries,
overhead/reasoning split, single-agent comparison.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.cost_tracker import (
    TokenUsage,
    CostEntry,
    TaskCostSummary,
    ProjectCostSummary,
    CostTracker,
)


class TestTokenUsage:
    """Test token usage data class."""

    def test_total_tokens(self):
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        assert usage.total_tokens == 150

    def test_overhead_ratio(self):
        usage = TokenUsage(input_tokens=1000, overhead_tokens=200)
        assert usage.overhead_ratio == 0.2

    def test_overhead_ratio_zero_input(self):
        usage = TokenUsage(input_tokens=0, overhead_tokens=0)
        assert usage.overhead_ratio == 0.0


class TestCostTracker:
    """Test cost tracking and aggregation."""

    def setup_method(self):
        self.tracker = CostTracker()

    def test_record_entry(self):
        entry = CostEntry(
            task_id="t1",
            provider="anthropic",
            model_id="claude-sonnet-4-5",
            agent_id="claude-sonnet-4-5",
            tokens=TokenUsage(input_tokens=100, output_tokens=50),
            cost_usd=0.01,
            latency_ms=500,
        )
        self.tracker.record(entry)
        summary = self.tracker.get_task_summary("t1")
        assert summary.total_input_tokens == 100
        assert summary.total_output_tokens == 50
        assert summary.total_cost_usd == 0.01

    def test_task_summary_aggregates(self):
        """Multiple entries for same task aggregate correctly."""
        for i in range(3):
            self.tracker.record(CostEntry(
                task_id="t1",
                provider="anthropic",
                model_id="claude",
                agent_id="claude",
                tokens=TokenUsage(input_tokens=100, output_tokens=50),
                cost_usd=0.01,
                latency_ms=500,
                is_retry=(i > 0),
            ))
        summary = self.tracker.get_task_summary("t1")
        assert summary.total_input_tokens == 300
        assert summary.total_cost_usd == 0.03
        assert summary.attempts == 3
        assert summary.retries == 2

    def test_project_summary(self):
        """Project summary aggregates across tasks."""
        self.tracker.record(CostEntry(
            task_id="t1", provider="anthropic", model_id="claude",
            agent_id="claude", cost_usd=0.05,
            tokens=TokenUsage(input_tokens=500, output_tokens=200),
        ))
        self.tracker.record(CostEntry(
            task_id="t2", provider="openai", model_id="gpt-5",
            agent_id="gpt-5", cost_usd=0.03,
            tokens=TokenUsage(input_tokens=300, output_tokens=100),
        ))
        summary = self.tracker.get_project_summary("proj1")
        assert summary.total_tasks == 2
        assert summary.total_cost_usd == 0.08
        assert summary.total_input_tokens == 800

    def test_validation_cost_tracked(self):
        self.tracker.record(CostEntry(
            task_id="t1", provider="anthropic", model_id="claude",
            agent_id="claude", cost_usd=0.05,
            tokens=TokenUsage(input_tokens=500, output_tokens=200),
        ))
        self.tracker.record(CostEntry(
            task_id="t1", provider="anthropic", model_id="claude",
            agent_id="claude", cost_usd=0.01, is_validation=True,
            tokens=TokenUsage(input_tokens=100, output_tokens=20),
        ))
        summary = self.tracker.get_task_summary("t1")
        assert summary.validation_cost_usd == 0.01

    def test_multi_provider_tracking(self):
        self.tracker.record(CostEntry(
            task_id="t1", provider="anthropic", model_id="claude",
            agent_id="claude", cost_usd=0.05,
            tokens=TokenUsage(input_tokens=500, output_tokens=200),
        ))
        self.tracker.record(CostEntry(
            task_id="t1", provider="openai", model_id="gpt-5",
            agent_id="gpt-5", cost_usd=0.03, is_retry=True,
            tokens=TokenUsage(input_tokens=300, output_tokens=100),
        ))
        summary = self.tracker.get_task_summary("t1")
        assert set(summary.providers_used) == {"anthropic", "openai"}

    def test_clear(self):
        self.tracker.record(CostEntry(
            task_id="t1", provider="test", model_id="test",
            agent_id="test", cost_usd=1.0,
            tokens=TokenUsage(),
        ))
        self.tracker.clear()
        summary = self.tracker.get_project_summary()
        assert summary.total_tasks == 0

    def test_empty_tracker(self):
        summary = self.tracker.get_project_summary()
        assert summary.total_tasks == 0
        assert summary.total_cost_usd == 0.0


class TestProjectCostSummary:
    """Test project summary computed properties."""

    def test_cost_per_completed_task(self):
        summary = ProjectCostSummary(
            project_id="p1",
            total_cost_usd=0.10,
            completed_tasks=5,
        )
        assert summary.cost_per_completed_task == 0.02

    def test_cost_per_completed_task_zero(self):
        summary = ProjectCostSummary(project_id="p1", completed_tasks=0)
        assert summary.cost_per_completed_task == 0.0

    def test_overhead_ratio_with_validation(self):
        summary = ProjectCostSummary(
            project_id="p1",
            total_cost_usd=0.10,
            validation_cost_usd=0.02,
            task_summaries=[],
        )
        assert summary.overhead_ratio == 0.2


class TestSingleAgentComparison:
    """Test cost savings comparison (Competitive Advantage #7)."""

    def test_savings_calculation(self):
        tracker = CostTracker()
        # Record a task using a cheap agent
        tracker.record(CostEntry(
            task_id="t1", provider="deepseek", model_id="deepseek-chat",
            agent_id="deepseek-v3-1", cost_usd=0.001,
            tokens=TokenUsage(input_tokens=1000, output_tokens=500),
        ))
        result = tracker.get_single_agent_comparison()
        assert result["actual_cost"] == 0.001
        assert result["single_agent_cost"] > result["actual_cost"]
        assert result["savings_usd"] > 0
        assert result["savings_pct"] > 0

    def test_empty_tracker_comparison(self):
        tracker = CostTracker()
        result = tracker.get_single_agent_comparison()
        assert result["savings_usd"] == 0
