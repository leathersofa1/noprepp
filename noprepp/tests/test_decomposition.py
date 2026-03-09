"""
Tests for Module J: Task Decomposition Transparency.

Tests the plan preview builder, approval gate, dependency chain detection,
risk analysis, and serialization.
"""

import pytest
from src.backend.modules.decomposition import (
    build_plan_preview,
    validate_approval,
    preview_to_dict,
    TaskPreview,
    PlanPreview,
    _find_dependency_chains,
    _auto_reasoning,
    _get_fallback_agents,
)
from src.backend.modules.agent_registry import load_registry


# ── Fixtures ──

@pytest.fixture
def sample_registry():
    """Load real registry for integration tests."""
    return load_registry()


@pytest.fixture
def single_task_plan():
    return {
        "project_summary": "Build an API endpoint",
        "tasks": [
            {
                "description": "Generate REST API handler",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 2000,
                "estimated_cost": 0.02,
                "dependencies": [],
                "reasoning": "Strong code generation capability.",
            },
        ],
    }


@pytest.fixture
def multi_task_plan():
    return {
        "project_summary": "Build a web app with tests",
        "tasks": [
            {
                "description": "Design database schema",
                "task_type": "design",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 1500,
                "estimated_cost": 0.015,
                "dependencies": [],
            },
            {
                "description": "Generate API code",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 3000,
                "estimated_cost": 0.03,
                "dependencies": [0],
            },
            {
                "description": "Write unit tests",
                "task_type": "testing",
                "recommended_agent": "claude-haiku-3-5",
                "estimated_tokens": 1000,
                "estimated_cost": 0.005,
                "dependencies": [1],
            },
            {
                "description": "Write documentation",
                "task_type": "documentation",
                "recommended_agent": "gpt-5-nano",
                "estimated_tokens": 800,
                "estimated_cost": 0.002,
                "dependencies": [1],
            },
        ],
    }


# ── Build Plan Preview ──

class TestBuildPlanPreview:

    def test_single_task_preview(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        assert preview.total_tasks == 1
        assert preview.unique_agents == 1
        assert preview.approval_status == "pending"
        assert preview.budget_ok is True

    def test_multi_task_preview(self, multi_task_plan, sample_registry):
        preview = build_plan_preview(
            multi_task_plan, "proj-2", registry=sample_registry
        )
        assert preview.total_tasks == 4
        assert preview.unique_agents >= 2
        assert len(preview.tasks) == 4

    def test_cost_estimates(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        assert preview.total_cost_low > 0
        assert preview.total_cost_high > preview.total_cost_low

    def test_cost_high_is_1_5x(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        # High estimate = low * 1.5
        assert abs(preview.total_cost_high - preview.total_cost_low * 1.5) < 0.0001

    def test_budget_ok_within_cap(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1",
            budget_cap=10.0,
            registry=sample_registry,
        )
        assert preview.budget_ok is True

    def test_budget_exceeded(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1",
            budget_cap=0.001,  # Very low cap
            registry=sample_registry,
        )
        assert preview.budget_ok is False
        assert any("exceed" in w.lower() for w in preview.risk_warnings)

    def test_empty_plan(self, sample_registry):
        preview = build_plan_preview(
            {"tasks": []}, "proj-1", registry=sample_registry
        )
        assert preview.total_tasks == 0
        assert "Empty plan" in preview.plan_summary

    def test_weight_mode_in_summary(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1",
            weight_mode="quality",
            registry=sample_registry,
        )
        assert "quality" in preview.plan_summary.lower()

    def test_task_has_fallback_agents(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        assert len(preview.tasks[0].fallback_agents) > 0

    def test_task_capability_match(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        # claude-sonnet-4-5 should have good capability for code_generation
        assert preview.tasks[0].capability_match > 0

    def test_unknown_agent_handled(self, sample_registry):
        plan = {
            "tasks": [{
                "description": "Do something",
                "task_type": "code_generation",
                "recommended_agent": "nonexistent-agent",
                "estimated_tokens": 100,
                "estimated_cost": 0.01,
                "dependencies": [],
            }],
        }
        preview = build_plan_preview(plan, "proj-1", registry=sample_registry)
        assert preview.total_tasks == 1
        assert preview.tasks[0].capability_match == 0


# ── Dependency Chains ──

class TestDependencyChains:

    def test_linear_chain(self):
        tasks = [
            {"dependencies": []},
            {"dependencies": [0]},
            {"dependencies": [1]},
        ]
        chains = _find_dependency_chains(tasks)
        assert len(chains) >= 1
        assert chains[0] == [0, 1, 2]

    def test_no_dependencies(self):
        tasks = [
            {"dependencies": []},
            {"dependencies": []},
        ]
        chains = _find_dependency_chains(tasks)
        # No chains of length > 1
        assert all(len(c) > 1 for c in chains) or len(chains) == 0

    def test_empty_tasks(self):
        chains = _find_dependency_chains([])
        assert chains == []

    def test_multi_task_plan_chains(self, multi_task_plan):
        chains = _find_dependency_chains(multi_task_plan["tasks"])
        # Should find the chain: 0 → 1 → 2 (or 0 → 1 → 3)
        assert len(chains) >= 1
        assert chains[0][0] == 0  # Starts at task 0


# ── Approval Gate ──

class TestApprovalGate:

    def test_approve(self):
        preview = PlanPreview(project_id="p1", plan_summary="test")
        result = validate_approval(preview, "approved")
        assert result["approval_status"] == "approved"
        assert result["plan_ready"] is True
        assert preview.approval_status == "approved"

    def test_reject(self):
        preview = PlanPreview(project_id="p1", plan_summary="test")
        result = validate_approval(preview, "rejected")
        assert result["approval_status"] == "rejected"
        assert result["plan_ready"] is False

    def test_modify_reassign(self, sample_registry):
        task = TaskPreview(
            task_index=0,
            description="Write code",
            task_type="code_generation",
            assigned_agent_id="claude-sonnet-4-5",
            assigned_agent_name="Claude Sonnet 4.5",
            estimated_cost_low=0.01,
            estimated_cost_high=0.015,
            estimated_tokens=1000,
            capability_match=0.95,
        )
        preview = PlanPreview(
            project_id="p1",
            plan_summary="test",
            tasks=[task],
        )
        mods = {"reassign": {"0": "claude-haiku-3-5"}}
        result = validate_approval(preview, "modified", modifications=mods)
        assert result["approval_status"] == "modified"
        assert result["plan_ready"] is True
        assert len(result["modifications_applied"]) == 1

    def test_modify_remove(self):
        tasks = [
            TaskPreview(
                task_index=i,
                description=f"Task {i}",
                task_type="code_generation",
                assigned_agent_id="agent",
                assigned_agent_name="Agent",
                estimated_cost_low=0.01,
                estimated_cost_high=0.015,
                estimated_tokens=100,
                capability_match=0.5,
            )
            for i in range(3)
        ]
        preview = PlanPreview(
            project_id="p1",
            plan_summary="test",
            tasks=tasks,
        )
        mods = {"remove": [1]}
        result = validate_approval(preview, "modified", modifications=mods)
        assert len(preview.tasks) == 2
        assert all(t.task_index != 1 for t in preview.tasks)

    def test_invalid_approval(self):
        preview = PlanPreview(project_id="p1", plan_summary="test")
        result = validate_approval(preview, "invalid_value")
        assert result["approval_status"] == "invalid"
        assert result["plan_ready"] is False


# ── Serialization ──

class TestPreviewSerialization:

    def test_to_dict(self, single_task_plan, sample_registry):
        preview = build_plan_preview(
            single_task_plan, "proj-1", registry=sample_registry
        )
        d = preview_to_dict(preview)
        assert d["project_id"] == "proj-1"
        assert d["total_tasks"] == 1
        assert "tasks" in d
        assert len(d["tasks"]) == 1
        assert "assigned_agent_name" in d["tasks"][0]

    def test_dict_has_all_fields(self, multi_task_plan, sample_registry):
        preview = build_plan_preview(
            multi_task_plan, "proj-2", registry=sample_registry
        )
        d = preview_to_dict(preview)
        expected_keys = {
            "project_id", "plan_summary", "tasks",
            "total_cost_low", "total_cost_high", "total_tasks",
            "unique_agents", "dependency_chains", "risk_warnings",
            "budget_cap", "budget_ok", "weight_mode", "approval_status",
        }
        assert expected_keys.issubset(set(d.keys()))


# ── Helpers ──

class TestAutoReasoning:

    def test_strong_capability(self):
        reason = _auto_reasoning("Claude Sonnet", "code_generation", 0.95, "balanced")
        assert "strong" in reason.lower()
        assert "Claude Sonnet" in reason

    def test_good_capability(self):
        reason = _auto_reasoning("Claude Haiku", "testing", 0.6, "budget")
        assert "good" in reason.lower()

    def test_weak_capability(self):
        reason = _auto_reasoning("GPT-5 Nano", "design", 0.2, "budget")
        assert "cost" in reason.lower() or "budget" in reason.lower()


class TestFallbackAgents:

    def test_returns_fallbacks(self, sample_registry):
        fallbacks = _get_fallback_agents(
            "code_generation", "claude-sonnet-4-5", "balanced", sample_registry
        )
        assert len(fallbacks) > 0
        # Primary agent should not be in fallbacks
        assert "Claude Sonnet 4.5" not in fallbacks

    def test_max_fallbacks(self, sample_registry):
        fallbacks = _get_fallback_agents(
            "code_generation", "claude-sonnet-4-5", "balanced",
            sample_registry, max_fallbacks=1,
        )
        assert len(fallbacks) <= 1
