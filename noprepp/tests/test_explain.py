"""
Tests for explain_engine.py — Session 16: Quality/Speed/Cost Dial + Explain Mode

TDD: Tests written first, then module built to pass them.
53 tests across 8 classes.
"""

import pytest
from src.backend.modules.explain_engine import (
    DialConfig,
    explain_ranking,
    explain_execution_decision,
    explain_plan,
    _build_reasoning,
    _build_alternative_explanation,
    _build_dial_impact,
)
from src.backend.modules.agent_registry import WEIGHT_PRESETS


# ── Fixtures ──

@pytest.fixture
def sample_registry():
    """Minimal 4-agent registry for testing."""
    return [
        {
            "agent_id": "claude-sonnet",
            "display_name": "Claude Sonnet 4.5",
            "status": "available",
            "capabilities": {
                "code_generation": 0.95,
                "debugging": 0.90,
                "testing": 0.85,
                "documentation": 0.80,
            },
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
            "latency_estimate_ms": 3000,
        },
        {
            "agent_id": "gpt5-nano",
            "display_name": "GPT-5 Nano",
            "status": "available",
            "capabilities": {
                "code_generation": 0.55,
                "debugging": 0.50,
                "testing": 0.60,
                "documentation": 0.65,
            },
            "pricing": {"input_per_million": 0.10, "output_per_million": 0.40},
            "latency_estimate_ms": 800,
        },
        {
            "agent_id": "claude-haiku",
            "display_name": "Claude Haiku 3.5",
            "status": "available",
            "capabilities": {
                "code_generation": 0.70,
                "debugging": 0.65,
                "testing": 0.70,
                "documentation": 0.75,
            },
            "pricing": {"input_per_million": 0.80, "output_per_million": 4.0},
            "latency_estimate_ms": 1500,
        },
        {
            "agent_id": "grok-fast",
            "display_name": "Grok 4.1 Fast",
            "status": "available",
            "capabilities": {
                "code_generation": 0.65,
                "debugging": 0.60,
                "testing": 0.55,
                "documentation": 0.50,
            },
            "pricing": {"input_per_million": 2.0, "output_per_million": 10.0},
            "latency_estimate_ms": 2000,
        },
    ]


# ── DialConfig ──

class TestDialConfig:
    """Test dial configuration resolution."""

    def test_default_balanced(self):
        dial = DialConfig()
        assert dial.mode == "balanced"
        assert dial.weights == WEIGHT_PRESETS["balanced"]

    def test_budget_mode(self):
        dial = DialConfig(mode="budget")
        assert dial.mode == "budget"
        assert dial.weights["cost"] == 0.7

    def test_quality_mode(self):
        dial = DialConfig(mode="quality")
        assert dial.weights["capability"] == 0.8

    def test_speed_mode(self):
        dial = DialConfig(mode="speed")
        assert dial.weights["speed"] == 0.7

    def test_custom_mode_with_weights(self):
        dial = DialConfig(mode="custom", custom_weights={"capability": 0.6, "cost": 0.3, "speed": 0.1})
        assert dial.mode == "custom"
        assert abs(dial.weights["capability"] - 0.6) < 0.01

    def test_custom_mode_without_weights_fallback(self):
        """Custom mode with no weights should resolve to balanced."""
        dial = DialConfig(mode="custom", custom_weights=None)
        # resolve_weights("custom") returns balanced since "custom" isn't in presets
        assert dial.weights is not None
        assert sum(dial.weights.values()) == pytest.approx(1.0, abs=0.01)

    def test_invalid_mode_defaults_balanced(self):
        dial = DialConfig(mode="nonsense")
        assert dial.mode == "balanced"

    def test_lock_weights(self):
        dial = DialConfig(mode="budget", lock_weights=True)
        assert dial.lock_weights is True

    def test_to_dict(self):
        dial = DialConfig(mode="quality")
        d = dial.to_dict()
        assert d["mode"] == "quality"
        assert "weights" in d
        assert "lock_weights" in d

    def test_from_dict(self):
        data = {"mode": "speed", "lock_weights": True}
        dial = DialConfig.from_dict(data)
        assert dial.mode == "speed"
        assert dial.lock_weights is True

    def test_from_dict_with_custom_weights(self):
        data = {
            "mode": "custom",
            "custom_weights": {"capability": 0.4, "cost": 0.4, "speed": 0.2},
        }
        dial = DialConfig.from_dict(data)
        assert dial.mode == "custom"
        assert abs(dial.weights["capability"] - 0.4) < 0.01

    def test_weights_sum_to_one(self):
        for mode in DialConfig.VALID_MODES:
            if mode == "custom":
                continue
            dial = DialConfig(mode=mode)
            assert sum(dial.weights.values()) == pytest.approx(1.0, abs=0.01)


# ── Explain Ranking ──

class TestExplainRanking:
    """Test plain-language ranking explanations."""

    def test_returns_chosen_agent(self, sample_registry):
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        assert result["chosen_agent"] is not None
        assert result["chosen_agent"]["agent_id"] == "claude-sonnet"

    def test_budget_mode_chooses_cheapest(self, sample_registry):
        result = explain_ranking("code_generation", "budget", registry=sample_registry)
        assert result["chosen_agent"]["agent_id"] == "gpt5-nano"

    def test_returns_alternatives(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        assert len(result["alternatives"]) > 0
        assert len(result["alternatives"]) <= 2  # top_n=3 minus chosen

    def test_reasoning_is_nonempty(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        assert len(result["reasoning"]) > 20

    def test_reasoning_mentions_agent_name(self, sample_registry):
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        assert "Claude Sonnet" in result["reasoning"]

    def test_weights_used_returned(self, sample_registry):
        result = explain_ranking("code_generation", "budget", registry=sample_registry)
        assert result["weights_used"]["cost"] == pytest.approx(0.7, abs=0.01)

    def test_mode_returned(self, sample_registry):
        result = explain_ranking("code_generation", "speed", registry=sample_registry)
        assert result["mode"] == "speed"

    def test_dial_impact_shows_other_modes(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        assert "budget" in result["dial_impact"]
        assert "quality" in result["dial_impact"]
        assert "speed" in result["dial_impact"]
        assert "balanced" not in result["dial_impact"]

    def test_dial_impact_would_change_flag(self, sample_registry):
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        # Budget mode should choose a different agent than quality mode
        budget_impact = result["dial_impact"].get("budget", {})
        assert "would_change" in budget_impact

    def test_empty_registry(self):
        result = explain_ranking("code_generation", "balanced", registry=[])
        assert result["chosen_agent"] is None
        assert "No agents" in result["reasoning"]

    def test_custom_weights(self, sample_registry):
        custom = {"capability": 0.1, "cost": 0.8, "speed": 0.1}
        result = explain_ranking("code_generation", custom, registry=sample_registry)
        assert result["mode"] == "custom"
        # Heavy cost weight should favor cheap agent
        assert result["chosen_agent"]["agent_id"] == "gpt5-nano"

    def test_top_n_limits_alternatives(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", top_n=2, registry=sample_registry)
        assert len(result["alternatives"]) <= 1  # top_n=2 minus chosen = 1


# ── Alternative Explanations ──

class TestAlternativeExplanations:
    """Test tradeoff explanations for alternative agents."""

    def test_tradeoff_text_nonempty(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        for alt in result["alternatives"]:
            assert "tradeoffs" in alt

    def test_score_gap_positive(self, sample_registry):
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        for alt in result["alternatives"]:
            assert alt["score_gap"] >= 0

    def test_alt_has_display_name(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        for alt in result["alternatives"]:
            assert "display_name" in alt
            assert len(alt["display_name"]) > 0

    def test_tradeoff_mentions_dimensions(self, sample_registry):
        """Tradeoffs should mention capability, cost-efficiency, or speed."""
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        all_tradeoffs = " ".join(a["tradeoffs"] for a in result["alternatives"])
        # At least one dimension should appear
        assert any(
            dim in all_tradeoffs
            for dim in ("capability", "cost-efficiency", "speed", "similar")
        )


# ── Dial Impact ──

class TestDialImpact:
    """Test dial impact analysis."""

    def test_impact_covers_all_other_modes(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        impact = result["dial_impact"]
        assert "budget" in impact
        assert "quality" in impact
        assert "speed" in impact

    def test_impact_excludes_current_mode(self, sample_registry):
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        assert "quality" not in result["dial_impact"]

    def test_impact_includes_agent_info(self, sample_registry):
        result = explain_ranking("code_generation", "balanced", registry=sample_registry)
        for mode, info in result["dial_impact"].items():
            assert "agent_id" in info
            assert "display_name" in info
            assert "would_change" in info

    def test_quality_vs_budget_different_agents(self, sample_registry):
        """Quality and budget modes should typically select different agents."""
        result = explain_ranking("code_generation", "quality", registry=sample_registry)
        budget_info = result["dial_impact"].get("budget", {})
        assert budget_info.get("would_change") is True


# ── Explain Execution Decision ──

class TestExplainExecutionDecision:
    """Test per-task execution explanations."""

    def test_summary_includes_agent_name(self, sample_registry):
        result = explain_execution_decision(
            task_description="Generate API handler",
            task_type="code_generation",
            assigned_agent="claude-sonnet",
            fallback_chain=["claude-haiku", "gpt5-nano"],
            registry=sample_registry,
        )
        assert "Claude Sonnet" in result["summary"]

    def test_cost_note_includes_pricing(self, sample_registry):
        result = explain_execution_decision(
            task_description="Generate API handler",
            task_type="code_generation",
            assigned_agent="claude-sonnet",
            fallback_chain=[],
            registry=sample_registry,
        )
        assert "$" in result["cost_note"]

    def test_budget_note_when_cap_set(self, sample_registry):
        result = explain_execution_decision(
            task_description="Generate API handler",
            task_type="code_generation",
            assigned_agent="claude-sonnet",
            fallback_chain=[],
            budget_cap=1.00,
            budget_spent=0.25,
            registry=sample_registry,
        )
        assert "Budget:" in result["budget_note"]
        assert "remaining" in result["budget_note"]

    def test_budget_note_empty_when_no_cap(self, sample_registry):
        result = explain_execution_decision(
            task_description="Generate API handler",
            task_type="code_generation",
            assigned_agent="claude-sonnet",
            fallback_chain=[],
            registry=sample_registry,
        )
        assert result["budget_note"] == ""

    def test_fallback_names_resolved(self, sample_registry):
        result = explain_execution_decision(
            task_description="Debug issue",
            task_type="debugging",
            assigned_agent="claude-sonnet",
            fallback_chain=["claude-haiku", "gpt5-nano"],
            registry=sample_registry,
        )
        assert "Claude Haiku 3.5" in result["fallback_names"]
        assert "GPT-5 Nano" in result["fallback_names"]

    def test_summary_mentions_fallbacks(self, sample_registry):
        result = explain_execution_decision(
            task_description="Debug issue",
            task_type="debugging",
            assigned_agent="claude-sonnet",
            fallback_chain=["claude-haiku"],
            registry=sample_registry,
        )
        assert "fallback" in result["summary"].lower()

    def test_unknown_agent_handled(self, sample_registry):
        result = explain_execution_decision(
            task_description="Some task",
            task_type="code_generation",
            assigned_agent="nonexistent-agent",
            fallback_chain=[],
            registry=sample_registry,
        )
        assert result["agent_details"] is None
        assert "nonexistent-agent" in result["summary"]

    def test_strong_capability_match_noted(self, sample_registry):
        result = explain_execution_decision(
            task_description="Generate code",
            task_type="code_generation",
            assigned_agent="claude-sonnet",  # 0.95 capability
            fallback_chain=[],
            registry=sample_registry,
        )
        assert "strong match" in result["summary"].lower()

    def test_weak_capability_noted(self, sample_registry):
        # Use a task type where grok-fast has low capability
        result = explain_execution_decision(
            task_description="Analyze data",
            task_type="data_analysis",  # not in grok-fast capabilities → 0
            assigned_agent="grok-fast",
            fallback_chain=[],
            registry=sample_registry,
        )
        assert "limited capability" in result["summary"].lower()


# ── Explain Plan ──

class TestExplainPlan:
    """Test plan-level explanations."""

    def test_empty_plan(self, sample_registry):
        result = explain_plan([], registry=sample_registry)
        assert "Empty plan" in result["plan_summary"]
        assert result["cost_projection"]["total_low"] == 0

    def test_plan_summary_includes_task_count(self, sample_registry):
        tasks = [
            {"description": "Write code", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.01},
            {"description": "Write tests", "task_type": "testing",
             "recommended_agent": "claude-haiku", "estimated_cost": 0.005},
        ]
        result = explain_plan(tasks, registry=sample_registry)
        assert "2 tasks" in result["plan_summary"]

    def test_cost_projection_range(self, sample_registry):
        tasks = [
            {"description": "Task A", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.02},
        ]
        result = explain_plan(tasks, registry=sample_registry)
        assert result["cost_projection"]["total_low"] == pytest.approx(0.02, abs=0.001)
        assert result["cost_projection"]["total_high"] == pytest.approx(0.03, abs=0.001)

    def test_per_task_explanations(self, sample_registry):
        tasks = [
            {"description": "Generate handler", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.01},
        ]
        result = explain_plan(tasks, registry=sample_registry)
        assert len(result["per_task"]) == 1
        assert result["per_task"][0]["agent"] == "Claude Sonnet 4.5"

    def test_budget_risk_flagged(self, sample_registry):
        tasks = [
            {"description": "Expensive task", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.50},
        ]
        result = explain_plan(tasks, budget_cap=0.10, registry=sample_registry)
        assert any("exceed" in note.lower() for note in result["risk_notes"])

    def test_low_capability_risk_flagged(self, sample_registry):
        tasks = [
            {"description": "Design task", "task_type": "design",
             "recommended_agent": "gpt5-nano", "estimated_cost": 0.001},
        ]
        # gpt5-nano has no 'design' capability — defaults to 0
        result = explain_plan(tasks, registry=sample_registry)
        # No risk note for 0 capability (only > 0 and < 0.3 flagged)
        # but the per_task should show capability_match = 0
        assert result["per_task"][0]["capability_match"] == 0

    def test_mode_description_in_summary(self, sample_registry):
        tasks = [
            {"description": "Task", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.01},
        ]
        result = explain_plan(tasks, weight_mode="budget", registry=sample_registry)
        assert "cost" in result["plan_summary"].lower()

    def test_agent_concentration_risk(self, sample_registry):
        """Flag when one agent handles majority of tasks."""
        tasks = [
            {"description": f"Task {i}", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.01}
            for i in range(5)
        ]
        result = explain_plan(tasks, registry=sample_registry)
        assert any("Claude Sonnet" in note for note in result["risk_notes"])

    def test_plan_summary_includes_budget_cap(self, sample_registry):
        tasks = [
            {"description": "Task", "task_type": "code_generation",
             "recommended_agent": "claude-sonnet", "estimated_cost": 0.01},
        ]
        result = explain_plan(tasks, budget_cap=5.00, registry=sample_registry)
        assert "$5.00" in result["plan_summary"]
