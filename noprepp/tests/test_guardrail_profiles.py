"""
Tests for guardrail_profiles module (Session 18).

Covers: profile registry, gate checking, prompt adaptation,
explanation adaptation, risk warning filtering, serialization.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from modules.guardrail_profiles import (
    get_profile,
    get_all_profiles,
    profile_to_dict,
    check_gate,
    adapt_prompt,
    adapt_explanation,
    filter_risk_warnings,
    GuardrailProfile,
    BEGINNER_PROFILE,
    INTERMEDIATE_PROFILE,
    ADVANCED_PROFILE,
    GATEABLE_ACTIONS,
)


# ── Profile Registry ──

class TestProfileRegistry:
    """Tests for profile lookup and registry."""

    def test_get_beginner_profile(self):
        p = get_profile("beginner")
        assert p.skill_level == "beginner"
        assert p.prompt_verbosity == "verbose"

    def test_get_intermediate_profile(self):
        p = get_profile("intermediate")
        assert p.skill_level == "intermediate"
        assert p.prompt_verbosity == "standard"

    def test_get_advanced_profile(self):
        p = get_profile("advanced")
        assert p.skill_level == "advanced"
        assert p.prompt_verbosity == "concise"

    def test_unknown_level_falls_back_to_beginner(self):
        p = get_profile("expert")
        assert p.skill_level == "beginner"

    def test_empty_level_falls_back_to_beginner(self):
        p = get_profile("")
        assert p.skill_level == "beginner"

    def test_get_all_profiles_returns_three(self):
        profiles = get_all_profiles()
        assert len(profiles) == 3
        assert set(profiles.keys()) == {"beginner", "intermediate", "advanced"}

    def test_profiles_are_frozen(self):
        p = get_profile("beginner")
        with pytest.raises(AttributeError):
            p.skill_level = "advanced"


class TestProfileProperties:
    """Tests for profile property values and consistency."""

    def test_beginner_has_examples_and_glossary(self):
        p = BEGINNER_PROFILE
        assert p.include_examples is True
        assert p.include_glossary is True

    def test_advanced_no_examples_no_glossary(self):
        p = ADVANCED_PROFILE
        assert p.include_examples is False
        assert p.include_glossary is False

    def test_beginner_gates_everything(self):
        p = BEGINNER_PROFILE
        assert p.require_plan_approval is True
        assert p.require_cost_confirmation is True
        assert p.require_agent_confirmation is True
        assert p.auto_execute_threshold == 0.0

    def test_advanced_gates_nothing(self):
        p = ADVANCED_PROFILE
        assert p.require_plan_approval is False
        assert p.require_cost_confirmation is False
        assert p.require_agent_confirmation is False

    def test_intermediate_partial_gates(self):
        p = INTERMEDIATE_PROFILE
        assert p.require_plan_approval is True
        assert p.require_agent_confirmation is False

    def test_beginner_shows_full_explanations(self):
        p = BEGINNER_PROFILE
        assert p.explanation_detail == "full"
        assert p.show_alternatives is True
        assert p.show_technical_scores is False

    def test_advanced_shows_technical_scores(self):
        p = ADVANCED_PROFILE
        assert p.show_technical_scores is True
        assert p.explanation_detail == "minimal"

    def test_risk_threshold_increases_with_skill(self):
        assert BEGINNER_PROFILE.risk_warning_threshold < INTERMEDIATE_PROFILE.risk_warning_threshold
        assert INTERMEDIATE_PROFILE.risk_warning_threshold < ADVANCED_PROFILE.risk_warning_threshold

    def test_budget_warning_pct_increases_with_skill(self):
        assert BEGINNER_PROFILE.budget_warning_pct < INTERMEDIATE_PROFILE.budget_warning_pct
        assert INTERMEDIATE_PROFILE.budget_warning_pct < ADVANCED_PROFILE.budget_warning_pct


# ── Gate Checking ──

class TestGateChecking:
    """Tests for confirmation gate logic."""

    def test_plan_approval_beginner_required(self):
        assert check_gate("plan_approval", BEGINNER_PROFILE) is True

    def test_plan_approval_advanced_not_required(self):
        assert check_gate("plan_approval", ADVANCED_PROFILE) is False

    def test_cost_confirmation_below_threshold(self):
        # Intermediate: threshold is $0.50
        result = check_gate(
            "cost_confirmation", INTERMEDIATE_PROFILE,
            context={"estimated_cost": 0.25}
        )
        assert result is False  # below threshold, auto-proceed

    def test_cost_confirmation_above_threshold(self):
        result = check_gate(
            "cost_confirmation", INTERMEDIATE_PROFILE,
            context={"estimated_cost": 1.50}
        )
        assert result is True  # above threshold, must confirm

    def test_cost_confirmation_advanced_disabled(self):
        result = check_gate(
            "cost_confirmation", ADVANCED_PROFILE,
            context={"estimated_cost": 100.0}
        )
        assert result is False  # advanced: cost confirmation disabled entirely

    def test_agent_confirmation_intermediate_not_required(self):
        assert check_gate("agent_confirmation", INTERMEDIATE_PROFILE) is False

    def test_budget_warning_below_threshold(self):
        result = check_gate(
            "budget_warning", BEGINNER_PROFILE,
            context={"budget_used_pct": 30.0}
        )
        assert result is False

    def test_budget_warning_above_threshold(self):
        result = check_gate(
            "budget_warning", BEGINNER_PROFILE,
            context={"budget_used_pct": 60.0}
        )
        assert result is True  # beginner threshold is 50%

    def test_unknown_action_always_gates(self):
        assert check_gate("unknown_action", ADVANCED_PROFILE) is True

    def test_execution_start_inherits_plan_approval(self):
        assert check_gate("execution_start", BEGINNER_PROFILE) is True
        assert check_gate("execution_start", ADVANCED_PROFILE) is False


# ── Prompt Adaptation ──

class TestPromptAdaptation:
    """Tests for adapt_prompt behaviour."""

    def test_advanced_returns_prompt_unchanged(self):
        prompt = "Write a REST API"
        result = adapt_prompt(prompt, ADVANCED_PROFILE)
        assert result == prompt

    def test_beginner_adds_context_header(self):
        prompt = "Write a REST API"
        result = adapt_prompt(prompt, BEGINNER_PROFILE, context={
            "agent_name": "Claude",
            "task_type": "code_generation",
        })
        assert "[CONTEXT:" in result
        assert "Claude" in result
        assert prompt in result

    def test_beginner_adds_glossary(self):
        result = adapt_prompt("Do stuff", BEGINNER_PROFILE, context={
            "task_type": "code_generation",
        })
        assert "[GLOSSARY]" in result
        assert "Token" in result
        assert "API" in result  # code_generation glossary

    def test_beginner_adds_tip(self):
        result = adapt_prompt("Do stuff", BEGINNER_PROFILE)
        assert "[TIP:" in result

    def test_intermediate_no_glossary(self):
        result = adapt_prompt("Do stuff", INTERMEDIATE_PROFILE)
        assert "[GLOSSARY]" not in result

    def test_intermediate_no_context_header(self):
        result = adapt_prompt("Do stuff", INTERMEDIATE_PROFILE)
        assert "[CONTEXT:" not in result


# ── Explanation Adaptation ──

class TestExplanationAdaptation:
    """Tests for adapt_explanation behaviour."""

    def test_full_detail_includes_everything(self):
        explanation = {
            "reasoning": "Best quality agent",
            "chosen_agent": "claude-sonnet",
            "alternatives": [{"agent": "gpt-5", "tradeoff": "cheaper"}],
            "confidence": 0.9,
        }
        result = adapt_explanation(explanation, BEGINNER_PROFILE)
        assert "reasoning" in result
        assert "alternatives" in result
        assert "confidence" in result

    def test_full_detail_adds_analogies_for_beginner(self):
        explanation = {
            "reasoning": "Optimized for quality of output",
            "chosen_agent": "claude-sonnet",
        }
        result = adapt_explanation(explanation, BEGINNER_PROFILE)
        assert "analogy" in result

    def test_summary_strips_scores(self):
        explanation = {
            "reasoning": "Best agent",
            "chosen_agent": "claude-sonnet",
            "capability_score": 0.95,
            "cost_score": 0.3,
            "speed_score": 0.5,
            "combined_score": 0.72,
        }
        result = adapt_explanation(explanation, INTERMEDIATE_PROFILE)
        assert "capability_score" not in result
        assert "combined_score" not in result

    def test_summary_keeps_alternatives_if_configured(self):
        explanation = {
            "reasoning": "Best agent",
            "alternatives": [{"agent": "gpt-5", "tradeoff": "cheaper"}],
        }
        result = adapt_explanation(explanation, INTERMEDIATE_PROFILE)
        assert "alternatives" in result

    def test_minimal_only_conclusion(self):
        explanation = {
            "reasoning": "Very detailed reasoning here. With multiple sentences.",
            "chosen_agent": "claude-sonnet",
            "alternatives": [{"agent": "gpt-5"}],
            "capability_score": 0.95,
        }
        result = adapt_explanation(explanation, ADVANCED_PROFILE)
        assert "chosen_agent" in result
        assert "alternatives" not in result
        assert "capability_score" not in result
        # Reasoning should be truncated to first sentence
        assert result["reasoning"].count(". ") == 0 or result["reasoning"].endswith(".")


# ── Risk Warning Filtering ──

class TestRiskWarningFiltering:
    """Tests for filter_risk_warnings."""

    def test_beginner_sees_low_severity_warnings(self):
        warnings = [
            {"message": "Minor risk", "severity": 0.3},
            {"message": "Major risk", "severity": 0.8},
        ]
        result = filter_risk_warnings(warnings, BEGINNER_PROFILE)
        assert len(result) == 2  # beginner threshold is 0.3

    def test_advanced_only_sees_high_severity(self):
        warnings = [
            {"message": "Minor risk", "severity": 0.3},
            {"message": "Medium risk", "severity": 0.5},
            {"message": "Major risk", "severity": 0.8},
        ]
        result = filter_risk_warnings(warnings, ADVANCED_PROFILE)
        assert len(result) == 1  # only severity >= 0.7
        assert result[0]["message"] == "Major risk"

    def test_empty_warnings_list(self):
        result = filter_risk_warnings([], BEGINNER_PROFILE)
        assert result == []

    def test_missing_severity_defaults_to_shown(self):
        warnings = [{"message": "No severity field"}]
        result = filter_risk_warnings(warnings, ADVANCED_PROFILE)
        assert len(result) == 1  # default severity 1.0 >= any threshold


# ── Serialization ──

class TestSerialization:
    """Tests for profile_to_dict."""

    def test_dict_has_all_sections(self):
        d = profile_to_dict(BEGINNER_PROFILE)
        assert "skill_level" in d
        assert "prompt" in d
        assert "gates" in d
        assert "explanation" in d
        assert "terminology" in d
        assert "warnings" in d

    def test_dict_values_match_profile(self):
        d = profile_to_dict(INTERMEDIATE_PROFILE)
        assert d["skill_level"] == "intermediate"
        assert d["prompt"]["verbosity"] == "standard"
        assert d["gates"]["require_agent_confirmation"] is False
        assert d["explanation"]["detail"] == "summary"

    def test_round_trip_consistency(self):
        """All three profiles should serialize without error."""
        for level in ("beginner", "intermediate", "advanced"):
            d = profile_to_dict(get_profile(level))
            assert d["skill_level"] == level
