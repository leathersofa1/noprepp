"""
Tests for skill_adapter module (Session 18).

Covers: AdaptationContext, prompt/explanation/warning adaptation,
gate checking, event recording, progression checking, log maintenance.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from modules.skill_adapter import (
    AdaptationContext,
    build_context,
    adapt_prompt_for_user,
    adapt_explanation_for_user,
    check_gate_for_user,
    filter_warnings_for_user,
    record_event,
    record_explanation_viewed,
    record_gate_decision,
    check_progression,
    apply_level_change,
    get_user_log_summary,
    maintain_log,
    _next_level,
    _prev_level,
)
from modules.learning_log import create_entry


# ── AdaptationContext ──

class TestAdaptationContext:
    """Tests for AdaptationContext construction."""

    def test_default_context(self):
        ctx = build_context()
        assert ctx.skill_level == "beginner"
        assert ctx.profile.skill_level == "beginner"
        assert ctx.known_terms == set()
        assert ctx.learning_log == []

    def test_intermediate_context(self):
        ctx = build_context(skill_level="intermediate")
        assert ctx.skill_level == "intermediate"
        assert ctx.profile.prompt_verbosity == "standard"

    def test_context_with_learning_log(self):
        log = [
            create_entry("glossary_dismissed", {"terms": ["Token", "API"]}),
        ]
        ctx = build_context(skill_level="beginner", learning_log=log)
        assert "Token" in ctx.known_terms
        assert "API" in ctx.known_terms

    def test_context_to_dict(self):
        ctx = build_context(skill_level="advanced")
        d = ctx.to_dict()
        assert d["skill_level"] == "advanced"
        assert "profile" in d
        assert d["known_terms_count"] == 0

    def test_custom_dimensions(self):
        dims = {
            "code_literacy": "advanced",
            "ai_interaction": "intermediate",
            "project_experience": "beginner",
        }
        ctx = build_context(skill_level="intermediate", skill_dimensions=dims)
        assert ctx.skill_dimensions["code_literacy"] == "advanced"


# ── Prompt Adaptation ──

class TestAdaptPromptForUser:
    """Tests for adapt_prompt_for_user with glossary filtering."""

    def test_beginner_gets_glossary(self):
        ctx = build_context(skill_level="beginner")
        result = adapt_prompt_for_user("Write code", ctx, task_type="code_generation")
        assert "[GLOSSARY]" in result

    def test_known_terms_stripped_from_glossary(self):
        log = [
            create_entry("glossary_dismissed", {"terms": ["Token"]}),
        ]
        ctx = build_context(skill_level="beginner", learning_log=log)
        result = adapt_prompt_for_user("Write code", ctx, task_type="code_generation")
        # Token should be removed from glossary
        lines = result.split("\n")
        token_lines = [l for l in lines if l.startswith("- Token:")]
        assert len(token_lines) == 0

    def test_advanced_no_modification(self):
        ctx = build_context(skill_level="advanced")
        prompt = "Write a REST API"
        result = adapt_prompt_for_user(prompt, ctx)
        assert result == prompt


# ── Explanation Adaptation ──

class TestAdaptExplanationForUser:
    """Tests for adapt_explanation_for_user."""

    def test_beginner_full_detail(self):
        ctx = build_context(skill_level="beginner")
        explanation = {
            "reasoning": "Quality optimized",
            "chosen_agent": "claude-sonnet",
        }
        result = adapt_explanation_for_user(explanation, ctx)
        assert "reasoning" in result

    def test_advanced_minimal(self):
        ctx = build_context(skill_level="advanced")
        explanation = {
            "reasoning": "Best agent. Multiple factors considered.",
            "chosen_agent": "claude-sonnet",
            "alternatives": [{"agent": "gpt-5"}],
            "capability_score": 0.95,
        }
        result = adapt_explanation_for_user(explanation, ctx)
        assert "alternatives" not in result
        assert "capability_score" not in result


# ── Gate Checking ──

class TestCheckGateForUser:
    """Tests for check_gate_for_user."""

    def test_beginner_plan_approval_required(self):
        ctx = build_context(skill_level="beginner")
        result = check_gate_for_user("plan_approval", ctx)
        assert result["requires_confirmation"] is True
        assert result["skill_level"] == "beginner"

    def test_advanced_plan_approval_not_required(self):
        ctx = build_context(skill_level="advanced")
        result = check_gate_for_user("plan_approval", ctx)
        assert result["requires_confirmation"] is False

    def test_gate_result_includes_setting_name(self):
        ctx = build_context(skill_level="intermediate")
        result = check_gate_for_user("cost_confirmation", ctx, context={"estimated_cost": 2.0})
        assert result["profile_setting"] == "require_cost_confirmation"


# ── Warning Filtering ──

class TestFilterWarningsForUser:
    """Tests for filter_warnings_for_user."""

    def test_beginner_sees_more_warnings(self):
        ctx = build_context(skill_level="beginner")
        warnings = [
            {"message": "Low risk", "severity": 0.3},
            {"message": "High risk", "severity": 0.8},
        ]
        result = filter_warnings_for_user(warnings, ctx)
        assert len(result) == 2

    def test_advanced_sees_fewer_warnings(self):
        ctx = build_context(skill_level="advanced")
        warnings = [
            {"message": "Low risk", "severity": 0.3},
            {"message": "High risk", "severity": 0.8},
        ]
        result = filter_warnings_for_user(warnings, ctx)
        assert len(result) == 1


# ── Event Recording ──

class TestEventRecording:
    """Tests for learning event recording functions."""

    def test_record_event(self):
        log = record_event([], "task_completed", {"task_id": "t1"})
        assert len(log) == 1
        assert log[0]["event_type"] == "task_completed"

    def test_record_explanation_viewed(self):
        log = record_explanation_viewed([], "agent_ranking", "ranking", ["Token", "Agent"])
        assert len(log) == 1
        assert log[0]["payload"]["concept_id"] == "agent_ranking"
        assert log[0]["payload"]["glossary_terms_shown"] == ["Token", "Agent"]

    def test_record_gate_confirmed(self):
        log = record_gate_decision([], "plan_approval", confirmed=True)
        assert log[0]["event_type"] == "gate_confirmed"

    def test_record_gate_skipped(self):
        log = record_gate_decision([], "plan_approval", confirmed=False)
        assert log[0]["event_type"] == "gate_skipped"

    def test_recording_chain(self):
        log = []
        log = record_event(log, "calibration_completed")
        log = record_event(log, "task_completed")
        log = record_event(log, "task_completed")
        assert len(log) == 3


# ── Progression ──

class TestCheckProgression:
    """Tests for check_progression."""

    def test_new_user_no_change(self):
        ctx = build_context(skill_level="beginner")
        result = check_progression(ctx)
        assert result["level_change_recommended"] is False
        assert result["current_level"] == "beginner"
        assert result["suggested_level"] == "beginner"

    def test_level_up_suggested(self):
        log = []
        for _ in range(10):
            log = record_event(log, "task_completed")
        for _ in range(5):
            log = record_event(log, "gate_skipped")
        ctx = build_context(skill_level="beginner", learning_log=log)
        result = check_progression(ctx)
        assert result["level_change_recommended"] is True
        assert result["suggested_level"] == "intermediate"

    def test_advanced_cant_go_higher(self):
        log = []
        for _ in range(10):
            log = record_event(log, "task_completed")
        for _ in range(5):
            log = record_event(log, "gate_skipped")
        ctx = build_context(skill_level="advanced", learning_log=log)
        result = check_progression(ctx)
        # Already advanced, suggested_level should stay advanced
        assert result["suggested_level"] == "advanced"

    def test_level_down_suggested(self):
        log = []
        for _ in range(3):
            log = record_event(log, "task_completed")
        for _ in range(4):
            log = record_event(log, "plan_rejected")
        ctx = build_context(skill_level="intermediate", learning_log=log)
        result = check_progression(ctx)
        assert result["level_change_recommended"] is True
        assert result["suggested_level"] == "beginner"


class TestLevelNavigation:
    """Tests for _next_level and _prev_level."""

    def test_next_from_beginner(self):
        assert _next_level("beginner") == "intermediate"

    def test_next_from_intermediate(self):
        assert _next_level("intermediate") == "advanced"

    def test_next_from_advanced_stays(self):
        assert _next_level("advanced") == "advanced"

    def test_prev_from_advanced(self):
        assert _prev_level("advanced") == "intermediate"

    def test_prev_from_beginner_stays(self):
        assert _prev_level("beginner") == "beginner"


class TestApplyLevelChange:
    """Tests for apply_level_change."""

    def test_records_level_change(self):
        log = apply_level_change([], "beginner", "intermediate")
        assert len(log) == 1
        assert log[0]["event_type"] == "level_change"
        assert log[0]["payload"]["old_level"] == "beginner"
        assert log[0]["payload"]["new_level"] == "intermediate"


# ── Log Maintenance ──

class TestLogMaintenance:
    """Tests for get_user_log_summary and maintain_log."""

    def test_summary(self):
        log = [
            create_entry("task_completed"),
            create_entry("plan_approved"),
        ]
        s = get_user_log_summary(log)
        assert s["total_entries"] == 2

    def test_maintain_log_prunes(self):
        log = [
            create_entry("task_completed", timestamp=f"2026-01-{i+1:02d}T00:00:00+00:00")
            for i in range(100)
        ]
        result = maintain_log(log, max_entries=20)
        assert len(result) == 20

    def test_maintain_log_no_prune_needed(self):
        log = [create_entry("task_completed") for _ in range(5)]
        result = maintain_log(log, max_entries=100)
        assert len(result) == 5
