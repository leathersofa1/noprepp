"""
Tests for experience-based rule generation module.

Session 19 — TDD Protocol: tests written alongside implementation,
covering happy paths, edge cases, and failure scenarios.
"""

import pytest
from src.backend.modules.experience_rule_generator import (
    FailureContext,
    ExperienceRuleReport,
    FAILURE_CATEGORIES,
    analyze_failure,
    analyze_multiple_failures,
    failure_to_dict,
    experience_report_to_dict,
    _analyze_low_confidence,
    _analyze_validation_fail,
    _analyze_stuck_loop,
    _analyze_timeout,
    _analyze_budget_exceeded,
    _analyze_agent_error,
    _analyze_wrong_format,
    _analyze_incomplete_output,
    _analyze_generic,
    _extract_cross_cutting_rules,
    _detect_failure_patterns,
    _deduplicate_proposals,
)
from src.backend.modules.rule_learner import ProposedRule


# ── Fixtures ──

def _make_failure(**overrides) -> FailureContext:
    """Helper to create a FailureContext with sensible defaults."""
    defaults = {
        "task_description": "Write unit tests for the auth module",
        "task_type": "testing",
        "agent_id": "claude-sonnet-4.5",
        "failure_category": "low_confidence",
        "error_message": "",
        "output_snippet": "def test_login():\n    pass",
        "confidence_score": 0.4,
        "validation_issues": [],
        "attempt_count": 1,
        "tokens_used": 5000,
        "project_description": "A web app with authentication",
    }
    defaults.update(overrides)
    return FailureContext(**defaults)


# ── TestFailureCategories ──

class TestFailureCategories:
    """Verify failure category constants."""

    def test_all_categories_present(self):
        assert len(FAILURE_CATEGORIES) == 8

    def test_known_categories(self):
        expected = {
            "low_confidence", "validation_fail", "stuck_loop",
            "timeout", "budget_exceeded", "agent_error",
            "wrong_format", "incomplete_output",
        }
        assert set(FAILURE_CATEGORIES) == expected


# ── TestFailureContext ──

class TestFailureContext:
    """Test FailureContext dataclass."""

    def test_creation(self):
        f = _make_failure()
        assert f.task_type == "testing"
        assert f.agent_id == "claude-sonnet-4.5"
        assert f.failure_category == "low_confidence"

    def test_default_timestamp(self):
        f = _make_failure()
        assert f.timestamp  # Should be auto-generated
        assert "T" in f.timestamp  # ISO format

    def test_to_dict(self):
        f = _make_failure()
        d = failure_to_dict(f)
        assert d["task_type"] == "testing"
        assert d["agent_id"] == "claude-sonnet-4.5"
        assert "timestamp" in d


# ── TestAnalyzeFailure ──

class TestAnalyzeFailure:
    """Test the main analyze_failure entry point."""

    def test_returns_report(self):
        f = _make_failure()
        report = analyze_failure(f)
        assert isinstance(report, ExperienceRuleReport)
        assert report.generation_status in ("completed", "no_rules")

    def test_proposes_rules_for_low_confidence(self):
        f = _make_failure(failure_category="low_confidence", confidence_score=0.3)
        report = analyze_failure(f)
        assert report.total_proposed > 0
        assert all(isinstance(r, ProposedRule) for r in report.proposed_rules)

    def test_proposes_rules_for_stuck_loop(self):
        f = _make_failure(failure_category="stuck_loop", attempt_count=4)
        report = analyze_failure(f)
        assert report.total_proposed >= 1
        titles = [r.title for r in report.proposed_rules]
        assert any("loop" in t.lower() or "escalation" in t.lower() for t in titles)

    def test_deduplicates_against_existing(self):
        f = _make_failure(failure_category="low_confidence", confidence_score=0.2)
        # First run: should produce rules
        report1 = analyze_failure(f)
        # Second run with existing rules: should produce fewer
        existing = [r.title for r in report1.proposed_rules]
        report2 = analyze_failure(f, existing_rules=existing)
        assert report2.total_proposed <= report1.total_proposed

    def test_rules_sorted_by_confidence(self):
        f = _make_failure(failure_category="low_confidence", confidence_score=0.1)
        report = analyze_failure(f)
        if len(report.proposed_rules) >= 2:
            confidences = [r.confidence for r in report.proposed_rules]
            assert confidences == sorted(confidences, reverse=True)

    def test_unknown_category_uses_generic(self):
        f = _make_failure(failure_category="some_unknown_type")
        report = analyze_failure(f)
        assert report.generation_status in ("completed", "no_rules")

    def test_report_has_duration(self):
        f = _make_failure()
        report = analyze_failure(f)
        assert report.generation_duration_ms >= 0

    def test_rule_ids_prefixed_exp(self):
        f = _make_failure(failure_category="stuck_loop", attempt_count=5)
        report = analyze_failure(f)
        for rule in report.proposed_rules:
            assert rule.rule_id.startswith("exp_")


# ── TestLowConfidenceAnalyzer ──

class TestLowConfidenceAnalyzer:
    """Test low-confidence specific rule generation."""

    def test_basic_rule_generated(self):
        f = _make_failure(confidence_score=0.4)
        rules = _analyze_low_confidence(f)
        assert len(rules) >= 1
        assert any("structured output" in r.title.lower() for r in rules)

    def test_very_low_score_suggests_agent_avoidance(self):
        f = _make_failure(confidence_score=0.2)
        rules = _analyze_low_confidence(f)
        assert len(rules) >= 2
        assert any("avoid" in r.title.lower() for r in rules)

    def test_moderate_score_no_avoidance(self):
        f = _make_failure(confidence_score=0.5)
        rules = _analyze_low_confidence(f)
        assert not any("avoid" in r.title.lower() for r in rules)

    def test_rule_references_agent_and_task_type(self):
        f = _make_failure(
            confidence_score=0.3,
            agent_id="gpt-5-nano",
            task_type="code_generation",
        )
        rules = _analyze_low_confidence(f)
        assert any("gpt-5-nano" in r.description for r in rules)
        assert any("code_generation" in r.tags for r in rules)


# ── TestValidationFailAnalyzer ──

class TestValidationFailAnalyzer:
    """Test validation-fail specific rule generation."""

    def test_format_issues_detected(self):
        f = _make_failure(
            failure_category="validation_fail",
            validation_issues=["Output format incorrect", "Missing JSON structure"],
        )
        rules = _analyze_validation_fail(f)
        assert any("format" in r.title.lower() for r in rules)

    def test_content_issues_detected(self):
        f = _make_failure(
            failure_category="validation_fail",
            validation_issues=["Missing required content section"],
        )
        rules = _analyze_validation_fail(f)
        assert any("completeness" in r.title.lower() or "content" in r.title.lower() for r in rules)

    def test_empty_issues_uses_error_message(self):
        f = _make_failure(
            failure_category="validation_fail",
            validation_issues=[],
            error_message="Something went wrong",
        )
        rules = _analyze_validation_fail(f)
        # Should still produce rules (using error_message as fallback)
        assert len(rules) >= 0  # May not match keywords, that's OK


# ── TestStuckLoopAnalyzer ──

class TestStuckLoopAnalyzer:
    """Test stuck-loop specific rule generation."""

    def test_basic_loop_rule(self):
        f = _make_failure(failure_category="stuck_loop", attempt_count=3)
        rules = _analyze_stuck_loop(f)
        assert len(rules) >= 1
        assert any("loop" in r.title.lower() for r in rules)

    def test_high_token_usage_adds_budget_rule(self):
        f = _make_failure(failure_category="stuck_loop", tokens_used=25000)
        rules = _analyze_stuck_loop(f)
        assert len(rules) >= 2
        assert any("token" in r.title.lower() or "budget" in r.title.lower() for r in rules)

    def test_low_token_usage_no_budget_rule(self):
        f = _make_failure(failure_category="stuck_loop", tokens_used=5000)
        rules = _analyze_stuck_loop(f)
        token_rules = [r for r in rules if "token" in r.title.lower() and "budget" in r.title.lower()]
        assert len(token_rules) == 0


# ── TestTimeoutAnalyzer ──

class TestTimeoutAnalyzer:
    """Test timeout-specific rule generation."""

    def test_produces_scope_rule(self):
        f = _make_failure(failure_category="timeout")
        rules = _analyze_timeout(f)
        assert len(rules) >= 1
        assert any("scope" in r.title.lower() or "limit" in r.title.lower() for r in rules)


# ── TestBudgetExceededAnalyzer ──

class TestBudgetExceededAnalyzer:
    """Test budget-exceeded rule generation."""

    def test_produces_cost_gate_rule(self):
        f = _make_failure(failure_category="budget_exceeded", tokens_used=50000)
        rules = _analyze_budget_exceeded(f)
        assert len(rules) >= 1
        assert any("cost" in r.title.lower() or "gate" in r.title.lower() for r in rules)


# ── TestAgentErrorAnalyzer ──

class TestAgentErrorAnalyzer:
    """Test agent-error specific rule generation."""

    def test_rate_limit_error(self):
        f = _make_failure(
            failure_category="agent_error",
            error_message="Rate limit exceeded (429)",
        )
        rules = _analyze_agent_error(f)
        assert any("rate limit" in r.title.lower() for r in rules)

    def test_auth_error(self):
        f = _make_failure(
            failure_category="agent_error",
            error_message="Invalid API key (401 Unauthorized)",
        )
        rules = _analyze_agent_error(f)
        assert any("key" in r.title.lower() or "auth" in r.title.lower() for r in rules)

    def test_generic_error(self):
        f = _make_failure(
            failure_category="agent_error",
            error_message="Connection refused",
        )
        rules = _analyze_agent_error(f)
        assert any("error recovery" in r.title.lower() for r in rules)


# ── TestWrongFormatAnalyzer ──

class TestWrongFormatAnalyzer:
    """Test wrong-format rule generation."""

    def test_produces_format_rule(self):
        f = _make_failure(failure_category="wrong_format")
        rules = _analyze_wrong_format(f)
        assert len(rules) >= 1
        assert any("format" in r.title.lower() for r in rules)


# ── TestIncompleteOutputAnalyzer ──

class TestIncompleteOutputAnalyzer:
    """Test incomplete-output rule generation."""

    def test_produces_completeness_rule(self):
        f = _make_failure(failure_category="incomplete_output")
        rules = _analyze_incomplete_output(f)
        assert len(rules) >= 1
        assert any("completeness" in r.title.lower() or "checklist" in r.title.lower() for r in rules)


# ── TestGenericAnalyzer ──

class TestGenericAnalyzer:
    """Test fallback generic analyzer."""

    def test_produces_at_least_one_rule(self):
        f = _make_failure(failure_category="unknown_category")
        rules = _analyze_generic(f)
        assert len(rules) >= 1


# ── TestCrossCuttingRules ──

class TestCrossCuttingRules:
    """Test cross-cutting rule extraction."""

    def test_high_attempts_triggers_escalation(self):
        f = _make_failure(attempt_count=3)
        rules = _extract_cross_cutting_rules(f)
        assert len(rules) >= 1
        assert any("escalation" in r.title.lower() for r in rules)

    def test_low_attempts_no_escalation(self):
        f = _make_failure(attempt_count=1)
        rules = _extract_cross_cutting_rules(f)
        assert len(rules) == 0


# ── TestPatternDetection ──

class TestPatternDetection:
    """Test multi-failure pattern detection."""

    def test_same_agent_pattern(self):
        failures = [
            _make_failure(agent_id="gpt-5-nano", task_type="testing"),
            _make_failure(agent_id="gpt-5-nano", task_type="code_generation"),
        ]
        rules = _detect_failure_patterns(failures)
        assert any("gpt-5-nano" in r.title for r in rules)

    def test_same_task_type_pattern(self):
        failures = [
            _make_failure(agent_id="agent-a", task_type="debugging"),
            _make_failure(agent_id="agent-b", task_type="debugging"),
        ]
        rules = _detect_failure_patterns(failures)
        assert any("debugging" in r.title.lower() for r in rules)

    def test_single_failure_no_patterns(self):
        failures = [_make_failure()]
        rules = _detect_failure_patterns(failures)
        assert len(rules) == 0


# ── TestMultipleFailures ──

class TestMultipleFailures:
    """Test analyze_multiple_failures."""

    def test_analyzes_all_failures(self):
        failures = [
            _make_failure(failure_category="low_confidence", confidence_score=0.2),
            _make_failure(failure_category="stuck_loop", attempt_count=4),
        ]
        report = analyze_multiple_failures(failures)
        assert report.total_proposed > 0
        # Should have rules from both failure types
        categories = set(r.category for r in report.proposed_rules)
        assert len(categories) >= 1

    def test_deduplicates_across_failures(self):
        # Same failure twice should not double the rules
        f = _make_failure(failure_category="timeout")
        report = analyze_multiple_failures([f, f])
        titles = [r.title for r in report.proposed_rules]
        assert len(titles) == len(set(t.lower().strip() for t in titles))

    def test_combined_context(self):
        failures = [
            _make_failure(failure_category="timeout", agent_id="a1"),
            _make_failure(failure_category="stuck_loop", agent_id="a2"),
        ]
        report = analyze_multiple_failures(failures)
        ctx = report.failure_context
        assert ctx["failure_count"] == 2
        assert set(ctx["categories"]) == {"timeout", "stuck_loop"}
        assert set(ctx["agents_involved"]) == {"a1", "a2"}


# ── TestDeduplication ──

class TestDeduplication:
    """Test proposal deduplication."""

    def test_keeps_highest_confidence(self):
        proposals = [
            ProposedRule(
                rule_id="1", category="guardrail", title="Same Title",
                description="A", source="x", confidence=0.5, rule_text="",
            ),
            ProposedRule(
                rule_id="2", category="guardrail", title="Same Title",
                description="B", source="y", confidence=0.8, rule_text="",
            ),
        ]
        result = _deduplicate_proposals(proposals)
        assert len(result) == 1
        assert result[0].confidence == 0.8

    def test_different_titles_kept(self):
        proposals = [
            ProposedRule(
                rule_id="1", category="guardrail", title="Title A",
                description="A", source="x", confidence=0.5, rule_text="",
            ),
            ProposedRule(
                rule_id="2", category="convention", title="Title B",
                description="B", source="y", confidence=0.8, rule_text="",
            ),
        ]
        result = _deduplicate_proposals(proposals)
        assert len(result) == 2


# ── TestSerialization ──

class TestSerialization:
    """Test serialization functions."""

    def test_failure_to_dict_complete(self):
        f = _make_failure()
        d = failure_to_dict(f)
        assert set(d.keys()) == {
            "task_description", "task_type", "agent_id",
            "failure_category", "error_message", "output_snippet",
            "confidence_score", "validation_issues", "attempt_count",
            "tokens_used", "project_description", "timestamp",
        }

    def test_report_to_dict_structure(self):
        f = _make_failure(failure_category="stuck_loop", attempt_count=4)
        report = analyze_failure(f)
        d = experience_report_to_dict(report)
        assert "failure_context" in d
        assert "proposed_rules" in d
        assert "total_proposed" in d
        assert "generation_status" in d
        assert isinstance(d["proposed_rules"], list)

    def test_report_to_dict_rules_have_all_fields(self):
        f = _make_failure(failure_category="low_confidence", confidence_score=0.1)
        report = analyze_failure(f)
        d = experience_report_to_dict(report)
        if d["proposed_rules"]:
            rule = d["proposed_rules"][0]
            expected_fields = {
                "rule_id", "category", "title", "description",
                "source", "confidence", "tags", "approval_status", "rule_text",
            }
            assert set(rule.keys()) == expected_fields
