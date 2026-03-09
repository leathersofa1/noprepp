"""
Tests for learning_log module (Session 18).

Covers: entry creation, append, queries, progression signals,
log pruning, summary.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from modules.learning_log import (
    create_entry,
    append_entry,
    count_events,
    has_seen_concept,
    get_known_glossary_terms,
    get_events_since,
    get_recent_entries,
    compute_progression_signals,
    prune_log,
    log_summary,
    EVENT_TYPES,
)


# ── Entry Creation ──

class TestEntryCreation:
    """Tests for create_entry."""

    def test_basic_entry(self):
        entry = create_entry("task_completed", {"task_id": "t1"})
        assert entry["event_type"] == "task_completed"
        assert entry["payload"]["task_id"] == "t1"
        assert "timestamp" in entry

    def test_custom_timestamp(self):
        entry = create_entry("task_completed", timestamp="2026-03-01T00:00:00+00:00")
        assert entry["timestamp"] == "2026-03-01T00:00:00+00:00"

    def test_empty_payload_defaults(self):
        entry = create_entry("plan_approved")
        assert entry["payload"] == {}

    def test_unknown_type_flagged(self):
        entry = create_entry("custom_event")
        assert entry["_unknown_type"] is True

    def test_known_type_not_flagged(self):
        entry = create_entry("task_completed")
        assert "_unknown_type" not in entry

    def test_all_event_types_valid(self):
        for et in EVENT_TYPES:
            entry = create_entry(et)
            assert "_unknown_type" not in entry


class TestAppendEntry:
    """Tests for append_entry."""

    def test_append_to_empty_log(self):
        log = append_entry([], "task_completed")
        assert len(log) == 1
        assert log[0]["event_type"] == "task_completed"

    def test_append_preserves_existing(self):
        existing = [create_entry("plan_approved")]
        log = append_entry(existing, "task_completed")
        assert len(log) == 2
        assert log[0]["event_type"] == "plan_approved"
        assert log[1]["event_type"] == "task_completed"

    def test_append_does_not_mutate_original(self):
        existing = [create_entry("plan_approved")]
        original_len = len(existing)
        append_entry(existing, "task_completed")
        assert len(existing) == original_len


# ── Query Helpers ──

class TestCountEvents:
    """Tests for count_events."""

    def test_count_zero(self):
        log = [create_entry("plan_approved")]
        assert count_events(log, "task_completed") == 0

    def test_count_multiple(self):
        log = [
            create_entry("task_completed"),
            create_entry("plan_approved"),
            create_entry("task_completed"),
            create_entry("task_completed"),
        ]
        assert count_events(log, "task_completed") == 3

    def test_count_empty_log(self):
        assert count_events([], "task_completed") == 0


class TestHasSeenConcept:
    """Tests for has_seen_concept."""

    def test_concept_seen(self):
        log = [
            create_entry("explanation_viewed", {"concept_id": "agent_ranking"}),
        ]
        assert has_seen_concept(log, "agent_ranking") is True

    def test_concept_not_seen(self):
        log = [
            create_entry("explanation_viewed", {"concept_id": "cost_model"}),
        ]
        assert has_seen_concept(log, "agent_ranking") is False

    def test_concept_learned_counts(self):
        log = [
            create_entry("concept_learned", {"concept_id": "budget_cap"}),
        ]
        assert has_seen_concept(log, "budget_cap") is True

    def test_empty_log(self):
        assert has_seen_concept([], "anything") is False


class TestKnownGlossaryTerms:
    """Tests for get_known_glossary_terms."""

    def test_dismissed_terms(self):
        log = [
            create_entry("glossary_dismissed", {"terms": ["Token", "Agent"]}),
        ]
        terms = get_known_glossary_terms(log)
        assert "Token" in terms
        assert "Agent" in terms

    def test_viewed_terms(self):
        log = [
            create_entry("explanation_viewed", {"glossary_terms_shown": ["API"]}),
        ]
        terms = get_known_glossary_terms(log)
        assert "API" in terms

    def test_combined_sources(self):
        log = [
            create_entry("glossary_dismissed", {"terms": ["Token"]}),
            create_entry("explanation_viewed", {"glossary_terms_shown": ["Agent"]}),
        ]
        terms = get_known_glossary_terms(log)
        assert terms == {"Token", "Agent"}

    def test_empty_log(self):
        assert get_known_glossary_terms([]) == set()


class TestGetEventsSince:
    """Tests for get_events_since."""

    def test_filters_by_timestamp(self):
        log = [
            create_entry("task_completed", timestamp="2026-01-01T00:00:00+00:00"),
            create_entry("task_completed", timestamp="2026-02-01T00:00:00+00:00"),
            create_entry("task_completed", timestamp="2026-03-01T00:00:00+00:00"),
        ]
        result = get_events_since(log, "2026-02-01T00:00:00+00:00")
        assert len(result) == 2  # Feb and March

    def test_filters_by_type(self):
        log = [
            create_entry("task_completed", timestamp="2026-03-01T00:00:00+00:00"),
            create_entry("plan_approved", timestamp="2026-03-02T00:00:00+00:00"),
        ]
        result = get_events_since(log, "2026-01-01T00:00:00+00:00", event_type="plan_approved")
        assert len(result) == 1


class TestGetRecentEntries:
    """Tests for get_recent_entries."""

    def test_returns_last_n(self):
        log = [create_entry("task_completed") for _ in range(20)]
        result = get_recent_entries(log, n=5)
        assert len(result) == 5

    def test_returns_all_if_fewer_than_n(self):
        log = [create_entry("task_completed") for _ in range(3)]
        result = get_recent_entries(log, n=10)
        assert len(result) == 3

    def test_filters_by_type(self):
        log = [
            create_entry("task_completed"),
            create_entry("plan_approved"),
            create_entry("task_completed"),
        ]
        result = get_recent_entries(log, n=10, event_type="plan_approved")
        assert len(result) == 1


# ── Progression Signals ──

class TestProgressionSignals:
    """Tests for compute_progression_signals."""

    def test_no_suggestions_for_new_user(self):
        signals = compute_progression_signals([])
        assert signals["suggest_level_up"] is False
        assert signals["suggest_level_down"] is False

    def test_level_up_from_gate_skipping(self):
        log = []
        for _ in range(10):
            log = append_entry(log, "task_completed")
        for _ in range(5):
            log = append_entry(log, "gate_skipped")
        signals = compute_progression_signals(log)
        assert signals["suggest_level_up"] is True
        assert signals["tasks_completed"] == 10
        assert signals["gates_skipped"] == 5

    def test_level_up_from_glossary_dismissal(self):
        log = []
        for _ in range(5):
            log = append_entry(log, "task_completed")
        for _ in range(3):
            log = append_entry(log, "glossary_dismissed")
        for _ in range(2):
            log = append_entry(log, "plan_modified")
        signals = compute_progression_signals(log)
        assert signals["suggest_level_up"] is True

    def test_level_down_from_rejections(self):
        log = []
        for _ in range(3):
            log = append_entry(log, "task_completed")
        for _ in range(4):
            log = append_entry(log, "plan_rejected")
        signals = compute_progression_signals(log)
        assert signals["suggest_level_down"] is True

    def test_unique_concepts_counted(self):
        log = [
            create_entry("explanation_viewed", {"concept_id": "ranking"}),
            create_entry("explanation_viewed", {"concept_id": "ranking"}),  # duplicate
            create_entry("concept_learned", {"concept_id": "budget"}),
        ]
        signals = compute_progression_signals(log)
        assert signals["unique_concepts_seen"] == 2

    def test_reasoning_present_when_suggestion_made(self):
        log = []
        for _ in range(10):
            log = append_entry(log, "task_completed")
        for _ in range(5):
            log = append_entry(log, "gate_skipped")
        signals = compute_progression_signals(log)
        assert len(signals["reasoning"]) > 0


# ── Log Maintenance ──

class TestPruneLog:
    """Tests for prune_log."""

    def test_no_prune_if_under_limit(self):
        log = [create_entry("task_completed") for _ in range(10)]
        result = prune_log(log, max_entries=100)
        assert len(result) == 10

    def test_prune_to_limit(self):
        log = [
            create_entry("task_completed", timestamp=f"2026-01-{i+1:02d}T00:00:00+00:00")
            for i in range(100)
        ]
        result = prune_log(log, max_entries=20)
        assert len(result) == 20

    def test_always_keeps_level_change(self):
        log = [
            create_entry("task_completed", timestamp=f"2026-01-{i+1:02d}T00:00:00+00:00")
            for i in range(50)
        ]
        log.insert(0, create_entry("level_change", {"old_level": "beginner", "new_level": "intermediate"}, timestamp="2025-01-01T00:00:00+00:00"))
        result = prune_log(log, max_entries=10)
        level_changes = [e for e in result if e["event_type"] == "level_change"]
        assert len(level_changes) == 1

    def test_always_keeps_calibration(self):
        log = [
            create_entry("task_completed", timestamp=f"2026-01-{i+1:02d}T00:00:00+00:00")
            for i in range(50)
        ]
        log.insert(0, create_entry("calibration_completed", timestamp="2025-01-01T00:00:00+00:00"))
        result = prune_log(log, max_entries=10)
        cals = [e for e in result if e["event_type"] == "calibration_completed"]
        assert len(cals) == 1


class TestLogSummary:
    """Tests for log_summary."""

    def test_basic_summary(self):
        log = [
            create_entry("task_completed", timestamp="2026-01-01T00:00:00+00:00"),
            create_entry("plan_approved", timestamp="2026-01-02T00:00:00+00:00"),
            create_entry("task_completed", timestamp="2026-01-03T00:00:00+00:00"),
        ]
        s = log_summary(log)
        assert s["total_entries"] == 3
        assert s["event_counts"]["task_completed"] == 2
        assert s["event_counts"]["plan_approved"] == 1

    def test_empty_log_summary(self):
        s = log_summary([])
        assert s["total_entries"] == 0
        assert s["first_entry"] == ""
