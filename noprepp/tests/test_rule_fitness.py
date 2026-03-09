"""
NOPREPP — Rule Fitness Tracking Tests (Session 24)

Covers trigger tracking, sample recording, scoring math, tiered recommendation
policy, passive mode behavior, and persistence.
"""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.database import Base
from src.backend.models import RuleFitnessSample, RuleFitnessStat
from src.backend.modules.context_loader import assemble_agent_prompt
from src.backend.modules.rule_fitness import (
    RuleTriggerEvent,
    RuleFitnessTracker,
    compute_fitness_score,
    compute_outcome_correlation_score,
    compute_task_outcome_score,
    compute_trigger_score,
    parse_fundamental_rule_units,
    resolve_recommended_action,
    resolve_rule_fitness_mode,
)


TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)


def test_fundamental_logical_ids_are_stable():
    units = parse_fundamental_rule_units()
    assert len(units) >= 8
    assert units[0].rule_id == "fundamental:1"
    assert units[1].rule_id == "fundamental:2"
    assert all(unit.rule_id.startswith("fundamental:") for unit in units)


def test_trigger_tracking_when_rules_loaded():
    db = TestSession()
    tracker = RuleFitnessTracker()

    tracker.note_rules_loaded(
        RuleTriggerEvent(
            rule_ids=["fundamental:1", "code_generation:1"],
            triggered_at=datetime.now(timezone.utc),
        )
    )
    tracker.flush_pending_triggers(db)

    stat_one = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "fundamental:1").first()
    stat_two = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "code_generation:1").first()

    assert stat_one is not None
    assert stat_two is not None
    assert stat_one.trigger_count_lifetime == 1
    assert stat_two.trigger_count_lifetime == 1
    assert stat_one.last_triggered_at is not None
    db.close()


def test_sample_recording_after_task_completion():
    db = TestSession()
    tracker = RuleFitnessTracker()

    tracker.record_task_sample(
        db=db,
        task_id="task-1",
        project_id="proj-1",
        task_type="code_generation",
        role="code_generation",
        weight_mode="quality",
        confidence_score=0.9,
        verification_verdict="pass",
        validator_verdict="pass",
        task_status="completed",
        loaded_rule_ids=["fundamental:1", "code_generation:1"],
        completed_at=datetime.now(timezone.utc),
        tracking_mode="full",
    )

    sample = db.query(RuleFitnessSample).filter(RuleFitnessSample.task_id == "task-1").first()
    assert sample is not None
    assert sample.task_outcome_score > 0.9
    assert "fundamental:1" in sample.loaded_rule_ids_json
    db.close()


def test_task_outcome_score_formula_and_caps():
    score = compute_task_outcome_score(
        confidence_score=0.8,
        verification_verdict="pass",
        validator_verdict="pass",
        task_status="completed",
    )
    assert score == pytest.approx(0.87, rel=1e-6)

    capped = compute_task_outcome_score(
        confidence_score=0.95,
        verification_verdict="pass",
        validator_verdict="fail",
        task_status="completed",
    )
    assert capped == 0.25

    failed = compute_task_outcome_score(
        confidence_score=0.95,
        verification_verdict="pass",
        validator_verdict="pass",
        task_status="failed",
    )
    assert failed == 0.0


def test_fitness_score_calculation_normalization():
    score = compute_fitness_score(
        tier="tier1",
        trigger_score=0.5,
        recency_score=0.25,
        outcome_correlation_score=0.8,
    )
    # 0.25*0.5 + 0.20*0.25 + 0.55*0.8 = 0.615
    assert score == pytest.approx(0.615, rel=1e-6)
    assert 0.0 <= score <= 1.0


def test_low_sample_shrinkage_toward_neutral():
    low_sample = compute_outcome_correlation_score(
        rule_mean_outcome=0.9,
        cohort_baseline_outcome=0.4,
        sample_count=3,
    )
    high_sample = compute_outcome_correlation_score(
        rule_mean_outcome=0.9,
        cohort_baseline_outcome=0.4,
        sample_count=20,
    )
    assert low_sample < high_sample
    assert low_sample > 0.5


def test_threshold_based_review_flagging():
    first = resolve_recommended_action(
        tier="tier1",
        fitness_score=0.35,
        sample_count=20,
        previous_review_streak=0,
    )
    second = resolve_recommended_action(
        tier="tier1",
        fitness_score=0.35,
        sample_count=20,
        previous_review_streak=first.next_review_streak,
    )
    assert first.recommended_action != "review"
    assert second.recommended_action == "review"


def test_passive_mode_skips_correlation_and_evaluation():
    db = TestSession()
    tracker = RuleFitnessTracker()

    tracker.note_rules_loaded(
        RuleTriggerEvent(
            rule_ids=["fundamental:1"],
            triggered_at=datetime.now(timezone.utc),
        )
    )
    tracker.flush_pending_triggers(db)

    tracker.record_task_sample(
        db=db,
        task_id="task-passive",
        project_id="proj-1",
        task_type="testing",
        role="testing",
        weight_mode="budget",
        confidence_score=0.9,
        verification_verdict=None,
        validator_verdict="pass",
        task_status="completed",
        loaded_rule_ids=["fundamental:1"],
        completed_at=datetime.now(timezone.utc),
        tracking_mode="passive",
    )

    sample = db.query(RuleFitnessSample).filter(RuleFitnessSample.task_id == "task-passive").first()
    stat = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "fundamental:1").first()
    assert sample is None
    assert stat is not None
    assert stat.trigger_count_lifetime == 1
    assert stat.last_evaluated_at is None
    db.close()


def test_hot_path_prompt_assembly_behavior_is_preserved():
    prompt = assemble_agent_prompt(
        role="code_generation",
        task_description="Write a function",
        task_context="Input spec: x, y integers.",
        user_original_request="Build a tiny calculator.",
        plan_summary="1. Data model\n2. Function implementation",
    )
    assert "YOUR TASK" in prompt
    assert "Write a function" in prompt
    assert "Input spec" in prompt
    assert isinstance(prompt, str)


def test_settings_resolution_from_weight_mode():
    assert resolve_rule_fitness_mode(weight_mode="quality", explicit_enabled=None) == "full"
    assert resolve_rule_fitness_mode(weight_mode="balanced", explicit_enabled=None) == "passive"
    assert resolve_rule_fitness_mode(weight_mode="speed", explicit_enabled=None) == "passive"
    assert resolve_rule_fitness_mode(weight_mode="budget", explicit_enabled=None) == "passive"
    assert resolve_rule_fitness_mode(weight_mode="budget", explicit_enabled=True) == "full"
    assert resolve_rule_fitness_mode(weight_mode="quality", explicit_enabled=False) == "passive"


def test_persistence_across_db_reload():
    tracker = RuleFitnessTracker()
    created_at = datetime.now(timezone.utc)

    db_one = TestSession()
    tracker.note_rules_loaded(RuleTriggerEvent(rule_ids=["fundamental:1"], triggered_at=created_at))
    tracker.flush_pending_triggers(db_one)
    tracker.record_task_sample(
        db=db_one,
        task_id="task-restart",
        project_id="proj-r",
        task_type="review",
        role="review",
        weight_mode="quality",
        confidence_score=0.7,
        verification_verdict="flag",
        validator_verdict="pass",
        task_status="completed",
        loaded_rule_ids=["fundamental:1"],
        completed_at=created_at,
        tracking_mode="full",
    )
    db_one.commit()
    db_one.close()

    db_two = TestSession()
    stat = db_two.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "fundamental:1").first()
    sample = db_two.query(RuleFitnessSample).filter(RuleFitnessSample.task_id == "task-restart").first()
    assert stat is not None
    assert sample is not None
    assert stat.trigger_count_lifetime >= 1
    db_two.close()
