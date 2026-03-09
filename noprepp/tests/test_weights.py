"""
Tests for the Variable Ranking Weights Engine (Phase 1, Step 4).

Covers: weight resolution, multi-dimensional scoring, budget adjustment,
per-task overrides, backward compatibility, and API endpoints.
"""

import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend.app import app
from src.backend.database import Base, get_db
from src.backend.modules.agent_registry import (
    resolve_weights,
    normalize_weights,
    adjust_weights_for_budget,
    rank_agents,
    compute_cost_score,
    compute_speed_score,
    WEIGHT_PRESETS,
)


# ── Test Database ──

TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_db():
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client():
    return TestClient(app)


# ── Weight Resolution Tests ──

class TestResolveWeights:
    def test_none_defaults_to_balanced(self):
        w = resolve_weights(None)
        assert w == WEIGHT_PRESETS["balanced"]

    def test_named_mode_budget(self):
        w = resolve_weights("budget")
        assert w["cost"] == 0.7
        assert w["capability"] == 0.2

    def test_named_mode_quality(self):
        w = resolve_weights("quality")
        assert w["capability"] == 0.8

    def test_named_mode_speed(self):
        w = resolve_weights("speed")
        assert w["speed"] == 0.7

    def test_legacy_fast_maps_to_budget(self):
        w = resolve_weights("fast")
        assert w == WEIGHT_PRESETS["budget"]

    def test_legacy_thorough_maps_to_quality(self):
        w = resolve_weights("thorough")
        assert w == WEIGHT_PRESETS["quality"]

    def test_custom_dict(self):
        w = resolve_weights({"capability": 0.9, "cost": 0.05, "speed": 0.05})
        assert abs(sum(w.values()) - 1.0) < 0.01
        assert w["capability"] == 0.9

    def test_custom_dict_normalizes(self):
        w = resolve_weights({"capability": 2, "cost": 1, "speed": 1})
        assert abs(sum(w.values()) - 1.0) < 0.01
        assert w["capability"] == 0.5

    def test_unknown_mode_defaults_balanced(self):
        w = resolve_weights("nonexistent")
        assert w == WEIGHT_PRESETS["balanced"]


class TestNormalizeWeights:
    def test_already_normalized(self):
        w = normalize_weights({"capability": 0.5, "cost": 0.3, "speed": 0.2})
        assert abs(sum(w.values()) - 1.0) < 0.01

    def test_unnormalized(self):
        w = normalize_weights({"capability": 10, "cost": 5, "speed": 5})
        assert w["capability"] == 0.5

    def test_all_zeros_defaults_balanced(self):
        w = normalize_weights({"capability": 0, "cost": 0, "speed": 0})
        assert w == WEIGHT_PRESETS["balanced"]

    def test_missing_dimensions_filled(self):
        w = normalize_weights({"capability": 1.0})
        assert w["cost"] == 0.0
        assert w["speed"] == 0.0
        assert w["capability"] == 1.0

    def test_negative_values_clamped_to_zero(self):
        w = normalize_weights({"capability": -1, "cost": 1, "speed": 1})
        assert w["capability"] == 0.0


# ── Budget Adjustment Tests ──

class TestBudgetAdjustment:
    def test_no_adjustment_above_threshold(self):
        weights = {"capability": 0.5, "cost": 0.3, "speed": 0.2}
        adjusted = adjust_weights_for_budget(weights, 50.0, 100.0)
        assert adjusted == weights

    def test_adjustment_below_threshold(self):
        weights = {"capability": 0.5, "cost": 0.3, "speed": 0.2}
        adjusted = adjust_weights_for_budget(weights, 20.0, 100.0)
        # Should shift 0.2 from capability to cost
        assert adjusted["capability"] < weights["capability"]
        assert adjusted["cost"] > weights["cost"]

    def test_locked_weights_no_adjustment(self):
        weights = {"capability": 0.5, "cost": 0.3, "speed": 0.2}
        adjusted = adjust_weights_for_budget(weights, 10.0, 100.0, lock_weights=True)
        assert adjusted == weights

    def test_zero_budget_cap_no_adjustment(self):
        weights = {"capability": 0.5, "cost": 0.3, "speed": 0.2}
        adjusted = adjust_weights_for_budget(weights, 0.0, 0.0)
        assert adjusted == weights


# ── Ranking Tests ──

class TestRankAgents:
    def test_budget_mode_favors_cheap(self):
        ranked = rank_agents("code_generation", weight_vector="budget")
        # Cheapest agents should be near the top
        assert len(ranked) > 0
        # MiniMax (cheapest) should rank higher than Opus (most expensive)
        ids = [a["agent_id"] for a in ranked]
        minimax_pos = ids.index("minimax-m2-5") if "minimax-m2-5" in ids else 999
        opus_pos = ids.index("claude-opus-4-6") if "claude-opus-4-6" in ids else 999
        assert minimax_pos < opus_pos

    def test_quality_mode_favors_capable(self):
        ranked = rank_agents("code_generation", weight_vector="quality")
        # Most capable agents should be at top
        assert len(ranked) > 0
        top = ranked[0]
        assert top["_capability_score"] >= 0.85

    def test_speed_score_present(self):
        ranked = rank_agents("code_generation", weight_vector="balanced")
        for agent in ranked:
            assert "_speed_score" in agent
            assert 0.0 <= agent["_speed_score"] <= 1.0

    def test_weights_used_attached(self):
        ranked = rank_agents("code_generation", weight_vector="quality")
        for agent in ranked:
            assert "_weights_used" in agent
            assert agent["_weights_used"]["capability"] == 0.8

    def test_backward_compat_quality_preference(self):
        """Old quality_preference param still works."""
        ranked_old = rank_agents("code_generation", quality_preference="thorough")
        ranked_new = rank_agents("code_generation", weight_vector="quality")
        # Same ranking order
        old_ids = [a["agent_id"] for a in ranked_old]
        new_ids = [a["agent_id"] for a in ranked_new]
        assert old_ids == new_ids

    def test_weight_vector_overrides_quality_preference(self):
        """weight_vector takes priority over quality_preference."""
        ranked = rank_agents(
            "code_generation",
            quality_preference="thorough",
            weight_vector="budget",
        )
        # Should use budget weights, not thorough
        assert ranked[0]["_weights_used"]["cost"] == 0.7

    def test_custom_weight_dict(self):
        ranked = rank_agents(
            "code_generation",
            weight_vector={"capability": 1.0, "cost": 0.0, "speed": 0.0},
        )
        # Pure capability ranking — highest capability should win
        assert ranked[0]["_capability_score"] >= ranked[1]["_capability_score"]

    def test_dynamic_budget_adjustment_in_ranking(self):
        ranked_normal = rank_agents(
            "code_generation",
            weight_vector="balanced",
        )
        ranked_low_budget = rank_agents(
            "code_generation",
            weight_vector="balanced",
            budget_remaining=5.0,
            budget_cap=100.0,
        )
        # Under low budget, cost weight increases → ranking should differ
        normal_ids = [a["agent_id"] for a in ranked_normal]
        low_ids = [a["agent_id"] for a in ranked_low_budget]
        # At minimum, weights should differ
        assert ranked_low_budget[0]["_weights_used"]["cost"] > ranked_normal[0]["_weights_used"]["cost"]

    def test_empty_registry_returns_empty(self):
        ranked = rank_agents("code_generation", registry=[])
        assert ranked == []


# ── Speed Score Independence Tests ──

class TestSpeedScoreIndependence:
    """Verify speed_score uses latency, not cost."""

    def test_speed_score_differs_from_cost_score(self):
        """Speed and cost scores must not be identical for agents with latency data."""
        ranked = rank_agents("code_generation", weight_vector="balanced")
        differs = False
        for agent in ranked:
            if agent["_speed_score"] != agent["_cost_score"]:
                differs = True
                break
        assert differs, "speed_score is identical to cost_score for all agents"

    def test_speed_mode_differs_from_budget_mode(self):
        """Speed mode and budget mode must produce different rankings."""
        budget_ranked = rank_agents("code_generation", weight_vector="budget")
        speed_ranked = rank_agents("code_generation", weight_vector="speed")
        budget_ids = [a["agent_id"] for a in budget_ranked]
        speed_ids = [a["agent_id"] for a in speed_ranked]
        assert budget_ids != speed_ids, (
            "Budget and speed modes produce identical rankings"
        )

    def test_speed_mode_favors_low_latency(self):
        """Speed mode should rank Haiku (1500ms) above Opus (8000ms)."""
        ranked = rank_agents("code_generation", weight_vector="speed")
        ids = [a["agent_id"] for a in ranked]
        haiku_pos = ids.index("claude-haiku-4-5")
        opus_pos = ids.index("claude-opus-4-6")
        assert haiku_pos < opus_pos

    def test_thinking_model_penalized_in_speed_mode(self):
        """GPT-5.2 Thinking (10000ms) should rank below GPT-5.2 (4500ms) in speed mode."""
        ranked = rank_agents("code_generation", weight_vector="speed")
        ids = [a["agent_id"] for a in ranked]
        gpt_pos = ids.index("gpt-5-2")
        thinking_pos = ids.index("gpt-5-2-thinking")
        assert gpt_pos < thinking_pos

    def test_latency_fallback_when_missing(self):
        """Agent without latency_estimate_ms falls back to cost-based proxy."""
        agent_no_latency = {
            "agent_id": "test-no-latency",
            "pricing": {"output_per_million": 5.0},
        }
        agent_with_latency = {
            "agent_id": "test-with-latency",
            "latency_estimate_ms": 2000,
            "pricing": {"output_per_million": 5.0},
        }
        score_no = compute_speed_score(agent_no_latency)
        score_with = compute_speed_score(agent_with_latency)
        # Both should return valid scores but different values
        assert 0.0 <= score_no <= 1.0
        assert 0.0 <= score_with <= 1.0
        # The fallback (cost-based) for $5 output: 1 - 5/25 = 0.8
        # The latency-based for 2000ms: 1 - 2000/10000 = 0.8
        # These happen to match, so just verify both work
        assert score_no == 0.8
        assert score_with == 0.8

    def test_compute_speed_score_uses_latency(self):
        """Directly verify latency-based computation."""
        agent = {
            "agent_id": "test",
            "latency_estimate_ms": 5000,
            "pricing": {"output_per_million": 1.0},
        }
        speed = compute_speed_score(agent)
        cost = compute_cost_score(agent)
        # speed: 1 - 5000/10000 = 0.5
        # cost:  1 - 1.0/25.0 = 0.96
        assert speed == 0.5
        assert cost == 0.96
        assert speed != cost


# ── API Endpoint Tests ──

class TestWeightEndpoints:
    def test_rank_with_mode_param(self, client):
        res = client.get("/api/agents/rank?task_type=code_generation&mode=budget")
        assert res.status_code == 200
        data = res.json()
        assert len(data) > 0
        assert "weights_used" in data[0]
        assert data[0]["weights_used"]["cost"] == 0.7

    def test_rank_backward_compat(self, client):
        """Legacy quality param still works."""
        res = client.get("/api/agents/rank?task_type=code_generation&quality=thorough")
        assert res.status_code == 200
        data = res.json()
        assert len(data) > 0

    def test_get_user_weights(self, client):
        # Create a user first
        create_res = client.post("/api/users", json={"skill_level": "beginner"})
        user_id = create_res.json()["user_id"]
        res = client.get(f"/api/users/{user_id}/weights")
        assert res.status_code == 200
        data = res.json()
        assert "config" in data
        assert "resolved_weights" in data
        assert abs(sum(data["resolved_weights"].values()) - 1.0) < 0.01

    def test_update_user_weights(self, client):
        create_res = client.post("/api/users", json={"skill_level": "beginner"})
        user_id = create_res.json()["user_id"]
        res = client.put(f"/api/users/{user_id}/weights", json={
            "mode": "quality",
            "lock_weights": True,
        })
        assert res.status_code == 200
        data = res.json()
        assert data["config"]["mode"] == "quality"
        assert data["config"]["lock_weights"] is True
        assert data["resolved_weights"]["capability"] == 0.8

    def test_update_user_weights_custom(self, client):
        create_res = client.post("/api/users", json={"skill_level": "beginner"})
        user_id = create_res.json()["user_id"]
        res = client.put(f"/api/users/{user_id}/weights", json={
            "mode": "custom",
            "custom_weights": {"capability": 0.9, "cost": 0.05, "speed": 0.05},
        })
        assert res.status_code == 200
        data = res.json()
        assert data["resolved_weights"]["capability"] == 0.9
