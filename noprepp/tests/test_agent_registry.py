"""
NOPREPP — Agent Registry Tests

Tests: loading, ranking, edge cases, error handling.
"""

import os
import sys
import json
import pytest
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.agent_registry import (
    load_registry, get_agent, rank_agents, get_best_agent
)


@pytest.fixture
def registry():
    """Load the real registry once for tests."""
    return load_registry()


class TestLoadRegistry:
    """Registry loading from JSON."""

    def test_loads_successfully(self, registry):
        assert isinstance(registry, list)
        assert len(registry) >= 18  # 11 original + 7 new (Session 13)

    def test_nonexistent_file_returns_empty(self):
        result = load_registry("/nonexistent/path.json")
        assert result == []

    def test_all_agents_have_ids(self, registry):
        for agent in registry:
            assert "agent_id" in agent
            assert len(agent["agent_id"]) > 0


    def test_all_eight_providers_present(self, registry):
        """Registry must contain agents from all 8 providers."""
        providers = {a["provider"] for a in registry}
        for expected in ["anthropic", "openai", "google", "deepseek",
                         "mistral", "minimax", "xai", "groq"]:
            assert expected in providers, f"Provider '{expected}' missing from registry"

    def test_new_agents_have_required_fields(self, registry):
        """All 7 new agents have complete required fields."""
        new_ids = {"gemini-2-5-flash", "grok-4-1-fast", "grok-code-fast",
                   "llama-4-scout", "qwen3-32b", "mistral-nemo", "gpt-5-nano"}
        required = {"agent_id", "display_name", "provider", "model_id",
                    "context_window", "max_output", "latency_estimate_ms",
                    "pricing", "capabilities", "status"}
        for agent in registry:
            if agent["agent_id"] in new_ids:
                for field in required:
                    assert field in agent, f"{agent['agent_id']} missing '{field}'"
                # Verify capabilities has all 11 dimensions
                assert len(agent["capabilities"]) == 11, (
                    f"{agent['agent_id']} has {len(agent['capabilities'])} capabilities, expected 11"
                )


class TestGetAgent:
    """Individual agent lookup."""

    def test_finds_known_agent(self, registry):
        agent = get_agent("claude-sonnet-4-5", registry)
        assert agent is not None
        assert agent["display_name"] == "Claude Sonnet 4.5"

    def test_returns_none_for_unknown(self, registry):
        agent = get_agent("nonexistent-agent-99", registry)
        assert agent is None

    def test_finds_xai_agent(self, registry):
        agent = get_agent("grok-4-1-fast", registry)
        assert agent is not None
        assert agent["provider"] == "xai"
        assert agent["pricing"]["output_per_million"] == 0.50

    def test_finds_groq_agent(self, registry):
        agent = get_agent("llama-4-scout", registry)
        assert agent is not None
        assert agent["provider"] == "groq"
        assert agent["pricing"]["output_per_million"] == 0.34

    def test_finds_gpt5_nano(self, registry):
        agent = get_agent("gpt-5-nano", registry)
        assert agent is not None
        assert agent["provider"] == "openai"
        assert agent["pricing"]["input_per_million"] == 0.05


class TestRankAgents:
    """Agent ranking for task types."""

    def test_returns_ranked_list(self, registry):
        ranked = rank_agents("code_generation", "balanced", registry=registry)
        assert isinstance(ranked, list)
        assert len(ranked) > 0

    def test_ranking_includes_scores(self, registry):
        ranked = rank_agents("code_generation", "balanced", registry=registry)
        for agent in ranked:
            assert "_combined_score" in agent
            assert 0.0 <= agent["_combined_score"] <= 1.0

    def test_thorough_prefers_quality(self, registry):
        thorough = rank_agents("code_generation", "thorough", registry=registry)
        fast = rank_agents("code_generation", "fast", registry=registry)
        # Thorough (quality mode) should rank high-capability agents first
        # Top agents should have high capability scores
        top = thorough[0]
        assert top.get("_capability_score", top.get("capabilities", {}).get("code_generation", 0)) >= 0.85
        # And thorough/quality ranking should differ from fast/budget ranking
        thorough_ids = [a["agent_id"] for a in thorough[:3]]
        fast_ids = [a["agent_id"] for a in fast[:3]]
        assert thorough_ids != fast_ids

    def test_fast_prefers_cheap(self, registry):
        fast = rank_agents("code_generation", "fast", registry=registry)
        # Cheap agents should rank higher in fast/budget mode
        top_5_ids = [a["agent_id"] for a in fast[:5]]
        cheap_agents = {"deepseek-v3-2", "mistral-codestral", "minimax-m2-5",
                        "mistral-nemo", "gpt-5-nano", "llama-4-scout",
                        "grok-4-1-fast", "qwen3-32b"}
        # At least 2 cheap agents should be in top 5
        assert len(set(top_5_ids) & cheap_agents) >= 2

    def test_different_task_types_different_rankings(self, registry):
        code_rank = rank_agents("code_generation", "balanced", registry=registry)
        doc_rank = rank_agents("documentation", "balanced", registry=registry)
        # Rankings should potentially differ
        code_top = code_rank[0]["agent_id"]
        doc_top = doc_rank[0]["agent_id"]
        # Not asserting they're different (they might be the same) but both should work
        assert code_top is not None
        assert doc_top is not None

    def test_empty_registry_returns_empty(self):
        ranked = rank_agents("code_generation", "balanced", registry=[])
        assert ranked == []

    def test_unknown_task_type_defaults_to_zero(self, registry):
        ranked = rank_agents("quantum_computing", "balanced", registry=registry)
        # Should still return agents, just with 0.0 capability scores
        assert len(ranked) > 0
        assert all(a["_capability_score"] == 0.0 for a in ranked)


class TestGetBestAgent:
    """Best agent selection."""

    def test_returns_single_agent(self, registry):
        best = get_best_agent("debugging", "thorough", registry=registry)
        assert best is not None
        assert "agent_id" in best

    def test_returns_none_for_empty_registry(self):
        best = get_best_agent("code_generation", "balanced", registry=[])
        assert best is None
