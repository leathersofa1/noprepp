"""
NOPREPP — Context Loader Tests

Tests: tiered loading, prompt assembly, manifest building.
"""

import os
import sys
import json
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.context_loader import (
    load_fundamental_rules, load_role_rules, build_manifest,
    assemble_brain_prompt, assemble_agent_prompt, summarize_agent_registry,
)
from src.backend.modules.agent_registry import load_registry


class TestLoadRules:
    """Rule file loading."""

    def test_fundamental_rules_load(self):
        rules = load_fundamental_rules()
        assert len(rules) > 0
        assert "No guessing" in rules

    def test_brain_rules_load(self):
        rules = load_role_rules("brain")
        assert len(rules) > 0
        assert "central brain" in rules.lower() or "decompose" in rules.lower()

    def test_code_gen_rules_load(self):
        rules = load_role_rules("code_generation")
        assert len(rules) > 0

    def test_nonexistent_role_returns_empty(self):
        rules = load_role_rules("nonexistent_role_xyz")
        assert rules == ""


class TestBuildManifest:
    """Manifest (Tier 1 context) construction."""

    def test_returns_valid_manifest(self):
        manifest = build_manifest(
            project_id="test-123",
            project_name="Test Project",
        )
        assert manifest["project_id"] == "test-123"
        assert manifest["project_name"] == "Test Project"
        assert manifest["user_skill_level"] == "beginner"
        assert "last_updated" in manifest

    def test_budget_calculation(self):
        manifest = build_manifest(
            project_id="test",
            project_name="Test",
            budget_cap=10.0,
            budget_spent=3.5,
        )
        assert manifest["budget_status"]["cap"] == 10.0
        assert manifest["budget_status"]["spent"] == 3.5
        assert manifest["budget_status"]["remaining"] == 6.5

    def test_no_budget_cap(self):
        manifest = build_manifest(project_id="test", project_name="Test")
        assert manifest["budget_status"]["remaining"] is None

    def test_recent_log_limited_to_3(self):
        logs = [{"date": f"2026-03-0{i}", "summary": f"Entry {i}"} for i in range(10)]
        manifest = build_manifest(
            project_id="test", project_name="Test", recent_log=logs
        )
        assert len(manifest["recent_log"]) == 3

    def test_manifest_is_compact(self):
        """Manifest should be ~300-500 tokens when serialized."""
        manifest = build_manifest(project_id="test", project_name="Test Project")
        serialized = json.dumps(manifest)
        # Rough token estimate: ~4 chars per token
        estimated_tokens = len(serialized) / 4
        assert estimated_tokens < 600, f"Manifest too large: ~{estimated_tokens} tokens"


class TestAssembleBrainPrompt:
    """Full brain prompt assembly."""

    def test_contains_all_sections(self):
        manifest = build_manifest(project_id="test", project_name="Test")
        prompt = assemble_brain_prompt(manifest, "Build me an app")
        assert "PROJECT CONTEXT" in prompt
        assert "FUNDAMENTAL RULES" in prompt
        assert "CENTRAL BRAIN" in prompt
        assert "USER REQUEST" in prompt
        assert "Build me an app" in prompt

    def test_contains_agent_registry(self):
        manifest = build_manifest(project_id="test", project_name="Test")
        registry = load_registry()
        summary = summarize_agent_registry(registry)
        prompt = assemble_brain_prompt(manifest, "Test", agent_registry_summary=summary)
        assert "AVAILABLE AGENTS" in prompt
        assert "claude-sonnet-4-5" in prompt


class TestAssembleAgentPrompt:
    """Sub-agent prompt assembly."""

    def test_contains_rules_and_task(self):
        prompt = assemble_agent_prompt(
            role="code_generation",
            task_description="Write a Python function",
        )
        assert "RULES" in prompt
        assert "YOUR TASK" in prompt
        assert "Python function" in prompt

    def test_includes_task_context(self):
        prompt = assemble_agent_prompt(
            role="testing",
            task_description="Write tests",
            task_context="The main module exports: calculate_total()",
        )
        assert "calculate_total" in prompt

    def test_compressed_fundamentals(self):
        prompt = assemble_agent_prompt(role="debugging", task_description="Fix bug")
        # Sub-agents get compressed fundamentals, not the full document
        assert "No guessing" in prompt
        assert "Test before delivering" in prompt


class TestSummarizeAgentRegistry:
    """Agent registry summary for brain context."""

    def test_includes_all_available_agents(self):
        registry = load_registry()
        summary = summarize_agent_registry(registry)
        available_count = sum(1 for a in registry if a.get("status") == "available")
        lines = [l for l in summary.strip().split("\n") if l.strip()]
        assert len(lines) == available_count

    def test_includes_cost_tiers(self):
        registry = load_registry()
        summary = summarize_agent_registry(registry)
        assert "expensive" in summary or "medium" in summary or "cheap" in summary
