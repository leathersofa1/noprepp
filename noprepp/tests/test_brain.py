"""
NOPREPP — Central Brain Tests

Tests: meta-prompt assembly, response parsing (valid/malformed), task prompts.
"""

import os
import sys
import json
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.brain import (
    generate_meta_prompt, parse_brain_response, generate_task_prompt, _extract_json
)


class TestGenerateMetaPrompt:
    """Meta-prompt assembly for the central brain."""

    def test_returns_prompt_and_instructions(self):
        result = generate_meta_prompt("Build me an expense tracker")
        assert "meta_prompt" in result
        assert "instructions" in result
        assert "character_count" in result
        assert len(result["meta_prompt"]) > 100

    def test_prompt_contains_user_message(self):
        result = generate_meta_prompt("Build me a recipe organizer")
        assert "recipe organizer" in result["meta_prompt"]

    def test_prompt_contains_fundamental_rules(self):
        result = generate_meta_prompt("Build me something")
        assert "No guessing" in result["meta_prompt"]

    def test_prompt_contains_brain_rules(self):
        result = generate_meta_prompt("Build me something")
        assert "central brain" in result["meta_prompt"].lower() or "CENTRAL BRAIN" in result["meta_prompt"]

    def test_prompt_contains_agent_registry(self):
        result = generate_meta_prompt("Build me something")
        assert "claude-sonnet-4-5" in result["meta_prompt"]

    def test_instructions_are_non_technical(self):
        result = generate_meta_prompt("Build me something")
        instructions_text = " ".join(result["instructions"])
        # Should reference claude.ai, not "API" or "model"
        assert "claude.ai" in instructions_text.lower() or "browser" in instructions_text.lower()


class TestParseBrainResponse:
    """Parsing the brain's structured JSON response."""

    def test_valid_json_response(self):
        response = json.dumps({
            "project_summary": "An expense tracking tool",
            "clarification_needed": None,
            "deployment_note": None,
            "tasks": [
                {
                    "description": "Create data model for expenses",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "estimated_tokens": 2000,
                    "estimated_cost": 0.03,
                    "dependencies": [],
                    "reasoning": "Best balance of quality and cost"
                }
            ],
            "total_estimated_cost_low": 0.02,
            "total_estimated_cost_high": 0.05
        })
        result = parse_brain_response(response)
        assert result["success"] is True
        assert result["needs_clarification"] is False
        assert "plan" in result
        assert len(result["plan"]["tasks"]) == 1

    def test_json_in_code_block(self):
        response = '```json\n{"project_summary": "Test", "tasks": []}\n```'
        result = parse_brain_response(response)
        assert result["success"] is True

    def test_json_with_surrounding_text(self):
        response = 'Here is the plan:\n\n{"project_summary": "Test", "tasks": []}\n\nLet me know if you need changes.'
        result = parse_brain_response(response)
        assert result["success"] is True

    def test_clarification_needed(self):
        response = json.dumps({
            "project_summary": "",
            "clarification_needed": "What kind of expenses? Personal or business?",
            "tasks": []
        })
        result = parse_brain_response(response)
        assert result["success"] is True
        assert result["needs_clarification"] is True
        assert "expenses" in result["clarification_question"]

    def test_clarification_with_tasks_forces_empty(self):
        """If brain sends both clarification AND tasks (rule violation),
        parser should force-clear tasks to prevent stale data in frontend."""
        response = json.dumps({
            "project_summary": "Mushroom identifier app",
            "clarification_needed": "How do you want to use the app?",
            "tasks": [
                {
                    "description": "Build the app",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-opus-4-6",
                    "estimated_tokens": 4000,
                    "estimated_cost": 0.06,
                    "dependencies": [],
                    "reasoning": "Test"
                }
            ],
            "total_estimated_cost_low": 0.09,
            "total_estimated_cost_high": 0.20
        })
        result = parse_brain_response(response)
        assert result["success"] is True
        assert result["needs_clarification"] is True
        assert "How do you want" in result["clarification_question"]
        # Defensive: tasks must be cleared even though brain sent them
        assert result["plan"]["tasks"] == []
        assert result["plan"]["total_estimated_cost_low"] == 0
        assert result["plan"]["total_estimated_cost_high"] == 0

    def test_malformed_json_returns_error(self):
        result = parse_brain_response("{invalid json here")
        assert result["success"] is False
        assert "error" in result

    def test_no_json_returns_error(self):
        result = parse_brain_response("This is just plain text with no JSON at all.")
        assert result["success"] is False
        assert "error" in result

    def test_missing_required_fields(self):
        response = json.dumps({"some_random_field": "value"})
        result = parse_brain_response(response)
        assert result["success"] is False
        assert "missing" in result["error"].lower()

    def test_empty_string_returns_error(self):
        result = parse_brain_response("")
        assert result["success"] is False

    def test_valid_response_includes_cost_estimate(self):
        response = json.dumps({
            "project_summary": "Test app",
            "tasks": [
                {
                    "description": "Build it",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "estimated_tokens": 2000,
                    "estimated_cost": 0.03,
                    "dependencies": [],
                    "reasoning": "Good fit"
                }
            ]
        })
        result = parse_brain_response(response)
        assert result["success"] is True
        assert "cost_estimate" in result
        assert result["cost_estimate"]["total_low"] > 0


class TestExtractJson:
    """JSON extraction from various formats."""

    def test_pure_json(self):
        result = _extract_json('{"key": "value"}')
        assert result is not None
        assert json.loads(result)["key"] == "value"

    def test_json_code_block(self):
        result = _extract_json('```json\n{"key": "value"}\n```')
        assert result is not None

    def test_json_plain_code_block(self):
        result = _extract_json('```\n{"key": "value"}\n```')
        assert result is not None

    def test_no_json_returns_none(self):
        result = _extract_json("Just plain text here")
        assert result is None

    def test_nested_json(self):
        data = {"outer": {"inner": [1, 2, 3]}}
        result = _extract_json(json.dumps(data))
        assert result is not None
        parsed = json.loads(result)
        assert parsed["outer"]["inner"] == [1, 2, 3]


class TestGenerateTaskPrompt:
    """Sub-agent task prompt generation."""

    def test_returns_prompt_and_instructions(self):
        result = generate_task_prompt(
            task_description="Create a Python class for Expense",
            task_type="code_generation",
            agent_id="claude-sonnet-4-5",
        )
        assert "prompt" in result
        assert "instructions" in result
        assert "agent_info" in result
        assert len(result["prompt"]) > 50

    def test_prompt_includes_task_description(self):
        result = generate_task_prompt(
            task_description="Write unit tests for the parser",
            task_type="testing",
            agent_id="claude-sonnet-4-5",
        )
        assert "unit tests" in result["prompt"]

    def test_prompt_includes_role_rules(self):
        result = generate_task_prompt(
            task_description="Fix the database connection bug",
            task_type="debugging",
            agent_id="gpt-5-2",
        )
        assert "RULES" in result["prompt"]

    def test_includes_task_context(self):
        result = generate_task_prompt(
            task_description="Add tests",
            task_type="testing",
            agent_id="claude-sonnet-4-5",
            task_context="Previous task created: expense.py with Expense class",
        )
        assert "expense.py" in result["prompt"]
