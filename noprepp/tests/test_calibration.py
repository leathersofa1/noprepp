"""
NOPREPP — Calibration Tests

Tests: skill level computation, edge cases, composite scoring.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.calibration import (
    get_calibration_questions, compute_skill_level
)


class TestCalibrationQuestions:
    """Question set is valid."""

    def test_returns_3_questions(self):
        questions = get_calibration_questions()
        assert len(questions) == 3

    def test_each_has_required_fields(self):
        questions = get_calibration_questions()
        for q in questions:
            assert "id" in q
            assert "dimension" in q
            assert "question" in q
            assert "options" in q
            assert len(q["options"]) == 3

    def test_each_option_has_value(self):
        questions = get_calibration_questions()
        valid_values = {"beginner", "intermediate", "advanced"}
        for q in questions:
            for opt in q["options"]:
                assert opt["value"] in valid_values


class TestComputeSkillLevel:
    """Composite skill scoring."""

    def test_all_beginner(self):
        answers = [
            {"question_id": 1, "answer": "beginner"},
            {"question_id": 2, "answer": "beginner"},
            {"question_id": 3, "answer": "beginner"},
        ]
        result = compute_skill_level(answers)
        assert result["skill_level"] == "beginner"

    def test_all_advanced(self):
        answers = [
            {"question_id": 1, "answer": "advanced"},
            {"question_id": 2, "answer": "advanced"},
            {"question_id": 3, "answer": "advanced"},
        ]
        result = compute_skill_level(answers)
        assert result["skill_level"] == "advanced"

    def test_majority_intermediate(self):
        answers = [
            {"question_id": 1, "answer": "beginner"},
            {"question_id": 2, "answer": "intermediate"},
            {"question_id": 3, "answer": "intermediate"},
        ]
        result = compute_skill_level(answers)
        assert result["skill_level"] == "intermediate"

    def test_all_different_defaults_to_intermediate(self):
        """One of each level — ties default down to intermediate."""
        answers = [
            {"question_id": 1, "answer": "beginner"},
            {"question_id": 2, "answer": "intermediate"},
            {"question_id": 3, "answer": "advanced"},
        ]
        result = compute_skill_level(answers)
        assert result["skill_level"] == "intermediate"

    def test_returns_dimensions(self):
        answers = [
            {"question_id": 1, "answer": "advanced"},
            {"question_id": 2, "answer": "beginner"},
            {"question_id": 3, "answer": "intermediate"},
        ]
        result = compute_skill_level(answers)
        assert "skill_dimensions" in result
        assert result["skill_dimensions"]["code_literacy"] == "advanced"
        assert result["skill_dimensions"]["ai_interaction"] == "beginner"
        assert result["skill_dimensions"]["project_experience"] == "intermediate"

    def test_empty_answers_defaults_beginner(self):
        result = compute_skill_level([])
        assert result["skill_level"] == "beginner"

    def test_partial_answers_fills_defaults(self):
        answers = [{"question_id": 1, "answer": "advanced"}]
        result = compute_skill_level(answers)
        # Only 1 advanced, 2 default to beginner → majority beginner
        assert result["skill_level"] == "beginner"
