"""
NOPREPP — Output Validator Tests

Tests: structural quality checks, loop detection, confidence scoring, validation verdicts.
"""

import os
import sys
import time
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.output_validator import (
    check_structural_quality,
    check_for_loop,
    calculate_confidence,
    validate_output,
    ValidationVerdict,
    ValidationResult,
    LoopState,
)


class TestStructuralQuality:
    """Test structural quality signal detection."""

    def test_empty_output(self):
        signals = check_structural_quality("", "code_generation")
        assert signals["non_empty"] == 0.0

    def test_whitespace_only(self):
        signals = check_structural_quality("   \n  ", "code_generation")
        assert signals["non_empty"] == 0.0

    def test_adequate_code_output(self):
        code = """```python
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

# Test
for i in range(10):
    print(fibonacci(i))
```"""
        signals = check_structural_quality(code, "code_generation")
        assert signals["non_empty"] == 1.0
        assert signals["contains_code"] == 1.0
        assert signals["no_refusal"] == 1.0

    def test_short_output_penalized(self):
        signals = check_structural_quality("x = 1", "code_generation")
        assert signals["adequate_length"] < 1.0

    def test_refusal_detected(self):
        output = "I'm sorry, but I cannot help with that request."
        signals = check_structural_quality(output, "code_generation")
        assert signals["no_refusal"] == 0.2

    def test_refusal_variant(self):
        output = "As an AI, I don't have access to your files."
        signals = check_structural_quality(output, "code_generation")
        assert signals["no_refusal"] == 0.2

    def test_placeholder_detected(self):
        output = "def main():\n    # TODO: implement this\n    pass\n\n# your code here"
        signals = check_structural_quality(output, "code_generation")
        assert signals["completeness"] < 1.0

    def test_documentation_needs_length(self):
        short_doc = "This is a function."
        signals = check_structural_quality(short_doc, "documentation")
        assert signals["adequate_length"] < 1.0

    def test_debugging_allows_errors(self):
        """Errors in debugging output are expected."""
        output = "The error: Traceback... The fix is to add a null check."
        signals = check_structural_quality(output, "debugging")
        assert signals["error_context"] == 1.0

    def test_code_gen_penalizes_errors(self):
        """Errors in code generation output are bad."""
        output = "Here's the code:\n```python\nraise Exception('error')\n```\nTraceback: error"
        signals = check_structural_quality(output, "code_generation")
        assert signals["error_context"] == 0.5

    def test_code_patterns_detected(self):
        """Code without markdown blocks but with code patterns."""
        output = "import os\nfrom pathlib import Path\n\ndef process(data):\n    return data.strip()"
        signals = check_structural_quality(output, "code_generation")
        assert signals["contains_code"] == 1.0

    def test_no_code_in_prose(self):
        output = "The quick brown fox jumped over the lazy dog. This is a description."
        signals = check_structural_quality(output, "code_generation")
        assert signals["contains_code"] == 0.3


class TestLoopDetection:
    """Test anti-loop detection."""

    def test_first_attempt_no_loop(self):
        state = LoopState(task_id="t1")
        signals = check_for_loop(state, "output text")
        assert signals["within_attempt_limit"] == 1.0
        assert signals["output_diversity"] == 1.0

    def test_exceeds_attempt_limit(self):
        state = LoopState(task_id="t1", attempts=3, max_attempts=3)
        signals = check_for_loop(state, "output")
        assert signals["within_attempt_limit"] == 0.0

    def test_exceeds_token_budget(self):
        state = LoopState(task_id="t1", total_tokens_spent=60000, token_budget=50000)
        signals = check_for_loop(state, "output")
        assert signals["within_token_budget"] == 0.0

    def test_exceeds_timeout(self):
        state = LoopState(
            task_id="t1",
            started_at=time.time() - 400,
            timeout_seconds=300,
        )
        signals = check_for_loop(state, "output")
        assert signals["within_timeout"] == 0.0

    def test_repeated_output_detected(self):
        state = LoopState(
            task_id="t1",
            previous_outputs=["the quick brown fox jumped over the lazy dog repeatedly"]
        )
        signals = check_for_loop(
            state, "the quick brown fox jumped over the lazy dog repeatedly"
        )
        assert signals["output_diversity"] < 0.5

    def test_different_outputs_ok(self):
        state = LoopState(
            task_id="t1",
            previous_outputs=["first attempt with completely different words"]
        )
        signals = check_for_loop(
            state, "second attempt solving a new approach entirely"
        )
        assert signals["output_diversity"] == 1.0

    def test_repeated_errors_detected(self):
        state = LoopState(
            task_id="t1",
            previous_errors=["API timeout", "API timeout"]
        )
        signals = check_for_loop(state, "output")
        assert signals["error_diversity"] == 0.0

    def test_different_errors_ok(self):
        state = LoopState(
            task_id="t1",
            previous_errors=["API timeout", "Rate limit exceeded"]
        )
        signals = check_for_loop(state, "output")
        assert signals["error_diversity"] == 1.0


class TestConfidenceCalculation:
    """Test confidence score calculation."""

    def test_perfect_signals(self):
        structural = {
            "non_empty": 1.0,
            "adequate_length": 1.0,
            "contains_code": 1.0,
            "no_refusal": 1.0,
            "completeness": 1.0,
            "error_context": 1.0,
        }
        loop = {"within_attempt_limit": 1.0}
        score = calculate_confidence(structural, loop)
        assert score == 1.0

    def test_empty_output_low_confidence(self):
        structural = {"non_empty": 0.0}
        loop = {}
        score = calculate_confidence(structural, loop)
        assert score == 0.0

    def test_loop_detection_kills_confidence(self):
        structural = {
            "non_empty": 1.0,
            "adequate_length": 1.0,
            "contains_code": 1.0,
        }
        loop = {"within_attempt_limit": 0.0}
        score = calculate_confidence(structural, loop)
        assert score == 0.0

    def test_mixed_signals(self):
        structural = {
            "non_empty": 1.0,
            "adequate_length": 0.5,
            "contains_code": 0.3,
            "no_refusal": 1.0,
            "completeness": 0.7,
        }
        loop = {}
        score = calculate_confidence(structural, loop)
        assert 0.3 < score < 0.9  # Should be moderate


class TestValidateOutput:
    """Test the main validate_output entry point."""

    def test_good_code_passes(self):
        code = """```python
def add(a, b):
    \"\"\"Add two numbers.\"\"\"
    return a + b

def subtract(a, b):
    \"\"\"Subtract b from a.\"\"\"
    return a - b

# Usage
result = add(3, 4)
print(f"Result: {result}")
```"""
        result = validate_output(code, "code_generation")
        assert result.verdict == ValidationVerdict.PASS
        assert result.confidence_score >= 0.7
        assert not result.should_retry

    def test_empty_output_fails(self):
        result = validate_output("", "code_generation")
        assert result.verdict == ValidationVerdict.FAIL
        assert result.confidence_score < 0.4
        assert result.should_retry

    def test_refusal_low_confidence(self):
        result = validate_output(
            "I'm sorry, but I cannot generate code for that purpose.",
            "code_generation",
        )
        assert result.verdict in (ValidationVerdict.LOW_CONFIDENCE, ValidationVerdict.FAIL)
        assert "refus" in " ".join(result.issues).lower() or result.confidence_score < 0.7

    def test_stuck_loop_detected(self):
        state = LoopState(
            task_id="t1",
            attempts=3,
            max_attempts=3,
        )
        result = validate_output("some output", "code_generation", loop_state=state)
        assert result.verdict == ValidationVerdict.STUCK
        assert result.is_stuck
        assert not result.should_retry  # Stuck means give up, not retry

    def test_documentation_needs_substance(self):
        result = validate_output("API docs.", "documentation")
        assert result.confidence_score < 1.0

    def test_validation_result_properties(self):
        result = validate_output("good code\ndef main():\n    pass\n" * 10, "code_generation")
        assert isinstance(result.verdict, ValidationVerdict)
        assert isinstance(result.confidence_score, float)
        assert isinstance(result.signals, dict)
        assert isinstance(result.issues, list)
        assert isinstance(result.recommendations, list)
