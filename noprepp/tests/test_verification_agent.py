"""
NOPREPP — Verification Agent Tests

Unit tests for the post-task verification module.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.backend.modules.api_adapter import AdapterResponse
from src.backend.modules.verification_agent import (
    VerificationResult,
    VerificationVerdict,
    annotate_flagged_output,
    parse_verification_response,
    select_verification_agent,
    should_verify_task,
    verify_task_output,
)


def make_adapter_response(content, success=True, input_tokens=120, output_tokens=60):
    return AdapterResponse(
        success=success,
        content=content if success else "",
        error="" if success else "verification unavailable",
        provider="anthropic",
        model_id="claude-haiku-4-5-20251001",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        latency_ms=120,
    )


class TestVerificationRouting:
    def test_explicit_execution_brain_is_used(self):
        agent = select_verification_agent(
            execution_brain_id="gpt-5.4",
            registry=[{"agent_id": "gpt-5.4", "provider": "openai"}],
        )
        assert agent["agent_id"] == "gpt-5.4"

    def test_default_prefers_haiku(self):
        registry = [
            {"agent_id": "claude-haiku-4-5", "provider": "anthropic"},
            {"agent_id": "gpt-5.4", "provider": "openai"},
        ]
        agent = select_verification_agent(registry=registry)
        assert agent["agent_id"] == "claude-haiku-4-5"

    def test_budget_mode_skips_without_explicit_execution_brain(self):
        assert should_verify_task(weight_vector="budget", execution_brain_id=None) is False

    def test_budget_mode_does_not_skip_when_explicit_execution_brain_present(self):
        assert should_verify_task(weight_vector="budget", execution_brain_id="claude-haiku-4-5") is True


class TestVerificationParsing:
    def test_parse_valid_json_pass(self):
        result = parse_verification_response(
            '{"verdict": "PASS", "summary": "Looks good", "issues": []}'
        )
        assert result.verdict == VerificationVerdict.PASS
        assert result.summary == "Looks good"

    def test_parse_invalid_payload_degrades_to_flag(self):
        result = parse_verification_response("not json at all")
        assert result.verdict == VerificationVerdict.FLAG
        assert result.issues

    def test_annotate_flagged_output(self):
        flagged = VerificationResult(
            verdict=VerificationVerdict.FLAG,
            summary="Needs review",
            issues=["Potentially incomplete"],
            verification_agent_id="claude-haiku-4-5",
        )
        annotated = annotate_flagged_output("original output", flagged)
        assert "[VERIFICATION FLAG]" in annotated
        assert "Potentially incomplete" in annotated


class TestVerifyTaskOutput:
    @patch("src.backend.modules.verification_agent.get_key_for_dispatch")
    @patch("src.backend.modules.verification_agent.get_adapter_for_agent")
    def test_verify_task_output_dispatches_and_returns_result(self, mock_adapter_factory, mock_key):
        mock_key.return_value = "test-key"
        adapter = MagicMock()
        adapter.dispatch.return_value = make_adapter_response(
            '{"verdict": "PASS", "summary": "Verified", "issues": []}'
        )
        mock_adapter_factory.return_value = adapter

        result = verify_task_output(
            task_description="Write a hello world function",
            task_type="code_generation",
            output="def hello(): print('hello')",
            user_id="user-1",
            execution_brain_id="claude-haiku-4-5",
            registry=[
                {
                    "agent_id": "claude-haiku-4-5",
                    "provider": "anthropic",
                    "model_id": "claude-haiku-4-5-20251001",
                    "pricing": {"input_per_million": 0.8, "output_per_million": 4.0},
                }
            ],
        )

        assert result.verdict == VerificationVerdict.PASS
        assert result.verification_agent_id == "claude-haiku-4-5"
        assert result.cost_usd > 0

    def test_verify_task_output_returns_none_when_verification_skipped(self):
        result = verify_task_output(
            task_description="Write a hello world function",
            task_type="code_generation",
            output="def hello(): print('hello')",
            user_id="user-1",
            weight_vector="budget",
            execution_brain_id=None,
            registry=[],
        )
        assert result is None
