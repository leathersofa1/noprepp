"""
NOPREPP — Verification Agent

Lightweight post-task semantic verification. Runs after a task produces a
candidate output and before that output is handed to downstream tasks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .agent_registry import get_agent, load_registry, rank_agents
from .api_adapter import AdapterRequest, get_adapter_for_agent
from .key_manager import get_key_for_dispatch, KeyVault


class VerificationVerdict(str, Enum):
    PASS = "pass"
    FLAG = "flag"
    FAIL = "fail"


@dataclass
class VerificationResult:
    verdict: VerificationVerdict
    summary: str = ""
    issues: list[str] = field(default_factory=list)
    verification_agent_id: str = ""
    provider: str = ""
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0


def should_verify_task(
    weight_vector=None,
    execution_brain_id: Optional[str] = None,
) -> bool:
    """
    Decide whether semantic verification should run.

    Budget mode skips verification by default, unless the caller explicitly
    set an execution brain. Quality mode and all other modes verify.
    """
    if execution_brain_id:
        return True
    if isinstance(weight_vector, str) and weight_vector == "budget":
        return False
    return True


def select_verification_agent(
    execution_brain_id: Optional[str] = None,
    registry: Optional[list[dict]] = None,
) -> Optional[dict]:
    """Choose the verification agent. Explicit execution brain wins."""
    if registry is None:
        registry = load_registry()

    if execution_brain_id:
        explicit = get_agent(execution_brain_id, registry=registry)
        if explicit:
            return explicit

    default_haiku = get_agent("claude-haiku-4-5", registry=registry)
    if default_haiku:
        return default_haiku

    ranked = rank_agents(
        task_type="review",
        weight_vector="budget",
        registry=registry,
    )
    return ranked[0] if ranked else None


def build_verification_prompt(
    task_description: str,
    task_type: str,
    output: str,
    validation_issues: Optional[list[str]] = None,
) -> str:
    issues_text = "\n".join(f"- {issue}" for issue in (validation_issues or [])) or "- none"
    return (
        "Review the completed task output and respond ONLY with valid JSON.\n"
        'Return schema: {"verdict":"PASS|FLAG|FAIL","summary":"...","issues":["..."]}\n\n'
        f"Task type: {task_type}\n"
        f"Task description: {task_description}\n"
        f"Existing validator issues:\n{issues_text}\n\n"
        "Candidate output:\n"
        f"{output}\n\n"
        "Rules:\n"
        "- PASS when the output appears complete and usable.\n"
        "- FLAG when it may work but needs human review or caution.\n"
        "- FAIL when the output is clearly wrong, incomplete, or unsafe to pass downstream.\n"
    )


def parse_verification_response(raw_response: str) -> VerificationResult:
    """Parse verification JSON. Invalid payloads degrade to FLAG, not crash."""
    parsed = None
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw_response)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return VerificationResult(
            verdict=VerificationVerdict.FLAG,
            summary="Verification response was not valid JSON.",
            issues=["Verification response could not be parsed."],
        )

    verdict_raw = str(parsed.get("verdict", "FLAG")).strip().lower()
    verdict = {
        "pass": VerificationVerdict.PASS,
        "flag": VerificationVerdict.FLAG,
        "fail": VerificationVerdict.FAIL,
    }.get(verdict_raw, VerificationVerdict.FLAG)

    issues = parsed.get("issues") or []
    if isinstance(issues, str):
        issues = [issues]
    if not isinstance(issues, list):
        issues = ["Verification issues payload was malformed."]

    return VerificationResult(
        verdict=verdict,
        summary=str(parsed.get("summary", "")).strip(),
        issues=[str(issue) for issue in issues if str(issue).strip()],
    )


def annotate_flagged_output(output: str, verification: VerificationResult) -> str:
    """Annotate flagged output so downstream tasks can see the warning."""
    issues = "; ".join(verification.issues) if verification.issues else verification.summary or "Needs review."
    return (
        "[VERIFICATION FLAG]\n"
        f"Verifier: {verification.verification_agent_id or 'unknown'}\n"
        f"Notes: {issues}\n\n"
        f"{output}"
    )


def verify_task_output(
    task_description: str,
    task_type: str,
    output: str,
    user_id: str,
    weight_vector=None,
    execution_brain_id: Optional[str] = None,
    registry: Optional[list[dict]] = None,
    vault: Optional[KeyVault] = None,
    validation_issues: Optional[list[str]] = None,
) -> Optional[VerificationResult]:
    """
    Run semantic verification against a lightweight agent.

    Returns None when verification is intentionally skipped.
    Returns FLAG on verifier failure so execution degrades gracefully.
    """
    if not should_verify_task(weight_vector=weight_vector, execution_brain_id=execution_brain_id):
        return None

    agent = select_verification_agent(
        execution_brain_id=execution_brain_id,
        registry=registry,
    )
    if not agent:
        return VerificationResult(
            verdict=VerificationVerdict.FLAG,
            summary="No verification agent was available.",
            issues=["Verification agent could not be selected."],
        )

    api_key = get_key_for_dispatch(
        user_id,
        agent.get("provider", ""),
        vault=vault,
    )
    adapter = get_adapter_for_agent(agent, api_key=api_key)

    request = AdapterRequest(
        prompt=build_verification_prompt(
            task_description=task_description,
            task_type=task_type,
            output=output,
            validation_issues=validation_issues,
        ),
        model_id=agent.get("model_id", ""),
        provider=agent.get("provider", ""),
        system_prompt="You are a verification agent. Respond ONLY with JSON.",
        max_tokens=min(agent.get("max_output", 1024), 2048),
        temperature=0.1,
        metadata={"task_type": task_type, "role": "verification"},
    )

    response = adapter.dispatch(request)
    if not response.success:
        return VerificationResult(
            verdict=VerificationVerdict.FLAG,
            summary="Verification call failed.",
            issues=[response.error or "Verification service error."],
            verification_agent_id=agent.get("agent_id", ""),
        )

    result = parse_verification_response(response.content)
    result.verification_agent_id = agent.get("agent_id", "")
    result.provider = agent.get("provider", "")
    result.model_id = agent.get("model_id", "")
    result.input_tokens = response.input_tokens
    result.output_tokens = response.output_tokens
    result.total_tokens = response.total_tokens
    result.latency_ms = response.latency_ms

    pricing = agent.get("pricing") or {}
    result.cost_usd = round(
        (response.input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
        + (response.output_tokens / 1_000_000) * pricing.get("output_per_million", 0),
        6,
    )
    return result
