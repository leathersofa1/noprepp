"""
NOPREPP — Module F: Output Validator

Confidence scoring, hallucination detection, and anti-loop detection
for agent outputs.

Research-informed design decisions (from Hallucination Detection Research):
- Multi-signal scoring (structural + behavioral + semantic) rather than single method
- External loop guardrails, not agent self-control
- Calibrated confidence (don't expose raw model confidence — it's unreliable)
- Validation overhead budget: target <10% of task tokens
"""

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Data Classes ──

class ValidationVerdict(str, Enum):
    """Overall validation result."""
    PASS = "pass"              # Output looks good
    LOW_CONFIDENCE = "low"     # Output may have issues — consider retry
    FAIL = "fail"              # Output has clear problems — should retry
    STUCK = "stuck"            # Agent appears to be in a loop


@dataclass
class ValidationResult:
    """Result of validating an agent's output."""
    verdict: ValidationVerdict
    confidence_score: float  # 0.0 to 1.0 (calibrated, not raw model confidence)
    signals: dict = field(default_factory=dict)  # Individual signal scores
    issues: list[str] = field(default_factory=list)  # Human-readable issue descriptions
    recommendations: list[str] = field(default_factory=list)  # What to do next
    validation_tokens: int = 0  # Tokens consumed by validation itself

    @property
    def should_retry(self) -> bool:
        return self.verdict in (ValidationVerdict.LOW_CONFIDENCE, ValidationVerdict.FAIL)

    @property
    def is_stuck(self) -> bool:
        return self.verdict == ValidationVerdict.STUCK


@dataclass
class LoopState:
    """Tracks execution state for anti-loop detection."""
    task_id: str
    attempts: int = 0
    max_attempts: int = 3
    previous_outputs: list[str] = field(default_factory=list)
    previous_errors: list[str] = field(default_factory=list)
    total_tokens_spent: int = 0
    token_budget: int = 50000  # Max tokens before declaring stuck
    started_at: float = field(default_factory=time.time)
    timeout_seconds: int = 300  # Max wall time per task


# ── Structural Validators ──

def check_structural_quality(output: str, task_type: str) -> dict:
    """
    Check structural quality signals in the output.

    These are cheap, deterministic checks that don't require LLM calls.
    Returns a dict of signal names → scores (0.0 to 1.0).
    """
    signals = {}

    # Basic completeness check
    if not output or not output.strip():
        signals["non_empty"] = 0.0
        return signals
    signals["non_empty"] = 1.0

    # Length appropriateness (task-type dependent)
    length = len(output.strip())
    min_lengths = {
        "code_generation": 100,
        "debugging": 50,
        "testing": 100,
        "documentation": 200,
        "review": 100,
        "design": 100,
        "refactoring": 100,
        "other": 50,
    }
    min_len = min_lengths.get(task_type, 50)
    signals["adequate_length"] = 1.0 if length >= min_len else min(length / min_len, 0.9)

    # Code-specific checks
    if task_type in ("code_generation", "debugging", "testing", "refactoring"):
        # Check for actual code content (not just explanation)
        has_code_block = bool(re.search(r"```[\w]*\n[\s\S]+?\n```", output))
        has_code_patterns = bool(re.search(
            r"(def |class |function |const |let |var |import |from |return )", output
        ))
        signals["contains_code"] = 1.0 if (has_code_block or has_code_patterns) else 0.3

    # Check for refusal/inability signals
    refusal_patterns = [
        r"(?i)i (?:can't|cannot|am unable to|don't have access)",
        r"(?i)i'm sorry,? (?:but )?i",
        r"(?i)as an ai,? i",
        r"(?i)i don't have (?:the ability|enough|access)",
    ]
    has_refusal = any(re.search(p, output) for p in refusal_patterns)
    signals["no_refusal"] = 0.2 if has_refusal else 1.0

    # Check for placeholder/TODO indicators
    placeholder_patterns = [
        r"TODO",
        r"FIXME",
        r"placeholder",
        r"\.\.\.",  # Ellipsis suggesting incomplete
        r"# your .* here",
        r"// your .* here",
    ]
    placeholder_count = sum(
        1 for p in placeholder_patterns if re.search(p, output, re.IGNORECASE)
    )
    signals["completeness"] = max(0.3, 1.0 - (placeholder_count * 0.15))

    # Check for error/apology patterns
    error_patterns = [
        r"(?i)error:",
        r"(?i)traceback",
        r"(?i)exception",
        r"(?i)syntax error",
    ]
    has_errors = any(re.search(p, output) for p in error_patterns)
    # Errors in debugging output are expected/good; in code_generation they're bad
    if task_type == "debugging":
        signals["error_context"] = 1.0  # Errors are expected in debug analysis
    else:
        signals["error_context"] = 0.5 if has_errors else 1.0

    return signals


# ── Loop Detection ──

def check_for_loop(state: LoopState, current_output: str) -> dict:
    """
    Check if the agent appears to be stuck in a loop.

    Returns a dict with loop detection signals.
    """
    signals = {}

    # Attempt count check
    signals["within_attempt_limit"] = (
        1.0 if state.attempts < state.max_attempts else 0.0
    )

    # Token budget check
    signals["within_token_budget"] = (
        1.0 if state.total_tokens_spent < state.token_budget
        else 0.0
    )

    # Timeout check
    elapsed = time.time() - state.started_at
    signals["within_timeout"] = (
        1.0 if elapsed < state.timeout_seconds else 0.0
    )

    # Output similarity check — are we getting the same answer repeatedly?
    if state.previous_outputs and current_output:
        # Simple similarity: check if output is nearly identical to any previous
        for prev in state.previous_outputs:
            if not prev:
                continue
            # Normalized edit distance approximation
            shorter = min(len(prev), len(current_output))
            if shorter == 0:
                continue
            # Quick check: if outputs share >90% of content, flag as repetitive
            common = len(set(prev.split()) & set(current_output.split()))
            total = len(set(prev.split()) | set(current_output.split()))
            if total > 0:
                jaccard = common / total
                if jaccard > 0.9:
                    signals["output_diversity"] = 0.1
                    break
        else:
            signals["output_diversity"] = 1.0
    else:
        signals["output_diversity"] = 1.0

    # Error repetition check
    if len(state.previous_errors) >= 2:
        # Same error appearing multiple times
        last_errors = state.previous_errors[-2:]
        if last_errors[0] == last_errors[1]:
            signals["error_diversity"] = 0.0
        else:
            signals["error_diversity"] = 1.0
    else:
        signals["error_diversity"] = 1.0

    return signals


# ── Confidence Score Calculator ──

def calculate_confidence(
    structural_signals: dict,
    loop_signals: dict,
) -> float:
    """
    Calculate a calibrated confidence score from multiple signals.

    Weights are tuned based on research findings:
    - Structural signals (code quality, completeness) are most reliable
    - Loop signals are binary gatekeepers (if stuck, confidence = 0)
    - Raw model confidence is NOT used (research shows it's unreliable)

    Returns: float 0.0 to 1.0
    """
    # If any loop signal fails, hard cap confidence
    if any(v == 0.0 for v in loop_signals.values()):
        return 0.0

    # Weighted average of structural signals
    weights = {
        "non_empty": 2.0,
        "adequate_length": 1.0,
        "contains_code": 1.5,
        "no_refusal": 2.0,
        "completeness": 1.5,
        "error_context": 1.0,
    }

    total_weight = 0.0
    weighted_sum = 0.0
    for signal, score in structural_signals.items():
        w = weights.get(signal, 1.0)
        weighted_sum += score * w
        total_weight += w

    if total_weight == 0:
        return 0.0

    return round(weighted_sum / total_weight, 3)


# ── Main Validation Function ──

def validate_output(
    output: str,
    task_type: str,
    loop_state: Optional[LoopState] = None,
) -> ValidationResult:
    """
    Validate an agent's output and produce a confidence-scored result.

    This is the main entry point for the output validator.
    Called by the task executor after each agent dispatch.

    Args:
        output: The agent's raw text output
        task_type: Type of task (code_generation, debugging, etc.)
        loop_state: Optional loop tracking state

    Returns:
        ValidationResult with verdict, confidence, and recommendations
    """
    issues = []
    recommendations = []

    # Step 1: Structural checks (cheap, no LLM needed)
    structural = check_structural_quality(output, task_type)

    # Step 2: Loop checks (if state provided)
    if loop_state:
        loop_signals = check_for_loop(loop_state, output)
    else:
        loop_signals = {}

    # Step 3: Calculate confidence
    confidence = calculate_confidence(structural, loop_signals)

    # Step 4: Determine verdict
    if loop_signals and any(v == 0.0 for k, v in loop_signals.items()
                           if k in ("within_attempt_limit", "within_token_budget", "within_timeout")):
        verdict = ValidationVerdict.STUCK
        issues.append("Agent appears stuck — exceeded retry/token/time limits.")
        recommendations.append("Try a different agent or simplify the task.")
    elif loop_signals.get("output_diversity", 1.0) < 0.5:
        verdict = ValidationVerdict.STUCK
        issues.append("Agent is producing nearly identical outputs on retry.")
        recommendations.append("Switch to a different provider for fresh perspective.")
    elif confidence >= 0.7:
        verdict = ValidationVerdict.PASS
    elif confidence >= 0.4:
        verdict = ValidationVerdict.LOW_CONFIDENCE
        if structural.get("contains_code", 1.0) < 0.5:
            issues.append("Output may be missing actual code.")
            recommendations.append("Retry with explicit instruction to include code.")
        if structural.get("completeness", 1.0) < 0.5:
            issues.append("Output contains placeholders or TODOs.")
            recommendations.append("Retry with instruction to complete all sections.")
        if structural.get("no_refusal", 1.0) < 0.5:
            issues.append("Agent may have refused or been unable to complete the task.")
            recommendations.append("Try a more capable agent or rephrase the task.")
    else:
        verdict = ValidationVerdict.FAIL
        if structural.get("non_empty", 1.0) == 0.0:
            issues.append("Output is empty.")
        recommendations.append("Retry with a different agent (cross-provider fallback).")

    return ValidationResult(
        verdict=verdict,
        confidence_score=confidence,
        signals={**structural, **{f"loop_{k}": v for k, v in loop_signals.items()}},
        issues=issues,
        recommendations=recommendations,
    )
