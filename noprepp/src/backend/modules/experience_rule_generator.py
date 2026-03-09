"""
NOPREPP — Module M: Experience-Based Rule Generation

When task executions fail, this module analyzes the failure context
and proposes new rules to prevent similar failures. Approved rules
persist to the rules/ directory.

Session 19: React frontend + experience-based rule generation.

Pipeline:
1. Task execution fails (low confidence, stuck, or explicit error)
2. This module analyzes failure context (task, agent, output, validation)
3. Proposes rules categorized by failure type
4. User approves/rejects proposed rules
5. Approved rules written to rules/ directory via shared persistence

Reuses ProposedRule and approve_rules from rule_learner.py.
"""

import time
import logging
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field

from .rule_learner import ProposedRule, approve_rules, _is_duplicate, _rule_filename

logger = logging.getLogger(__name__)


# ── Failure Categories ──

FAILURE_CATEGORIES = (
    "low_confidence",     # Output scored below confidence threshold
    "validation_fail",    # Output failed validation checks
    "stuck_loop",         # Agent entered a retry loop
    "timeout",            # Task exceeded time budget
    "budget_exceeded",    # Task exceeded cost budget
    "agent_error",        # Agent returned an error
    "wrong_format",       # Output not in expected format
    "incomplete_output",  # Output missing required sections
)


@dataclass
class FailureContext:
    """Context about a task execution failure."""
    task_description: str
    task_type: str
    agent_id: str
    failure_category: str
    error_message: str = ""
    output_snippet: str = ""       # First N chars of problematic output
    confidence_score: float = 0.0
    validation_issues: list[str] = field(default_factory=list)
    attempt_count: int = 1
    tokens_used: int = 0
    project_description: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class ExperienceRuleReport:
    """Report from experience-based rule generation."""
    failure_context: dict
    proposed_rules: list[ProposedRule] = field(default_factory=list)
    total_proposed: int = 0
    generation_status: str = "pending"   # pending | completed | no_rules | error
    generation_duration_ms: int = 0


# ── Core Analysis ──

def analyze_failure(
    failure: FailureContext,
    existing_rules: Optional[list[str]] = None,
) -> ExperienceRuleReport:
    """
    Analyze a task failure and propose rules to prevent recurrence.

    Args:
        failure: Context about what went wrong
        existing_rules: Existing rule filenames to avoid duplicates

    Returns:
        ExperienceRuleReport with proposed rules
    """
    start_time = time.time()
    existing_rules = existing_rules or []

    proposed = []
    rule_counter = 0

    # Route to category-specific analyzers
    analyzers = {
        "low_confidence": _analyze_low_confidence,
        "validation_fail": _analyze_validation_fail,
        "stuck_loop": _analyze_stuck_loop,
        "timeout": _analyze_timeout,
        "budget_exceeded": _analyze_budget_exceeded,
        "agent_error": _analyze_agent_error,
        "wrong_format": _analyze_wrong_format,
        "incomplete_output": _analyze_incomplete_output,
    }

    analyzer = analyzers.get(failure.failure_category, _analyze_generic)
    category_rules = analyzer(failure)

    for rule in category_rules:
        rule_counter += 1
        rule.rule_id = f"exp_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # Always check for cross-cutting rules
    cross_rules = _extract_cross_cutting_rules(failure)
    for rule in cross_rules:
        rule_counter += 1
        rule.rule_id = f"exp_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # Sort by confidence
    proposed.sort(key=lambda r: r.confidence, reverse=True)

    duration_ms = int((time.time() - start_time) * 1000)

    status = "completed" if proposed else "no_rules"

    return ExperienceRuleReport(
        failure_context=failure_to_dict(failure),
        proposed_rules=proposed,
        total_proposed=len(proposed),
        generation_status=status,
        generation_duration_ms=duration_ms,
    )


def analyze_multiple_failures(
    failures: list[FailureContext],
    existing_rules: Optional[list[str]] = None,
) -> ExperienceRuleReport:
    """
    Analyze multiple failures to find patterns and propose rules.

    When multiple failures share characteristics, confidence is higher.
    """
    start_time = time.time()
    existing_rules = existing_rules or []

    # Analyze each failure individually
    all_proposed = []
    for failure in failures:
        report = analyze_failure(failure, existing_rules)
        all_proposed.extend(report.proposed_rules)

    # Detect patterns across failures
    pattern_rules = _detect_failure_patterns(failures)
    rule_counter = len(all_proposed)
    for rule in pattern_rules:
        rule_counter += 1
        rule.rule_id = f"exp_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            all_proposed.append(rule)

    # Deduplicate by title (keep highest confidence)
    deduped = _deduplicate_proposals(all_proposed)
    deduped.sort(key=lambda r: r.confidence, reverse=True)

    duration_ms = int((time.time() - start_time) * 1000)

    combined_context = {
        "failure_count": len(failures),
        "categories": list(set(f.failure_category for f in failures)),
        "agents_involved": list(set(f.agent_id for f in failures)),
        "task_types": list(set(f.task_type for f in failures)),
    }

    return ExperienceRuleReport(
        failure_context=combined_context,
        proposed_rules=deduped,
        total_proposed=len(deduped),
        generation_status="completed" if deduped else "no_rules",
        generation_duration_ms=duration_ms,
    )


# ── Category-Specific Analyzers ──

def _analyze_low_confidence(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for low-confidence outputs."""
    rules = []
    task_type = failure.task_type
    agent = failure.agent_id
    score = failure.confidence_score

    # Rule: Specify expected output structure for this task type
    rules.append(ProposedRule(
        rule_id="",
        category="guardrail",
        title=f"Require structured output for {task_type} tasks",
        description=(
            f"Agent {agent} produced a low-confidence output (score: {score:.2f}) "
            f"for a {task_type} task. Adding explicit output format requirements "
            f"may improve result quality."
        ),
        source=f"Experience: low-confidence {task_type} output from {agent}",
        confidence=min(0.5 + (1.0 - score) * 0.3, 0.8),
        tags=["output_quality", task_type, "experience"],
        rule_text=(
            f"## Guardrail: Structured Output for {task_type.replace('_', ' ').title()}\n\n"
            f"When assigning {task_type} tasks, always specify the expected output format:\n"
            f"- Include section headers the output must contain\n"
            f"- Specify any required code patterns or conventions\n"
            f"- Define what constitutes a complete vs incomplete response\n\n"
            f"**Trigger:** Low-confidence output (score {score:.2f}) from {agent}\n"
        ),
    ))

    # If score is very low, suggest agent avoidance for this task type
    if score < 0.3:
        rules.append(ProposedRule(
            rule_id="",
            category="convention",
            title=f"Avoid {agent} for {task_type} tasks",
            description=(
                f"Agent {agent} consistently produced very low confidence ({score:.2f}) "
                f"for {task_type} tasks. Consider deprioritizing this agent for similar tasks."
            ),
            source=f"Experience: repeated low-confidence from {agent}",
            confidence=0.6,
            tags=["agent_selection", task_type, agent, "experience"],
            rule_text=(
                f"## Convention: Agent Preference for {task_type.replace('_', ' ').title()}\n\n"
                f"Deprioritize **{agent}** for {task_type} tasks.\n\n"
                f"**Reason:** Produced very low-confidence output (score: {score:.2f}).\n"
                f"Consider alternative agents with stronger {task_type} capabilities.\n"
            ),
        ))

    return rules


def _analyze_validation_fail(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for outputs that failed validation."""
    rules = []
    issues = failure.validation_issues

    if not issues:
        issues = [failure.error_message or "Validation failed (no details)"]

    # Group issues by type
    has_format_issue = any("format" in i.lower() or "structure" in i.lower() for i in issues)
    has_content_issue = any("content" in i.lower() or "missing" in i.lower() for i in issues)
    has_quality_issue = any("quality" in i.lower() or "incomplete" in i.lower() for i in issues)

    if has_format_issue:
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title=f"Enforce output format for {failure.task_type}",
            description=(
                f"Output from {failure.agent_id} failed format validation. "
                f"Issues: {'; '.join(issues[:3])}"
            ),
            source=f"Experience: validation failure on {failure.task_type}",
            confidence=0.7,
            tags=["validation", "format", failure.task_type, "experience"],
            rule_text=(
                f"## Guardrail: Output Format for {failure.task_type.replace('_', ' ').title()}\n\n"
                f"Enforce strict output format requirements for {failure.task_type} tasks:\n"
                f"- Validate structure before accepting output\n"
                f"- Reject outputs missing required sections\n"
                f"- Include format examples in the task prompt\n\n"
                f"**Trigger:** Validation failure — {'; '.join(issues[:3])}\n"
            ),
        ))

    if has_content_issue or has_quality_issue:
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title=f"Content completeness check for {failure.task_type}",
            description=(
                f"Output was incomplete or had quality issues. "
                f"Issues: {'; '.join(issues[:3])}"
            ),
            source=f"Experience: content issues in {failure.task_type} output",
            confidence=0.65,
            tags=["validation", "content", failure.task_type, "experience"],
            rule_text=(
                f"## Guardrail: Content Completeness for {failure.task_type.replace('_', ' ').title()}\n\n"
                f"Before accepting {failure.task_type} outputs, verify:\n"
                f"- All requested deliverables are present\n"
                f"- Code includes error handling and edge cases\n"
                f"- Documentation covers usage and limitations\n\n"
                f"**Trigger:** Content validation issues\n"
            ),
        ))

    return rules


def _analyze_stuck_loop(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for agent loop situations."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="guardrail",
        title=f"Loop prevention for {failure.task_type} tasks",
        description=(
            f"Agent {failure.agent_id} entered a retry loop after "
            f"{failure.attempt_count} attempts on a {failure.task_type} task. "
            f"Used {failure.tokens_used} tokens without producing acceptable output."
        ),
        source=f"Experience: stuck loop on {failure.task_type}",
        confidence=0.8,
        tags=["loop_prevention", failure.task_type, "experience"],
        rule_text=(
            f"## Guardrail: Loop Prevention for {failure.task_type.replace('_', ' ').title()}\n\n"
            f"If a {failure.task_type} task fails twice with the same agent:\n"
            f"1. Switch to a different agent on the third attempt\n"
            f"2. Simplify the task description (break into smaller subtasks)\n"
            f"3. If the third attempt also fails, escalate to user for guidance\n\n"
            f"**Trigger:** {failure.agent_id} looped {failure.attempt_count} times "
            f"({failure.tokens_used} tokens)\n"
        ),
    ))

    # If many tokens were burned, add a token budget rule
    if failure.tokens_used > 20000:
        rules.append(ProposedRule(
            rule_id="",
            category="convention",
            title=f"Token budget for {failure.task_type} retries",
            description=(
                f"Loop consumed {failure.tokens_used} tokens. "
                f"Set a per-task token ceiling to prevent runaway costs."
            ),
            source=f"Experience: high token usage in retry loop",
            confidence=0.7,
            tags=["cost", "loop_prevention", "experience"],
            rule_text=(
                f"## Convention: Token Budget per Task\n\n"
                f"Set a token ceiling of 20,000 tokens per individual task retry cycle.\n"
                f"If the ceiling is reached without acceptable output, stop retrying "
                f"and either switch agents or break the task down.\n\n"
                f"**Trigger:** Retry loop consumed {failure.tokens_used} tokens\n"
            ),
        ))

    return rules


def _analyze_timeout(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for timeout failures."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="convention",
        title=f"Task scope limit for {failure.task_type}",
        description=(
            f"A {failure.task_type} task timed out with agent {failure.agent_id}. "
            f"Consider breaking large {failure.task_type} tasks into smaller pieces."
        ),
        source=f"Experience: timeout on {failure.task_type}",
        confidence=0.7,
        tags=["timeout", "task_scope", failure.task_type, "experience"],
        rule_text=(
            f"## Convention: Scope Limit for {failure.task_type.replace('_', ' ').title()}\n\n"
            f"Break {failure.task_type} tasks into chunks that complete within "
            f"the timeout window:\n"
            f"- Code generation: max 200 lines per task\n"
            f"- Testing: max 10 test cases per task\n"
            f"- Documentation: max 1 section per task\n\n"
            f"**Trigger:** Task timed out with {failure.agent_id}\n"
        ),
    ))

    return rules


def _analyze_budget_exceeded(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for budget overrun failures."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="guardrail",
        title="Pre-execution cost gate",
        description=(
            f"Task exceeded budget ({failure.tokens_used} tokens used). "
            f"Add a cost gate that blocks execution when estimated cost "
            f"exceeds remaining budget."
        ),
        source=f"Experience: budget exceeded on {failure.task_type}",
        confidence=0.8,
        tags=["budget", "cost", "guardrail", "experience"],
        rule_text=(
            "## Guardrail: Pre-Execution Cost Gate\n\n"
            "Before executing any task, check:\n"
            "1. Estimated cost does not exceed 50% of remaining budget\n"
            "2. If it does, require explicit user approval\n"
            "3. Log the cost estimate vs actual after completion\n\n"
            f"**Trigger:** Task exceeded budget ({failure.tokens_used} tokens)\n"
        ),
    ))

    return rules


def _analyze_agent_error(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for agent errors."""
    rules = []
    error_msg = failure.error_message.lower()

    # Rate limit errors
    if "rate" in error_msg or "limit" in error_msg or "429" in error_msg:
        rules.append(ProposedRule(
            rule_id="",
            category="convention",
            title=f"Rate limit handling for {failure.agent_id}",
            description=(
                f"Agent {failure.agent_id} returned a rate limit error. "
                f"Add backoff and fallback logic."
            ),
            source=f"Experience: rate limit from {failure.agent_id}",
            confidence=0.85,
            tags=["rate_limit", failure.agent_id, "experience"],
            rule_text=(
                f"## Convention: Rate Limit Handling for {failure.agent_id}\n\n"
                f"When {failure.agent_id} returns a rate limit error:\n"
                f"1. Wait 30 seconds before retrying\n"
                f"2. If retry fails, fall back to the next-ranked agent\n"
                f"3. Log the rate limit event for capacity planning\n"
            ),
        ))

    # Auth errors
    elif "auth" in error_msg or "key" in error_msg or "401" in error_msg or "403" in error_msg:
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title=f"API key validation for {failure.agent_id}",
            description=(
                f"Agent {failure.agent_id} returned an authentication error. "
                f"Validate API keys before attempting task execution."
            ),
            source=f"Experience: auth error from {failure.agent_id}",
            confidence=0.9,
            tags=["auth", failure.agent_id, "experience"],
            rule_text=(
                f"## Guardrail: API Key Validation\n\n"
                f"Before dispatching to {failure.agent_id}:\n"
                f"1. Verify the API key is present and non-empty\n"
                f"2. Test with a minimal health check call\n"
                f"3. If validation fails, skip this agent and use fallback\n"
            ),
        ))

    # Generic agent error
    else:
        rules.append(ProposedRule(
            rule_id="",
            category="convention",
            title=f"Error recovery for {failure.agent_id}",
            description=(
                f"Agent {failure.agent_id} returned an error: "
                f"{failure.error_message[:100]}. Add fallback handling."
            ),
            source=f"Experience: agent error from {failure.agent_id}",
            confidence=0.6,
            tags=["error_handling", failure.agent_id, "experience"],
            rule_text=(
                f"## Convention: Error Recovery for {failure.agent_id}\n\n"
                f"When {failure.agent_id} returns an error:\n"
                f"1. Log the error with full context\n"
                f"2. Retry once with simplified prompt\n"
                f"3. Fall back to next-ranked agent if retry fails\n\n"
                f"**Original error:** {failure.error_message[:200]}\n"
            ),
        ))

    return rules


def _analyze_wrong_format(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for wrong-format outputs."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="guardrail",
        title=f"Output format specification for {failure.task_type}",
        description=(
            f"Agent {failure.agent_id} returned output in wrong format "
            f"for {failure.task_type} task. Include explicit format "
            f"instructions in the prompt."
        ),
        source=f"Experience: wrong format from {failure.agent_id}",
        confidence=0.75,
        tags=["format", failure.task_type, "experience"],
        rule_text=(
            f"## Guardrail: Format Specification for {failure.task_type.replace('_', ' ').title()}\n\n"
            f"Always include explicit format instructions in {failure.task_type} prompts:\n"
            f"- Specify JSON schema if structured output is expected\n"
            f"- Include an example of the expected output format\n"
            f"- State which sections are mandatory vs optional\n\n"
            f"**Trigger:** {failure.agent_id} returned wrong format\n"
        ),
    ))

    return rules


def _analyze_incomplete_output(failure: FailureContext) -> list[ProposedRule]:
    """Propose rules for incomplete outputs."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="convention",
        title=f"Completeness checklist for {failure.task_type}",
        description=(
            f"Output from {failure.agent_id} was incomplete. "
            f"Add a completeness checklist to the task prompt."
        ),
        source=f"Experience: incomplete {failure.task_type} output",
        confidence=0.7,
        tags=["completeness", failure.task_type, "experience"],
        rule_text=(
            f"## Convention: Completeness Checklist for {failure.task_type.replace('_', ' ').title()}\n\n"
            f"Append a completeness checklist to {failure.task_type} prompts:\n"
            f"- [ ] All requested features/sections present\n"
            f"- [ ] Error handling included\n"
            f"- [ ] Edge cases addressed\n"
            f"- [ ] Output matches specified format\n\n"
            f"**Trigger:** Incomplete output from {failure.agent_id}\n"
        ),
    ))

    return rules


def _analyze_generic(failure: FailureContext) -> list[ProposedRule]:
    """Fallback analyzer for unknown failure categories."""
    rules = []

    rules.append(ProposedRule(
        rule_id="",
        category="guardrail",
        title=f"Failure handling for {failure.task_type}",
        description=(
            f"Task failed with category '{failure.failure_category}': "
            f"{failure.error_message[:100]}"
        ),
        source=f"Experience: {failure.failure_category} failure",
        confidence=0.5,
        tags=[failure.failure_category, failure.task_type, "experience"],
        rule_text=(
            f"## Guardrail: Failure Handling\n\n"
            f"When a {failure.task_type} task fails with "
            f"'{failure.failure_category}':\n"
            f"1. Log the failure context for future analysis\n"
            f"2. Attempt with a different agent\n"
            f"3. If repeated, simplify the task\n\n"
            f"**Original error:** {failure.error_message[:200]}\n"
        ),
    ))

    return rules


# ── Cross-Cutting Rules ──

def _extract_cross_cutting_rules(failure: FailureContext) -> list[ProposedRule]:
    """Extract rules that apply regardless of failure category."""
    rules = []

    # High-attempt-count rule
    if failure.attempt_count >= 3:
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title="Escalation after repeated failures",
            description=(
                f"Task required {failure.attempt_count} attempts. "
                f"Auto-escalate to user after 2 failed attempts."
            ),
            source=f"Experience: {failure.attempt_count} attempts on task",
            confidence=0.75,
            tags=["escalation", "retry", "experience"],
            rule_text=(
                "## Guardrail: Escalation on Repeated Failure\n\n"
                "After 2 failed attempts on any task:\n"
                "1. Stop automatic retries\n"
                "2. Present the failure context to the user\n"
                "3. Offer options: retry with different agent, simplify task, or skip\n\n"
                f"**Trigger:** Task required {failure.attempt_count} attempts\n"
            ),
        ))

    return rules


# ── Pattern Detection ──

def _detect_failure_patterns(failures: list[FailureContext]) -> list[ProposedRule]:
    """Detect patterns across multiple failures."""
    rules = []

    if len(failures) < 2:
        return rules

    # Pattern: Same agent failing repeatedly
    agent_failures = {}
    for f in failures:
        agent_failures.setdefault(f.agent_id, []).append(f)

    for agent_id, agent_fails in agent_failures.items():
        if len(agent_fails) >= 2:
            task_types = list(set(af.task_type for af in agent_fails))
            rules.append(ProposedRule(
                rule_id="",
                category="convention",
                title=f"Reliability concern: {agent_id}",
                description=(
                    f"Agent {agent_id} failed {len(agent_fails)} times across "
                    f"task types: {', '.join(task_types)}. Consider deprioritizing."
                ),
                source=f"Pattern: repeated failures from {agent_id}",
                confidence=min(0.5 + len(agent_fails) * 0.1, 0.9),
                tags=["reliability", agent_id, "pattern", "experience"],
                rule_text=(
                    f"## Convention: Reliability Note for {agent_id}\n\n"
                    f"Agent {agent_id} has failed {len(agent_fails)} times.\n"
                    f"Task types affected: {', '.join(task_types)}\n\n"
                    f"Consider:\n"
                    f"- Lowering {agent_id}'s ranking weight\n"
                    f"- Using as fallback only, not primary agent\n"
                    f"- Monitoring for improvement in future sessions\n"
                ),
            ))

    # Pattern: Same task type failing with different agents
    type_failures = {}
    for f in failures:
        type_failures.setdefault(f.task_type, []).append(f)

    for task_type, type_fails in type_failures.items():
        unique_agents = set(tf.agent_id for tf in type_fails)
        if len(unique_agents) >= 2:
            rules.append(ProposedRule(
                rule_id="",
                category="guardrail",
                title=f"Difficult task type: {task_type}",
                description=(
                    f"{task_type} tasks failed with {len(unique_agents)} different agents. "
                    f"This task type may need more specific prompting or decomposition."
                ),
                source=f"Pattern: {task_type} fails across agents",
                confidence=min(0.5 + len(type_fails) * 0.1, 0.85),
                tags=["task_difficulty", task_type, "pattern", "experience"],
                rule_text=(
                    f"## Guardrail: Handling {task_type.replace('_', ' ').title()} Tasks\n\n"
                    f"This task type has failed with multiple agents "
                    f"({', '.join(sorted(unique_agents))}).\n\n"
                    f"When assigning {task_type} tasks:\n"
                    f"1. Break into smaller subtasks\n"
                    f"2. Provide detailed examples in the prompt\n"
                    f"3. Set conservative token budgets\n"
                    f"4. Consider requiring user review before finalizing\n"
                ),
            ))

    return rules


# ── Deduplication ──

def _deduplicate_proposals(proposals: list[ProposedRule]) -> list[ProposedRule]:
    """Remove duplicate proposals, keeping highest confidence."""
    seen_titles = {}
    for p in proposals:
        title_key = p.title.lower().strip()
        if title_key not in seen_titles or p.confidence > seen_titles[title_key].confidence:
            seen_titles[title_key] = p

    return list(seen_titles.values())


# ── Serialization ──

def failure_to_dict(failure: FailureContext) -> dict:
    """Convert FailureContext to JSON-serializable dict."""
    return {
        "task_description": failure.task_description,
        "task_type": failure.task_type,
        "agent_id": failure.agent_id,
        "failure_category": failure.failure_category,
        "error_message": failure.error_message,
        "output_snippet": failure.output_snippet,
        "confidence_score": failure.confidence_score,
        "validation_issues": failure.validation_issues,
        "attempt_count": failure.attempt_count,
        "tokens_used": failure.tokens_used,
        "project_description": failure.project_description,
        "timestamp": failure.timestamp,
    }


def experience_report_to_dict(report: ExperienceRuleReport) -> dict:
    """Convert ExperienceRuleReport to JSON-serializable dict."""
    return {
        "failure_context": report.failure_context,
        "proposed_rules": [
            {
                "rule_id": r.rule_id,
                "category": r.category,
                "title": r.title,
                "description": r.description,
                "source": r.source,
                "confidence": r.confidence,
                "tags": r.tags,
                "approval_status": r.approval_status,
                "rule_text": r.rule_text,
            }
            for r in report.proposed_rules
        ],
        "total_proposed": report.total_proposed,
        "generation_status": report.generation_status,
        "generation_duration_ms": report.generation_duration_ms,
    }
