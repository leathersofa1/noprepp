"""
NOPREPP — Module G: Task Execution Engine

Sequential task dispatch with dependency resolution, fallback cascade,
and output validation integration.

Research-informed design decisions (from Multi-Agent Coordination Research):
- Sequential dispatch with dependency DAG (Phase 1 — parallel in Phase 2)
- Four-layer failure defense: retry → fallback → error classification → abort
- External loop guardrails via LoopState
- Token budget enforcement at task and project level
- Checkpoint-style state tracking for resumability
"""

import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .api_adapter import AdapterRequest, AdapterResponse, get_adapter_for_agent
from .agent_registry import load_registry, get_agent, get_best_agent, rank_agents
from .output_validator import (
    validate_output, ValidationResult, ValidationVerdict, LoopState
)
from .key_manager import get_key_for_dispatch, KeyVault
from .verification_agent import (
    VerificationResult,
    VerificationVerdict,
    annotate_flagged_output,
    should_verify_task,
    verify_task_output,
)
from .rule_fitness import (
    RuleTriggerEvent,
    get_loaded_rule_ids_for_role,
    get_rule_fitness_tracker,
)


# ── Data Classes ──

class TaskStatus(str, Enum):
    PENDING = "pending"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"
    FAILED = "failed"
    STUCK = "stuck"
    SKIPPED = "skipped"


@dataclass
class TaskExecution:
    """Tracks execution state for a single task."""
    task_index: int
    description: str
    task_type: str
    assigned_agent: str
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    max_attempts: int = 3
    output: str = ""
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    confidence_score: float = 0.0
    validation: Optional[ValidationResult] = None
    verification: Optional[VerificationResult] = None
    verification_status: Optional[str] = None
    verification_agent: str = ""
    verification_notes: list[str] = field(default_factory=list)
    verification_cost_usd: float = 0.0
    loaded_rule_ids: list[str] = field(default_factory=list)
    provider_used: str = ""
    model_used: str = ""
    fallback_chain: list[str] = field(default_factory=list)  # Agents tried
    attempt_records: list[dict] = field(default_factory=list)  # Per-attempt detail


@dataclass
class ExecutionPlan:
    """Full execution plan for a project's tasks."""
    project_id: str
    user_id: str
    tasks: list[TaskExecution] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    budget_cap: Optional[float] = None
    status: str = "pending"  # pending | running | completed | failed | budget_exceeded
    started_at: Optional[float] = None
    completed_at: Optional[float] = None


def _resolve_prompt_role(task_type: str) -> str:
    if task_type in ("code_generation", "debugging", "testing", "documentation", "review"):
        return task_type
    return "code_generation"


# ── Dependency Resolution ──

def resolve_execution_order(tasks: list[dict]) -> list[int]:
    """
    Resolve task execution order based on dependencies.

    Phase 1: Simple topological sort for sequential execution.
    Phase 2 will add parallel execution for independent tasks.

    Args:
        tasks: List of task dicts with "dependencies" field (list of task indices)

    Returns:
        List of task indices in execution order

    Raises:
        ValueError: If circular dependencies detected
    """
    n = len(tasks)
    if n == 0:
        return []

    # Build adjacency list
    deps = {}
    for i, task in enumerate(tasks):
        deps[i] = set(task.get("dependencies", []))

    # Topological sort (Kahn's algorithm)
    in_degree = {i: len(deps[i]) for i in range(n)}
    queue = [i for i in range(n) if in_degree[i] == 0]
    order = []

    while queue:
        # Pick the task with lowest index (stable ordering)
        queue.sort()
        current = queue.pop(0)
        order.append(current)

        # Remove current from dependencies of other tasks
        for i in range(n):
            if current in deps[i]:
                deps[i].remove(current)
                in_degree[i] -= 1
                if in_degree[i] == 0:
                    queue.append(i)

    if len(order) != n:
        raise ValueError(
            f"Circular dependency detected: could only order {len(order)} of {n} tasks. "
            f"Unresolved tasks: {[i for i in range(n) if i not in order]}"
        )

    return order


# ── Budget Enforcement ──

def check_budget(plan: ExecutionPlan, estimated_task_cost: float) -> dict:
    """
    Check if executing the next task would exceed the budget.

    Returns:
        dict with "allowed" bool and "reason" string
    """
    if plan.budget_cap is None:
        return {"allowed": True, "reason": "No budget cap set"}

    remaining = plan.budget_cap - plan.total_cost_usd
    if remaining <= 0:
        return {
            "allowed": False,
            "reason": f"Budget exhausted. Cap: ${plan.budget_cap:.4f}, "
                     f"Spent: ${plan.total_cost_usd:.4f}"
        }

    if estimated_task_cost > remaining:
        return {
            "allowed": False,
            "reason": f"Estimated task cost (${estimated_task_cost:.4f}) exceeds "
                     f"remaining budget (${remaining:.4f})"
        }

    return {"allowed": True, "reason": f"${remaining:.4f} remaining"}


# ── Fallback Chain ──

def build_fallback_chain(
    primary_agent_id: str,
    task_type: str,
    registry: Optional[list[dict]] = None,
    max_fallbacks: int = 2,
    weight_vector=None,
    budget_remaining: Optional[float] = None,
    budget_cap: Optional[float] = None,
) -> list[dict]:
    """
    Build a fallback chain using the ranking engine.

    Instead of following hardcoded fallback_agent pointers in the registry,
    this asks rank_agents() for the best alternatives — respecting the
    user's active weight mode, budget state, and cross-provider diversity.

    The primary agent is always first. Subsequent agents are chosen by
    ranking score, with a preference for different providers.

    Returns:
        List of agent dicts in fallback order (primary first)
    """
    if registry is None:
        registry = load_registry()

    agents_by_id = {a["agent_id"]: a for a in registry}
    primary = agents_by_id.get(primary_agent_id)
    if not primary:
        return []

    chain = [primary]
    used_providers = {primary.get("provider")}
    used_ids = {primary_agent_id}

    # Get ranking-engine-ordered candidates
    ranked = rank_agents(
        task_type=task_type,
        weight_vector=weight_vector,
        budget_remaining=budget_remaining,
        budget_cap=budget_cap,
        registry=registry,
    )

    # First pass: pick top-ranked agents from DIFFERENT providers
    for candidate in ranked:
        if len(chain) > max_fallbacks:
            break
        cid = candidate["agent_id"]
        cprovider = candidate.get("provider")
        if cid in used_ids:
            continue
        if cprovider not in used_providers:
            chain.append(candidate)
            used_providers.add(cprovider)
            used_ids.add(cid)

    # Second pass: if we still need more, allow same-provider agents
    if len(chain) <= max_fallbacks:
        for candidate in ranked:
            if len(chain) > max_fallbacks:
                break
            cid = candidate["agent_id"]
            if cid in used_ids:
                continue
            chain.append(candidate)
            used_ids.add(cid)

    return chain


# ── Task Dispatch ──

def dispatch_single_task(
    task: TaskExecution,
    prompt: str,
    system_prompt: str = "",
    agent_config: Optional[dict] = None,
    api_key: Optional[str] = None,
) -> AdapterResponse:
    """
    Dispatch a single task to an agent via the API adapter.

    Args:
        task: TaskExecution object to update
        prompt: The assembled prompt for this task
        system_prompt: Optional system prompt
        agent_config: Agent configuration from registry
        api_key: Optional API key override

    Returns:
        AdapterResponse from the adapter
    """
    if not agent_config:
        agent_config = get_agent(task.assigned_agent)
        if not agent_config:
            return AdapterResponse(
                success=False,
                error=f"Agent '{task.assigned_agent}' not found in registry.",
                provider="unknown",
                model_id="unknown",
            )

    adapter = get_adapter_for_agent(agent_config, api_key=api_key)

    request = AdapterRequest(
        prompt=prompt,
        model_id=agent_config.get("model_id", ""),
        provider=agent_config.get("provider", ""),
        system_prompt=system_prompt,
        max_tokens=min(agent_config.get("max_output", 4096), 16384),
        temperature=0.7,
        metadata={"task_index": task.task_index, "agent_id": task.assigned_agent},
    )

    return adapter.dispatch(request)


# ── Execution Engine ──

def execute_plan(
    plan: ExecutionPlan,
    brain_plan: dict,
    vault: Optional[KeyVault] = None,
    prompt_assembler=None,
    tracker=None,
    weight_vector=None,
    execution_brain_id: Optional[str] = None,
) -> ExecutionPlan:
    """
    Execute a full task plan sequentially.

    This is the main entry point for Phase 1 automated dispatch.
    Replaces the manual copy-paste handoff from Phase 0.

    Args:
        plan: ExecutionPlan with tasks to execute
        brain_plan: The brain's original plan dict (for context)
        vault: Optional KeyVault for BYOK key retrieval
        prompt_assembler: Callable that builds the prompt for each task.
                         Signature: (task_desc, task_type, agent_id, context) -> str
                         If None, uses the task description as the prompt directly.
        weight_vector: Weight mode or dict for ranking-based fallback selection.
                      Passed through to build_fallback_chain → rank_agents.
        execution_brain_id: Optional execution coordinator/verifier agent.
                           When set, becomes the default verification agent.

    Returns:
        Updated ExecutionPlan with results
    """
    plan.status = "running"
    plan.started_at = time.time()

    tasks_dict = brain_plan.get("tasks", [])
    if not tasks_dict:
        plan.status = "completed"
        plan.completed_at = time.time()
        return plan

    # Resolve execution order
    try:
        order = resolve_execution_order(tasks_dict)
    except ValueError as e:
        plan.status = "failed"
        plan.completed_at = time.time()
        # Mark all tasks as failed
        for task in plan.tasks:
            task.status = TaskStatus.FAILED
            task.error = str(e)
        return plan

    registry = load_registry()
    fitness_tracker = get_rule_fitness_tracker()

    for idx in order:
        if idx >= len(plan.tasks):
            continue

        task = plan.tasks[idx]
        task_dict = tasks_dict[idx] if idx < len(tasks_dict) else {}

        # Skip tasks already marked (e.g., by _skip_dependents)
        if task.status == TaskStatus.SKIPPED:
            continue

        # Budget check
        estimated_cost = task_dict.get("estimated_cost", 0.05)  # Default estimate
        budget_check = check_budget(plan, estimated_cost)
        if not budget_check["allowed"]:
            task.status = TaskStatus.SKIPPED
            task.error = budget_check["reason"]
            plan.status = "budget_exceeded"
            break

        # Build fallback chain using ranking engine
        budget_remaining = None
        if plan.budget_cap is not None:
            budget_remaining = plan.budget_cap - plan.total_cost_usd
        chain = build_fallback_chain(
            task.assigned_agent,
            task.task_type,
            registry=registry,
            weight_vector=weight_vector,
            budget_remaining=budget_remaining,
            budget_cap=plan.budget_cap,
        )

        # Initialize loop state
        loop_state = LoopState(
            task_id=f"task-{idx}",
            max_attempts=task.max_attempts,
        )

        # Try each agent in fallback chain
        task.status = TaskStatus.DISPATCHED
        for agent_config in chain:
            loop_state.attempts += 1
            task.attempts += 1
            task.fallback_chain.append(agent_config["agent_id"])

            prompt_role = _resolve_prompt_role(task.task_type)
            loaded_rule_ids = get_loaded_rule_ids_for_role(prompt_role)
            if loaded_rule_ids:
                task.loaded_rule_ids = list(dict.fromkeys([*task.loaded_rule_ids, *loaded_rule_ids]))
                fitness_tracker.note_rules_loaded(
                    RuleTriggerEvent(
                        rule_ids=loaded_rule_ids,
                        triggered_at=datetime.now(timezone.utc),
                    )
                )

            # Get API key
            api_key = get_key_for_dispatch(
                plan.user_id,
                agent_config.get("provider", ""),
                vault=vault,
            )

            # Gather outputs from upstream dependencies (agent-to-agent)
            upstream_context = _collect_upstream_outputs(
                plan, idx, tasks_dict
            )

            # Build prompt
            if prompt_assembler:
                prompt = prompt_assembler(
                    task.description,
                    task.task_type,
                    agent_config["agent_id"],
                    brain_plan.get("project_summary", ""),
                    upstream_context,
                )
            elif upstream_context:
                # Even without a custom assembler, inject upstream context
                prompt = (
                    f"=== CONTEXT FROM PREVIOUS TASKS ===\n"
                    f"{upstream_context}\n\n"
                    f"=== YOUR TASK ===\n"
                    f"{task.description}"
                )
            else:
                prompt = task.description

            # Dispatch
            response = dispatch_single_task(
                task, prompt,
                agent_config=agent_config,
                api_key=api_key,
            )

            # Update token tracking
            task.input_tokens += response.input_tokens
            task.output_tokens += response.output_tokens
            task.total_tokens += response.total_tokens
            task.latency_ms += response.latency_ms
            task.provider_used = response.provider
            task.model_used = response.model_id
            loop_state.total_tokens_spent += response.total_tokens

            # Calculate and record cost
            pricing = agent_config.get("pricing")
            if pricing and response.input_tokens + response.output_tokens > 0:
                cost = (
                    (response.input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
                    + (response.output_tokens / 1_000_000) * pricing.get("output_per_million", 0)
                )
                task.cost_usd += round(cost, 6)

            if tracker:
                tracker.record_from_response(
                    task_id=f"task-{idx}",
                    agent_id=agent_config["agent_id"],
                    response=response,
                    is_retry=(task.attempts > 1),
                    pricing=pricing,
                )

            if not response.success:
                loop_state.previous_errors.append(response.error)
                task.error = response.error
                # Record failed attempt
                task.attempt_records.append({
                    "agent_id": agent_config["agent_id"],
                    "provider": response.provider,
                    "model_id": response.model_id,
                    "attempt_number": task.attempts,
                    "status": "failure",
                    "error": response.error,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": round(cost, 6) if pricing and response.input_tokens + response.output_tokens > 0 else 0.0,
                    "latency_ms": response.latency_ms,
                })
                continue  # Try next agent in fallback chain

            # Validate output (append AFTER validation to avoid self-comparison in loop check)
            validation = validate_output(
                response.content, task.task_type, loop_state
            )
            loop_state.previous_outputs.append(response.content)
            task.validation = validation
            task.confidence_score = validation.confidence_score

            # Build attempt record
            attempt_record = {
                "agent_id": agent_config["agent_id"],
                "provider": response.provider,
                "model_id": response.model_id,
                "attempt_number": task.attempts,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": round(cost, 6) if pricing and response.input_tokens + response.output_tokens > 0 else 0.0,
                "latency_ms": response.latency_ms,
                "confidence_score": validation.confidence_score,
                "validation_verdict": validation.verdict.value,
            }

            verification = None
            if (
                validation.verdict in (ValidationVerdict.PASS, ValidationVerdict.LOW_CONFIDENCE)
                and should_verify_task(weight_vector=weight_vector, execution_brain_id=execution_brain_id)
            ):
                verification = verify_task_output(
                    task_description=task.description,
                    task_type=task.task_type,
                    output=response.content,
                    user_id=plan.user_id,
                    weight_vector=weight_vector,
                    execution_brain_id=execution_brain_id,
                    registry=registry,
                    vault=vault,
                    validation_issues=validation.issues,
                )
                if verification:
                    task.verification = verification
                    task.verification_status = verification.verdict.value
                    task.verification_agent = verification.verification_agent_id
                    task.verification_notes = verification.issues[:] if verification.issues else (
                        [verification.summary] if verification.summary else []
                    )
                    task.verification_cost_usd += verification.cost_usd
                    task.cost_usd += verification.cost_usd
                    task.total_tokens += verification.total_tokens
                    if tracker and verification.total_tokens > 0:
                        verifier_agent = get_agent(verification.verification_agent_id, registry=registry)
                        verifier_pricing = verifier_agent.get("pricing") if verifier_agent else None
                        verifier_response = type("VerificationResponse", (), {
                            "provider": verification.provider,
                            "model_id": verification.model_id,
                            "input_tokens": verification.input_tokens,
                            "output_tokens": verification.output_tokens,
                            "latency_ms": verification.latency_ms,
                        })()
                        tracker.record_from_response(
                            task_id=f"task-{idx}",
                            agent_id=verification.verification_agent_id,
                            response=verifier_response,
                            is_retry=False,
                            is_validation=True,
                            pricing=verifier_pricing,
                        )
                    attempt_record["verification_verdict"] = verification.verdict.value
                    attempt_record["verification_agent"] = verification.verification_agent_id
                    attempt_record["verification_issues"] = verification.issues
                    attempt_record["verification_cost_usd"] = verification.cost_usd

            if validation.verdict == ValidationVerdict.PASS:
                if verification and verification.verdict == VerificationVerdict.FAIL:
                    task.error = "; ".join(verification.issues or [verification.summary or "Verification failed."])
                    attempt_record["status"] = "failure"
                    attempt_record["error"] = task.error
                    task.attempt_records.append(attempt_record)
                    continue
                task.output = response.content
                if verification and verification.verdict == VerificationVerdict.FLAG:
                    task.output = annotate_flagged_output(response.content, verification)
                    task.error = "; ".join(verification.issues or [verification.summary or "Verification flagged output."])
                task.status = TaskStatus.COMPLETED
                attempt_record["status"] = "success"
                attempt_record["output"] = task.output
                task.attempt_records.append(attempt_record)
                break
            elif validation.verdict == ValidationVerdict.STUCK:
                task.status = TaskStatus.STUCK
                task.error = "; ".join(validation.issues)
                attempt_record["status"] = "stuck"
                attempt_record["error"] = task.error
                task.attempt_records.append(attempt_record)
                break
            elif validation.verdict == ValidationVerdict.FAIL:
                task.error = "; ".join(validation.issues)
                attempt_record["status"] = "failure"
                attempt_record["error"] = task.error
                task.attempt_records.append(attempt_record)
                continue  # Try fallback
            else:
                # LOW_CONFIDENCE — accept but note the concern
                if verification and verification.verdict == VerificationVerdict.FAIL:
                    task.error = "; ".join(verification.issues or [verification.summary or "Verification failed."])
                    attempt_record["status"] = "failure"
                    attempt_record["error"] = task.error
                    task.attempt_records.append(attempt_record)
                    continue
                task.output = response.content
                if verification and verification.verdict == VerificationVerdict.FLAG:
                    task.output = annotate_flagged_output(response.content, verification)
                task.status = TaskStatus.COMPLETED
                notes = validation.issues[:]
                if verification and verification.verdict == VerificationVerdict.FLAG:
                    notes.extend(verification.issues or [verification.summary or "Verification flagged output."])
                task.error = "; ".join(notes)  # Preserve warnings
                attempt_record["status"] = "success"
                attempt_record["output"] = task.output
                task.attempt_records.append(attempt_record)
                break

        # If no agent succeeded
        if task.status == TaskStatus.DISPATCHED:
            task.status = TaskStatus.FAILED
            if not task.error:
                task.error = "All agents in fallback chain failed."

        # Update plan totals
        plan.total_input_tokens += task.input_tokens
        plan.total_output_tokens += task.output_tokens
        plan.total_cost_usd += task.cost_usd

        # If task failed and it has dependents, mark those as skipped
        if task.status in (TaskStatus.FAILED, TaskStatus.STUCK):
            _skip_dependents(plan, idx, tasks_dict)

    # Final status
    if plan.status != "budget_exceeded":
        all_done = all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED)
            for t in plan.tasks
        )
        any_failed = any(
            t.status in (TaskStatus.FAILED, TaskStatus.STUCK)
            for t in plan.tasks
        )
        if all_done and not any_failed:
            plan.status = "completed"
        elif any_failed:
            plan.status = "failed"

    plan.completed_at = time.time()
    return plan


def _collect_upstream_outputs(
    plan: ExecutionPlan, task_idx: int, tasks_dict: list[dict]
) -> str:
    """
    Collect outputs from completed upstream dependencies.

    For agent-to-agent communication: when task B depends on task A,
    task A's output is injected into task B's prompt as context.
    This lets agents build on each other's work.

    Returns:
        Concatenated upstream outputs as a single context string,
        or empty string if no dependencies or no completed outputs.
    """
    if task_idx >= len(tasks_dict):
        return ""

    dep_indices = tasks_dict[task_idx].get("dependencies", [])
    if not dep_indices:
        return ""

    parts = []
    for dep_idx in dep_indices:
        if dep_idx >= len(plan.tasks):
            continue
        dep_task = plan.tasks[dep_idx]
        if dep_task.status == TaskStatus.COMPLETED and dep_task.output:
            label = dep_task.description[:80]
            parts.append(
                f"--- Output from task {dep_idx} ({label}) ---\n"
                f"{dep_task.output}"
            )

    return "\n\n".join(parts)


def _skip_dependents(plan: ExecutionPlan, failed_idx: int, tasks_dict: list[dict]):
    """Mark tasks that depend on a failed task as skipped."""
    for i, task_dict in enumerate(tasks_dict):
        if failed_idx in task_dict.get("dependencies", []):
            if i < len(plan.tasks) and plan.tasks[i].status == TaskStatus.PENDING:
                plan.tasks[i].status = TaskStatus.SKIPPED
                plan.tasks[i].error = (
                    f"Skipped: dependency on task {failed_idx} "
                    f"which {plan.tasks[failed_idx].status.value}"
                )
                # Recursively skip dependents of this task too
                _skip_dependents(plan, i, tasks_dict)


# ── Plan Builder ──

def build_execution_plan(
    brain_plan: dict,
    project_id: str,
    user_id: str,
    budget_cap: Optional[float] = None,
) -> ExecutionPlan:
    """
    Convert a brain plan into an executable plan.

    Args:
        brain_plan: The parsed brain response (from parse_brain_response)
        project_id: Project identifier
        user_id: User identifier
        budget_cap: Optional budget limit in USD

    Returns:
        ExecutionPlan ready for execute_plan()
    """
    tasks = []
    for i, task_dict in enumerate(brain_plan.get("tasks", [])):
        tasks.append(TaskExecution(
            task_index=i,
            description=task_dict.get("description", ""),
            task_type=task_dict.get("task_type", "other"),
            assigned_agent=task_dict.get("recommended_agent", ""),
        ))

    return ExecutionPlan(
        project_id=project_id,
        user_id=user_id,
        tasks=tasks,
        budget_cap=budget_cap,
    )
