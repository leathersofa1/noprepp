"""
NOPREPP — Module H: Multi-Agent Dispatch Engine

Extends the Phase 1 sequential executor with:
- Parallel execution groups (independent tasks run concurrently)
- Multi-agent dispatch strategies (race, consensus, best-of-N)
- Cross-agent context handoff (prior outputs feed dependent tasks)
- Dispatch strategy selector (auto-selects single vs. multi-agent)

Phase 2, Session 14.  Does not replace the Phase 1 execute_plan() — that
stays as a fallback.  This module provides execute_plan_v2() as the
upgraded entry point.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable

from .api_adapter import AdapterResponse
from .agent_registry import load_registry, rank_agents
from .output_validator import validate_output, ValidationVerdict, LoopState
from .key_manager import get_key_for_dispatch, KeyVault
from .task_executor import (
    TaskExecution,
    TaskStatus,
    ExecutionPlan,
    resolve_execution_order,
    check_budget,
    build_fallback_chain,
    dispatch_single_task,
    _skip_dependents,
)


# ── Dispatch Strategies ──

class DispatchStrategy(str, Enum):
    """How a task is dispatched to agents."""
    SINGLE = "single"           # One agent, fallback on failure
    RACE = "race"               # N agents in parallel, first good result wins
    CONSENSUS = "consensus"     # N agents in parallel, majority-agreement result wins
    BEST_OF_N = "best_of_n"     # N agents in parallel, highest-confidence result wins


# ── Parallel Groups ──

@dataclass
class ParallelGroup:
    """A set of tasks that can execute concurrently."""
    task_indices: list[int] = field(default_factory=list)
    level: int = 0  # Dependency depth (0 = no deps, 1 = depends on level 0, etc.)


def identify_parallel_groups(tasks: list[dict]) -> list[ParallelGroup]:
    """
    Identify groups of tasks that can execute in parallel.

    Uses the dependency DAG to compute levels: tasks at the same level
    have no dependencies on each other and can run concurrently.

    Args:
        tasks: List of task dicts with "dependencies" field

    Returns:
        List of ParallelGroup in execution order (level 0 first)

    Raises:
        ValueError: If circular dependencies detected (via resolve_execution_order)
    """
    if not tasks:
        return []

    # Validate DAG (will raise on circular deps)
    resolve_execution_order(tasks)

    n = len(tasks)
    levels = [0] * n

    # Compute level for each task = max(level of deps) + 1
    # Iterate until stable (handles deep chains)
    changed = True
    iterations = 0
    while changed and iterations < n:
        changed = False
        iterations += 1
        for i in range(n):
            for dep in tasks[i].get("dependencies", []):
                new_level = levels[dep] + 1
                if new_level > levels[i]:
                    levels[i] = new_level
                    changed = True

    # Group by level
    level_map: dict[int, list[int]] = {}
    for i, level in enumerate(levels):
        level_map.setdefault(level, []).append(i)

    groups = []
    for level in sorted(level_map.keys()):
        groups.append(ParallelGroup(
            task_indices=sorted(level_map[level]),
            level=level,
        ))

    return groups


# ── Multi-Agent Dispatch ──

@dataclass
class MultiAgentResult:
    """Result of dispatching a task to multiple agents."""
    best_response: Optional[AdapterResponse] = None
    best_agent_id: str = ""
    best_confidence: float = 0.0
    all_responses: list[dict] = field(default_factory=list)
    strategy_used: str = ""


def dispatch_multi_agent(
    task: TaskExecution,
    agents: list[dict],
    strategy: DispatchStrategy,
    prompt: str,
    system_prompt: str = "",
    user_id: str = "",
    vault: Optional[KeyVault] = None,
    max_workers: int = 3,
    dispatch_fn: Optional[Callable] = None,
) -> MultiAgentResult:
    """
    Dispatch a single task to multiple agents using the specified strategy.

    Args:
        task: The task to dispatch
        agents: List of agent configs to try (from registry/ranking)
        strategy: RACE, CONSENSUS, or BEST_OF_N
        prompt: The assembled prompt
        system_prompt: Optional system-level instructions
        user_id: For key retrieval
        vault: Optional BYOK vault
        max_workers: Max concurrent agents (default 3)
        dispatch_fn: Optional override for dispatch_single_task (for testing)

    Returns:
        MultiAgentResult with the selected best response
    """
    if not agents:
        return MultiAgentResult(strategy_used=strategy.value)

    _dispatch = dispatch_fn or _default_dispatch
    result = MultiAgentResult(strategy_used=strategy.value)

    if strategy == DispatchStrategy.SINGLE:
        # Single agent — just use the first one
        resp = _dispatch(task, prompt, system_prompt, agents[0], user_id, vault)
        result.all_responses.append({
            "agent_id": agents[0]["agent_id"],
            "response": resp,
            "confidence": 0.0,
        })
        if resp.success:
            result.best_response = resp
            result.best_agent_id = agents[0]["agent_id"]
        return result

    # Multi-agent strategies: dispatch to all agents concurrently
    agent_responses: list[dict] = []

    with ThreadPoolExecutor(max_workers=min(max_workers, len(agents))) as executor:
        futures = {}
        for agent in agents:
            future = executor.submit(
                _dispatch, task, prompt, system_prompt, agent, user_id, vault
            )
            futures[future] = agent

        if strategy == DispatchStrategy.RACE:
            # First successful result wins
            for future in as_completed(futures):
                agent = futures[future]
                try:
                    resp = future.result(timeout=30)
                except Exception as e:
                    resp = AdapterResponse(
                        success=False, error=str(e),
                        provider=agent.get("provider", ""),
                    )

                entry = {
                    "agent_id": agent["agent_id"],
                    "response": resp,
                    "confidence": 0.0,
                }
                agent_responses.append(entry)

                if resp.success and result.best_response is None:
                    result.best_response = resp
                    result.best_agent_id = agent["agent_id"]
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break
        else:
            # CONSENSUS and BEST_OF_N: collect all results
            for future in as_completed(futures):
                agent = futures[future]
                try:
                    resp = future.result(timeout=30)
                except Exception as e:
                    resp = AdapterResponse(
                        success=False, error=str(e),
                        provider=agent.get("provider", ""),
                    )
                agent_responses.append({
                    "agent_id": agent["agent_id"],
                    "response": resp,
                    "confidence": 0.0,
                })

    # Score responses with validator
    for entry in agent_responses:
        resp = entry["response"]
        if resp.success:
            loop_state = LoopState(task_id=f"task-{task.task_index}", max_attempts=1)
            validation = validate_output(resp.content, task.task_type, loop_state)
            entry["confidence"] = validation.confidence_score
            entry["validation"] = validation

    result.all_responses = agent_responses

    if strategy == DispatchStrategy.BEST_OF_N:
        _select_best_of_n(result)
    elif strategy == DispatchStrategy.CONSENSUS:
        _select_consensus(result)

    return result


def _default_dispatch(
    task: TaskExecution,
    prompt: str,
    system_prompt: str,
    agent_config: dict,
    user_id: str,
    vault: Optional[KeyVault],
) -> AdapterResponse:
    """Default dispatch using the existing single-task dispatcher."""
    api_key = get_key_for_dispatch(
        user_id, agent_config.get("provider", ""), vault=vault
    )
    return dispatch_single_task(
        task, prompt,
        system_prompt=system_prompt,
        agent_config=agent_config,
        api_key=api_key,
    )


def _select_best_of_n(result: MultiAgentResult):
    """Pick the response with highest confidence score."""
    best = None
    for entry in result.all_responses:
        if entry["response"].success and (
            best is None or entry["confidence"] > best["confidence"]
        ):
            best = entry

    if best:
        result.best_response = best["response"]
        result.best_agent_id = best["agent_id"]
        result.best_confidence = best["confidence"]


def _select_consensus(result: MultiAgentResult):
    """
    Pick the response that most other responses agree with.

    Agreement is measured by content overlap (simple word-set Jaccard similarity).
    Falls back to best_of_n if no clear consensus.
    """
    successful = [e for e in result.all_responses if e["response"].success]
    if not successful:
        return
    if len(successful) == 1:
        result.best_response = successful[0]["response"]
        result.best_agent_id = successful[0]["agent_id"]
        result.best_confidence = successful[0].get("confidence", 0.0)
        return

    # Compute pairwise similarity
    contents = [e["response"].content for e in successful]
    word_sets = [set(c.lower().split()) for c in contents]

    agreement_scores = []
    for i in range(len(successful)):
        total_sim = 0.0
        for j in range(len(successful)):
            if i == j:
                continue
            intersection = len(word_sets[i] & word_sets[j])
            union = len(word_sets[i] | word_sets[j])
            if union > 0:
                total_sim += intersection / union
        agreement_scores.append(total_sim)

    # Pick highest agreement, break ties with confidence
    best_idx = 0
    for i in range(1, len(successful)):
        if agreement_scores[i] > agreement_scores[best_idx]:
            best_idx = i
        elif (agreement_scores[i] == agreement_scores[best_idx]
              and successful[i].get("confidence", 0) > successful[best_idx].get("confidence", 0)):
            best_idx = i

    result.best_response = successful[best_idx]["response"]
    result.best_agent_id = successful[best_idx]["agent_id"]
    result.best_confidence = successful[best_idx].get("confidence", 0.0)


# ── Strategy Selector ──

def select_strategy(
    task_type: str,
    weight_mode: str = "balanced",
    task_complexity: str = "normal",
    budget_remaining: Optional[float] = None,
) -> tuple[DispatchStrategy, int]:
    """
    Auto-select dispatch strategy based on task properties.

    Args:
        task_type: The type of task (code_generation, architecture, etc.)
        weight_mode: User's weight preference (thorough, balanced, fast, budget)
        task_complexity: "simple", "normal", or "complex"
        budget_remaining: Remaining budget in USD (None = unlimited)

    Returns:
        (strategy, num_agents) tuple
    """
    # Budget-constrained: always single agent
    if budget_remaining is not None and budget_remaining < 0.10:
        return DispatchStrategy.SINGLE, 1

    # Fast/budget mode: always single agent
    if weight_mode in ("fast", "budget"):
        return DispatchStrategy.SINGLE, 1

    # High-stakes task types benefit from multi-agent
    high_stakes = {"architecture", "review", "algorithm"}

    if weight_mode == "thorough":
        if task_type in high_stakes or task_complexity == "complex":
            return DispatchStrategy.BEST_OF_N, 3
        return DispatchStrategy.BEST_OF_N, 2

    # Balanced mode
    if task_complexity == "complex" and task_type in high_stakes:
        return DispatchStrategy.BEST_OF_N, 2

    return DispatchStrategy.SINGLE, 1


# ── Context Handoff ──

def build_task_context(
    plan: ExecutionPlan,
    task_idx: int,
    tasks_dict: list[dict],
    max_context_chars: int = 8000,
) -> str:
    """
    Build context string from completed dependency outputs.

    Collects outputs from all tasks that the current task depends on,
    truncating if necessary to stay within the context budget.

    Args:
        plan: Current execution plan with task results
        task_idx: Index of the task needing context
        tasks_dict: Original task definitions (with dependencies field)
        max_context_chars: Maximum characters for combined context

    Returns:
        Formatted context string (empty if no dependencies or no outputs)
    """
    if task_idx >= len(tasks_dict):
        return ""

    deps = tasks_dict[task_idx].get("dependencies", [])
    if not deps:
        return ""

    context_parts = []
    total_chars = 0

    for dep_idx in deps:
        if dep_idx >= len(plan.tasks):
            continue
        dep_task = plan.tasks[dep_idx]
        if dep_task.status != TaskStatus.COMPLETED or not dep_task.output:
            continue

        header = f"[Output from: {dep_task.description}]"
        output = dep_task.output

        # Budget remaining for this entry
        remaining = max_context_chars - total_chars - len(header) - 4
        if remaining <= 0:
            break

        # Truncate output to fit within remaining budget
        if len(output) > remaining:
            output = output[:remaining] + "\n... (truncated)"

        context_parts.append(f"{header}\n{output}")
        total_chars += len(header) + len(output) + 2

    if not context_parts:
        return ""

    return "--- Prior task outputs ---\n" + "\n\n".join(context_parts) + "\n--- End prior outputs ---"


# ── V2 Execution Engine ──

def execute_plan_v2(
    plan: ExecutionPlan,
    brain_plan: dict,
    vault: Optional[KeyVault] = None,
    prompt_assembler=None,
    tracker=None,
    weight_vector=None,
    dispatch_fn: Optional[Callable] = None,
    max_parallel: int = 3,
) -> ExecutionPlan:
    """
    Execute a task plan with parallel groups, multi-agent dispatch,
    and context handoff.

    Upgrades over execute_plan():
    - Independent tasks run concurrently within parallel groups
    - Critical tasks can be dispatched to multiple agents
    - Completed outputs are passed as context to dependent tasks

    Args:
        plan: ExecutionPlan with tasks to execute
        brain_plan: The brain's original plan dict
        vault: Optional KeyVault for BYOK key retrieval
        prompt_assembler: Callable (desc, type, agent_id, context) -> str
        tracker: Optional CostTracker
        weight_vector: Weight mode or dict for ranking
        dispatch_fn: Optional dispatch override (for testing)
        max_parallel: Max concurrent tasks per group (default 3)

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

    # Identify parallel groups
    try:
        groups = identify_parallel_groups(tasks_dict)
    except ValueError as e:
        plan.status = "failed"
        plan.completed_at = time.time()
        for task in plan.tasks:
            task.status = TaskStatus.FAILED
            task.error = str(e)
        return plan

    registry = load_registry()
    weight_mode = weight_vector if isinstance(weight_vector, str) else "balanced"

    for group in groups:
        # Check if plan is already in a terminal state
        if plan.status in ("budget_exceeded", "failed"):
            break

        if len(group.task_indices) == 1:
            # Single task — execute directly (no thread overhead)
            idx = group.task_indices[0]
            _execute_single_in_group(
                plan, idx, tasks_dict, registry, weight_mode,
                weight_vector, vault, prompt_assembler, tracker,
                dispatch_fn,
            )
        else:
            # Multiple independent tasks — run in parallel
            with ThreadPoolExecutor(max_workers=min(max_parallel, len(group.task_indices))) as executor:
                futures = {}
                for idx in group.task_indices:
                    if idx >= len(plan.tasks):
                        continue
                    task = plan.tasks[idx]
                    if task.status == TaskStatus.SKIPPED:
                        continue

                    # Budget check before dispatching
                    estimated_cost = tasks_dict[idx].get("estimated_cost", 0.05) if idx < len(tasks_dict) else 0.05
                    budget_check = check_budget(plan, estimated_cost)
                    if not budget_check["allowed"]:
                        task.status = TaskStatus.SKIPPED
                        task.error = budget_check["reason"]
                        plan.status = "budget_exceeded"
                        continue

                    future = executor.submit(
                        _execute_single_in_group,
                        plan, idx, tasks_dict, registry, weight_mode,
                        weight_vector, vault, prompt_assembler, tracker,
                        dispatch_fn,
                    )
                    futures[future] = idx

                # Wait for all tasks in this group
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        future.result(timeout=120)
                    except Exception as e:
                        if idx < len(plan.tasks):
                            plan.tasks[idx].status = TaskStatus.FAILED
                            plan.tasks[idx].error = f"Execution error: {e}"

        # After group completes, check for failures and skip dependents
        for idx in group.task_indices:
            if idx < len(plan.tasks):
                task = plan.tasks[idx]
                if task.status in (TaskStatus.FAILED, TaskStatus.STUCK):
                    _skip_dependents(plan, idx, tasks_dict)

    # Final status
    if plan.status not in ("budget_exceeded",):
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


def _execute_single_in_group(
    plan: ExecutionPlan,
    idx: int,
    tasks_dict: list[dict],
    registry: list[dict],
    weight_mode: str,
    weight_vector,
    vault: Optional[KeyVault],
    prompt_assembler,
    tracker,
    dispatch_fn: Optional[Callable],
):
    """
    Execute a single task within a parallel group.

    Handles strategy selection, context building, multi-agent dispatch,
    and result recording.
    """
    if idx >= len(plan.tasks):
        return
    task = plan.tasks[idx]
    task_dict = tasks_dict[idx] if idx < len(tasks_dict) else {}

    if task.status == TaskStatus.SKIPPED:
        return

    # Budget check
    estimated_cost = task_dict.get("estimated_cost", 0.05)
    budget_check = check_budget(plan, estimated_cost)
    if not budget_check["allowed"]:
        task.status = TaskStatus.SKIPPED
        task.error = budget_check["reason"]
        return

    # Build context from dependency outputs
    context = build_task_context(plan, idx, tasks_dict)

    # Select dispatch strategy
    complexity = task_dict.get("complexity", "normal")
    budget_remaining = None
    if plan.budget_cap is not None:
        budget_remaining = plan.budget_cap - plan.total_cost_usd
    strategy, num_agents = select_strategy(
        task.task_type, weight_mode, complexity, budget_remaining
    )

    # Build agent pool
    chain = build_fallback_chain(
        task.assigned_agent, task.task_type,
        registry=registry,
        max_fallbacks=max(num_agents, 2),
        weight_vector=weight_vector,
        budget_remaining=budget_remaining,
        budget_cap=plan.budget_cap,
    )
    if not chain:
        task.status = TaskStatus.FAILED
        task.error = f"No agents available for '{task.assigned_agent}'"
        return

    # Build prompt (with context)
    if prompt_assembler:
        base_prompt = prompt_assembler(
            task.description, task.task_type,
            chain[0]["agent_id"],
            brain_plan_summary=task_dict.get("project_summary", ""),
        )
    else:
        base_prompt = task.description

    if context:
        full_prompt = f"{context}\n\n{base_prompt}"
    else:
        full_prompt = base_prompt

    # Dispatch
    task.status = TaskStatus.DISPATCHED

    if strategy == DispatchStrategy.SINGLE:
        # Single-agent with fallback chain (existing behavior)
        _dispatch_with_fallback(
            task, chain, full_prompt, plan, idx,
            vault, tracker, dispatch_fn,
        )
    else:
        # Multi-agent dispatch
        agents_to_use = chain[:num_agents]
        multi_result = dispatch_multi_agent(
            task, agents_to_use, strategy, full_prompt,
            user_id=plan.user_id, vault=vault,
            dispatch_fn=dispatch_fn,
        )
        _apply_multi_result(task, multi_result, plan, idx, tracker)

    # Update plan totals (thread-safe for simple additions)
    plan.total_input_tokens += task.input_tokens
    plan.total_output_tokens += task.output_tokens
    plan.total_cost_usd += task.cost_usd


def _dispatch_with_fallback(
    task: TaskExecution,
    chain: list[dict],
    prompt: str,
    plan: ExecutionPlan,
    idx: int,
    vault: Optional[KeyVault],
    tracker,
    dispatch_fn: Optional[Callable],
):
    """Single-agent dispatch with fallback chain (matches Phase 1 behavior)."""
    loop_state = LoopState(
        task_id=f"task-{idx}",
        max_attempts=task.max_attempts,
    )

    for agent_config in chain:
        loop_state.attempts += 1
        task.attempts += 1
        task.fallback_chain.append(agent_config["agent_id"])

        if dispatch_fn:
            response = dispatch_fn(
                task, prompt, "", agent_config, plan.user_id, vault
            )
        else:
            api_key = get_key_for_dispatch(
                plan.user_id, agent_config.get("provider", ""), vault=vault,
            )
            response = dispatch_single_task(
                task, prompt, agent_config=agent_config, api_key=api_key,
            )

        # Track tokens and cost
        task.input_tokens += response.input_tokens
        task.output_tokens += response.output_tokens
        task.total_tokens += response.total_tokens
        task.latency_ms += response.latency_ms
        task.provider_used = response.provider
        task.model_used = response.model_id

        pricing = agent_config.get("pricing")
        cost = 0.0
        if pricing and (response.input_tokens + response.output_tokens) > 0:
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
            task.attempt_records.append({
                "agent_id": agent_config["agent_id"],
                "provider": response.provider,
                "status": "failure",
                "error": response.error,
            })
            continue

        validation = validate_output(response.content, task.task_type, loop_state)
        loop_state.previous_outputs.append(response.content)
        task.validation = validation
        task.confidence_score = validation.confidence_score

        if validation.verdict in (ValidationVerdict.PASS, ValidationVerdict.LOW_CONFIDENCE):
            task.output = response.content
            task.status = TaskStatus.COMPLETED
            if validation.verdict == ValidationVerdict.LOW_CONFIDENCE:
                task.error = "; ".join(validation.issues)
            task.attempt_records.append({
                "agent_id": agent_config["agent_id"],
                "provider": response.provider,
                "status": "success",
                "confidence": validation.confidence_score,
            })
            return
        elif validation.verdict == ValidationVerdict.STUCK:
            task.status = TaskStatus.STUCK
            task.error = "; ".join(validation.issues)
            task.attempt_records.append({
                "agent_id": agent_config["agent_id"],
                "status": "stuck",
                "error": task.error,
            })
            return
        else:
            task.error = "; ".join(validation.issues)
            task.attempt_records.append({
                "agent_id": agent_config["agent_id"],
                "status": "failure",
                "error": task.error,
            })
            continue

    # All agents exhausted
    if task.status == TaskStatus.DISPATCHED:
        task.status = TaskStatus.FAILED
        if not task.error:
            task.error = "All agents in fallback chain failed."


def _apply_multi_result(
    task: TaskExecution,
    result: MultiAgentResult,
    plan: ExecutionPlan,
    idx: int,
    tracker,
):
    """Apply results from multi-agent dispatch to the task."""
    # Record all attempts
    for entry in result.all_responses:
        resp = entry["response"]
        task.attempt_records.append({
            "agent_id": entry["agent_id"],
            "provider": resp.provider,
            "status": "success" if resp.success else "failure",
            "confidence": entry.get("confidence", 0.0),
            "error": resp.error if not resp.success else "",
        })
        task.input_tokens += resp.input_tokens
        task.output_tokens += resp.output_tokens
        task.total_tokens += resp.total_tokens

    task.attempts = len(result.all_responses)

    if result.best_response and result.best_response.success:
        task.output = result.best_response.content
        task.status = TaskStatus.COMPLETED
        task.provider_used = result.best_response.provider
        task.model_used = result.best_response.model_id
        task.confidence_score = result.best_confidence
    else:
        task.status = TaskStatus.FAILED
        errors = [e["response"].error for e in result.all_responses if not e["response"].success]
        task.error = "; ".join(errors) if errors else "No agent produced a successful result."
