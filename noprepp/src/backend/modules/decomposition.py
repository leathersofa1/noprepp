"""
NOPREPP — Module J: Task Decomposition Transparency

Generates a detailed, user-readable preview of a task execution plan
*before* execution begins. Provides per-task cost estimates, agent
assignments, dependency visualization, and an approval gate.

Session 17: Internet scanner + browse-based rule learning + task
decomposition transparency.
"""

from typing import Optional
from dataclasses import dataclass, field

from .agent_registry import load_registry, rank_agents, resolve_weights
from .cost_estimator import estimate_plan_cost
from .explain_engine import DialConfig, explain_ranking


# ── Data Classes ──

@dataclass
class TaskPreview:
    """Preview of a single planned task before execution."""
    task_index: int
    description: str
    task_type: str
    assigned_agent_id: str
    assigned_agent_name: str
    estimated_cost_low: float
    estimated_cost_high: float
    estimated_tokens: int
    capability_match: float  # 0.0-1.0
    dependencies: list[int] = field(default_factory=list)
    fallback_agents: list[str] = field(default_factory=list)
    reasoning: str = ""
    risk_flag: str = ""  # empty or warning text


@dataclass
class PlanPreview:
    """Full plan preview for user approval before execution."""
    project_id: str
    plan_summary: str
    tasks: list[TaskPreview] = field(default_factory=list)
    total_cost_low: float = 0.0
    total_cost_high: float = 0.0
    total_tasks: int = 0
    unique_agents: int = 0
    dependency_chains: list[list[int]] = field(default_factory=list)
    risk_warnings: list[str] = field(default_factory=list)
    budget_cap: Optional[float] = None
    budget_ok: bool = True
    weight_mode: str = "balanced"
    approval_status: str = "pending"  # pending | approved | rejected | modified


# ── Plan Preview Builder ──

def build_plan_preview(
    brain_plan: dict,
    project_id: str,
    weight_mode: str = "balanced",
    budget_cap: Optional[float] = None,
    registry: Optional[list[dict]] = None,
) -> PlanPreview:
    """
    Build a detailed plan preview from a brain plan for user review.

    Args:
        brain_plan: Parsed brain response with 'tasks' list
        project_id: The project this plan belongs to
        weight_mode: Current dial mode
        budget_cap: Optional budget ceiling
        registry: Agent registry (loaded if None)

    Returns:
        PlanPreview with per-task details and risk analysis
    """
    if registry is None:
        registry = load_registry()

    tasks_raw = brain_plan.get("tasks", [])
    if not tasks_raw:
        return PlanPreview(
            project_id=project_id,
            plan_summary="Empty plan — no tasks to decompose.",
            weight_mode=weight_mode,
            budget_cap=budget_cap,
        )

    task_previews = []
    total_low = 0.0
    total_high = 0.0
    agent_set = set()
    risk_warnings = []

    for i, task in enumerate(tasks_raw):
        agent_id = task.get("recommended_agent", "unknown")
        est_cost = task.get("estimated_cost", 0.0)
        est_tokens = task.get("estimated_tokens", 0)
        task_type = task.get("task_type", "other")
        deps = task.get("dependencies", [])
        reasoning = task.get("reasoning", "")

        # Look up agent
        agent_info = _find_agent(agent_id, registry)
        agent_name = agent_info["display_name"] if agent_info else agent_id
        agent_set.add(agent_id)

        # Capability match
        cap_score = (
            agent_info.get("capabilities", {}).get(task_type, 0)
            if agent_info else 0
        )

        # Cost range
        cost_low = est_cost
        cost_high = est_cost * 1.5  # 50% buffer
        total_low += cost_low
        total_high += cost_high

        # Build fallback list
        fallbacks = _get_fallback_agents(
            task_type, agent_id, weight_mode, registry
        )

        # Risk flags
        risk_flag = ""
        if cap_score < 0.3 and cap_score > 0:
            risk_flag = f"Low capability ({cap_score:.2f}) for {task_type}"
            risk_warnings.append(
                f"Task {i}: {agent_name} has {risk_flag}."
            )
        elif cap_score == 0:
            risk_flag = f"No capability data for {task_type}"
            risk_warnings.append(
                f"Task {i}: {agent_name} has no capability score for "
                f"{task_type} — may not be ideal."
            )

        # Auto-generate reasoning if brain didn't provide it
        if not reasoning:
            reasoning = _auto_reasoning(agent_name, task_type, cap_score, weight_mode)

        preview = TaskPreview(
            task_index=i,
            description=task.get("description", ""),
            task_type=task_type,
            assigned_agent_id=agent_id,
            assigned_agent_name=agent_name,
            estimated_cost_low=round(cost_low, 6),
            estimated_cost_high=round(cost_high, 6),
            estimated_tokens=est_tokens,
            capability_match=cap_score,
            dependencies=deps,
            fallback_agents=fallbacks,
            reasoning=reasoning,
            risk_flag=risk_flag,
        )
        task_previews.append(preview)

    # Budget check
    budget_ok = True
    if budget_cap is not None and total_high > budget_cap:
        budget_ok = False
        risk_warnings.append(
            f"Estimated high cost (${total_high:.4f}) may exceed "
            f"budget cap (${budget_cap:.2f})."
        )

    # Agent concentration warning
    for aid in agent_set:
        count = sum(1 for t in task_previews if t.assigned_agent_id == aid)
        if count > len(task_previews) * 0.6 and len(task_previews) > 2:
            name = _find_agent(aid, registry)
            name = name["display_name"] if name else aid
            risk_warnings.append(
                f"{name} handles {count}/{len(task_previews)} tasks — "
                "high concentration risk."
            )

    # Dependency chains
    chains = _find_dependency_chains(tasks_raw)

    # Summary
    mode_labels = {
        "budget": "cost savings",
        "balanced": "balanced tradeoffs",
        "quality": "output quality",
        "speed": "fast response",
    }
    mode_label = mode_labels.get(weight_mode, weight_mode)

    summary = (
        f"{len(task_previews)} tasks across {len(agent_set)} agents, "
        f"optimized for {mode_label}. "
        f"Estimated cost: ${total_low:.4f}–${total_high:.4f}."
    )
    if budget_cap is not None:
        summary += f" Budget cap: ${budget_cap:.2f}."

    return PlanPreview(
        project_id=project_id,
        plan_summary=summary,
        tasks=task_previews,
        total_cost_low=round(total_low, 6),
        total_cost_high=round(total_high, 6),
        total_tasks=len(task_previews),
        unique_agents=len(agent_set),
        dependency_chains=chains,
        risk_warnings=risk_warnings,
        budget_cap=budget_cap,
        budget_ok=budget_ok,
        weight_mode=weight_mode,
    )


# ── Approval Gate ──

def validate_approval(
    preview: PlanPreview,
    approval: str,
    modifications: Optional[dict] = None,
) -> dict:
    """
    Process user's approval decision for a plan preview.

    Args:
        preview: The plan preview that was shown to the user
        approval: "approved" | "rejected" | "modified"
        modifications: Optional dict of changes if approval == "modified"

    Returns:
        dict with approval_status, plan (possibly modified), notes
    """
    if approval == "approved":
        preview.approval_status = "approved"
        return {
            "approval_status": "approved",
            "plan_ready": True,
            "notes": "Plan approved. Ready for execution.",
        }

    if approval == "rejected":
        preview.approval_status = "rejected"
        return {
            "approval_status": "rejected",
            "plan_ready": False,
            "notes": "Plan rejected by user. Execution will not proceed.",
        }

    if approval == "modified" and modifications:
        preview.approval_status = "modified"
        applied = _apply_modifications(preview, modifications)
        return {
            "approval_status": "modified",
            "plan_ready": True,
            "modifications_applied": applied,
            "notes": f"Plan modified: {len(applied)} changes applied.",
        }

    return {
        "approval_status": "invalid",
        "plan_ready": False,
        "notes": "Invalid approval status. Use: approved, rejected, or modified.",
    }


def _apply_modifications(preview: PlanPreview, mods: dict) -> list[str]:
    """Apply user modifications to a plan preview."""
    applied = []

    # Agent reassignment: {"reassign": {task_index: new_agent_id}}
    reassignments = mods.get("reassign", {})
    for idx_str, new_agent_id in reassignments.items():
        idx = int(idx_str)
        for task in preview.tasks:
            if task.task_index == idx:
                old = task.assigned_agent_name
                task.assigned_agent_id = new_agent_id
                # Try to resolve name
                registry = load_registry()
                agent = _find_agent(new_agent_id, registry)
                task.assigned_agent_name = (
                    agent["display_name"] if agent else new_agent_id
                )
                applied.append(
                    f"Task {idx}: reassigned from {old} to "
                    f"{task.assigned_agent_name}"
                )
                break

    # Remove tasks: {"remove": [task_index, ...]}
    removals = mods.get("remove", [])
    if removals:
        preview.tasks = [
            t for t in preview.tasks if t.task_index not in removals
        ]
        applied.append(f"Removed tasks: {removals}")

    return applied


# ── Serialization ──

def preview_to_dict(preview: PlanPreview) -> dict:
    """Convert a PlanPreview to a JSON-serializable dict."""
    return {
        "project_id": preview.project_id,
        "plan_summary": preview.plan_summary,
        "tasks": [
            {
                "task_index": t.task_index,
                "description": t.description,
                "task_type": t.task_type,
                "assigned_agent_id": t.assigned_agent_id,
                "assigned_agent_name": t.assigned_agent_name,
                "estimated_cost_low": t.estimated_cost_low,
                "estimated_cost_high": t.estimated_cost_high,
                "estimated_tokens": t.estimated_tokens,
                "capability_match": t.capability_match,
                "dependencies": t.dependencies,
                "fallback_agents": t.fallback_agents,
                "reasoning": t.reasoning,
                "risk_flag": t.risk_flag,
            }
            for t in preview.tasks
        ],
        "total_cost_low": preview.total_cost_low,
        "total_cost_high": preview.total_cost_high,
        "total_tasks": preview.total_tasks,
        "unique_agents": preview.unique_agents,
        "dependency_chains": preview.dependency_chains,
        "risk_warnings": preview.risk_warnings,
        "budget_cap": preview.budget_cap,
        "budget_ok": preview.budget_ok,
        "weight_mode": preview.weight_mode,
        "approval_status": preview.approval_status,
    }


# ── Helpers ──

def _find_agent(agent_id: str, registry: list[dict]) -> Optional[dict]:
    """Look up agent by ID in registry."""
    for a in registry:
        if a["agent_id"] == agent_id:
            return a
    return None


def _get_fallback_agents(
    task_type: str,
    primary_agent_id: str,
    weight_mode: str,
    registry: list[dict],
    max_fallbacks: int = 2,
) -> list[str]:
    """Get fallback agent names for a task type, excluding the primary."""
    ranked = rank_agents(
        task_type=task_type,
        weight_vector=weight_mode,
        registry=registry,
    )
    fallbacks = []
    for agent in ranked:
        if agent["agent_id"] != primary_agent_id:
            fallbacks.append(agent["display_name"])
            if len(fallbacks) >= max_fallbacks:
                break
    return fallbacks


def _auto_reasoning(
    agent_name: str,
    task_type: str,
    cap_score: float,
    weight_mode: str,
) -> str:
    """Generate automatic reasoning when brain didn't provide one."""
    mode_labels = {
        "budget": "cost efficiency",
        "balanced": "a balance of capability, cost, and speed",
        "quality": "output quality",
        "speed": "fast response time",
    }
    mode_desc = mode_labels.get(weight_mode, weight_mode)

    if cap_score >= 0.8:
        return (
            f"{agent_name} selected for {task_type.replace('_', ' ')} — "
            f"strong capability match ({cap_score:.2f}), "
            f"optimized for {mode_desc}."
        )
    elif cap_score >= 0.5:
        return (
            f"{agent_name} selected for {task_type.replace('_', ' ')} — "
            f"good capability match ({cap_score:.2f}), "
            f"optimized for {mode_desc}."
        )
    else:
        return (
            f"{agent_name} selected for {task_type.replace('_', ' ')} — "
            f"selected primarily for {mode_desc} "
            f"(capability: {cap_score:.2f})."
        )


def _find_dependency_chains(tasks: list[dict]) -> list[list[int]]:
    """
    Find linear dependency chains in the task list.

    Returns list of chains, where each chain is a list of task indices
    that must execute sequentially.
    """
    if not tasks:
        return []

    # Build adjacency: task_index -> list of dependents
    n = len(tasks)
    dependents = {i: [] for i in range(n)}
    has_deps = set()

    for i, task in enumerate(tasks):
        for dep in task.get("dependencies", []):
            if 0 <= dep < n:
                dependents[dep].append(i)
                has_deps.add(i)

    # Find chain starts (tasks with no dependencies)
    starts = [i for i in range(n) if i not in has_deps]
    if not starts:
        starts = list(range(n))  # fallback: treat all as starts

    chains = []
    visited = set()

    for start in starts:
        chain = [start]
        visited.add(start)
        current = start
        while dependents[current]:
            # Follow first dependent
            next_task = dependents[current][0]
            if next_task in visited:
                break
            chain.append(next_task)
            visited.add(next_task)
            current = next_task
        if len(chain) > 1:
            chains.append(chain)

    return chains
