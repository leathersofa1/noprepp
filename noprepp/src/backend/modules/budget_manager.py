"""
NOPREPP — Module I: Budget Manager

Budget cap enforcement with progressive cost estimation, re-planning
to cheaper agents, warning thresholds, and cost savings summary.

Phase 2, Session 15.

Key features:
- Progressive cost estimation: estimate total project cost before execution
- Budget warning thresholds: 50% (caution), 70% (warning), 90% (critical)
- Re-planning: when budget is tight, swap expensive agents for cheaper ones
- Hard ceiling: execution stops when cap is reached
- Cost savings summary: compare multi-agent cost vs single-agent baseline
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .agent_registry import load_registry, rank_agents, get_agent


# ── Budget Status ──

class BudgetStatus(str, Enum):
    """Budget health indicator."""
    OK = "ok"                  # < 50% spent
    CAUTION = "caution"        # 50-70% spent
    WARNING = "warning"        # 70-90% spent
    CRITICAL = "critical"      # > 90% spent
    EXCEEDED = "exceeded"      # 100% spent


@dataclass
class BudgetState:
    """Current budget state for a project."""
    budget_cap: Optional[float] = None
    spent: float = 0.0
    estimated_remaining_cost: float = 0.0
    status: BudgetStatus = BudgetStatus.OK
    tasks_completed: int = 0
    tasks_remaining: int = 0
    warning_message: Optional[str] = None
    replanned: bool = False  # Whether we've already re-planned to cheaper agents

    @property
    def remaining(self) -> Optional[float]:
        """Budget remaining. None if no cap set."""
        if self.budget_cap is None:
            return None
        return max(0.0, self.budget_cap - self.spent)

    @property
    def spent_pct(self) -> float:
        """Percentage of budget spent. 0.0 if no cap."""
        if not self.budget_cap or self.budget_cap <= 0:
            return 0.0
        return min(100.0, round(self.spent / self.budget_cap * 100, 1))

    @property
    def will_exceed(self) -> bool:
        """Whether estimated remaining cost exceeds remaining budget."""
        if self.budget_cap is None:
            return False
        return self.spent + self.estimated_remaining_cost > self.budget_cap


@dataclass
class CostEstimate:
    """Pre-execution cost estimate for a task."""
    task_index: int
    agent_id: str
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cheaper_alternative: Optional[str] = None  # Agent ID of a cheaper option
    cheaper_cost_usd: float = 0.0


@dataclass
class CostSavingsSummary:
    """Post-execution cost comparison."""
    actual_cost: float = 0.0
    single_agent_cost: float = 0.0  # What it would cost with most expensive agent
    cheapest_single_cost: float = 0.0  # What it would cost with cheapest agent
    savings_vs_expensive: float = 0.0  # Savings compared to most expensive
    savings_pct: float = 0.0
    agents_used: list[str] = field(default_factory=list)
    total_tasks: int = 0
    avg_cost_per_task: float = 0.0


# ── Budget Thresholds ──

BUDGET_THRESHOLDS = {
    BudgetStatus.CAUTION: 0.50,   # 50% spent
    BudgetStatus.WARNING: 0.70,   # 70% spent
    BudgetStatus.CRITICAL: 0.90,  # 90% spent
    BudgetStatus.EXCEEDED: 1.00,  # 100% spent
}


def compute_budget_status(spent: float, budget_cap: Optional[float]) -> BudgetStatus:
    """
    Determine budget health status from spend and cap.

    Args:
        spent: Amount spent so far
        budget_cap: Budget ceiling (None = no limit)

    Returns:
        BudgetStatus enum value
    """
    if budget_cap is None or budget_cap <= 0:
        return BudgetStatus.OK

    ratio = spent / budget_cap

    if ratio >= BUDGET_THRESHOLDS[BudgetStatus.EXCEEDED]:
        return BudgetStatus.EXCEEDED
    elif ratio >= BUDGET_THRESHOLDS[BudgetStatus.CRITICAL]:
        return BudgetStatus.CRITICAL
    elif ratio >= BUDGET_THRESHOLDS[BudgetStatus.WARNING]:
        return BudgetStatus.WARNING
    elif ratio >= BUDGET_THRESHOLDS[BudgetStatus.CAUTION]:
        return BudgetStatus.CAUTION
    else:
        return BudgetStatus.OK


# ── Cost Estimation ──

def estimate_task_cost(
    agent_id: str,
    estimated_tokens: int = 0,
    registry: Optional[list[dict]] = None,
) -> float:
    """
    Estimate cost for a single task based on agent pricing and token estimate.

    Uses a 30/70 input/output token split heuristic when only total tokens given.
    Falls back to $0.05 default when no pricing data available.

    Args:
        agent_id: Agent identifier from registry
        estimated_tokens: Estimated total tokens for the task
        registry: Optional pre-loaded registry

    Returns:
        Estimated cost in USD
    """
    if registry is None:
        registry = load_registry()

    agent = get_agent(agent_id, registry)
    if not agent:
        return 0.05  # Conservative default

    pricing = agent.get("pricing")
    if not pricing:
        return 0.05

    if estimated_tokens <= 0:
        # Default token estimate based on max_output
        estimated_tokens = min(agent.get("max_output", 4096), 4096)

    # Heuristic: 30% input, 70% output tokens
    input_tokens = int(estimated_tokens * 0.3)
    output_tokens = int(estimated_tokens * 0.7)

    cost = (
        (input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
        + (output_tokens / 1_000_000) * pricing.get("output_per_million", 0)
    )
    return round(cost, 6)


def estimate_plan_cost(
    tasks: list[dict],
    registry: Optional[list[dict]] = None,
) -> list[CostEstimate]:
    """
    Estimate total cost for a plan before execution.

    For each task, computes estimated cost from agent pricing and token estimates.
    Also identifies cheaper alternatives from the registry.

    Args:
        tasks: List of task dicts from brain plan
        registry: Optional pre-loaded registry

    Returns:
        List of CostEstimate objects
    """
    if registry is None:
        registry = load_registry()

    estimates = []
    for i, task in enumerate(tasks):
        agent_id = task.get("recommended_agent", "")
        estimated_tokens = task.get("estimated_tokens", 0)
        task_type = task.get("task_type", "other")

        est_cost = estimate_task_cost(agent_id, estimated_tokens, registry)

        # Find cheaper alternative
        cheaper_id, cheaper_cost = _find_cheaper_alternative(
            agent_id, task_type, estimated_tokens, registry
        )

        estimates.append(CostEstimate(
            task_index=i,
            agent_id=agent_id,
            estimated_input_tokens=int(estimated_tokens * 0.3) if estimated_tokens > 0 else 0,
            estimated_output_tokens=int(estimated_tokens * 0.7) if estimated_tokens > 0 else 0,
            estimated_cost_usd=est_cost,
            cheaper_alternative=cheaper_id,
            cheaper_cost_usd=cheaper_cost,
        ))

    return estimates


def _find_cheaper_alternative(
    current_agent_id: str,
    task_type: str,
    estimated_tokens: int,
    registry: list[dict],
) -> tuple[Optional[str], float]:
    """
    Find a cheaper agent that can handle the same task type.

    Returns:
        Tuple of (agent_id, estimated_cost) or (None, 0.0) if no cheaper option.
    """
    current_cost = estimate_task_cost(current_agent_id, estimated_tokens, registry)

    # Rank by budget mode (heavily weights cost)
    ranked = rank_agents(
        task_type=task_type,
        weight_vector={"capability": 0.2, "cost": 0.7, "speed": 0.1},
        registry=registry,
    )

    for candidate in ranked:
        cid = candidate["agent_id"]
        if cid == current_agent_id:
            continue
        cand_cost = estimate_task_cost(cid, estimated_tokens, registry)
        # Must be at least 20% cheaper and still have reasonable capability
        cap_score = candidate.get("_capability_score", 0)
        if cand_cost < current_cost * 0.8 and cap_score >= 0.4:
            return cid, cand_cost

    return None, 0.0


# ── Re-planning ──

def replan_to_cheaper_agents(
    tasks: list[dict],
    budget_remaining: float,
    registry: Optional[list[dict]] = None,
) -> list[dict]:
    """
    Re-plan tasks to use cheaper agents when budget is tight.

    Strategy: for each pending task, if the current agent's estimated cost
    exceeds what we can afford (equal share of remaining budget), swap to
    the cheapest viable alternative.

    Args:
        tasks: List of task dicts (modified in place)
        budget_remaining: Budget dollars remaining
        registry: Optional pre-loaded registry

    Returns:
        Modified tasks list with updated recommended_agent fields.
        Also returns the list (for convenience, though it modifies in place).
    """
    if registry is None:
        registry = load_registry()

    n_pending = len(tasks)
    if n_pending == 0:
        return tasks

    per_task_budget = budget_remaining / n_pending
    swapped = []

    for i, task in enumerate(tasks):
        agent_id = task.get("recommended_agent", "")
        estimated_tokens = task.get("estimated_tokens", 0)
        task_type = task.get("task_type", "other")

        est_cost = estimate_task_cost(agent_id, estimated_tokens, registry)

        if est_cost > per_task_budget:
            # Find cheapest agent that can handle this task type
            ranked = rank_agents(
                task_type=task_type,
                weight_vector={"capability": 0.2, "cost": 0.7, "speed": 0.1},
                registry=registry,
            )
            for candidate in ranked:
                cid = candidate["agent_id"]
                cand_cost = estimate_task_cost(cid, estimated_tokens, registry)
                cap_score = candidate.get("_capability_score", 0)
                if cand_cost <= per_task_budget and cap_score >= 0.3:
                    task["recommended_agent"] = cid
                    task["_replanned_from"] = agent_id
                    task["_replanned_cost"] = cand_cost
                    swapped.append({
                        "task_index": i,
                        "original_agent": agent_id,
                        "new_agent": cid,
                        "original_cost": est_cost,
                        "new_cost": cand_cost,
                    })
                    break

    return tasks


# ── Budget Gate ──

def check_budget_gate(
    budget_state: BudgetState,
    next_task_cost: float,
) -> dict:
    """
    Pre-execution budget gate check. More sophisticated than the basic
    check_budget() in task_executor.py — considers thresholds and provides
    actionable guidance.

    Returns:
        dict with:
        - allowed: bool
        - status: BudgetStatus
        - message: str (human-readable)
        - action: str (proceed | replan | halt)
    """
    if budget_state.budget_cap is None:
        return {
            "allowed": True,
            "status": BudgetStatus.OK.value,
            "message": "No budget cap set.",
            "action": "proceed",
        }

    remaining = budget_state.remaining
    if remaining is None:
        remaining = 0.0

    status = compute_budget_status(budget_state.spent, budget_state.budget_cap)

    # Hard ceiling
    if remaining <= 0:
        return {
            "allowed": False,
            "status": BudgetStatus.EXCEEDED.value,
            "message": f"Budget exhausted. Cap: ${budget_state.budget_cap:.4f}, "
                       f"Spent: ${budget_state.spent:.4f}.",
            "action": "halt",
        }

    # Next task would exceed cap
    if next_task_cost > remaining:
        return {
            "allowed": False,
            "status": status.value,
            "message": f"Next task costs ~${next_task_cost:.4f} but only "
                       f"${remaining:.4f} remains.",
            "action": "replan" if not budget_state.replanned else "halt",
        }

    # Warning thresholds
    if status == BudgetStatus.CRITICAL:
        return {
            "allowed": True,
            "status": status.value,
            "message": f"Budget critical: {budget_state.spent_pct}% spent "
                       f"(${remaining:.4f} remaining). "
                       f"Consider re-planning to cheaper agents.",
            "action": "replan" if not budget_state.replanned else "proceed",
        }

    if status == BudgetStatus.WARNING:
        return {
            "allowed": True,
            "status": status.value,
            "message": f"Budget warning: {budget_state.spent_pct}% spent "
                       f"(${remaining:.4f} remaining).",
            "action": "proceed",
        }

    if status == BudgetStatus.CAUTION:
        return {
            "allowed": True,
            "status": status.value,
            "message": f"Budget caution: {budget_state.spent_pct}% spent.",
            "action": "proceed",
        }

    return {
        "allowed": True,
        "status": status.value,
        "message": f"Budget OK: ${remaining:.4f} remaining.",
        "action": "proceed",
    }


# ── Budget-Aware Execution Wrapper ──

def update_budget_state(
    state: BudgetState,
    task_cost: float,
    tasks_remaining: int,
    estimated_remaining_cost: float = 0.0,
) -> BudgetState:
    """
    Update budget state after a task completes.

    Args:
        state: Current budget state
        task_cost: Cost of the just-completed task
        tasks_remaining: Number of tasks left
        estimated_remaining_cost: Estimated cost of remaining tasks

    Returns:
        Updated BudgetState
    """
    state.spent += task_cost
    state.spent = round(state.spent, 6)
    state.tasks_completed += 1
    state.tasks_remaining = tasks_remaining
    state.estimated_remaining_cost = estimated_remaining_cost
    state.status = compute_budget_status(state.spent, state.budget_cap)

    # Generate warning message
    if state.status == BudgetStatus.CRITICAL:
        state.warning_message = (
            f"Budget critical: {state.spent_pct}% spent. "
            f"Only ${state.remaining:.4f} remaining for {tasks_remaining} tasks."
        )
    elif state.status == BudgetStatus.WARNING:
        state.warning_message = (
            f"Budget warning: {state.spent_pct}% spent. "
            f"${state.remaining:.4f} remaining."
        )
    elif state.status == BudgetStatus.EXCEEDED:
        state.warning_message = "Budget exceeded. Halting execution."
    else:
        state.warning_message = None

    return state


# ── Cost Savings Summary ──

def compute_savings_summary(
    task_results: list[dict],
    registry: Optional[list[dict]] = None,
) -> CostSavingsSummary:
    """
    Compute cost savings summary after execution completes.

    Compares actual multi-agent cost against:
    1. Most expensive single agent (upper bound)
    2. Cheapest single agent (lower bound)

    Args:
        task_results: List of dicts with at least:
            - input_tokens: int
            - output_tokens: int
            - cost_usd: float
            - agent_id: str (optional)
        registry: Optional pre-loaded registry

    Returns:
        CostSavingsSummary
    """
    if registry is None:
        registry = load_registry()

    if not task_results:
        return CostSavingsSummary()

    # Actual cost
    actual_cost = sum(t.get("cost_usd", 0.0) for t in task_results)
    agents_used = list(set(t.get("agent_id", "") for t in task_results if t.get("agent_id")))
    total_tasks = len(task_results)

    # Find most expensive and cheapest agents
    if not registry:
        return CostSavingsSummary(
            actual_cost=round(actual_cost, 6),
            agents_used=agents_used,
            total_tasks=total_tasks,
            avg_cost_per_task=round(actual_cost / max(total_tasks, 1), 6),
        )

    max_input_price = max(
        (a.get("pricing", {}).get("input_per_million", 0) for a in registry), default=0
    )
    max_output_price = max(
        (a.get("pricing", {}).get("output_per_million", 0) for a in registry), default=0
    )
    min_input_price = min(
        (a.get("pricing", {}).get("input_per_million", 0) for a in registry
         if a.get("pricing", {}).get("input_per_million", 0) > 0),
        default=0,
    )
    min_output_price = min(
        (a.get("pricing", {}).get("output_per_million", 0) for a in registry
         if a.get("pricing", {}).get("output_per_million", 0) > 0),
        default=0,
    )

    # What it would cost with most/least expensive agent
    single_expensive = 0.0
    single_cheapest = 0.0
    for t in task_results:
        inp = t.get("input_tokens", 0)
        out = t.get("output_tokens", 0)
        single_expensive += (inp / 1_000_000) * max_input_price + (out / 1_000_000) * max_output_price
        single_cheapest += (inp / 1_000_000) * min_input_price + (out / 1_000_000) * min_output_price

    savings = single_expensive - actual_cost
    savings_pct = round(savings / single_expensive * 100, 1) if single_expensive > 0 else 0.0

    return CostSavingsSummary(
        actual_cost=round(actual_cost, 6),
        single_agent_cost=round(single_expensive, 6),
        cheapest_single_cost=round(single_cheapest, 6),
        savings_vs_expensive=round(max(0, savings), 6),
        savings_pct=max(0.0, savings_pct),
        agents_used=agents_used,
        total_tasks=total_tasks,
        avg_cost_per_task=round(actual_cost / max(total_tasks, 1), 6),
    )


# ── Budget Endpoints Helper ──

def get_budget_overview(
    budget_cap: Optional[float],
    spent: float,
    tasks_completed: int,
    tasks_remaining: int,
    plan_estimates: Optional[list[CostEstimate]] = None,
) -> dict:
    """
    Build a budget overview dict suitable for API responses.

    Args:
        budget_cap: Budget ceiling
        spent: Amount spent
        tasks_completed: Tasks finished
        tasks_remaining: Tasks left
        plan_estimates: Optional pre-execution cost estimates

    Returns:
        dict with budget state, thresholds, and projections
    """
    status = compute_budget_status(spent, budget_cap)
    remaining = max(0.0, budget_cap - spent) if budget_cap else None

    estimated_total = spent
    if plan_estimates:
        estimated_total += sum(e.estimated_cost_usd for e in plan_estimates)

    overview = {
        "budget_cap": budget_cap,
        "spent": round(spent, 6),
        "remaining": round(remaining, 6) if remaining is not None else None,
        "spent_pct": round(spent / budget_cap * 100, 1) if budget_cap and budget_cap > 0 else 0.0,
        "status": status.value,
        "tasks_completed": tasks_completed,
        "tasks_remaining": tasks_remaining,
        "estimated_total": round(estimated_total, 6),
        "will_exceed": estimated_total > budget_cap if budget_cap else False,
    }

    # Threshold markers for UI
    if budget_cap:
        overview["thresholds"] = {
            "caution": round(budget_cap * BUDGET_THRESHOLDS[BudgetStatus.CAUTION], 6),
            "warning": round(budget_cap * BUDGET_THRESHOLDS[BudgetStatus.WARNING], 6),
            "critical": round(budget_cap * BUDGET_THRESHOLDS[BudgetStatus.CRITICAL], 6),
        }

    return overview
