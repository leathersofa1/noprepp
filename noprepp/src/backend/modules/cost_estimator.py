"""
NOPREPP — Module C: Cost Estimator

Estimates token usage and cost for task plans.
Uses heuristic token estimates from Spec Appendix B.
"""

from typing import Optional

# Token estimation heuristics (from Spec Appendix B)
# Format: task_type -> (input_tokens_low, input_tokens_high, output_tokens_low, output_tokens_high)
TOKEN_HEURISTICS = {
    "code_generation": (500, 5000, 1000, 10000),
    "debugging": (2000, 8000, 1000, 5000),
    "testing": (500, 1500, 1000, 3000),
    "documentation": (1000, 3000, 2000, 8000),
    "review": (2000, 10000, 1000, 3000),
    "design": (500, 2000, 1000, 5000),
    "refactoring": (2000, 5000, 2000, 8000),
    "other": (500, 3000, 500, 3000),
}

# Complexity multipliers
COMPLEXITY_MULTIPLIERS = {
    "simple": 0.5,
    "moderate": 1.0,
    "complex": 2.0,
}


def estimate_tokens(
    task_type: str,
    complexity: str = "moderate",
) -> dict:
    """
    Estimate token usage for a single task.

    Returns:
        dict with input_tokens, output_tokens (mid-range estimates)
    """
    heuristic = TOKEN_HEURISTICS.get(task_type, TOKEN_HEURISTICS["other"])
    multiplier = COMPLEXITY_MULTIPLIERS.get(complexity, 1.0)

    input_low, input_high, output_low, output_high = heuristic

    # Use midpoint as base estimate, apply complexity multiplier
    input_est = int(((input_low + input_high) / 2) * multiplier)
    output_est = int(((output_low + output_high) / 2) * multiplier)

    return {
        "input_tokens": input_est,
        "output_tokens": output_est,
        "total_tokens": input_est + output_est,
    }


def estimate_cost(
    task_type: str,
    agent_pricing: dict,
    complexity: str = "moderate",
) -> dict:
    """
    Estimate cost for a single task with a specific agent.

    Args:
        task_type: e.g., "code_generation"
        agent_pricing: {"input_per_million": X, "output_per_million": Y}
        complexity: "simple" | "moderate" | "complex"

    Returns:
        dict with cost_low, cost_mid, cost_high (in USD)
    """
    tokens = estimate_tokens(task_type, complexity)

    input_price = agent_pricing.get("input_per_million", 0)
    output_price = agent_pricing.get("output_per_million", 0)

    mid_cost = (
        (tokens["input_tokens"] / 1_000_000 * input_price)
        + (tokens["output_tokens"] / 1_000_000 * output_price)
    )

    return {
        "cost_low": round(mid_cost * 0.7, 6),
        "cost_mid": round(mid_cost, 6),
        "cost_high": round(mid_cost * 1.5, 6),
        "estimated_tokens": tokens["total_tokens"],
    }


def estimate_plan_cost(
    tasks: list[dict],
    agent_registry: list[dict],
) -> dict:
    """
    Estimate total cost for a full task plan.

    Args:
        tasks: List of planned tasks, each with "task_type" and "recommended_agent"
        agent_registry: Full agent registry to look up pricing

    Returns:
        dict with total_low, total_high, per_task breakdown
    """
    # Build agent lookup
    agents_by_id = {a["agent_id"]: a for a in agent_registry}

    total_low = 0.0
    total_high = 0.0
    per_task = []

    for i, task in enumerate(tasks):
        task_type = task.get("task_type", "other")
        agent_id = task.get("recommended_agent", "")

        agent = agents_by_id.get(agent_id)
        if agent is None:
            # Unknown agent — use conservative estimate
            pricing = {"input_per_million": 5.0, "output_per_million": 15.0}
        else:
            pricing = agent.get("pricing", {"input_per_million": 5.0, "output_per_million": 15.0})

        est = estimate_cost(task_type, pricing)

        per_task.append({
            "task_index": i,
            "task_type": task_type,
            "agent_id": agent_id,
            "estimated_tokens": est["estimated_tokens"],
            "cost_low": est["cost_low"],
            "cost_mid": est["cost_mid"],
            "cost_high": est["cost_high"],
        })

        total_low += est["cost_low"]
        total_high += est["cost_high"]

    return {
        "total_low": round(total_low, 4),
        "total_high": round(total_high, 4),
        "per_task": per_task,
    }
