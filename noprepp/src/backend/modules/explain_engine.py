"""
NOPREPP — Module I: Explain Engine

Generates plain-language explanations of agent selection decisions,
routing tradeoffs, and cost/quality/speed implications.

Session 16: Quality/Speed/Cost dial + Explain Mode.
"""

from typing import Optional

from .agent_registry import (
    load_registry, rank_agents, resolve_weights,
    WEIGHT_PRESETS, compute_cost_score, compute_speed_score,
)


# ── Dial Configuration ──

class DialConfig:
    """
    Project-level or task-level quality/speed/cost dial configuration.

    Wraps weight vector resolution and provides named-mode semantics
    for the UI dial component.
    """

    VALID_MODES = ("budget", "balanced", "quality", "speed", "custom")

    def __init__(
        self,
        mode: str = "balanced",
        custom_weights: Optional[dict] = None,
        lock_weights: bool = False,
    ):
        if mode not in self.VALID_MODES:
            mode = "balanced"
        self.mode = mode
        self.lock_weights = lock_weights

        if mode == "custom" and custom_weights:
            self.weights = resolve_weights(custom_weights)
        else:
            self.weights = resolve_weights(mode)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "weights": self.weights,
            "lock_weights": self.lock_weights,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DialConfig":
        return cls(
            mode=data.get("mode", "balanced"),
            custom_weights=data.get("custom_weights") or data.get("weights"),
            lock_weights=data.get("lock_weights", False),
        )


# ── Explain: Agent Ranking ──

def explain_ranking(
    task_type: str,
    mode_or_weights=None,
    budget_remaining: Optional[float] = None,
    budget_cap: Optional[float] = None,
    lock_weights: bool = False,
    top_n: int = 3,
    registry: Optional[list[dict]] = None,
) -> dict:
    """
    Generate a plain-language explanation of agent ranking for a task.

    Returns:
        dict with:
            - chosen_agent: best agent info
            - alternatives: next-best agents with tradeoff explanations
            - reasoning: plain-language why the chosen agent is best
            - weights_used: the resolved weight vector
            - mode: the constraint mode applied
            - dial_impact: how changing the dial would change the result
    """
    if registry is None:
        registry = load_registry()

    # Resolve mode name
    if isinstance(mode_or_weights, dict):
        mode_name = "custom"
    elif isinstance(mode_or_weights, str) and mode_or_weights in WEIGHT_PRESETS:
        mode_name = mode_or_weights
    else:
        mode_name = mode_or_weights or "balanced"

    ranked = rank_agents(
        task_type=task_type,
        weight_vector=mode_or_weights,
        budget_remaining=budget_remaining,
        budget_cap=budget_cap,
        lock_weights=lock_weights,
        registry=registry,
    )

    if not ranked:
        return {
            "chosen_agent": None,
            "alternatives": [],
            "reasoning": "No agents available for this task type.",
            "weights_used": resolve_weights(mode_or_weights),
            "mode": mode_name,
            "dial_impact": {},
        }

    chosen = ranked[0]
    alternatives = ranked[1:top_n]

    # Build plain-language reasoning
    reasoning = _build_reasoning(chosen, task_type, mode_name)

    # Build alternative explanations
    alt_explanations = [
        _build_alternative_explanation(alt, chosen, mode_name)
        for alt in alternatives
    ]

    # Build dial impact analysis
    dial_impact = _build_dial_impact(
        task_type, chosen, registry, mode_name,
    )

    return {
        "chosen_agent": {
            "agent_id": chosen["agent_id"],
            "display_name": chosen["display_name"],
            "combined_score": chosen.get("_combined_score", 0),
            "capability_score": chosen.get("_capability_score", 0),
            "cost_score": chosen.get("_cost_score", 0),
            "speed_score": chosen.get("_speed_score", 0),
        },
        "alternatives": alt_explanations,
        "reasoning": reasoning,
        "weights_used": chosen.get("_weights_used", {}),
        "mode": mode_name,
        "dial_impact": dial_impact,
    }


def _build_reasoning(agent: dict, task_type: str, mode: str) -> str:
    """Build plain-language explanation of why this agent was chosen."""
    name = agent["display_name"]
    cap = agent.get("_capability_score", 0)
    cost = agent.get("_cost_score", 0)
    speed = agent.get("_speed_score", 0)
    combined = agent.get("_combined_score", 0)

    # Identify the agent's strongest dimension
    scores = {"capability": cap, "cost-efficiency": cost, "speed": speed}
    best_dim = max(scores, key=scores.get)

    mode_descriptions = {
        "budget": "prioritizing cost savings",
        "balanced": "balancing capability, cost, and speed",
        "quality": "prioritizing output quality",
        "speed": "prioritizing fast response time",
        "custom": "using your custom weight settings",
    }
    mode_desc = mode_descriptions.get(mode, "balancing all factors")

    parts = [f"{name} was selected for {task_type.replace('_', ' ')} while {mode_desc}."]

    if best_dim == "capability":
        parts.append(f"It scores highest in capability ({cap:.2f}) for this task type.")
    elif best_dim == "cost-efficiency":
        parts.append(f"It offers the best cost-efficiency ({cost:.2f}) among qualified agents.")
    else:
        parts.append(f"It is the fastest available option ({speed:.2f}) for this task type.")

    # Add pricing context
    pricing = agent.get("pricing", {})
    output_price = pricing.get("output_per_million", 0)
    if output_price > 0:
        parts.append(f"Estimated output cost: ${output_price:.2f}/M tokens.")

    return " ".join(parts)


def _build_alternative_explanation(alt: dict, chosen: dict, mode: str) -> dict:
    """Explain the tradeoffs of an alternative agent vs the chosen one."""
    tradeoffs = []

    cap_diff = alt.get("_capability_score", 0) - chosen.get("_capability_score", 0)
    cost_diff = alt.get("_cost_score", 0) - chosen.get("_cost_score", 0)
    speed_diff = alt.get("_speed_score", 0) - chosen.get("_speed_score", 0)

    if cap_diff > 0.05:
        tradeoffs.append(f"+{cap_diff:.2f} capability")
    elif cap_diff < -0.05:
        tradeoffs.append(f"{cap_diff:.2f} capability")

    if cost_diff > 0.05:
        tradeoffs.append(f"+{cost_diff:.2f} cost-efficiency")
    elif cost_diff < -0.05:
        tradeoffs.append(f"{cost_diff:.2f} cost-efficiency")

    if speed_diff > 0.05:
        tradeoffs.append(f"+{speed_diff:.2f} speed")
    elif speed_diff < -0.05:
        tradeoffs.append(f"{speed_diff:.2f} speed")

    tradeoff_text = "; ".join(tradeoffs) if tradeoffs else "similar overall performance"

    return {
        "agent_id": alt["agent_id"],
        "display_name": alt["display_name"],
        "combined_score": alt.get("_combined_score", 0),
        "score_gap": round(
            chosen.get("_combined_score", 0) - alt.get("_combined_score", 0), 4
        ),
        "tradeoffs": tradeoff_text,
    }


def _build_dial_impact(
    task_type: str,
    current_choice: dict,
    registry: list[dict],
    current_mode: str,
) -> dict:
    """
    Show how switching the dial to a different mode would change the selection.

    Returns dict mapping mode names to the agent that would be chosen.
    """
    impact = {}
    current_id = current_choice["agent_id"]

    for mode_name in ("budget", "balanced", "quality", "speed"):
        if mode_name == current_mode:
            continue

        alt_ranked = rank_agents(
            task_type=task_type,
            weight_vector=mode_name,
            registry=registry,
        )
        if alt_ranked:
            best = alt_ranked[0]
            would_change = best["agent_id"] != current_id
            impact[mode_name] = {
                "agent_id": best["agent_id"],
                "display_name": best["display_name"],
                "combined_score": best.get("_combined_score", 0),
                "would_change": would_change,
            }

    return impact


# ── Explain: Execution Decision ──

def explain_execution_decision(
    task_description: str,
    task_type: str,
    assigned_agent: str,
    fallback_chain: list[str],
    weight_mode: str = "balanced",
    budget_cap: Optional[float] = None,
    budget_spent: float = 0.0,
    registry: Optional[list[dict]] = None,
) -> dict:
    """
    Explain a specific execution routing decision after planning.

    Used to explain why a task in a plan was assigned to a particular agent,
    what fallbacks exist, and what the cost implications are.
    """
    if registry is None:
        registry = load_registry()

    agent_info = None
    for a in registry:
        if a["agent_id"] == assigned_agent:
            agent_info = a
            break

    if not agent_info:
        return {
            "summary": f"Agent '{assigned_agent}' assigned to: {task_description}",
            "agent_details": None,
            "fallback_plan": fallback_chain,
            "cost_note": "",
            "budget_note": "",
        }

    # Agent details
    pricing = agent_info.get("pricing", {})
    input_price = pricing.get("input_per_million", 0)
    output_price = pricing.get("output_per_million", 0)

    cap_score = agent_info.get("capabilities", {}).get(task_type, 0)
    cost_score = compute_cost_score(agent_info)
    speed_score = compute_speed_score(agent_info)

    # Cost note
    cost_note = (
        f"{agent_info['display_name']} costs ${input_price:.2f}/M input, "
        f"${output_price:.2f}/M output."
    )

    # Budget note
    budget_note = ""
    if budget_cap is not None:
        remaining = budget_cap - budget_spent
        pct_used = (budget_spent / budget_cap * 100) if budget_cap > 0 else 0
        budget_note = (
            f"Budget: ${budget_spent:.4f} of ${budget_cap:.2f} used "
            f"({pct_used:.1f}%). ${remaining:.4f} remaining."
        )

    # Fallback note
    fallback_names = []
    for fid in fallback_chain:
        for a in registry:
            if a["agent_id"] == fid:
                fallback_names.append(a["display_name"])
                break
        else:
            fallback_names.append(fid)

    summary_parts = [
        f"{agent_info['display_name']} selected for \"{task_description}\"",
        f"({task_type.replace('_', ' ')}).",
    ]
    if cap_score >= 0.8:
        summary_parts.append("This is a strong match for this task type.")
    elif cap_score >= 0.5:
        summary_parts.append("This is a reasonable match for this task type.")
    else:
        summary_parts.append("This agent has limited capability for this task type; it was likely selected for cost or speed reasons.")

    if fallback_chain:
        summary_parts.append(
            f"If it fails, fallback agents are: {', '.join(fallback_names)}."
        )

    return {
        "summary": " ".join(summary_parts),
        "agent_details": {
            "agent_id": assigned_agent,
            "display_name": agent_info["display_name"],
            "capability_score": cap_score,
            "cost_score": cost_score,
            "speed_score": speed_score,
            "pricing": pricing,
        },
        "fallback_plan": fallback_chain,
        "fallback_names": fallback_names,
        "cost_note": cost_note,
        "budget_note": budget_note,
    }


# ── Explain: Plan Overview ──

def explain_plan(
    tasks: list[dict],
    weight_mode: str = "balanced",
    budget_cap: Optional[float] = None,
    registry: Optional[list[dict]] = None,
) -> dict:
    """
    Generate a plain-language overview of a full execution plan.

    Args:
        tasks: list of planned task dicts with description, task_type,
               recommended_agent, estimated_tokens, estimated_cost
        weight_mode: the dial mode used for planning
        budget_cap: optional budget limit

    Returns:
        dict with plan_summary, per_task_explanations, cost_projection,
        risk_notes
    """
    if registry is None:
        registry = load_registry()

    if not tasks:
        return {
            "plan_summary": "Empty plan — no tasks to execute.",
            "per_task": [],
            "cost_projection": {"total_low": 0, "total_high": 0},
            "risk_notes": [],
        }

    total_cost_low = 0.0
    total_cost_high = 0.0
    per_task = []
    risk_notes = []

    agent_usage = {}  # count how many tasks each agent handles

    for i, task in enumerate(tasks):
        agent_id = task.get("recommended_agent", "unknown")
        est_cost = task.get("estimated_cost", 0)
        total_cost_low += est_cost
        total_cost_high += est_cost * 1.5  # 50% buffer for high estimate

        agent_usage[agent_id] = agent_usage.get(agent_id, 0) + 1

        # Look up agent
        agent_info = None
        for a in registry:
            if a["agent_id"] == agent_id:
                agent_info = a
                break

        agent_name = agent_info["display_name"] if agent_info else agent_id
        cap_score = (
            agent_info.get("capabilities", {}).get(task.get("task_type", ""), 0)
            if agent_info else 0
        )

        explanation = {
            "task_index": i,
            "description": task.get("description", ""),
            "agent": agent_name,
            "agent_id": agent_id,
            "estimated_cost": est_cost,
            "capability_match": cap_score,
        }

        # Flag risks
        if cap_score < 0.3 and cap_score > 0:
            risk_notes.append(
                f"Task {i} (\"{task.get('description', '')[:50]}\"): "
                f"{agent_name} has low capability ({cap_score:.2f}) for "
                f"{task.get('task_type', 'unknown')}."
            )

        per_task.append(explanation)

    # Budget risk
    if budget_cap is not None and total_cost_high > budget_cap:
        risk_notes.append(
            f"High-end cost estimate (${total_cost_high:.4f}) may exceed "
            f"budget cap (${budget_cap:.2f})."
        )

    # Agent concentration risk
    for aid, count in agent_usage.items():
        if count > len(tasks) * 0.6 and len(tasks) > 2:
            for a in registry:
                if a["agent_id"] == aid:
                    risk_notes.append(
                        f"{a['display_name']} handles {count}/{len(tasks)} tasks. "
                        "If this agent goes down, most tasks will need fallback."
                    )
                    break

    # Mode description
    mode_descriptions = {
        "budget": "Cost savings prioritized — cheaper agents preferred.",
        "balanced": "Balanced across capability, cost, and speed.",
        "quality": "Output quality prioritized — most capable agents preferred.",
        "speed": "Fast response prioritized — fastest agents preferred.",
    }
    mode_desc = mode_descriptions.get(weight_mode, f"Custom weights ({weight_mode}).")

    plan_summary = (
        f"{len(tasks)} tasks planned. Mode: {mode_desc} "
        f"Estimated cost: ${total_cost_low:.4f} - ${total_cost_high:.4f}."
    )
    if budget_cap is not None:
        plan_summary += f" Budget cap: ${budget_cap:.2f}."

    return {
        "plan_summary": plan_summary,
        "per_task": per_task,
        "cost_projection": {
            "total_low": round(total_cost_low, 6),
            "total_high": round(total_cost_high, 6),
        },
        "risk_notes": risk_notes,
    }
