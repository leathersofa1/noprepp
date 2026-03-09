"""
NOPREPP — Module B: Agent Registry

Loads agent configurations and ranks them using a multi-dimensional
weight vector (capability, cost, speed).

v0.8.0: Variable Ranking Weights Engine — replaces fixed presets with
configurable weight vectors. Supports named constraint modes (budget,
balanced, quality, speed) and custom weight dicts.

v0.8.2: Independent speed scoring — uses latency_estimate_ms from
registry instead of duplicating cost formula.
"""

import json
from pathlib import Path
from typing import Optional, Union

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data"
REGISTRY_FILE = DATA_DIR / "agent_registry.json"

# ── Constraint Mode Presets ──
# Each mode maps to a weight vector across 3 dimensions.
# Weights must sum to 1.0.

WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "budget":   {"capability": 0.2, "cost": 0.7, "speed": 0.1},
    "balanced": {"capability": 0.5, "cost": 0.3, "speed": 0.2},
    "quality":  {"capability": 0.8, "cost": 0.1, "speed": 0.1},
    "speed":    {"capability": 0.2, "cost": 0.1, "speed": 0.7},
}

# Backward compatibility: map old quality_preference strings to new modes
_LEGACY_MAP = {
    "fast": "budget",
    "thorough": "quality",
    "balanced": "balanced",
}

# Maximum output pricing in registry (for normalization)
_MAX_OUTPUT_PRICE = 25.0  # Claude Opus ceiling (updated March 2026)

# Maximum latency estimate in registry (for normalization)
_MAX_LATENCY_MS = 10000  # GPT-5.2 Thinking ceiling (reasoning overhead)


# ── Registry I/O ──

def load_registry(filepath: Optional[str] = None) -> list[dict]:
    """Load agent configurations from JSON file."""
    path = Path(filepath) if filepath else REGISTRY_FILE
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry: list[dict], filepath: Optional[str] = None) -> None:
    """Persist the full agent registry back to the JSON file."""
    path = Path(filepath) if filepath else REGISTRY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
        f.write("\n")


def _validate_capabilities(capabilities: dict, require_nonempty: bool = False) -> dict[str, float]:
    if not isinstance(capabilities, dict):
        raise ValueError("capabilities must be a dictionary.")
    if require_nonempty and len(capabilities) == 0:
        raise ValueError("capabilities must contain at least one score.")

    validated: dict[str, float] = {}
    for key, value in capabilities.items():
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Capability '{key}' must be a float.") from exc
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"Capability '{key}' must be between 0.0 and 1.0.")
        validated[key] = score
    return validated


def _validate_pricing(pricing: dict, require_both: bool = False) -> dict[str, float]:
    if not isinstance(pricing, dict):
        raise ValueError("pricing must be a dictionary.")

    required = {"input_per_million", "output_per_million"}
    if require_both and not required.issubset(pricing.keys()):
        raise ValueError("pricing must include input_per_million and output_per_million.")

    validated: dict[str, float] = {}
    for key in required:
        if key not in pricing:
            continue
        try:
            numeric = float(pricing[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pricing.{key} must be a float.") from exc
        if numeric < 0:
            raise ValueError(f"pricing.{key} must be non-negative.")
        validated[key] = numeric
    return validated


def _validate_positive_int(field_name: str, value: Union[int, float]) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return parsed


def add_agent(agent_data: dict, filepath: Optional[str] = None) -> dict:
    """Add an agent to the registry with validation and defaults."""
    if not isinstance(agent_data, dict):
        raise ValueError("Agent payload must be an object.")

    required_fields = ("agent_id", "display_name", "provider", "model_id", "pricing", "capabilities")
    missing = [field for field in required_fields if field not in agent_data]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}.")

    registry = load_registry(filepath)
    agent_id = str(agent_data["agent_id"]).strip()
    if not agent_id:
        raise ValueError("agent_id is required.")
    if any(existing.get("agent_id") == agent_id for existing in registry):
        raise ValueError(f"Agent '{agent_id}' already exists.")

    display_name = str(agent_data["display_name"]).strip()
    provider = str(agent_data["provider"]).strip()
    model_id = str(agent_data["model_id"]).strip()
    if not display_name or not provider or not model_id:
        raise ValueError("display_name, provider, and model_id are required.")

    pricing = _validate_pricing(agent_data["pricing"], require_both=True)
    capabilities = _validate_capabilities(agent_data["capabilities"], require_nonempty=True)

    new_agent = dict(agent_data)
    new_agent["agent_id"] = agent_id
    new_agent["display_name"] = display_name
    new_agent["provider"] = provider
    new_agent["model_id"] = model_id
    new_agent["pricing"] = pricing
    new_agent["capabilities"] = capabilities
    new_agent["status"] = str(new_agent.get("status", "available")).strip() or "available"
    new_agent["agentic"] = bool(new_agent.get("agentic", False))
    new_agent["context_window"] = _validate_positive_int(
        "context_window", new_agent.get("context_window", 128000)
    )
    new_agent["max_output"] = _validate_positive_int(
        "max_output", new_agent.get("max_output", 4096)
    )
    new_agent["latency_estimate_ms"] = _validate_positive_int(
        "latency_estimate_ms", new_agent.get("latency_estimate_ms", 5000)
    )

    registry.append(new_agent)
    save_registry(registry, filepath)
    return new_agent


def update_agent(agent_id: str, updates: dict, filepath: Optional[str] = None) -> Optional[dict]:
    """Update an existing agent. Supports nested merge for pricing and capabilities."""
    if not isinstance(updates, dict):
        raise ValueError("Updates payload must be an object.")

    registry = load_registry(filepath)
    for index, agent in enumerate(registry):
        if agent.get("agent_id") != agent_id:
            continue

        if "agent_id" in updates and str(updates["agent_id"]) != agent_id:
            raise ValueError("agent_id cannot be changed.")

        updated = dict(agent)

        if "pricing" in updates:
            merged_pricing = dict(updated.get("pricing", {}))
            merged_pricing.update(_validate_pricing(updates["pricing"]))
            updated["pricing"] = merged_pricing

        if "capabilities" in updates:
            merged_caps = dict(updated.get("capabilities", {}))
            merged_caps.update(_validate_capabilities(updates["capabilities"]))
            updated["capabilities"] = merged_caps

        for key, value in updates.items():
            if key in {"pricing", "capabilities", "agent_id"}:
                continue
            if key in {"context_window", "max_output", "latency_estimate_ms"}:
                updated[key] = _validate_positive_int(key, value)
            else:
                updated[key] = value

        registry[index] = updated
        save_registry(registry, filepath)
        return updated
    return None


def remove_agent(agent_id: str, filepath: Optional[str] = None) -> bool:
    """Remove an agent by ID."""
    registry = load_registry(filepath)
    remaining = [agent for agent in registry if agent.get("agent_id") != agent_id]
    if len(remaining) == len(registry):
        return False
    save_registry(remaining, filepath)
    return True


def get_agent(agent_id: str, registry: Optional[list[dict]] = None) -> Optional[dict]:
    """Look up a single agent by ID."""
    if registry is None:
        registry = load_registry()
    for agent in registry:
        if agent["agent_id"] == agent_id:
            return agent
    return None


# ── Weight Resolution ──

def resolve_weights(
    mode_or_weights: Union[str, dict, None] = None,
) -> dict[str, float]:
    """
    Convert a constraint mode name or custom dict into a normalized weight vector.

    Accepts:
        - Mode name: "budget", "balanced", "quality", "speed"
        - Legacy name: "fast", "thorough"
        - Custom dict: {"capability": 0.6, "cost": 0.3, "speed": 0.1}
        - None: defaults to "balanced"

    Returns:
        dict with keys "capability", "cost", "speed" summing to 1.0
    """
    if mode_or_weights is None:
        return WEIGHT_PRESETS["balanced"].copy()

    if isinstance(mode_or_weights, str):
        # Check legacy map first
        mode = _LEGACY_MAP.get(mode_or_weights, mode_or_weights)
        if mode in WEIGHT_PRESETS:
            return WEIGHT_PRESETS[mode].copy()
        # Unknown mode — default to balanced
        return WEIGHT_PRESETS["balanced"].copy()

    if isinstance(mode_or_weights, dict):
        return normalize_weights(mode_or_weights)

    return WEIGHT_PRESETS["balanced"].copy()


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """
    Normalize a weight dict so values sum to 1.0.
    Fills missing dimensions with 0.0.
    """
    dimensions = ("capability", "cost", "speed")
    raw = {d: max(0.0, float(weights.get(d, 0.0))) for d in dimensions}
    total = sum(raw.values())
    if total == 0:
        return WEIGHT_PRESETS["balanced"].copy()
    return {d: round(v / total, 4) for d, v in raw.items()}


def adjust_weights_for_budget(
    weights: dict[str, float],
    budget_remaining: float,
    budget_cap: float,
    lock_weights: bool = False,
) -> dict[str, float]:
    """
    Dynamically shift weights toward cost-efficiency when budget is low.

    When budget_remaining / budget_cap < 0.3, shifts 0.2 weight from
    capability to cost. Skipped if lock_weights is True.

    Returns a new weight dict (does not mutate input).
    """
    if lock_weights or budget_cap <= 0:
        return weights.copy()

    ratio = budget_remaining / budget_cap
    if ratio >= 0.3:
        return weights.copy()

    # Shift 0.2 from capability to cost
    adjusted = weights.copy()
    shift = 0.2
    cap_reduction = min(shift, adjusted.get("capability", 0.0))
    adjusted["capability"] = round(adjusted.get("capability", 0.0) - cap_reduction, 4)
    adjusted["cost"] = round(adjusted.get("cost", 0.0) + cap_reduction, 4)
    return normalize_weights(adjusted)


# ── Scoring Functions ──

def compute_cost_score(agent: dict) -> float:
    """
    Compute normalized cost score (0.0 = most expensive, 1.0 = cheapest).
    Uses output pricing as proxy since that's the bulk of cost.
    """
    output_price = agent.get("pricing", {}).get("output_per_million", 1.0)
    return round(1.0 - min(output_price / _MAX_OUTPUT_PRICE, 1.0), 4)


def compute_speed_score(agent: dict) -> float:
    """
    Compute normalized speed score (0.0 = slowest, 1.0 = fastest).

    Uses latency_estimate_ms from the agent registry. This is a per-task
    estimate (typical ~500 output tokens) based on model size, provider
    infrastructure, and reasoning overhead. Will be replaced by real
    measured latency once execution history accumulates enough data.

    Falls back to cost-based proxy if latency_estimate_ms is missing.
    """
    latency = agent.get("latency_estimate_ms")
    if latency is not None and latency > 0:
        return round(1.0 - min(latency / _MAX_LATENCY_MS, 1.0), 4)
    # Fallback: cost-based proxy for agents without latency data
    output_price = agent.get("pricing", {}).get("output_per_million", 1.0)
    return round(1.0 - min(output_price / _MAX_OUTPUT_PRICE, 1.0), 4)


# ── Ranking Engine ──

def rank_agents(
    task_type: str,
    quality_preference: str = "balanced",  # backward compat param name
    budget_remaining: Optional[float] = None,
    registry: Optional[list[dict]] = None,
    weight_vector: Optional[Union[str, dict]] = None,
    budget_cap: Optional[float] = None,
    lock_weights: bool = False,
) -> list[dict]:
    """
    Rank agents for a given task type using multi-dimensional weight scoring.

    Args:
        task_type: Capability key (e.g., "code_generation", "debugging")
        quality_preference: Legacy preset name (used if weight_vector is None)
        budget_remaining: Current remaining budget (for dynamic adjustment)
        registry: Optional pre-loaded registry list
        weight_vector: Constraint mode name or custom weight dict.
                       If provided, overrides quality_preference.
        budget_cap: Total budget cap (for dynamic adjustment ratio)
        lock_weights: If True, skip dynamic budget adjustment

    Returns:
        List of agent dicts sorted by weighted score (best first).
        Each dict has _capability_score, _cost_score, _speed_score,
        _combined_score appended.
    """
    if registry is None:
        registry = load_registry()

    if not registry:
        return []

    # Resolve weights: weight_vector takes priority over quality_preference
    if weight_vector is not None:
        weights = resolve_weights(weight_vector)
    else:
        weights = resolve_weights(quality_preference)

    # Dynamic budget adjustment
    if budget_remaining is not None and budget_cap is not None and budget_cap > 0:
        weights = adjust_weights_for_budget(
            weights, budget_remaining, budget_cap, lock_weights
        )

    scored = []
    for agent in registry:
        if agent.get("status") != "available":
            continue

        # Score each dimension
        capability = agent.get("capabilities", {}).get(task_type, 0.0)
        cost_score = compute_cost_score(agent)
        speed_score = compute_speed_score(agent)

        # Weighted combination
        combined = (
            capability * weights["capability"]
            + cost_score * weights["cost"]
            + speed_score * weights["speed"]
        )

        scored.append({
            **agent,
            "_capability_score": round(capability, 4),
            "_cost_score": cost_score,
            "_speed_score": speed_score,
            "_combined_score": round(combined, 4),
            "_weights_used": weights,
        })

    # Sort by combined score descending; break ties by capability
    scored.sort(key=lambda a: (a["_combined_score"], a["_capability_score"]), reverse=True)

    return scored


def get_best_agent(
    task_type: str,
    quality_preference: str = "balanced",
    budget_remaining: Optional[float] = None,
    registry: Optional[list[dict]] = None,
    weight_vector: Optional[Union[str, dict]] = None,
) -> Optional[dict]:
    """Return the single best agent for a task type."""
    ranked = rank_agents(
        task_type, quality_preference, budget_remaining, registry,
        weight_vector=weight_vector,
    )
    return ranked[0] if ranked else None
