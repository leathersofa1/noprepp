"""
NOPREPP — Module L: Skill Adapter

Orchestrates user skill adaptation by combining:
- Calibration (Module E) — initial skill assessment
- Guardrail Profiles (Module J) — behaviour configuration per level
- Learning Log (Module K) — progression tracking over time

This module is the single entry point for the app layer.
It handles:
1. Initial profile setup after calibration
2. Active profile retrieval for any request
3. Prompt/explanation adaptation dispatch
4. Progression check and level-change recommendations
5. Recording learning events
"""

from typing import Optional

from .calibration import compute_skill_level, get_calibration_questions
from .guardrail_profiles import (
    GuardrailProfile,
    get_profile,
    profile_to_dict,
    check_gate,
    adapt_prompt,
    adapt_explanation,
    filter_risk_warnings,
)
from .learning_log import (
    create_entry,
    append_entry,
    count_events,
    has_seen_concept,
    get_known_glossary_terms,
    get_recent_entries,
    compute_progression_signals,
    prune_log,
    log_summary,
)


# ── User Adaptation Context ──

class AdaptationContext:
    """
    Encapsulates the full adaptation state for a single user request.

    Created once per request from the User record, then passed through
    the handler chain so every component can query it.
    """

    def __init__(
        self,
        skill_level: str = "beginner",
        skill_dimensions: Optional[dict] = None,
        learning_log: Optional[list[dict]] = None,
    ):
        self.skill_level = skill_level
        self.skill_dimensions = skill_dimensions or {
            "code_literacy": "beginner",
            "ai_interaction": "beginner",
            "project_experience": "beginner",
        }
        self.learning_log = learning_log or []
        self.profile = get_profile(skill_level)
        self.known_terms = get_known_glossary_terms(self.learning_log)

    def to_dict(self) -> dict:
        return {
            "skill_level": self.skill_level,
            "skill_dimensions": self.skill_dimensions,
            "profile": profile_to_dict(self.profile),
            "known_terms_count": len(self.known_terms),
            "log_entries": len(self.learning_log),
        }


def build_context(
    skill_level: str = "beginner",
    skill_dimensions: Optional[dict] = None,
    learning_log: Optional[list[dict]] = None,
) -> AdaptationContext:
    """
    Build an AdaptationContext from user data.

    This is the main entry point — called at the start of each request.
    """
    return AdaptationContext(
        skill_level=skill_level,
        skill_dimensions=skill_dimensions,
        learning_log=learning_log,
    )


# ── Adaptation Dispatch ──

def adapt_prompt_for_user(
    prompt: str,
    ctx: AdaptationContext,
    task_type: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> str:
    """
    Adapt a prompt for the user's skill level.

    Strips glossary terms the user already knows.
    """
    adapted = adapt_prompt(
        prompt,
        ctx.profile,
        context={"task_type": task_type, "agent_name": agent_name},
    )

    # Remove known glossary terms
    if ctx.known_terms and ctx.profile.include_glossary:
        lines = adapted.split("\n")
        filtered = []
        for line in lines:
            # Check if this is a glossary line for a known term
            is_known_term = False
            if line.startswith("- ") and ": " in line:
                term = line.split(": ")[0].replace("- ", "").strip()
                if term.lower() in {t.lower() for t in ctx.known_terms}:
                    is_known_term = True
            if not is_known_term:
                filtered.append(line)
        adapted = "\n".join(filtered)

    return adapted


def adapt_explanation_for_user(
    explanation: dict,
    ctx: AdaptationContext,
) -> dict:
    """Adapt an explanation for the user's skill level."""
    return adapt_explanation(explanation, ctx.profile)


def check_gate_for_user(
    action: str,
    ctx: AdaptationContext,
    context: Optional[dict] = None,
) -> dict:
    """
    Check whether an action requires user confirmation.

    Returns a dict with the decision and reasoning.
    """
    requires = check_gate(action, ctx.profile, context)
    return {
        "action": action,
        "requires_confirmation": requires,
        "skill_level": ctx.skill_level,
        "profile_setting": _get_gate_setting_name(action, ctx.profile),
    }


def _get_gate_setting_name(action: str, profile: GuardrailProfile) -> str:
    """Map action to the profile setting that controls it."""
    mapping = {
        "plan_approval": "require_plan_approval",
        "cost_confirmation": "require_cost_confirmation",
        "agent_confirmation": "require_agent_confirmation",
        "execution_start": "require_plan_approval",
        "budget_warning": "budget_warning_pct",
    }
    return mapping.get(action, "unknown_gate")


def filter_warnings_for_user(
    warnings: list[dict],
    ctx: AdaptationContext,
) -> list[dict]:
    """Filter risk warnings based on user's profile sensitivity."""
    return filter_risk_warnings(warnings, ctx.profile)


# ── Learning Event Recording ──

def record_event(
    learning_log: list[dict],
    event_type: str,
    payload: Optional[dict] = None,
) -> list[dict]:
    """
    Record a learning event and return the updated log.

    The caller is responsible for persisting the updated log
    to the User model.
    """
    return append_entry(learning_log, event_type, payload)


def record_explanation_viewed(
    learning_log: list[dict],
    concept_id: str,
    explanation_type: str = "ranking",
    glossary_terms_shown: Optional[list[str]] = None,
) -> list[dict]:
    """Convenience: record that the user viewed an explanation."""
    return append_entry(
        learning_log,
        "explanation_viewed",
        {
            "concept_id": concept_id,
            "explanation_type": explanation_type,
            "glossary_terms_shown": glossary_terms_shown or [],
        },
    )


def record_gate_decision(
    learning_log: list[dict],
    action: str,
    confirmed: bool,
) -> list[dict]:
    """Convenience: record a gate confirmation or skip."""
    event_type = "gate_confirmed" if confirmed else "gate_skipped"
    return append_entry(learning_log, event_type, {"action": action})


# ── Progression ──

def check_progression(
    ctx: AdaptationContext,
) -> dict:
    """
    Check whether the user should be suggested a level change.

    Returns:
        dict with suggest_level_up, suggest_level_down, reasoning,
        current_level, suggested_level, and progression stats.
    """
    signals = compute_progression_signals(ctx.learning_log)

    suggested_level = ctx.skill_level
    if signals["suggest_level_up"]:
        suggested_level = _next_level(ctx.skill_level)
    elif signals["suggest_level_down"]:
        suggested_level = _prev_level(ctx.skill_level)

    return {
        "current_level": ctx.skill_level,
        "suggested_level": suggested_level,
        "level_change_recommended": suggested_level != ctx.skill_level,
        "signals": signals,
    }


def _next_level(current: str) -> str:
    """Get the next skill level up."""
    order = ["beginner", "intermediate", "advanced"]
    idx = order.index(current) if current in order else 0
    return order[min(idx + 1, len(order) - 1)]


def _prev_level(current: str) -> str:
    """Get the previous skill level down."""
    order = ["beginner", "intermediate", "advanced"]
    idx = order.index(current) if current in order else 0
    return order[max(idx - 1, 0)]


def apply_level_change(
    learning_log: list[dict],
    old_level: str,
    new_level: str,
) -> list[dict]:
    """
    Record a level change event.

    The caller is responsible for actually updating User.skill_level
    and persisting.
    """
    return append_entry(
        learning_log,
        "level_change",
        {"old_level": old_level, "new_level": new_level},
    )


# ── Log Maintenance ──

def get_user_log_summary(learning_log: list[dict]) -> dict:
    """Get a dashboard-friendly summary of the user's learning log."""
    return log_summary(learning_log)


def maintain_log(
    learning_log: list[dict],
    max_entries: int = 500,
) -> list[dict]:
    """Prune the log if it exceeds max_entries."""
    return prune_log(learning_log, max_entries)
