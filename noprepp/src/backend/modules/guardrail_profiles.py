"""
NOPREPP — Module J: Guardrail Profiles

Adapts platform behavior based on user skill level.

Three profiles (beginner / intermediate / advanced) control:
- Prompt verbosity: how much context and hand-holding is included in prompts
- Confirmation gates: which actions require explicit user approval
- Explanation detail: depth of explain-mode output
- Terminology level: plain language vs. technical jargon
- Warning sensitivity: threshold for surfacing risk warnings

Each profile is a frozen configuration dict.  The module provides:
- get_profile(skill_level) → GuardrailProfile
- adapt_prompt(prompt, profile) → modified prompt with guardrail wrapping
- check_gate(action, profile) → bool (True = user must confirm)
- adapt_explanation(explanation, profile) → filtered/expanded explanation
"""

from dataclasses import dataclass, field
from typing import Optional


# ── Profile Definitions ──

@dataclass(frozen=True)
class GuardrailProfile:
    """Immutable behaviour configuration for a skill level."""

    skill_level: str  # beginner | intermediate | advanced

    # Prompt behaviour
    prompt_verbosity: str  # verbose | standard | concise
    include_examples: bool  # include worked examples in prompts
    include_glossary: bool  # append term definitions
    max_prompt_sections: int  # cap on context sections loaded

    # Confirmation gates
    require_plan_approval: bool  # must approve plan before execution
    require_cost_confirmation: bool  # must confirm cost before dispatch
    require_agent_confirmation: bool  # must confirm agent selection
    auto_execute_threshold: float  # cost below this → skip confirmation ($)

    # Explanation behaviour
    explanation_detail: str  # full | summary | minimal
    show_alternatives: bool  # show "you could also…" suggestions
    show_technical_scores: bool  # show raw scores and weights
    show_confidence_bars: bool  # visual confidence indicators

    # Terminology
    terminology_level: str  # plain | mixed | technical
    use_analogies: bool  # use metaphors to explain concepts

    # Warning sensitivity
    risk_warning_threshold: float  # 0.0–1.0, lower = more warnings
    budget_warning_pct: float  # warn when budget usage exceeds this %


# ── Profile Registry ──

BEGINNER_PROFILE = GuardrailProfile(
    skill_level="beginner",
    prompt_verbosity="verbose",
    include_examples=True,
    include_glossary=True,
    max_prompt_sections=3,
    require_plan_approval=True,
    require_cost_confirmation=True,
    require_agent_confirmation=True,
    auto_execute_threshold=0.0,  # always confirm
    explanation_detail="full",
    show_alternatives=True,
    show_technical_scores=False,
    show_confidence_bars=True,
    terminology_level="plain",
    use_analogies=True,
    risk_warning_threshold=0.3,  # warn on lower-risk items
    budget_warning_pct=50.0,
)

INTERMEDIATE_PROFILE = GuardrailProfile(
    skill_level="intermediate",
    prompt_verbosity="standard",
    include_examples=False,
    include_glossary=False,
    max_prompt_sections=5,
    require_plan_approval=True,
    require_cost_confirmation=True,
    require_agent_confirmation=False,
    auto_execute_threshold=0.50,  # skip confirmation under $0.50
    explanation_detail="summary",
    show_alternatives=True,
    show_technical_scores=False,
    show_confidence_bars=True,
    terminology_level="mixed",
    use_analogies=False,
    risk_warning_threshold=0.5,
    budget_warning_pct=70.0,
)

ADVANCED_PROFILE = GuardrailProfile(
    skill_level="advanced",
    prompt_verbosity="concise",
    include_examples=False,
    include_glossary=False,
    max_prompt_sections=10,
    require_plan_approval=False,
    require_cost_confirmation=False,
    require_agent_confirmation=False,
    auto_execute_threshold=5.00,  # auto-execute under $5
    explanation_detail="minimal",
    show_alternatives=False,
    show_technical_scores=True,
    show_confidence_bars=False,
    terminology_level="technical",
    use_analogies=False,
    risk_warning_threshold=0.7,  # only warn on high-risk
    budget_warning_pct=90.0,
)

_PROFILES = {
    "beginner": BEGINNER_PROFILE,
    "intermediate": INTERMEDIATE_PROFILE,
    "advanced": ADVANCED_PROFILE,
}


# ── Public API ──

def get_profile(skill_level: str) -> GuardrailProfile:
    """
    Return the guardrail profile for a skill level.

    Falls back to beginner if the level is unrecognised.
    """
    return _PROFILES.get(skill_level, BEGINNER_PROFILE)


def get_all_profiles() -> dict[str, GuardrailProfile]:
    """Return all profiles keyed by skill level."""
    return dict(_PROFILES)


def profile_to_dict(profile: GuardrailProfile) -> dict:
    """Serialize a profile to a plain dict."""
    return {
        "skill_level": profile.skill_level,
        "prompt": {
            "verbosity": profile.prompt_verbosity,
            "include_examples": profile.include_examples,
            "include_glossary": profile.include_glossary,
            "max_prompt_sections": profile.max_prompt_sections,
        },
        "gates": {
            "require_plan_approval": profile.require_plan_approval,
            "require_cost_confirmation": profile.require_cost_confirmation,
            "require_agent_confirmation": profile.require_agent_confirmation,
            "auto_execute_threshold": profile.auto_execute_threshold,
        },
        "explanation": {
            "detail": profile.explanation_detail,
            "show_alternatives": profile.show_alternatives,
            "show_technical_scores": profile.show_technical_scores,
            "show_confidence_bars": profile.show_confidence_bars,
        },
        "terminology": {
            "level": profile.terminology_level,
            "use_analogies": profile.use_analogies,
        },
        "warnings": {
            "risk_threshold": profile.risk_warning_threshold,
            "budget_warning_pct": profile.budget_warning_pct,
        },
    }


# ── Confirmation Gate Checking ──

# Actions that can be gated
GATEABLE_ACTIONS = (
    "plan_approval",
    "cost_confirmation",
    "agent_confirmation",
    "execution_start",
    "budget_warning",
)


def check_gate(action: str, profile: GuardrailProfile, context: Optional[dict] = None) -> bool:
    """
    Determine whether an action requires user confirmation under this profile.

    Args:
        action: one of GATEABLE_ACTIONS
        profile: the active guardrail profile
        context: optional dict with extra info (e.g., {"estimated_cost": 1.20})

    Returns:
        True if user confirmation is required, False if auto-proceed is OK.
    """
    context = context or {}

    if action == "plan_approval":
        return profile.require_plan_approval

    if action == "cost_confirmation":
        if not profile.require_cost_confirmation:
            return False
        estimated_cost = context.get("estimated_cost", 0.0)
        # Auto-execute if below threshold
        if estimated_cost <= profile.auto_execute_threshold:
            return False
        return True

    if action == "agent_confirmation":
        return profile.require_agent_confirmation

    if action == "execution_start":
        # Execution start gate inherits plan_approval behaviour
        return profile.require_plan_approval

    if action == "budget_warning":
        budget_pct = context.get("budget_used_pct", 0.0)
        return budget_pct >= profile.budget_warning_pct

    # Unknown action → always gate (safe default)
    return True


# ── Prompt Adaptation ──

def adapt_prompt(prompt: str, profile: GuardrailProfile, context: Optional[dict] = None) -> str:
    """
    Wrap / modify a prompt based on guardrail profile settings.

    - Beginner: adds context header, examples section, glossary
    - Intermediate: adds brief context note
    - Advanced: returns prompt as-is (concise)

    Args:
        prompt: the raw prompt text
        profile: active guardrail profile
        context: optional dict with {"task_type": str, "agent_name": str, ...}

    Returns:
        Adapted prompt string.
    """
    context = context or {}

    if profile.prompt_verbosity == "concise":
        return prompt

    parts = []

    if profile.prompt_verbosity == "verbose":
        # Add orientation header for beginners
        agent_name = context.get("agent_name", "the AI agent")
        task_type = context.get("task_type", "this task")
        parts.append(
            f"[CONTEXT: You are working with {agent_name} on {task_type}. "
            f"This prompt has been prepared by NOPREPP to get the best result. "
            f"You don't need to modify it — just paste it as-is.]"
        )
        parts.append("")

    parts.append(prompt)

    if profile.include_examples and profile.prompt_verbosity == "verbose":
        parts.append("")
        parts.append(
            "[TIP: If the response doesn't look right, you can paste it back "
            "into NOPREPP and we'll try a different approach.]"
        )

    if profile.include_glossary:
        glossary = _build_glossary(context.get("task_type"))
        if glossary:
            parts.append("")
            parts.append("[GLOSSARY]")
            for term, definition in glossary.items():
                parts.append(f"- {term}: {definition}")

    return "\n".join(parts)


def _build_glossary(task_type: Optional[str] = None) -> dict[str, str]:
    """
    Build a minimal glossary relevant to the task type.

    Returns dict of term → plain-language definition.
    """
    base = {
        "Agent": "An AI model that performs a specific part of your task",
        "Token": "A unit of text that AI models process (roughly 1 word = 1.3 tokens)",
        "Confidence score": "How sure the AI is about its answer (0–100%)",
    }

    type_glossaries = {
        "code_generation": {
            "API": "A way for programs to talk to each other",
            "Repository": "A folder where code is stored and tracked",
        },
        "debugging": {
            "Stack trace": "A list of steps the program took before an error",
            "Exception": "An error that interrupted the program",
        },
        "documentation": {
            "README": "A file that explains what a project does and how to use it",
            "Markdown": "A simple formatting language for text documents",
        },
        "testing": {
            "Unit test": "A small check that verifies one piece of code works correctly",
            "Assertion": "A statement that says 'this should be true'",
        },
    }

    if task_type and task_type in type_glossaries:
        base.update(type_glossaries[task_type])

    return base


# ── Explanation Adaptation ──

def adapt_explanation(explanation: dict, profile: GuardrailProfile) -> dict:
    """
    Filter or expand an explanation dict based on the profile.

    - full: include everything, add analogies where configured
    - summary: strip technical scores, keep narrative
    - minimal: just the conclusion and action items

    Args:
        explanation: dict from explain_engine (ranking, plan, or decision)
        profile: active guardrail profile

    Returns:
        Filtered/adapted explanation dict.
    """
    if profile.explanation_detail == "full":
        result = dict(explanation)
        if not profile.show_technical_scores:
            result = _strip_scores(result)
        if profile.use_analogies:
            result = _add_analogies(result)
        return result

    if profile.explanation_detail == "summary":
        return _summarize_explanation(explanation, profile)

    # minimal
    return _minimize_explanation(explanation)


def _strip_scores(explanation: dict) -> dict:
    """Remove raw numerical scores, keep human-readable text."""
    result = dict(explanation)
    score_keys = [
        "capability_score", "cost_score", "speed_score",
        "combined_score", "weights_used", "raw_scores",
    ]
    for key in score_keys:
        result.pop(key, None)

    # Strip from nested items
    if "alternatives" in result:
        result["alternatives"] = [
            {k: v for k, v in alt.items() if k not in score_keys}
            for alt in result["alternatives"]
        ]

    if "tasks" in result:
        result["tasks"] = [
            {k: v for k, v in task.items() if k not in score_keys}
            for task in result["tasks"]
        ]

    return result


def _add_analogies(explanation: dict) -> dict:
    """Add beginner-friendly analogies to explanation text."""
    result = dict(explanation)

    reasoning = result.get("reasoning", "")
    if "budget" in reasoning.lower() and "cost" in reasoning.lower():
        result["analogy"] = (
            "Think of it like hiring contractors: we picked the one "
            "that gives the best work for your budget."
        )
    elif "quality" in reasoning.lower():
        result["analogy"] = (
            "We chose the most skilled specialist for this job, "
            "like picking a surgeon for a complex operation."
        )
    elif "speed" in reasoning.lower():
        result["analogy"] = (
            "We went with the fastest option, like choosing express "
            "shipping when you need something delivered quickly."
        )

    return result


def _summarize_explanation(explanation: dict, profile: GuardrailProfile) -> dict:
    """Extract narrative summary, drop technical detail."""
    result = {}

    # Keep top-level narrative fields
    for key in ("reasoning", "summary", "chosen_agent", "plan_summary",
                "cost_projection", "risk_notes"):
        if key in explanation:
            result[key] = explanation[key]

    # Keep alternatives if configured
    if profile.show_alternatives and "alternatives" in explanation:
        result["alternatives"] = [
            {"agent": alt.get("agent", alt.get("agent_id", "")),
             "tradeoff": alt.get("tradeoff", alt.get("tradeoff_text", ""))}
            for alt in explanation["alternatives"]
        ]

    # Keep confidence bars if configured
    if profile.show_confidence_bars and "confidence" in explanation:
        result["confidence"] = explanation["confidence"]

    return result


def _minimize_explanation(explanation: dict) -> dict:
    """Return only the conclusion — no reasoning or alternatives."""
    result = {}

    # Just the decision and cost
    for key in ("chosen_agent", "summary", "plan_summary", "total_cost"):
        if key in explanation:
            result[key] = explanation[key]

    # One-line reasoning if available
    reasoning = explanation.get("reasoning", "")
    if reasoning:
        # Take first sentence only
        first_sentence = reasoning.split(". ")[0]
        if not first_sentence.endswith("."):
            first_sentence += "."
        result["reasoning"] = first_sentence

    return result


# ── Risk Warning Filtering ──

def filter_risk_warnings(
    warnings: list[dict],
    profile: GuardrailProfile,
) -> list[dict]:
    """
    Filter risk warnings based on profile sensitivity.

    Each warning should have a "severity" key (0.0–1.0).
    Only warnings at or above the profile's threshold are shown.

    Args:
        warnings: list of {"message": str, "severity": float, ...}
        profile: active guardrail profile

    Returns:
        Filtered list of warnings.
    """
    return [
        w for w in warnings
        if w.get("severity", 1.0) >= profile.risk_warning_threshold
    ]
