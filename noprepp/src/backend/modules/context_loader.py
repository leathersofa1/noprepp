"""
NOPREPP — Context Architecture: Tiered Loading

Implements the 3-tier context loading system from Spec Section 3.
- Tier 1: Always loaded (~300-500 tokens) — manifest + fundamental rules
- Tier 2: Loaded on relevance (~1-3k tokens) — role rules, project docs
- Tier 3: On demand (full docs) — complete history, full spec
"""

import json
from pathlib import Path
from typing import Optional

RULES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "rules"
DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data"


def load_fundamental_rules() -> str:
    """Load Layer 1 fundamental rules (always loaded, Tier 1)."""
    path = RULES_DIR / "fundamental.md"
    if not path.exists():
        return ""
    return path.read_text()


def load_role_rules(role: str, disabled_rules: Optional[set[str]] = None) -> str:
    """
    Load Layer 2 role-specific rules (Tier 2).

    Args:
        role: One of: brain, code_generation, debugging, documentation, review, testing
    """
    if disabled_rules and role in disabled_rules:
        return ""

    path = RULES_DIR / f"{role}.md"
    if not path.exists():
        return ""
    return path.read_text()


def load_project_rules(project_dir: Optional[Path] = None) -> str:
    """Load project-specific rules if they exist (Tier 2)."""
    if project_dir is None:
        path = RULES_DIR / "project.md"
    else:
        path = project_dir / "rules" / "project.md"
    if not path.exists():
        return ""
    return path.read_text()


def load_learned_rules(disabled_rules: Optional[set[str]] = None) -> str:
    """Load learned rules from rules/learned_*.md as a single section."""
    if not RULES_DIR.exists():
        return ""

    learned_files = sorted(RULES_DIR.glob("learned_*.md"))
    if not learned_files:
        return ""

    parts = []
    for learned in learned_files:
        if disabled_rules and learned.stem in disabled_rules:
            continue
        content = learned.read_text().strip()
        if not content:
            continue
        parts.append(f"### {learned.name}\n{content}")
    return "\n\n".join(parts).strip()


def build_manifest(
    project_id: str,
    project_name: str,
    user_skill_level: str = "beginner",
    active_tasks: Optional[list[str]] = None,
    budget_cap: Optional[float] = None,
    budget_spent: float = 0.0,
    recent_log: Optional[list[dict]] = None,
    active_rule_modules: Optional[list[str]] = None,
) -> dict:
    """
    Build Tier 1 manifest — the compact always-loaded context.

    Returns a dict matching the ManifestSchema from the spec (~300-500 tokens when serialized).
    """
    from datetime import datetime, timezone

    remaining = None
    if budget_cap is not None:
        remaining = max(0.0, budget_cap - budget_spent)

    return {
        "project_id": project_id,
        "project_name": project_name,
        "current_phase": "Phase 0: Foundation",
        "active_tasks": active_tasks or [],
        "budget_status": {
            "cap": budget_cap,
            "spent": round(budget_spent, 4),
            "remaining": round(remaining, 4) if remaining is not None else None,
        },
        "user_skill_level": user_skill_level,
        "recent_log": (recent_log or [])[-3:],  # Last 3 entries only
        "active_rule_modules": active_rule_modules or [],
        "last_updated": datetime.now(timezone.utc).isoformat(),
    }


def assemble_brain_prompt(
    manifest: dict,
    user_message: str,
    agent_registry_summary: Optional[str] = None,
    disabled_rules: Optional[set[str]] = None,
) -> str:
    """
    Assemble the full meta-prompt for the central brain.

    Tier 1: manifest + fundamental rules
    Tier 2: brain role rules + agent registry summary
    + User's message

    This is what gets copied to claude.ai in Phase 0.
    """
    parts = []

    # Tier 1: Manifest
    parts.append("=== PROJECT CONTEXT (always loaded) ===")
    parts.append(json.dumps(manifest, indent=2))
    parts.append("")

    # Tier 1: Fundamental rules
    fundamental = load_fundamental_rules()
    if fundamental:
        parts.append("=== FUNDAMENTAL RULES (always apply) ===")
        parts.append(fundamental)
        parts.append("")

    # Tier 2: Brain role rules
    brain_rules = load_role_rules("brain", disabled_rules=disabled_rules)
    if brain_rules:
        parts.append("=== YOUR ROLE: CENTRAL BRAIN ===")
        parts.append(brain_rules)
        parts.append("")

    learned_rules = load_learned_rules(disabled_rules=disabled_rules)
    if learned_rules:
        parts.append("=== LEARNED RULES (experience and scanner approved) ===")
        parts.append(learned_rules)
        parts.append("")

    # Tier 2: Agent registry summary (so brain knows what agents exist)
    if agent_registry_summary:
        parts.append("=== AVAILABLE AGENTS ===")
        parts.append(agent_registry_summary)
        parts.append("")

    # User's request
    parts.append("=== USER REQUEST ===")
    parts.append(user_message)

    return "\n".join(parts)


def assemble_agent_prompt(
    role: str,
    task_description: str,
    task_context: Optional[str] = None,
    project_rules: Optional[str] = None,
    user_original_request: Optional[str] = None,
    plan_summary: Optional[str] = None,
    disabled_rules: Optional[set[str]] = None,
) -> str:
    """
    Assemble the prompt for a sub-agent task.

    Tier 1: Compressed fundamental rules
    Tier 2: Role-specific rules + project rules
    + Project overview (user request + plan) + Task context + Task description
    """
    parts = []

    # Tier 1: Compressed fundamentals (shorter version for sub-agents)
    parts.append("=== RULES (always follow) ===")
    parts.append("1. No guessing — ask if uncertain. 2. Test before delivering. "
                 "3. Read context before acting. 4. Never expose secrets. "
                 "5. Explain what you did. 6. Fail gracefully.")
    parts.append("")

    # Project overview: what the user asked for and the full plan
    if user_original_request:
        parts.append("=== WHAT THE USER WANTS ===")
        parts.append(user_original_request)
        parts.append("")

    if plan_summary:
        parts.append("=== PROJECT PLAN (your task is one step in this plan) ===")
        parts.append(plan_summary)
        parts.append("")

    # Tier 2: Role rules
    role_rules = load_role_rules(role, disabled_rules=disabled_rules)
    if role_rules:
        parts.append(f"=== YOUR ROLE: {role.upper().replace('_', ' ')} ===")
        parts.append(role_rules)
        parts.append("")

    # Tier 2: Project rules
    if project_rules:
        parts.append("=== PROJECT-SPECIFIC RULES ===")
        parts.append(project_rules)
        parts.append("")

    learned_rules = load_learned_rules(disabled_rules=disabled_rules)
    if learned_rules:
        parts.append("=== LEARNED RULES (experience and scanner approved) ===")
        parts.append(learned_rules)
        parts.append("")

    # Task context from completed dependencies
    if task_context:
        parts.append("=== CONTEXT FROM PREVIOUS TASKS ===")
        parts.append(task_context)
        parts.append("")

    # The actual task
    parts.append("=== YOUR TASK ===")
    parts.append(task_description)

    return "\n".join(parts)


def summarize_agent_registry(registry: list[dict]) -> str:
    """
    Create a compact summary of available agents for the brain's context.

    Keeps it token-efficient — just names, strengths, and cost tiers.
    """
    lines = []
    for agent in registry:
        if agent.get("status") != "available":
            continue

        caps = agent.get("capabilities", {})
        # Find top 3 capabilities
        top_caps = sorted(caps.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = ", ".join(f"{k}={v}" for k, v in top_caps)

        output_price = agent.get("pricing", {}).get("output_per_million", 0)
        if output_price >= 15.0:
            tier = "expensive"
        elif output_price >= 5.0:
            tier = "medium"
        else:
            tier = "cheap"

        handoff = agent.get("manual_handoff_name", "N/A")
        lines.append(
            f"- {agent['agent_id']} ({agent['display_name']}): "
            f"strengths=[{top_str}], cost={tier}, handoff={handoff}"
        )

    return "\n".join(lines)
