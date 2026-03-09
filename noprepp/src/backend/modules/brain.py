"""
NOPREPP — Module A: Central Brain

Meta-prompt assembly and response parsing for the central brain.
Phase 0: Brain operates via manual handoff (user copies meta-prompt to claude.ai,
pastes response back, platform parses the structured JSON response).
"""

import json
import re
from typing import Optional

from .context_loader import (
    assemble_brain_prompt,
    build_manifest,
    summarize_agent_registry,
)
from .agent_registry import load_registry
from .cost_estimator import estimate_plan_cost


def generate_meta_prompt(
    user_message: str,
    project_id: str = "default",
    project_name: str = "New Project",
    user_skill_level: str = "beginner",
    budget_cap: Optional[float] = None,
    budget_spent: float = 0.0,
    planning_preferences: Optional[dict] = None,
    active_tasks: Optional[list[str]] = None,
    recent_log: Optional[list[dict]] = None,
    disabled_rules: Optional[set[str]] = None,
) -> dict:
    """
    Generate the full meta-prompt for the central brain.

    This is the prompt the user copies to claude.ai in Phase 0.

    Returns:
        dict with:
            - meta_prompt: str (the full prompt text)
            - instructions: list[str] (step-by-step for the user)
            - character_count: int (so user knows the size)
    """
    # Load agent registry
    registry = load_registry()
    registry_summary = summarize_agent_registry(registry)

    # Build manifest (Tier 1)
    manifest = build_manifest(
        project_id=project_id,
        project_name=project_name,
        user_skill_level=user_skill_level,
        active_tasks=active_tasks,
        budget_cap=budget_cap,
        budget_spent=budget_spent,
        recent_log=recent_log,
        active_rule_modules=["fundamental", "brain"],
    )

    # Assemble full brain prompt
    meta_prompt = assemble_brain_prompt(
        manifest=manifest,
        user_message=user_message,
        agent_registry_summary=registry_summary,
        disabled_rules=disabled_rules,
    )

    if planning_preferences:
        lines = ["=== ORCHESTRATION PREFERENCES ==="]

        mode = planning_preferences.get("mode")
        if mode:
            lines.append(f"- Routing preference: {mode}")

        budget_min = planning_preferences.get("budget_min")
        budget_limit = planning_preferences.get("budget_cap") or budget_cap
        if budget_min is not None or budget_limit is not None:
            lower = f"${budget_min:.2f}" if budget_min is not None else "no minimum target"
            upper = f"${budget_limit:.2f}" if budget_limit is not None else "no hard cap"
            lines.append(f"- Preferred budget range: {lower} to {upper}")

        if budget_limit is not None:
            lines.append(f"- Hard budget cap: ${budget_limit:.2f}")

        lines.append(
            "- Use these preferences to shape routing and cost tradeoffs without rewriting the user's request."
        )
        meta_prompt = meta_prompt + "\n\n" + "\n".join(lines)

    # Generate non-technical instructions
    instructions = _build_handoff_instructions("brain", meta_prompt)

    return {
        "meta_prompt": meta_prompt,
        "instructions": instructions,
        "character_count": len(meta_prompt),
    }


def generate_task_prompt(
    task_description: str,
    task_type: str,
    agent_id: str,
    task_context: Optional[str] = None,
    project_rules: Optional[str] = None,
    user_original_request: Optional[str] = None,
    plan_summary: Optional[str] = None,
    disabled_rules: Optional[set[str]] = None,
) -> dict:
    """
    Generate the prompt for a sub-agent task.

    Returns:
        dict with:
            - prompt: str (the prompt text)
            - agent_info: dict (where to paste it)
            - instructions: list[str] (step-by-step)
    """
    from .context_loader import assemble_agent_prompt
    from .agent_registry import get_agent

    # Map task_type to role module name
    role_map = {
        "code_generation": "code_generation",
        "debugging": "debugging",
        "testing": "testing",
        "documentation": "documentation",
        "review": "review",
        "design": "code_generation",  # reuse code gen rules for design
        "refactoring": "code_generation",
        "other": "code_generation",
    }
    role = role_map.get(task_type, "code_generation")

    prompt = assemble_agent_prompt(
        role=role,
        task_description=task_description,
        task_context=task_context,
        project_rules=project_rules,
        user_original_request=user_original_request,
        plan_summary=plan_summary,
        disabled_rules=disabled_rules,
    )

    agent = get_agent(agent_id)
    agent_info = {
        "agent_id": agent_id,
        "display_name": agent["display_name"] if agent else agent_id,
        "url": agent.get("manual_handoff_url", "") if agent else "",
        "handoff_name": agent.get("manual_handoff_name", agent_id) if agent else agent_id,
    }

    instructions = _build_handoff_instructions(
        "task",
        prompt,
        agent_name=agent_info["handoff_name"],
        agent_url=agent_info["url"],
    )

    return {
        "prompt": prompt,
        "agent_info": agent_info,
        "instructions": instructions,
        "character_count": len(prompt),
    }


def parse_brain_response(raw_response: str) -> dict:
    """
    Parse the central brain's structured JSON response.

    The brain is instructed to respond in a specific JSON format (see rules/brain.md).
    This parser handles both well-formed and malformed responses.

    Returns:
        dict with parsed plan, or error info if parsing fails.
    """
    # Try to extract JSON from the response
    json_str = _extract_json(raw_response)

    if json_str is None:
        return {
            "success": False,
            "error": "Could not find valid JSON in the response. "
                     "The brain's response should be a JSON object. "
                     "Please try again — make sure to copy the full response.",
            "raw_response": raw_response[:2000],  # Truncate for safety
        }

    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "error": f"The response contained JSON but it had a formatting error: {e}. "
                     "Please try again.",
            "raw_response": raw_response[:2000],
        }

    # Validate required fields
    required = ["project_summary", "tasks"]
    missing = [f for f in required if f not in parsed]
    if missing:
        return {
            "success": False,
            "error": f"The brain's response is missing required fields: {', '.join(missing)}. "
                     "Please try again.",
            "raw_response": raw_response[:2000],
        }

    # Check if clarification is needed
    if parsed.get("clarification_needed"):
        # Defensive: if brain sent both clarification AND tasks (rule violation),
        # force-clear tasks so the frontend never gets a dual response.
        parsed["tasks"] = []
        parsed["total_estimated_cost_low"] = 0
        parsed["total_estimated_cost_high"] = 0
        return {
            "success": True,
            "needs_clarification": True,
            "clarification_question": parsed["clarification_needed"],
            "plan": parsed,
        }

    # Enrich with cost estimates from our estimator
    registry = load_registry()
    cost_estimate = estimate_plan_cost(parsed.get("tasks", []), registry)

    return {
        "success": True,
        "needs_clarification": False,
        "plan": parsed,
        "cost_estimate": cost_estimate,
    }


def _extract_json(text: str) -> Optional[str]:
    """
    Extract JSON from text that may contain markdown code blocks or surrounding text.

    Handles:
    - Pure JSON
    - JSON inside ```json ... ``` blocks
    - JSON inside ``` ... ``` blocks
    - JSON embedded in prose (finds first { ... } block)
    """
    text = text.strip()

    # Try direct parse first
    if text.startswith("{"):
        # Find the matching closing brace
        depth = 0
        for i, char in enumerate(text):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[: i + 1]

    # Try code block extraction
    patterns = [
        r"```json\s*\n?(.*?)\n?\s*```",
        r"```\s*\n?(.*?)\n?\s*```",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue

    # Try finding any JSON object in the text
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidate = match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    return None


def _build_handoff_instructions(
    handoff_type: str,
    prompt: str,
    agent_name: str = "Claude (claude.ai)",
    agent_url: str = "https://claude.ai",
) -> list[str]:
    """
    Build step-by-step instructions for manual handoff.

    Written for non-technical users — no jargon, clear actions.
    """
    if handoff_type == "brain":
        return [
            "Here's what to do next:",
            f"1. Open {agent_url} in your web browser.",
            "2. Start a new conversation.",
            "3. Copy the text in the box below (click the copy button).",
            "4. Paste it into the chat and send it.",
            "5. Wait for the response. It should be a structured plan in JSON format.",
            "6. Copy the ENTIRE response (select all, then copy).",
            "7. Come back here and paste it in the response box below.",
            "",
            "Don't worry if the response looks technical — "
            "NOPREPP will read it and show you the plan in plain language.",
        ]
    else:  # task handoff
        return [
            "Time for the next step:",
            f"1. Open {agent_name} at {agent_url}.",
            "2. Start a new conversation (don't continue the previous one).",
            "3. Copy the text in the box below and paste it into the chat.",
            "4. Send it and wait for the response.",
            "5. Copy the full response.",
            "6. Come back here and paste it in the response box.",
        ]
