"""
NOPREPP — Module K: Learning Log

Tracks what explanations, concepts, and interactions the user has seen
so the platform can adapt over time.

The learning log is stored as a JSON list on the User model (users.learning_log).
Each entry records an event type, timestamp, and payload.

Over time, the log drives:
- Explanation de-duplication: don't re-explain concepts the user has seen
- Skill progression signals: frequent advanced actions → suggest level-up
- Prompt adaptation: skip glossary terms the user already knows
- Insight generation: "You've completed 12 projects — ready for advanced mode?"

The log is append-only in normal operation.  Pruning removes entries older
than the retention window to keep the JSON column manageable.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# ── Event Types ──

EVENT_TYPES = (
    "explanation_viewed",    # user saw an explain-mode explanation
    "concept_learned",       # user explicitly acknowledged understanding
    "plan_approved",         # user approved an execution plan
    "plan_modified",         # user modified a plan (shows engagement)
    "plan_rejected",         # user rejected a plan
    "gate_skipped",          # user asked to skip a confirmation gate
    "gate_confirmed",        # user confirmed at a gate
    "task_completed",        # a task finished (success tracking)
    "calibration_completed", # user completed calibration flow
    "level_change",          # skill level changed (up or down)
    "glossary_dismissed",    # user dismissed glossary (knows the terms)
)


@dataclass
class LogEntry:
    """A single learning log entry."""
    event_type: str
    timestamp: str  # ISO 8601
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "payload": self.payload,
        }


# ── Core API ──

def create_entry(
    event_type: str,
    payload: Optional[dict] = None,
    timestamp: Optional[str] = None,
) -> dict:
    """
    Create a new learning log entry dict.

    Args:
        event_type: one of EVENT_TYPES (unrecognised types are allowed
                    for forward-compatibility but logged with a warning flag)
        payload: arbitrary data for this event
        timestamp: ISO 8601 string; defaults to now (UTC)

    Returns:
        dict ready to append to the user's learning_log JSON column.
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()

    entry = {
        "event_type": event_type,
        "timestamp": timestamp,
        "payload": payload or {},
    }

    if event_type not in EVENT_TYPES:
        entry["_unknown_type"] = True

    return entry


def append_entry(
    existing_log: list[dict],
    event_type: str,
    payload: Optional[dict] = None,
    timestamp: Optional[str] = None,
) -> list[dict]:
    """
    Append a new entry to an existing log.

    Returns a NEW list (does not mutate the input).
    """
    entry = create_entry(event_type, payload, timestamp)
    return existing_log + [entry]


# ── Query Helpers ──

def count_events(log: list[dict], event_type: str) -> int:
    """Count entries of a specific type."""
    return sum(1 for e in log if e.get("event_type") == event_type)


def has_seen_concept(log: list[dict], concept_id: str) -> bool:
    """
    Check whether the user has seen a specific concept explanation.

    Looks for explanation_viewed or concept_learned events with
    matching concept_id in payload.
    """
    for entry in log:
        if entry.get("event_type") in ("explanation_viewed", "concept_learned"):
            if entry.get("payload", {}).get("concept_id") == concept_id:
                return True
    return False


def get_known_glossary_terms(log: list[dict]) -> set[str]:
    """
    Return the set of glossary terms the user has already seen or dismissed.

    Sources:
    - glossary_dismissed events (explicit)
    - explanation_viewed events that included glossary terms (implicit)
    """
    terms = set()
    for entry in log:
        et = entry.get("event_type", "")
        payload = entry.get("payload", {})

        if et == "glossary_dismissed":
            dismissed = payload.get("terms", [])
            terms.update(dismissed)

        if et == "explanation_viewed":
            viewed_terms = payload.get("glossary_terms_shown", [])
            terms.update(viewed_terms)

    return terms


def get_events_since(
    log: list[dict],
    since: str,
    event_type: Optional[str] = None,
) -> list[dict]:
    """
    Return log entries after a given ISO timestamp.

    Optionally filter by event_type.
    """
    results = []
    for entry in log:
        ts = entry.get("timestamp", "")
        if ts >= since:
            if event_type is None or entry.get("event_type") == event_type:
                results.append(entry)
    return results


def get_recent_entries(
    log: list[dict],
    n: int = 10,
    event_type: Optional[str] = None,
) -> list[dict]:
    """Return the last N entries, optionally filtered by type."""
    if event_type:
        filtered = [e for e in log if e.get("event_type") == event_type]
    else:
        filtered = list(log)
    return filtered[-n:]


# ── Progression Signals ──

def compute_progression_signals(log: list[dict]) -> dict:
    """
    Analyse the learning log for signals that suggest the user's
    skill level should change.

    Returns a dict with:
        - tasks_completed: int
        - plans_modified: int (shows engagement/confidence)
        - plans_rejected: int
        - gates_skipped: int (wanting fewer guardrails)
        - unique_concepts_seen: int
        - suggest_level_up: bool
        - suggest_level_down: bool
        - reasoning: str
    """
    tasks_completed = count_events(log, "task_completed")
    plans_modified = count_events(log, "plan_modified")
    plans_rejected = count_events(log, "plan_rejected")
    gates_skipped = count_events(log, "gate_skipped")
    gates_confirmed = count_events(log, "gate_confirmed")
    glossary_dismissed = count_events(log, "glossary_dismissed")

    # Unique concepts
    concepts = set()
    for entry in log:
        if entry.get("event_type") in ("explanation_viewed", "concept_learned"):
            cid = entry.get("payload", {}).get("concept_id")
            if cid:
                concepts.add(cid)

    suggest_up = False
    suggest_down = False
    reasoning = ""

    # Level-up signals: experienced user wanting fewer guardrails
    if tasks_completed >= 10 and gates_skipped >= 5:
        suggest_up = True
        reasoning = (
            f"You've completed {tasks_completed} tasks and skipped "
            f"confirmation gates {gates_skipped} times. "
            f"You might be ready for fewer guardrails."
        )
    elif tasks_completed >= 5 and glossary_dismissed >= 3 and plans_modified >= 2:
        suggest_up = True
        reasoning = (
            f"You've completed {tasks_completed} tasks, dismissed the glossary "
            f"{glossary_dismissed} times, and modified {plans_modified} plans. "
            f"You seem comfortable with the platform."
        )

    # Level-down signals: user struggling
    if tasks_completed >= 3 and plans_rejected >= tasks_completed * 0.5:
        suggest_down = True
        reasoning = (
            f"You've rejected {plans_rejected} of {tasks_completed + plans_rejected} "
            f"plans. More guidance might help."
        )

    return {
        "tasks_completed": tasks_completed,
        "plans_modified": plans_modified,
        "plans_rejected": plans_rejected,
        "gates_skipped": gates_skipped,
        "gates_confirmed": gates_confirmed,
        "unique_concepts_seen": len(concepts),
        "suggest_level_up": suggest_up,
        "suggest_level_down": suggest_down,
        "reasoning": reasoning,
    }


# ── Log Maintenance ──

def prune_log(
    log: list[dict],
    max_entries: int = 500,
    keep_types: Optional[set[str]] = None,
) -> list[dict]:
    """
    Prune a learning log to stay within size limits.

    Strategy:
    1. Always keep level_change and calibration_completed events.
    2. Keep the most recent max_entries of everything else.

    Args:
        log: the full log
        max_entries: maximum entries to retain
        keep_types: event types to always keep (never prune)

    Returns:
        Pruned log (new list).
    """
    if len(log) <= max_entries:
        return list(log)

    keep_types = keep_types or {"level_change", "calibration_completed"}

    # Separate always-keep from pruneable
    always_keep = [e for e in log if e.get("event_type") in keep_types]
    pruneable = [e for e in log if e.get("event_type") not in keep_types]

    # Keep the tail of pruneable entries
    budget = max(0, max_entries - len(always_keep))
    kept_pruneable = pruneable[-budget:] if budget > 0 else []

    # Merge and sort by timestamp
    combined = always_keep + kept_pruneable
    combined.sort(key=lambda e: e.get("timestamp", ""))

    return combined


def log_summary(log: list[dict]) -> dict:
    """
    Generate a compact summary of the learning log.

    Useful for the user profile dashboard.
    """
    type_counts = {}
    for entry in log:
        et = entry.get("event_type", "unknown")
        type_counts[et] = type_counts.get(et, 0) + 1

    first_ts = log[0].get("timestamp", "") if log else ""
    last_ts = log[-1].get("timestamp", "") if log else ""

    return {
        "total_entries": len(log),
        "event_counts": type_counts,
        "first_entry": first_ts,
        "last_entry": last_ts,
    }
