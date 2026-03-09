"""
NOPREPP — Module H: Cost Tracker

Real-time token usage tracking with overhead/reasoning split.
Tracks costs at task, project, and session levels.

Research-informed design decisions (from Context Management Research):
- Track context assembly tokens separately from reasoning tokens
- Surface overhead % in dashboard so users see what's "work" vs "plumbing"
- Per-task and per-project aggregation (not just raw token counts)
- Cost-per-outcome tracking (Competitive Advantage #7)
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from .agent_registry import load_registry


# ── Data Classes ──

@dataclass
class TokenUsage:
    """Token usage for a single operation."""
    input_tokens: int = 0
    output_tokens: int = 0
    overhead_tokens: int = 0  # Context assembly, system prompt, etc.
    reasoning_tokens: int = 0  # Actual LLM reasoning output

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def overhead_ratio(self) -> float:
        """What fraction of input tokens is overhead vs actual task content."""
        if self.input_tokens == 0:
            return 0.0
        return round(self.overhead_tokens / self.input_tokens, 3)


@dataclass
class CostEntry:
    """Cost record for a single API call."""
    task_id: str
    provider: str
    model_id: str
    agent_id: str
    tokens: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    latency_ms: int = 0
    timestamp: float = field(default_factory=time.time)
    is_retry: bool = False
    is_validation: bool = False  # Was this a validation call (overhead)?
    metadata: dict = field(default_factory=dict)


@dataclass
class TaskCostSummary:
    """Aggregated cost for a single task (may include retries)."""
    task_id: str
    task_type: str
    agent_id: str  # Primary agent
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_overhead_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: int = 0
    attempts: int = 0
    retries: int = 0
    validation_cost_usd: float = 0.0
    providers_used: list[str] = field(default_factory=list)


@dataclass
class ProjectCostSummary:
    """Aggregated cost for an entire project."""
    project_id: str
    task_summaries: list[TaskCostSummary] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_overhead_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: int = 0
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    retries: int = 0
    validation_cost_usd: float = 0.0

    @property
    def overhead_ratio(self) -> float:
        """What fraction of total cost is overhead (context, validation, retries)."""
        if self.total_cost_usd == 0:
            return 0.0
        overhead = self.validation_cost_usd
        # Add retry costs as overhead
        for ts in self.task_summaries:
            if ts.retries > 0:
                # Approximate: retry cost = total / attempts * retries
                if ts.attempts > 0:
                    overhead += (ts.total_cost_usd / ts.attempts) * ts.retries
        return round(overhead / self.total_cost_usd, 3)

    @property
    def cost_per_completed_task(self) -> float:
        """Average cost per successfully completed task."""
        if self.completed_tasks == 0:
            return 0.0
        return round(self.total_cost_usd / self.completed_tasks, 6)


# ── Cost Tracker ──

class CostTracker:
    """
    Tracks costs across tasks and projects.

    Usage:
        tracker = CostTracker()
        tracker.record(entry)
        summary = tracker.get_project_summary("project-123")
    """

    def __init__(self):
        self._entries: list[CostEntry] = []

    def record(self, entry: CostEntry) -> None:
        """Record a cost entry."""
        self._entries.append(entry)

    def record_from_response(
        self,
        task_id: str,
        agent_id: str,
        response,  # AdapterResponse
        overhead_tokens: int = 0,
        is_retry: bool = False,
        is_validation: bool = False,
        pricing: Optional[dict] = None,
    ) -> CostEntry:
        """
        Create and record a cost entry from an AdapterResponse.

        Args:
            task_id: Task identifier
            agent_id: Agent identifier from registry
            response: AdapterResponse from the adapter
            overhead_tokens: Tokens used for context assembly (not task content)
            is_retry: Whether this was a retry attempt
            is_validation: Whether this was a validation call
            pricing: Optional pricing dict {input_per_million, output_per_million}

        Returns:
            The created CostEntry
        """
        cost = 0.0
        if pricing:
            cost = (
                (response.input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
                + (response.output_tokens / 1_000_000) * pricing.get("output_per_million", 0)
            )

        entry = CostEntry(
            task_id=task_id,
            provider=response.provider,
            model_id=response.model_id,
            agent_id=agent_id,
            tokens=TokenUsage(
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                overhead_tokens=overhead_tokens,
                reasoning_tokens=max(0, response.output_tokens - overhead_tokens),
            ),
            cost_usd=round(cost, 6),
            latency_ms=response.latency_ms,
            is_retry=is_retry,
            is_validation=is_validation,
        )
        self.record(entry)
        return entry

    def get_task_summary(self, task_id: str) -> TaskCostSummary:
        """Get aggregated cost summary for a task."""
        entries = [e for e in self._entries if e.task_id == task_id]
        if not entries:
            return TaskCostSummary(task_id=task_id, task_type="", agent_id="")

        summary = TaskCostSummary(
            task_id=task_id,
            task_type=entries[0].metadata.get("task_type", ""),
            agent_id=entries[0].agent_id,
        )

        providers = set()
        for entry in entries:
            summary.total_input_tokens += entry.tokens.input_tokens
            summary.total_output_tokens += entry.tokens.output_tokens
            summary.total_overhead_tokens += entry.tokens.overhead_tokens
            summary.total_cost_usd += entry.cost_usd
            summary.total_latency_ms += entry.latency_ms
            summary.attempts += 1
            if entry.is_retry:
                summary.retries += 1
            if entry.is_validation:
                summary.validation_cost_usd += entry.cost_usd
            providers.add(entry.provider)

        summary.total_cost_usd = round(summary.total_cost_usd, 6)
        summary.validation_cost_usd = round(summary.validation_cost_usd, 6)
        summary.providers_used = sorted(providers)
        return summary

    def get_project_summary(self, project_id: str = "") -> ProjectCostSummary:
        """
        Get aggregated cost summary for a project.

        If project_id is empty, aggregates all entries.
        """
        # Group entries by task
        task_ids = sorted(set(e.task_id for e in self._entries))

        summary = ProjectCostSummary(project_id=project_id)
        for task_id in task_ids:
            task_summary = self.get_task_summary(task_id)
            summary.task_summaries.append(task_summary)
            summary.total_input_tokens += task_summary.total_input_tokens
            summary.total_output_tokens += task_summary.total_output_tokens
            summary.total_overhead_tokens += task_summary.total_overhead_tokens
            summary.total_cost_usd += task_summary.total_cost_usd
            summary.total_latency_ms += task_summary.total_latency_ms
            summary.total_tasks += 1
            summary.retries += task_summary.retries
            summary.validation_cost_usd += task_summary.validation_cost_usd

        summary.total_cost_usd = round(summary.total_cost_usd, 6)
        summary.validation_cost_usd = round(summary.validation_cost_usd, 6)
        return summary

    def get_single_agent_comparison(self, project_id: str = "") -> dict:
        """
        Calculate what the project would have cost using only the most
        expensive agent (Competitive Advantage #7: cost savings summary).

        Returns dict with actual_cost, single_agent_cost, savings_usd, savings_pct.
        """
        registry = load_registry()
        if not registry:
            return {"actual_cost": 0, "single_agent_cost": 0, "savings_usd": 0, "savings_pct": 0}

        # Find most expensive agent
        max_output_price = max(
            a.get("pricing", {}).get("output_per_million", 0)
            for a in registry
        )
        max_input_price = max(
            a.get("pricing", {}).get("input_per_million", 0)
            for a in registry
        )

        # Calculate what it would cost with the most expensive agent
        single_agent_cost = 0.0
        for entry in self._entries:
            single_agent_cost += (
                (entry.tokens.input_tokens / 1_000_000) * max_input_price
                + (entry.tokens.output_tokens / 1_000_000) * max_output_price
            )

        actual_cost = sum(e.cost_usd for e in self._entries)
        savings = max(0, single_agent_cost - actual_cost)

        return {
            "actual_cost": round(actual_cost, 4),
            "single_agent_cost": round(single_agent_cost, 4),
            "savings_usd": round(savings, 4),
            "savings_pct": round((savings / single_agent_cost * 100) if single_agent_cost > 0 else 0, 1),
        }

    def clear(self):
        """Clear all entries (for testing)."""
        self._entries.clear()
