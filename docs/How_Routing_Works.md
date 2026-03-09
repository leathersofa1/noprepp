# How Routing Works

NOPREPP selects the best agent for each task using a weighted scoring engine that balances three dimensions: **capability**, **cost**, and **speed**. This document explains the routing pipeline from task submission to agent assignment.

---

## The Three Scoring Dimensions

Every agent in the registry has scores across three dimensions, each normalized to a 0.0–1.0 scale.

**Capability** is a per-task-type score defined in the agent registry. Each agent lists scores for task types like `code_generation`, `debugging`, `testing`, `documentation`, `review`, `architecture`, etc. A score of 0.95 means the agent is excellent at that task type; 0.0 means it has no known ability. These scores are set when adding an agent and can be updated via the API as you observe real performance.

**Cost** is computed from the agent's output pricing. The formula is `1.0 - (output_price_per_million / max_ceiling)`, where the ceiling is the most expensive model in the registry. Cheaper agents score higher. This means a free model scores 1.0 and the most expensive model scores near 0.0.

**Speed** is computed from `latency_estimate_ms` in the agent registry. The formula mirrors cost scoring: `1.0 - (latency_ms / max_ceiling)`. Faster agents score higher. If an agent has no latency data, the system falls back to a cost-based proxy (cheaper models are assumed faster).

---

## Weight Vectors and Constraint Modes

The three dimension scores are combined into a single **combined score** using a weight vector that sums to 1.0. The weight vector determines how much each dimension matters for the current task.

NOPREPP ships with four named constraint modes:

- **budget** — capability: 0.2, cost: 0.7, speed: 0.1. Prioritizes cheapest agent that can handle the task.
- **balanced** — capability: 0.5, cost: 0.3, speed: 0.2. Default mode. Good balance for most tasks.
- **quality** — capability: 0.8, cost: 0.1, speed: 0.1. Picks the most capable agent regardless of price.
- **speed** — capability: 0.2, cost: 0.1, speed: 0.7. Picks the fastest agent that meets minimum capability.

You can also pass a **custom weight vector** as a dictionary (e.g., `{"capability": 0.6, "cost": 0.3, "speed": 0.1}`). The system normalizes any vector so the three values sum to 1.0.

The combined score formula is:

```
combined = (capability_score * weight_capability)
         + (cost_score * weight_cost)
         + (speed_score * weight_speed)
```

Agents are sorted by combined score descending. Ties are broken by capability score.

---

## Dynamic Budget Adjustment

When a project has a budget cap and the remaining budget drops below 30% of the cap, the system automatically shifts 0.2 weight from capability to cost. This nudges routing toward cheaper agents as budget runs low, preventing overspend on the last few tasks.

This adjustment can be disabled by setting `lock_weights: true` on the project's weight configuration.

---

## The Routing Pipeline

When you submit a task via `POST /api/execute`, this is what happens:

1. **Brain decomposition.** The brain module parses your request into individual tasks, each tagged with a `task_type` (e.g., `code_generation`, `debugging`).

2. **Weight resolution.** The system reads the project's constraint mode (or custom weights) and resolves the weight vector. If the budget is low and weights aren't locked, dynamic adjustment applies.

3. **Agent ranking.** For each task, the ranking engine scores every available agent (status = "available") across all three dimensions, applies the weight vector, and produces a sorted list.

4. **Agent assignment.** The top-ranked agent is assigned to the task.

5. **Context assembly.** The context loader builds the agent's prompt by combining tiered rule files (fundamental rules + role-specific rules + learned rules), filtering out any rules the user has disabled.

6. **Dispatch.** The task is sent to the assigned agent's provider API with the assembled prompt context.

7. **Validation.** The output validator checks the response for quality and completeness. If validation fails, the system may retry with the same agent or fall back to the agent's designated `fallback_agent`.

8. **Cost tracking.** Actual token usage and cost are recorded against the project's budget.

---

## The Explain Endpoint

If you want to understand *why* an agent was selected, use the explain endpoint:

```
POST /api/explain/ranking
```

This returns a plain-language explanation of the routing decision, including the weight vector used, how each agent scored, and what tradeoffs were made. This is useful for debugging routing decisions and for building trust in the system's choices.

---

## The Ranking API

You can query the ranking engine directly without executing a task:

```
GET /api/agents/rank?task_type=code_generation&mode=quality
```

This returns all available agents sorted by their combined score for the given task type and constraint mode. Each entry includes the individual dimension scores and the weights used, so you can see exactly how the ranking was computed.

---

## Fallback Chains

Each agent can specify a `fallback_agent` in the registry. If the primary agent fails (API error, rate limit, validation failure), the system automatically retries with the fallback agent. This creates a chain of increasingly reliable (usually cheaper/slower) agents that prevents single-point failures.

If no fallback is specified, or the fallback also fails, the task is marked as failed and the error is recorded.

---

## Rule Fitness Integration

When rule fitness tracking is enabled, the system records which rules were active during each task execution. Over time, this builds a statistical picture of which rules correlate with successful outcomes. Rules with consistently low fitness scores may be candidates for revision or removal. See the `rules/README.md` for details on editing rules.
