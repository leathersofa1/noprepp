# Adding and Managing Agents

NOPREPP ships with a default registry of 20 agents across 8 providers. You can add your own agents, update existing ones, or remove agents you don't use — all through the REST API or by editing the registry JSON directly.

---

## The Agent Registry

Agent configurations are stored in `noprepp/data/agent_registry.json`. Each agent entry defines its identity, pricing, capability scores, and operational metadata. The registry is read from disk on every ranking call, so changes take effect immediately with no restart.

---

## Adding an Agent via API

```
POST /api/agents
Content-Type: application/json

{
  "agent_id": "my-custom-model",
  "display_name": "My Custom Model",
  "provider": "openai",
  "model_id": "ft:gpt-4o-2024-08-06:my-org::abc123",
  "context_window": 128000,
  "max_output": 16384,
  "latency_estimate_ms": 3000,
  "pricing": {
    "input_per_million": 2.50,
    "output_per_million": 10.00
  },
  "capabilities": {
    "code_generation": 0.80,
    "debugging": 0.75,
    "documentation": 0.85
  },
  "agentic": false,
  "status": "available",
  "fallback_agent": "gpt-4o"
}
```

**Required fields:** `agent_id`, `display_name`, `provider`, `model_id`, `pricing`, `capabilities`.

**Defaults applied if omitted:** `context_window` (128000), `max_output` (4096), `latency_estimate_ms` (5000), `status` ("available"), `agentic` (false).

**Validation rules:**
- `agent_id` must be unique across the registry.
- `pricing.input_per_million` and `pricing.output_per_million` must be non-negative numbers.
- All capability scores must be between 0.0 and 1.0.
- At least one capability score is required.
- `context_window`, `max_output`, and `latency_estimate_ms` must be positive integers.

The endpoint returns `201` with the full agent record on success, `409` if the agent_id already exists, or `400` for validation errors.

---

## Updating an Agent

Use a partial update to change any fields on an existing agent:

```
PUT /api/agents/my-custom-model
Content-Type: application/json

{
  "pricing": {
    "output_per_million": 8.00
  },
  "capabilities": {
    "code_generation": 0.85,
    "testing": 0.70
  },
  "latency_estimate_ms": 2500
}
```

Pricing and capabilities use **nested merge** — you only need to send the fields you want to change. Existing keys you don't include are preserved. For example, sending `{"capabilities": {"code_generation": 0.85}}` updates code_generation but leaves all other capability scores untouched.

The `agent_id` field cannot be changed. To rename an agent, remove the old one and add a new one.

Returns `200` with the updated agent, `404` if not found, or `400` for validation errors.

---

## Removing an Agent

```
DELETE /api/agents/my-custom-model
```

Returns `200` with a confirmation message, or `404` if the agent doesn't exist.

Note: if other agents reference this agent as their `fallback_agent`, those references will point to a non-existent agent. Update or remove those references as needed.

---

## Editing the Registry Directly

You can also edit `noprepp/data/agent_registry.json` in a text editor. The file is a JSON array of agent objects. The format for each entry matches the API request body above, with all fields present.

After editing, save the file. No restart is needed — the registry is loaded from disk on each ranking request.

---

## Setting Capability Scores

Capability scores (0.0–1.0) tell the ranking engine how well an agent handles each task type. These are the task types NOPREPP recognizes:

- `code_generation` — writing new code from specifications
- `debugging` — diagnosing and fixing bugs
- `testing` — writing and running tests
- `documentation` — writing docs, comments, guides
- `architecture` — system design and planning
- `frontend` — UI/UX implementation
- `backend` — server-side logic and APIs
- `design` — visual and interaction design
- `review` — code review and quality assessment
- `refactoring` — restructuring existing code
- `algorithm` — algorithmic problem solving

You can add custom task types beyond this list. Any string key works — just make sure your brain prompts and task decomposition use the same key names so the ranking engine can match them.

**How to estimate scores:** Start with the model provider's published benchmarks as a rough guide. A flagship model (GPT-5, Claude Opus, Gemini Ultra) typically scores 0.85–0.95 on its strongest areas. Mid-tier models (Sonnet, GPT-4o) score 0.75–0.88. Lightweight models (Haiku, GPT-4o-mini) score 0.55–0.75. Adjust based on your own observations over time.

---

## Updating the Model Performance Table

As you run tasks, you'll observe how agents actually perform. Use the update endpoint to adjust scores based on real results:

```
PUT /api/agents/claude-sonnet-4-5
Content-Type: application/json

{
  "capabilities": {
    "testing": 0.78
  },
  "latency_estimate_ms": 3800
}
```

You can also update pricing when providers change their rates, or adjust `latency_estimate_ms` based on observed response times.

The rule fitness system (when enabled) provides statistical data on which rules correlate with success — but agent capability scores are still managed manually. This is intentional: automated score adjustment is on the roadmap but requires enough execution history to be statistically meaningful.

---

## Provider API Keys

NOPREPP uses a BYOK (Bring Your Own Key) model. Each provider requires an API key in your `.env` file. Check `.env.example` for the variable names:

- `ANTHROPIC_API_KEY` — for Claude models (Anthropic)
- `OPENAI_API_KEY` — for GPT models (OpenAI)
- `GOOGLE_API_KEY` — for Gemini models (Google)
- `DEEPSEEK_API_KEY` — for DeepSeek models
- `MISTRAL_API_KEY` — for Mistral models
- `MINIMAX_API_KEY` — for MiniMax models

An agent will fail at dispatch time if its provider's API key is missing or invalid. The fallback chain will then activate if a fallback agent is configured.

---

## Example: Adding a Local Model

If you're running a local model (e.g., via Ollama or vLLM), you can register it as an agent with zero pricing:

```
POST /api/agents
Content-Type: application/json

{
  "agent_id": "local-codellama-70b",
  "display_name": "Local CodeLlama 70B",
  "provider": "openai",
  "model_id": "codellama-70b",
  "context_window": 16384,
  "max_output": 4096,
  "latency_estimate_ms": 8000,
  "pricing": {
    "input_per_million": 0.0,
    "output_per_million": 0.0
  },
  "capabilities": {
    "code_generation": 0.70,
    "debugging": 0.60
  },
  "status": "available"
}
```

Set the provider to `"openai"` if your local server exposes an OpenAI-compatible API (most do). Configure the base URL in your `.env` or API adapter as needed.

With zero pricing, this agent will score 1.0 on the cost dimension, making it strongly preferred in budget mode.
