# NOPREPP

An open-source multi-agent orchestration platform that routes tasks to the best available AI agent based on capability, cost, and speed. Built for individual users who want to leverage multiple LLM providers without managing the complexity themselves.

## What It Does

You describe a task in plain language. NOPREPP's brain decomposes it into subtasks, ranks every available agent across three dimensions (capability, cost, speed), assigns the best-fit agent to each subtask, executes them, validates the outputs, and tracks your spend — all through a single API call or the built-in web UI.

**Core features:**

- Agent routing across 8+ LLM providers (Anthropic, OpenAI, Google, DeepSeek, Mistral, MiniMax, and more)
- Quality/speed/cost dial with four preset modes (budget, balanced, quality, speed) or custom weight vectors
- Automatic fallback chains when an agent fails
- Output validation with confidence scoring
- Real-time cost tracking with budget enforcement
- Explain mode that tells you why each routing decision was made
- Editable rule system that shapes agent behavior
- Rule fitness tracking that measures which rules correlate with success
- User skill adaptation (beginner/intermediate/advanced)
- Project history and artifact export

## Quick Start

**Prerequisites:** Python 3.10+, Node.js 18+ (for frontend build)

```bash
# Clone the repo
git clone https://github.com/leathersofa1/noprepp.git
cd noprepp

# Configure API keys
cp .env.example .env
# Edit .env and add your API keys for the providers you want to use

# Set up Python environment
cd noprepp
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Build the frontend (required — the UI won't load without this)
npm install
npm run build:frontend

# Run the server
uvicorn src.backend.app:app --reload
```

Open `http://127.0.0.1:8000/` in your browser. Interactive API documentation is available at `http://127.0.0.1:8000/docs` (Swagger UI) — you can test every endpoint directly from the browser.

## Frontend

NOPREPP includes a React-based web UI served directly by the FastAPI backend. The frontend source lives in `noprepp/src/frontend/` as JSX files and CSS. It is not a separate app or a separate server — FastAPI serves the compiled bundle as a static asset alongside the API.

**What the build step does:** The `npm run build:frontend` command runs esbuild, which compiles the JSX source files into a single `noprepp-app.bundle.js` file. This takes a few seconds. The compiled bundle is gitignored (it's a build artifact), so you must run this step after cloning. If you skip it, the UI page will be blank.

**What the UI provides:** The web interface is a single-page command center with the following screens:

- **Main workspace** — submit requests, review the brain's task decomposition, select from multiple plan proposals (budget/balanced/quality/speed), approve and execute, and view results with verification status and confidence scores.
- **Cost workspace** — real-time budget tracking, cost estimates before execution, and spending breakdown by agent and task.
- **Explain workspace** — plain-language explanations of why each agent was selected, with the weight vectors and dimension scores shown.
- **Task repository** — read-only execution history for the current project, showing tasks, outputs, and costs from the active session. (Backend-persisted cross-session history is planned for a future release.)
- **Settings drawer** — configure the quality/speed/cost dial, toggle rule fitness tracking (AUTO/ON/OFF), and manage agent registry visibility.
- **Onboarding and calibration** — skill-level assessment that adjusts how the system communicates with you (beginner/intermediate/advanced).

The UI is fully functional but intentionally minimal — it's a command center for orchestration, not a chat interface.

**Rebuilding after changes:** If you edit any `.jsx` file in `src/frontend/static/app/`, run `npm run build:frontend` again to recompile. The `--reload` flag on uvicorn will pick up backend changes automatically, but frontend changes require a rebuild.

## API Keys (BYOK)

NOPREPP uses a Bring Your Own Key model. You only need keys for the providers you want to use. See `.env.example` for the full list of supported providers. Agents whose provider key is missing will be skipped during routing.

## Project Structure

```
noprepp/
├── .env.example          # API key template
├── .gitignore
├── LICENSE               # MIT
├── README.md             # This file
├── docs/
│   ├── How_Routing_Works.md   # How the ranking engine selects agents
│   └── Adding_Agents.md       # How to add, update, and remove agents
└── noprepp/              # The engine
    ├── data/
    │   └── agent_registry.json  # 20 pre-configured agents
    ├── rules/                   # Editable rule files (see rules/README.md)
    ├── src/
    │   ├── backend/             # FastAPI app + all modules
    │   │   ├── app.py           # Main entrypoint and all API routes
    │   │   └── modules/         # Agent registry, context loader, brain, etc.
    │   └── frontend/            # React UI
    │       ├── templates/       # HTML shells (react_app.html, calibration, etc.)
    │       └── static/app/      # JSX source + CSS (bundle built from here)
    ├── scripts/
    │   ├── build_frontend.mjs   # esbuild config for frontend compilation
    │   └── create_distribution.py
    ├── tests/                   # Full test suite (~960+ tests)
    ├── requirements.txt         # Python dependencies
    └── package.json             # Node dependencies (React, esbuild)
```

## Key Endpoints

**Task execution:**
- `POST /api/execute` — submit a parsed plan for multi-agent execution
- `POST /api/auto` — end-to-end auto-handoff (plan + execute in one call)
- `POST /api/auto/plans` — generate multiple plan proposals across constraint modes

**Agent management:**
- `GET /api/agents` — list all agents in the registry
- `POST /api/agents` — add a new agent
- `PUT /api/agents/{agent_id}` — update an existing agent
- `DELETE /api/agents/{agent_id}` — remove an agent
- `GET /api/agents/rank?task_type=code_generation&mode=quality` — rank agents for a task type

**Planning and explanation:**
- `POST /api/brain/parse` — parse a natural-language request into a plan
- `POST /api/brain/plan` — full brain planning with decomposition
- `POST /api/plan/preview` — preview a plan with risk analysis and fallback chains
- `POST /api/plan/approve` — approve a previewed plan for execution
- `POST /api/explain/ranking` — plain-language explanation of a routing decision
- `POST /api/explain/plan` — explain a full plan's routing choices
- `POST /api/budget/estimate` — estimate cost before executing

**Projects and history:**
- `POST /api/projects` — create a project
- `GET /api/projects/{project_id}` — get project details
- `GET /api/projects/{project_id}/history` — view execution history
- `GET /api/projects/{project_id}/export` — download project artifacts as a ZIP
- `GET /api/projects/{project_id}/dial` — get project's constraint mode
- `PUT /api/projects/{project_id}/dial` — set project's constraint mode

**Rules:**
- `GET /api/rules/list` — list all rule files with enable/disable state
- `PUT /api/rules/{rule_id}/toggle` — enable or disable a rule
- `GET /api/rules/fitness` — view rule fitness scores
- `POST /api/rules/learn` — trigger rule learning from execution outcomes
- `POST /api/rules/approve` — approve a learned rule

**Users and skill adaptation:**
- `POST /api/users` — create a user
- `GET /api/users/{user_id}` — get user profile
- `POST /api/users/{user_id}/calibrate` — submit calibration answers
- `GET /api/users/{user_id}/progression` — view skill level progression

**System:**
- `GET /api/health` — health check (returns server status and version)
- `GET /docs` — interactive API documentation (Swagger UI)

## Documentation

- [How Routing Works](docs/How_Routing_Works.md) — the ranking engine, weight vectors, constraint modes, and the full routing pipeline
- [Adding Agents](docs/Adding_Agents.md) — how to add, update, and remove agents via API or JSON, with examples including local models
- [Rules README](noprepp/rules/README.md) — the tiered rule system, how to edit rules, and rule fitness tracking

## Running Tests

```bash
cd noprepp
source venv/bin/activate

# Full suite
python -m pytest tests/ -v

# Smoke test only
python -m pytest tests/test_smoke.py -v
```

Note: 17 frontend tests require the compiled bundle to exist. If you haven't run `npm run build:frontend`, these tests will be skipped automatically. All other tests run without the frontend build step.

## Common Operations (curl examples)

Create a project, submit a request, and check results — all from the terminal:

```bash
# Create a project
curl -X POST http://127.0.0.1:8000/api/projects \
  -H "Content-Type: application/json" \
  -d '{"name": "my-first-project", "description": "Testing NOPREPP"}'

# Generate plan proposals across all constraint modes (budget/balanced/quality/speed)
curl -X POST http://127.0.0.1:8000/api/auto/plans \
  -H "Content-Type: application/json" \
  -d '{"project_id": 1, "user_request": "Write a Python script that fetches weather data from an API"}'

# End-to-end auto-handoff (plan + execute in one call)
curl -X POST http://127.0.0.1:8000/api/auto \
  -H "Content-Type: application/json" \
  -d '{"project_id": 1, "user_request": "Write unit tests for a calculator module", "mode": "balanced"}'

# Rank agents for a task type
curl "http://127.0.0.1:8000/api/agents/rank?task_type=code_generation&mode=quality"

# Get a plain-language explanation of why an agent was selected
curl -X POST http://127.0.0.1:8000/api/explain/ranking \
  -H "Content-Type: application/json" \
  -d '{"task_type": "code_generation", "mode": "balanced"}'

# Estimate cost before executing
curl -X POST http://127.0.0.1:8000/api/budget/estimate \
  -H "Content-Type: application/json" \
  -d '{"project_id": 1, "tasks": [{"task_type": "code_generation", "description": "Build a REST API"}]}'
```

You can also explore every endpoint interactively at `http://127.0.0.1:8000/docs`.

## Clearing Session State

The web UI stores session data (active project, user ID, skill level, budget cap) in your browser's localStorage. If you want to start completely fresh:

- **New project only:** Click the "New Build" button in the UI. This clears the current project and its history while keeping your user profile.
- **Full reset:** Open your browser's developer tools (F12), go to the Console tab, and run:
  ```js
  localStorage.clear();
  location.reload();
  ```
  This removes all NOPREPP state and returns the UI to the onboarding screen.

The localStorage keys used are: `noprepp_user_id`, `noprepp_project_id`, `noprepp_project_name`, `noprepp_budget_cap`, `noprepp_skill_level`. You can also remove them individually if needed.

## How Routing Works (Summary)

Each agent is scored on three dimensions: capability (how good is it at this task type), cost (how cheap is it), and speed (how fast is it). A weight vector controls the tradeoff. The default "balanced" mode weights capability at 50%, cost at 30%, speed at 20%. Switch to "budget" mode to favor cheap agents, "quality" mode to favor the most capable, or "speed" mode to favor the fastest. See [docs/How_Routing_Works.md](docs/How_Routing_Works.md) for the full explanation.

## Adding Your Own Agents

NOPREPP ships with 20 agents across 8 providers, but you can add any model that exposes an API. See [docs/Adding_Agents.md](docs/Adding_Agents.md) for the full guide, including examples for fine-tuned models and locally-hosted models.

## Troubleshooting

**`pip install` fails with "Failed building wheel for pydantic_core":** Upgrade pip first (`pip install --upgrade pip`). pydantic v2 ships pre-built wheels for Python 3.10-3.13 on most platforms, but an outdated pip may try to compile from source (which requires a Rust toolchain). Upgrading pip resolves this in most cases.

**Frontend page is blank after starting the server:** You need to build the frontend bundle first. Run `npm install && npm run build:frontend` from the `noprepp/` directory, then refresh the page.

**macOS: `python` command not found:** macOS ships with `python3`, not `python`. Use `python3` in all commands (e.g., `python3 -m venv venv`).

## License

MIT — see [LICENSE](LICENSE).
