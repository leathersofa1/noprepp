# NOPREPP

A multi-agent orchestration platform for non-technical individual users. It turns a plain-language request into a reviewed plan, routes work to the best-fit AI agents across multiple providers, tracks cost and confidence, and explains why each routing decision was made.

**Version:** v0.9.24
**Status:** Phase 2 in progress — Session 24 rule-fitness tracking + editable rule repository landed in code; Session 25 GitHub-launch prep remains  
**Owner:** Jack

## Read Order

If you are an agent working in this repository, read in this order:

1. `CLAUDE.md`
2. `README.md`
3. `docs/Handoff_Notes.md`
4. `docs/Project_Spec.md`
5. `docs/Roadmap.md`
6. `docs/Work_Log.md`
7. `docs/TDD_Protocol.md`
8. The specific files you plan to modify

`docs/Handoff_Notes.md` is the canonical first-stop handoff document.  
`docs/Frontend_Handoff.md` is the detailed frontend appendix for Session 21 work.  
No canonical handoff material should live under `noprepp/docs/`.

## What Exists Now

- FastAPI backend with auto-handoff and execution verification support
- SQLite persistence via SQLAlchemy
- 20 agents across 8 providers in the registry
- Full plan/preview/execute/explain/budget/rule-learning pipeline
- Auto-handoff endpoint with server-side planning
- Multi-plan proposal endpoint with per-mode server-side planning variants
- Post-task verification agent with PASS / FLAG / FAIL verdicts
- Rule-fitness tracking with batched evaluation and SQLite persistence
- Rule fitness inspect endpoint: `GET /api/rules/fitness`
- Skill adaptation and learning log
- React frontend shell served from FastAPI as extracted static assets
- React frontend shell now uses clarification-first review, proposal selection, approved-plan execution flow, and a bundled static frontend asset
- Frontend build pipeline now uses local `npm` + `esbuild` instead of runtime Babel/CDN React
- Current full-suite baseline: 962 passing tests
- Session 23 stabilization smoke coverage: targeted frontend/API slices passing

## Current Product Shape

Core flow:

User request -> Brain planning -> Plan preview and approval -> Multi-agent execution -> Output validation and confidence scoring -> Cost tracking and savings summary -> Explain mode and project history

Primary backend capabilities:

- Agent ranking with quality / speed / cost weighting
- Cross-provider fallback logic
- Separate planning brain and execution-brain verifier path in auto-handoff
- Multi-plan proposal generation across budget / balanced / quality / speed modes
- Budget estimation and budget gates
- Plan decomposition preview with risks and fallback chains
- Explain mode for routing decisions
- Verification annotations passed into downstream task context
- Internet scanner and rule-learning pipeline
- Experience-based rule generation from failures
- User skill adaptation with beginner/intermediate/advanced guardrails

## Repository Structure

```text
.
├── CLAUDE.md
├── README.md
├── docs/
│   ├── Frontend_Handoff.md
│   ├── Frontend_Logic_Structure.md
│   ├── Handoff_Notes.md
│   ├── Project_Spec.md
│   ├── Roadmap.md
│   ├── TDD_Protocol.md
│   └── Work_Log.md
├── outputs/
│   ├── marketing/
│   ├── reports/
│   └── research/
└── noprepp/
    ├── data/
    ├── requirements.txt
    ├── rules/
    ├── src/
    │   ├── backend/
    │   └── frontend/
    ├── tests/
    └── venv/
```

## Key Files

- `docs/Handoff_Notes.md`: canonical session handoff summary
- `docs/Frontend_Handoff.md`: detailed Session 21 frontend build appendix
- `docs/Frontend_Logic_Structure.md`: screen flow and UX logic
- `docs/Project_Spec.md`: authoritative product and system specification
- `noprepp/src/backend/app.py`: FastAPI entrypoint
- `noprepp/src/frontend/templates/react_app.html`: thin mount shell for the current command-center frontend
- `noprepp/src/frontend/static/app/noprepp-app.bundle.js`: bundled frontend shell served in production mode
- `noprepp/scripts/build_frontend.mjs`: frontend build script

## Agent Routing

When recommending follow-up work, use a concrete route from this table instead of a generic placeholder.

| Task Tag | Recommended Agent | Use When |
|----------|-------------------|----------|
| `CODE_GENERATION` | `Codex` | Backend/frontend implementation, refactors, endpoint wiring, dependency remediation |
| `TESTING` | `Codex` | TDD slices, regression tests, smoke/full-suite execution |
| `DEBUGGING` | `Codex` | Root-cause analysis, bug isolation, failure reproduction |
| `REVIEW` | `Codex` | Code review, security audit, structural sanity pass |
| `DOCUMENTATION` | `Claude (Cowork)` | Handoff notes, roadmap updates, workflow docs, product-facing explanation |
| `DESIGN` | `Claude (Cowork)` | UX direction, layout logic, feature framing, frontend spec work |
| `RESEARCH` | `Claude (Cowork)` | Competitive analysis, technical research, market/positioning scans |

Preferred response format:

- `[AGENT: CODE_GENERATION -> Codex]`
- `[AGENT: DOCUMENTATION -> Claude (Cowork)]`

## Running The Project

Use the local virtual environment when possible.

```bash
cd ~/Desktop/products/Individual\ Platform/noprepp

# install frontend build dependencies once
npm install

# rebuild frontend bundle after changing static/app source files
npm run build:frontend

# smoke test
./venv/bin/python -m pytest tests/test_smoke.py -v

# full suite
./venv/bin/python -m pytest tests/ -v

# run backend
./venv/bin/uvicorn src.backend.app:app --reload
```

App URL:

- `http://127.0.0.1:8000/` -> current command-center shell
- `http://127.0.0.1:8000/classic` -> legacy HTML UI

## Session 21

Session 21 is complete.

The implementation inputs are:

- `docs/Handoff_Notes.md`
- `docs/Frontend_Handoff.md`
- `docs/Frontend_Logic_Structure.md`

The current frontend now mounts from `react_app.html` and loads extracted assets from `src/frontend/static/app/`.
The active shell includes header-level help links, clarification-first proposal review, review-step budget controls, relevant-project scanning, approved-plan execution, verification visibility, and a read-only execution-history repository until memory-backed navigation exists.

## Next Step

Session 24 remainder: editable rule repository + per-rule enable/disable controls, then Session 25 GitHub launch prep.
