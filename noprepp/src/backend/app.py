"""
NOPREPP — FastAPI Application

Phase 0 backend serving HTML frontend and API endpoints.
"""

import os
import logging
import time
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Optional
from pathlib import Path
from collections import defaultdict, deque
from threading import Lock
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Body, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse
from sqlalchemy.orm import Session

from .database import init_db, get_db
from .models import User, Project, Task, ExecutionAttempt, RuleFitnessStat
from .schemas import (
    UserCreate, UserResponse, ProjectCreate, ProjectResponse,
    TaskCreate, TaskResponse, BrainRequest, BrainResponse,
    CalibrationRequest, TaskPromptRequest,
    ExecuteRequest, ExecuteResponse, TaskExecutionResult,
    AgentCreateRequest, AgentUpdateRequest,
    WeightConfig, ExecutionHistoryResponse, TaskHistoryResponse,
    ExecutionAttemptResponse,
    ExplainRankingRequest, ExplainPlanRequest, DialConfigRequest,
    PlanPreviewRequest, PlanApprovalRequest,
    ScanRequest, RuleApprovalRequest,
    GateCheckRequest, PromptAdaptRequest,
    ExplanationAdaptRequest, LearningEventRequest,
    LevelChangeRequest,
    FailureAnalysisRequest, MultiFailureAnalysisRequest,
    ExperienceRuleApprovalRequest,
    AutoRequest, AutoResponse,
    MultiPlanRequest, MultiPlanResponse, MultiPlanProposal,
)
from .modules.brain import generate_meta_prompt, generate_task_prompt, parse_brain_response
from .modules.agent_registry import (
    add_agent as add_agent_to_registry,
    get_agent,
    load_registry,
    rank_agents,
    remove_agent as remove_agent_from_registry,
    resolve_weights,
    update_agent as update_agent_in_registry,
)
from .modules.cost_estimator import estimate_plan_cost
from .modules.calibration import get_calibration_questions, compute_skill_level
from .modules.task_executor import build_execution_plan, execute_plan, dispatch_single_task, TaskExecution
from .modules.cost_tracker import CostTracker
from .modules.explain_engine import (
    DialConfig,
    explain_ranking,
    explain_execution_decision,
    explain_plan,
)
from .modules.decomposition import (
    build_plan_preview,
    validate_approval,
    preview_to_dict,
)
from .modules.internet_scanner import (
    scan_for_similar_projects,
    scan_offline,
    scan_report_to_dict,
)
from .modules.rule_learner import (
    extract_rules_from_scan,
    approve_rules,
    learning_report_to_dict,
)
from .modules.guardrail_profiles import (
    get_profile,
    get_all_profiles,
    profile_to_dict,
)
from .modules.skill_adapter import (
    build_context,
    adapt_prompt_for_user,
    adapt_explanation_for_user,
    check_gate_for_user,
    filter_warnings_for_user,
    record_event,
    record_explanation_viewed,
    check_progression,
    apply_level_change,
    get_user_log_summary,
    maintain_log,
)
from .modules.experience_rule_generator import (
    FailureContext,
    analyze_failure as exp_analyze_failure,
    analyze_multiple_failures as exp_analyze_multiple,
    experience_report_to_dict,
)
from .modules.budget_manager import (
    BudgetState,
    estimate_plan_cost as budget_estimate_plan_cost,
    replan_to_cheaper_agents,
    check_budget_gate,
    update_budget_state,
    compute_savings_summary,
    get_budget_overview,
    compute_budget_status,
)
from .modules.rule_fitness import (
    RuleTriggerEvent,
    get_loaded_rule_ids_for_role,
    get_rule_fitness_tracker,
    normalize_weight_mode,
    resolve_rule_fitness_mode,
)

# ── Load Environment Variables ──
# Reads .env from the noprepp/ directory (project root).
# Keys become available via os.environ.get() across all modules.
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(_env_path)

logger = logging.getLogger(__name__)

# ── App Setup ──

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="NOPREPP",
    description="Multi-Agent Orchestration Platform — Phase 1",
    version="0.9.25",
    lifespan=lifespan,
)

# ── CORS Middleware ──
# Default to local frontend origins. Production origins should be injected via
# NOPREPP_ALLOWED_ORIGINS as a comma-separated list.
def _get_allowed_origins() -> list[str]:
    raw = os.environ.get("NOPREPP_ALLOWED_ORIGINS")
    if raw:
        origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
        if origins:
            return origins
    return [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]


ALLOWED_ORIGINS = _get_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)


# ── Rate Limiting ──

RATE_LIMIT_CONFIGS = {
    "execute": {"window_seconds": 60, "ip_limit": 60, "user_limit": 60},
    "auto": {"window_seconds": 60, "ip_limit": 30, "user_limit": 30},
    "auto_plans": {"window_seconds": 60, "ip_limit": 30, "user_limit": 30},
    "scan": {"window_seconds": 60, "ip_limit": 60, "user_limit": 60},
}
_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_RATE_LIMIT_LOCK = Lock()


def clear_rate_limit_store() -> None:
    with _RATE_LIMIT_LOCK:
        _RATE_LIMIT_BUCKETS.clear()


def _enforce_rate_limit(http_request: Request, scope: str, user_id: Optional[str] = None) -> None:
    config = RATE_LIMIT_CONFIGS.get(scope)
    if not config:
        return

    now = time.time()
    window_seconds = config["window_seconds"]
    client_ip = http_request.client.host if http_request.client else "unknown"
    bucket_keys = [(f"{scope}:ip:{client_ip}", config["ip_limit"])]
    if user_id:
        bucket_keys.append((f"{scope}:user:{user_id}", config["user_limit"]))

    retry_after = 0
    with _RATE_LIMIT_LOCK:
        for bucket_key, limit in bucket_keys:
            bucket = _RATE_LIMIT_BUCKETS[bucket_key]
            while bucket and bucket[0] <= now - window_seconds:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(
                    retry_after,
                    int(window_seconds - (now - bucket[0])) if bucket else window_seconds,
                )

        if retry_after > 0:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before retrying.",
                headers={"Retry-After": str(max(retry_after, 1))},
            )

        for bucket_key, _ in bucket_keys:
            _RATE_LIMIT_BUCKETS[bucket_key].append(now)


def _raise_internal_error(detail: str, exc: Exception) -> None:
    logger.exception(detail, exc_info=exc)
    raise HTTPException(status_code=500, detail=detail)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
STATIC_DIR = FRONTEND_DIR / "static"

# Templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Mount static files if directory exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── HTML Routes (Frontend) ──

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Main page — React SPA (served as static HTML, not Jinja2)."""
    react_path = TEMPLATES_DIR / "react_app.html"
    content = react_path.read_text(encoding="utf-8")
    return HTMLResponse(content=content)


@app.get("/classic", response_class=HTMLResponse)
async def home_classic(request: Request):
    """Classic (pre-React) main page — kept for backward compatibility."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/calibration", response_class=HTMLResponse)
async def calibration_page(request: Request):
    """Skill calibration flow."""
    questions = get_calibration_questions()
    return templates.TemplateResponse(request, "calibration.html", {
        "questions": questions,
    })


@app.get("/onboarding", response_class=HTMLResponse)
async def onboarding_page(request: Request):
    """Optional onboarding guide."""
    return templates.TemplateResponse(request, "onboarding.html")


# ── API Routes ──

# -- Users --

@app.post("/api/users", response_model=UserResponse)
def create_user(user_data: UserCreate, db: Session = Depends(get_db)):
    """Create a new user with default profile."""
    user = User(
        skill_level=user_data.skill_level,
        quality_default=user_data.quality_default,
        budget_default=user_data.budget_default,
        weight_config=(
            user_data.weight_config.model_dump() if user_data.weight_config
            else {"mode": "balanced", "lock_weights": False}
        ),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.get("/api/users/{user_id}", response_model=UserResponse)
def get_user(user_id: str, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@app.post("/api/users/{user_id}/calibrate")
def calibrate_user(user_id: str, calibration: CalibrationRequest, db: Session = Depends(get_db)):
    """Process calibration answers and update user profile."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    answers = [{"question_id": a.question_id, "answer": a.answer} for a in calibration.answers]
    result = compute_skill_level(answers)

    user.skill_level = result["skill_level"]
    user.skill_dimensions = result["skill_dimensions"]
    db.commit()
    db.refresh(user)

    return {
        "user_id": user.user_id,
        "skill_level": result["skill_level"],
        "skill_dimensions": result["skill_dimensions"],
    }


@app.get("/api/users/{user_id}/weights")
def get_user_weights(user_id: str, db: Session = Depends(get_db)):
    """Get a user's ranking weight configuration."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    config = user.weight_config or {"mode": "balanced", "lock_weights": False}
    resolved = resolve_weights(
        config.get("custom_weights") if config.get("mode") == "custom" else config.get("mode")
    )
    return {
        "config": config,
        "resolved_weights": resolved,
    }


@app.put("/api/users/{user_id}/weights")
def update_user_weights(
    user_id: str, weight_config: WeightConfig, db: Session = Depends(get_db)
):
    """Update a user's ranking weight configuration."""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.weight_config = weight_config.model_dump()
    db.commit()
    db.refresh(user)
    resolved = resolve_weights(
        weight_config.custom_weights.model_dump() if weight_config.mode == "custom" and weight_config.custom_weights
        else weight_config.mode
    )
    return {
        "config": user.weight_config,
        "resolved_weights": resolved,
    }


# -- Projects --

@app.post("/api/projects", response_model=ProjectResponse)
def create_project(project_data: ProjectCreate, db: Session = Depends(get_db)):
    """Create a new project."""
    # Verify user exists
    user = db.query(User).filter(User.user_id == project_data.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Resolve weight config
    weight_cfg = None
    if project_data.weight_config:
        dial = DialConfig(
            mode=project_data.weight_config.mode,
            custom_weights=(
                project_data.weight_config.custom_weights.model_dump()
                if project_data.weight_config.custom_weights else None
            ),
            lock_weights=project_data.weight_config.lock_weights,
        )
        weight_cfg = dial.to_dict()
        if project_data.weight_config.rule_fitness_tracking_enabled is not None:
            weight_cfg["rule_fitness_tracking_enabled"] = (
                project_data.weight_config.rule_fitness_tracking_enabled
            )

    project = Project(
        name=project_data.name,
        user_id=project_data.user_id,
        budget_cap=project_data.budget_cap,
        weight_config=weight_cfg,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


@app.get("/api/projects/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


# -- Brain (Central Intelligence) --

@app.post("/api/brain/plan")
def request_brain_plan(request: BrainRequest, db: Session = Depends(get_db)):
    """
    Step 1 of manual handoff: Generate the meta-prompt for the central brain.

    Returns the prompt text and step-by-step instructions for the user.
    """
    # Get user context if project exists
    user_skill = "beginner"
    project_name = "New Project"
    budget_cap = None
    budget_spent = 0.0

    if request.project_id:
        project = db.query(Project).filter(Project.project_id == request.project_id).first()
        if project:
            project_name = project.name
            budget_cap = project.budget_cap
            budget_spent = project.total_actual_cost
            user = db.query(User).filter(User.user_id == project.user_id).first()
            if user:
                user_skill = user.skill_level

    planning_preferences = (
        request.planning_preferences.model_dump(exclude_none=True)
        if request.planning_preferences else {}
    )
    if planning_preferences.get("budget_cap") is not None:
        budget_cap = planning_preferences["budget_cap"]
    disabled_rules = _get_disabled_rule_ids(db)

    result = generate_meta_prompt(
        user_message=request.user_message,
        project_id=request.project_id or "default",
        project_name=project_name,
        user_skill_level=user_skill,
        budget_cap=budget_cap,
        budget_spent=budget_spent,
        planning_preferences=planning_preferences,
        disabled_rules=disabled_rules,
    )
    get_rule_fitness_tracker().note_rules_loaded(
        RuleTriggerEvent(
            rule_ids=get_loaded_rule_ids_for_role("brain"),
            triggered_at=datetime.now(timezone.utc),
        )
    )

    return {
        "meta_prompt": result["meta_prompt"],
        "instructions": result["instructions"],
        "character_count": result["character_count"],
    }


@app.post("/api/brain/parse")
def parse_brain_plan(response_text: str = Body(..., media_type="application/json")):
    """
    Step 2 of manual handoff: Parse the brain's response.

    User pastes the brain's response here, platform extracts the task plan.
    Accepts a JSON-encoded string in the request body.
    """
    result = parse_brain_response(response_text)
    return result


@app.post("/api/brain/task-prompt")
def get_task_prompt(request: TaskPromptRequest, db: Session = Depends(get_db)):
    """
    Generate a prompt for a specific sub-agent task.

    Used during step-by-step task execution.
    Accepts a JSON body with task details and project context.
    """
    disabled_rules = _get_disabled_rule_ids(db)

    result = generate_task_prompt(
        task_description=request.task_description,
        task_type=request.task_type,
        agent_id=request.agent_id,
        task_context=request.task_context if request.task_context else None,
        user_original_request=request.user_original_request if request.user_original_request else None,
        plan_summary=request.plan_summary if request.plan_summary else None,
        disabled_rules=disabled_rules,
    )
    role_map = {
        "code_generation": "code_generation",
        "debugging": "debugging",
        "testing": "testing",
        "documentation": "documentation",
        "review": "review",
        "design": "code_generation",
        "refactoring": "code_generation",
        "other": "code_generation",
    }
    role = role_map.get(request.task_type, "code_generation")
    get_rule_fitness_tracker().note_rules_loaded(
        RuleTriggerEvent(
            rule_ids=get_loaded_rule_ids_for_role(role),
            triggered_at=datetime.now(timezone.utc),
        )
    )
    return result


# -- Agent Registry --

@app.get("/api/agents")
def list_agents():
    """List all available agents."""
    return load_registry()


@app.post("/api/agents", status_code=201)
def create_agent(agent_data: AgentCreateRequest):
    """Add a new agent to the registry."""
    try:
        return add_agent_to_registry(agent_data.model_dump(exclude_none=True))
    except ValueError as exc:
        detail = str(exc)
        if "already exists" in detail.lower():
            raise HTTPException(status_code=409, detail=detail)
        raise HTTPException(status_code=400, detail=detail)


@app.put("/api/agents/{agent_id}")
def update_agent(agent_id: str, updates: AgentUpdateRequest):
    """Partially update an existing agent."""
    payload = updates.model_dump(exclude_unset=True, exclude_none=True)
    if not payload:
        raise HTTPException(status_code=400, detail="No update fields provided.")

    try:
        updated = update_agent_in_registry(agent_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not updated:
        raise HTTPException(status_code=404, detail="Agent not found")
    return updated


@app.delete("/api/agents/{agent_id}")
def delete_agent(agent_id: str):
    """Remove an agent from the registry."""
    removed = remove_agent_from_registry(agent_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Agent not found")
    return {"message": "Agent removed.", "agent_id": agent_id}


@app.get("/api/agents/rank")
def rank_agents_for_task(
    task_type: str,
    quality: str = "balanced",
    mode: Optional[str] = None,
):
    """
    Rank agents for a specific task type.

    Args:
        task_type: Capability key (e.g., "code_generation")
        quality: Legacy preset (used if mode is not provided)
        mode: Constraint mode (budget | balanced | quality | speed)
    """
    weight_input = mode if mode else quality
    ranked = rank_agents(task_type, weight_vector=weight_input)
    return [
        {
            "agent_id": a["agent_id"],
            "display_name": a["display_name"],
            "capability_score": a.get("_capability_score", 0),
            "cost_score": a.get("_cost_score", 0),
            "speed_score": a.get("_speed_score", 0),
            "combined_score": a.get("_combined_score", 0),
            "weights_used": a.get("_weights_used", {}),
            "manual_handoff_name": a.get("manual_handoff_name"),
        }
        for a in ranked
    ]


# -- Calibration --

@app.get("/api/calibration/questions")
def calibration_questions():
    """Get the 3 calibration questions."""
    return get_calibration_questions()


# -- Execution (Phase 1 Automated Dispatch) --

@app.post("/api/execute", response_model=ExecuteResponse)
def execute_plan_endpoint(
    request: ExecuteRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """
    Execute a pre-parsed brain plan end-to-end.

    Replaces the manual copy-paste handoff from Phase 0.
    Flow: parsed plan → build execution plan → dispatch to agents →
          validate outputs → track costs → persist results → return.
    """
    _enforce_rate_limit(http_request, "execute", user_id=request.user_id)

    project_record = db.query(Project).filter(Project.project_id == request.project_id).first()
    project_weight_config = project_record.weight_config if project_record and project_record.weight_config else {}
    weight_mode = normalize_weight_mode(project_weight_config.get("mode"))
    rule_fitness_mode = resolve_rule_fitness_mode(
        weight_mode=weight_mode,
        explicit_enabled=project_weight_config.get("rule_fitness_tracking_enabled"),
    )
    disabled_rules = _get_disabled_rule_ids(db)

    # Convert Pydantic TaskPlan → dict for build_execution_plan
    brain_plan_dict = {
        "project_summary": request.plan.project_summary,
        "tasks": [
            {
                "description": t.description,
                "task_type": t.task_type,
                "recommended_agent": t.recommended_agent,
                "estimated_tokens": t.estimated_tokens,
                "estimated_cost": t.estimated_cost,
                "dependencies": t.dependencies,
                "reasoning": t.reasoning,
            }
            for t in request.plan.tasks
        ],
    }

    # Build execution plan
    try:
        execution_plan = build_execution_plan(
            brain_plan_dict,
            request.project_id,
            request.user_id,
            budget_cap=request.budget_cap,
        )
    except Exception as e:
        _raise_internal_error("Failed to build execution plan.", e)

    # Initialize cost tracker
    tracker = CostTracker()

    # Build prompt assembler that uses the context loader
    def _prompt_assembler(desc, task_type, agent_id, project_summary, upstream_context=""):
        from .modules.context_loader import assemble_agent_prompt
        return assemble_agent_prompt(
            role=task_type if task_type in (
                "code_generation", "debugging", "testing", "documentation", "review"
            ) else "code_generation",
            task_description=desc,
            task_context=upstream_context or None,
            user_original_request=request.plan.project_summary,
            plan_summary=project_summary,
            disabled_rules=disabled_rules,
        )

    # Execute (env var keys, no vault for Phase 1)
    try:
        execution_plan = execute_plan(
            execution_plan,
            brain_plan_dict,
            vault=None,
            prompt_assembler=_prompt_assembler,
            tracker=tracker,
            weight_vector=weight_mode,
        )
    except Exception as e:
        _raise_internal_error("Execution failed.", e)

    # ── Persist results to database ──
    task_id_map = _persist_execution_results(db, execution_plan, request.project_id)
    _record_rule_fitness_samples(
        db=db,
        execution_plan=execution_plan,
        project_id=request.project_id,
        task_id_map=task_id_map,
        weight_mode=weight_mode,
        tracking_mode=rule_fitness_mode,
    )

    # Build task results
    task_results = [
        TaskExecutionResult(
            task_index=t.task_index,
            description=t.description,
            status=t.status.value if hasattr(t.status, "value") else str(t.status),
            assigned_agent=t.assigned_agent,
            provider_used=t.provider_used,
            model_used=t.model_used,
            attempts=t.attempts,
            output=t.output or None,
            error=t.error or None,
            confidence_score=t.confidence_score,
            cost_usd=t.cost_usd,
            input_tokens=t.input_tokens,
            output_tokens=t.output_tokens,
            total_tokens=t.total_tokens,
            latency_ms=t.latency_ms,
            verification_status=t.verification_status,
            verification_agent=t.verification_agent or None,
            verification_notes=t.verification_notes,
            verification_cost_usd=t.verification_cost_usd,
        )
        for t in execution_plan.tasks
    ]

    # Build cost summary
    project_summary = tracker.get_project_summary(request.project_id)
    cost_summary = {
        "total_tasks": project_summary.total_tasks,
        "completed_tasks": project_summary.completed_tasks,
        "failed_tasks": project_summary.failed_tasks,
        "retries": project_summary.retries,
        "overhead_ratio": project_summary.overhead_ratio,
        "cost_per_completed_task": project_summary.cost_per_completed_task,
    }

    # Build budget status
    budget_overview = get_budget_overview(
        budget_cap=execution_plan.budget_cap,
        spent=execution_plan.total_cost_usd,
        tasks_completed=sum(1 for t in execution_plan.tasks if t.status.value == "completed"),
        tasks_remaining=0,  # Execution is done
    )

    # Build savings summary
    savings_results = [
        {
            "input_tokens": t.input_tokens,
            "output_tokens": t.output_tokens,
            "cost_usd": t.cost_usd,
            "agent_id": t.assigned_agent,
        }
        for t in execution_plan.tasks
        if t.status.value == "completed"
    ]
    savings = compute_savings_summary(savings_results)
    savings_dict = {
        "actual_cost": savings.actual_cost,
        "single_agent_cost": savings.single_agent_cost,
        "cheapest_single_cost": savings.cheapest_single_cost,
        "savings_vs_expensive": savings.savings_vs_expensive,
        "savings_pct": savings.savings_pct,
        "agents_used": savings.agents_used,
        "total_tasks": savings.total_tasks,
        "avg_cost_per_task": savings.avg_cost_per_task,
    }

    return ExecuteResponse(
        project_id=request.project_id,
        status=execution_plan.status,
        tasks=task_results,
        total_cost_usd=execution_plan.total_cost_usd,
        total_input_tokens=execution_plan.total_input_tokens,
        total_output_tokens=execution_plan.total_output_tokens,
        budget_cap=execution_plan.budget_cap,
        cost_summary=cost_summary,
        budget_status=budget_overview,
        savings_summary=savings_dict,
    )


def _persist_execution_results(
    db: Session, plan, project_id: str
):
    """
    Persist execution results to the database.

    Creates Task records and ExecutionAttempt records for each task.
    Updates the Project's total_actual_cost.
    """
    from datetime import datetime, timezone

    project = db.query(Project).filter(Project.project_id == project_id).first()
    task_id_map: dict[int, str] = {}

    for t in plan.tasks:
        status_value = t.status.value if hasattr(t.status, "value") else str(t.status)

        task_record = Task(
            project_id=project_id,
            description=t.description,
            task_type=t.task_type,
            assigned_agent=t.assigned_agent,
            status=status_value,
            confidence_score=t.confidence_score if t.confidence_score else None,
            validation_verdict=(
                t.validation.verdict.value if t.validation else None
            ),
            attempts=t.attempts,
            estimated_cost=t.cost_usd,  # Use actual as estimate for persisted records
            actual_cost=t.cost_usd,
            actual_tokens=t.total_tokens,
            output=t.output or None,
            error=t.error or None,
            provider_used=t.provider_used or None,
            model_used=t.model_used or None,
            fallback_agents_tried=t.fallback_chain,
            input_tokens=t.input_tokens,
            output_tokens=t.output_tokens,
            latency_ms=t.latency_ms,
            completed_at=(
                datetime.now(timezone.utc)
                if status_value in ("completed", "failed", "stuck", "skipped")
                else None
            ),
        )
        db.add(task_record)
        db.flush()  # Get task_id assigned
        task_id_map[t.task_index] = task_record.task_id

        # Create ExecutionAttempt records
        for attempt in t.attempt_records:
            attempt_record = ExecutionAttempt(
                task_id=task_record.task_id,
                agent_id=attempt.get("agent_id", ""),
                provider=attempt.get("provider"),
                model_id=attempt.get("model_id"),
                attempt_number=attempt.get("attempt_number", 1),
                status=attempt.get("status", "failure"),
                output=attempt.get("output"),
                error=attempt.get("error"),
                input_tokens=attempt.get("input_tokens", 0),
                output_tokens=attempt.get("output_tokens", 0),
                cost_usd=attempt.get("cost_usd", 0.0),
                latency_ms=attempt.get("latency_ms", 0),
                confidence_score=attempt.get("confidence_score"),
                validation_verdict=attempt.get("validation_verdict"),
            )
            db.add(attempt_record)

    # Update project total cost
    if project:
        project.total_actual_cost += plan.total_cost_usd

    db.commit()
    return task_id_map


def _record_rule_fitness_samples(
    db: Session,
    execution_plan,
    project_id: str,
    task_id_map: dict[int, str],
    weight_mode: str,
    tracking_mode: str,
) -> None:
    """
    Persist rule-fitness samples after execution completion.

    In passive mode, this only flushes pending trigger counters.
    """
    tracker = get_rule_fitness_tracker()
    normalized_task_ids: dict[int, str] = {}
    if isinstance(task_id_map, dict):
        for task_index, task_id in task_id_map.items():
            if not isinstance(task_id, str) or not task_id:
                continue
            try:
                normalized_task_ids[int(task_index)] = task_id
            except (TypeError, ValueError):
                continue

    for task in execution_plan.tasks:
        task_id = normalized_task_ids.get(task.task_index, f"{project_id}:task:{task.task_index}")
        validator_verdict = (
            task.validation.verdict.value
            if getattr(task, "validation", None) and getattr(task.validation, "verdict", None)
            else None
        )
        status_value = task.status.value if hasattr(task.status, "value") else str(task.status)

        tracker.record_task_sample(
            db=db,
            task_id=task_id,
            project_id=project_id,
            task_type=task.task_type,
            role=task.task_type,
            weight_mode=weight_mode,
            confidence_score=task.confidence_score,
            verification_verdict=task.verification_status,
            validator_verdict=validator_verdict,
            task_status=status_value,
            loaded_rule_ids=task.loaded_rule_ids,
            tracking_mode=tracking_mode,
        )

    db.commit()


# -- Execution History --

def _format_export_datetime(value: Optional[datetime]) -> str:
    if value is None:
        return "n/a"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _safe_export_name(value: str, fallback: str = "project") -> str:
    cleaned = re.sub(r"[\\/]+", "-", (value or "").strip())
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned).strip("-. _")
    return cleaned or fallback


def _slugify_task_description(description: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9\s-]", "", (description or "").lower())
    slug = re.sub(r"[\s-]+", "-", slug).strip("-")
    slug = slug[:40].strip("-")
    return slug or fallback


def _build_export_readme(project: Project, history: ExecutionHistoryResponse) -> str:
    lines = [
        f"# {project.name}",
        "",
        "## Project Summary",
        f"- Project ID: `{project.project_id}`",
        f"- Status: `{project.status}`",
        f"- Created At: `{_format_export_datetime(project.created_at)}`",
        f"- Exported At: `{_format_export_datetime(datetime.now(timezone.utc))}`",
        f"- Total Tasks: {history.total_tasks}",
        f"- Completed Tasks: {history.completed_tasks}",
        f"- Failed Tasks: {history.failed_tasks}",
        f"- Total Cost: ${history.total_cost_usd:.6f}",
        "",
        "## Task List",
    ]
    if history.tasks:
        for index, task in enumerate(history.tasks, start=1):
            lines.append(f"{index}. [{task.status}] {task.description}")
    else:
        lines.append("- No tasks recorded.")
    lines.append("")
    return "\n".join(lines)

@app.get("/api/projects/{project_id}/history")
def get_execution_history(project_id: str, db: Session = Depends(get_db)):
    """
    Retrieve execution history for a project.

    Returns all persisted tasks and their execution attempts.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    tasks = (
        db.query(Task)
        .filter(Task.project_id == project_id)
        .order_by(Task.created_at)
        .all()
    )

    task_responses = []
    for task in tasks:
        attempts = (
            db.query(ExecutionAttempt)
            .filter(ExecutionAttempt.task_id == task.task_id)
            .order_by(ExecutionAttempt.attempt_number)
            .all()
        )
        attempt_responses = [
            ExecutionAttemptResponse.model_validate(a) for a in attempts
        ]
        task_resp = TaskHistoryResponse(
            task_id=task.task_id,
            project_id=task.project_id,
            description=task.description,
            task_type=task.task_type,
            assigned_agent=task.assigned_agent,
            status=task.status,
            confidence_score=task.confidence_score,
            validation_verdict=task.validation_verdict,
            attempts=task.attempts,
            provider_used=task.provider_used,
            model_used=task.model_used,
            input_tokens=task.input_tokens,
            output_tokens=task.output_tokens,
            actual_cost=task.actual_cost,
            latency_ms=task.latency_ms,
            output=task.output,
            error=task.error,
            created_at=task.created_at,
            completed_at=task.completed_at,
            execution_attempts=attempt_responses,
        )
        task_responses.append(task_resp)

    completed_count = sum(1 for t in tasks if t.status == "completed")
    failed_count = sum(1 for t in tasks if t.status in ("failed", "stuck"))
    total_cost = sum(t.actual_cost or 0.0 for t in tasks)

    return ExecutionHistoryResponse(
        project_id=project_id,
        project_name=project.name,
        total_tasks=len(tasks),
        completed_tasks=completed_count,
        failed_tasks=failed_count,
        total_cost_usd=round(total_cost, 6),
        tasks=task_responses,
    )


@app.get("/api/projects/{project_id}/export")
def export_project_artifacts(project_id: str, db: Session = Depends(get_db)):
    """
    Export project artifacts as an in-memory zip archive.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    history = get_execution_history(project_id=project_id, db=db)
    root_folder = _safe_export_name(project.name, fallback=project.project_id)
    download_name = _safe_export_name(project.name, fallback=project.project_id)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{root_folder}/tasks/", "")
        archive.writestr(f"{root_folder}/outputs/", "")
        archive.writestr(f"{root_folder}/README.md", _build_export_readme(project, history))

        summary_payload = history.model_dump(mode="json")
        summary_payload["project_status"] = project.status
        summary_payload["project_created_at"] = _format_export_datetime(project.created_at)
        summary_payload["project_updated_at"] = _format_export_datetime(project.updated_at)
        archive.writestr(
            f"{root_folder}/summary.json",
            json.dumps(summary_payload, indent=2),
        )

        for index, task in enumerate(history.tasks, start=1):
            slug = _slugify_task_description(task.description, fallback=f"task-{index}")
            base_name = f"{index:02d}_{slug}"

            task_lines = [
                f"# Task {index:02d}: {task.description}",
                "",
                f"- Task ID: `{task.task_id}`",
                f"- Type: `{task.task_type}`",
                f"- Assigned Agent: `{task.assigned_agent or 'n/a'}`",
                f"- Status: `{task.status}`",
                f"- Confidence Score: `{task.confidence_score if task.confidence_score is not None else 'n/a'}`",
                f"- Validation Verdict: `{task.validation_verdict or 'n/a'}`",
                f"- Cost (USD): `{task.actual_cost if task.actual_cost is not None else 'n/a'}`",
                f"- Input Tokens: `{task.input_tokens}`",
                f"- Output Tokens: `{task.output_tokens}`",
                f"- Latency (ms): `{task.latency_ms}`",
                f"- Created At: `{_format_export_datetime(task.created_at)}`",
                f"- Completed At: `{_format_export_datetime(task.completed_at)}`",
            ]

            if task.execution_attempts:
                task_lines.extend(["", "## Execution Attempts"])
                for attempt in task.execution_attempts:
                    task_lines.append(
                        "- Attempt "
                        f"{attempt.attempt_number}: status={attempt.status}, agent={attempt.agent_id}, "
                        f"provider={attempt.provider or 'n/a'}, model={attempt.model_id or 'n/a'}, "
                        f"cost_usd={attempt.cost_usd:.6f}, input_tokens={attempt.input_tokens}, "
                        f"output_tokens={attempt.output_tokens}, latency_ms={attempt.latency_ms}"
                    )

            archive.writestr(
                f"{root_folder}/tasks/{base_name}.md",
                "\n".join(task_lines) + "\n",
            )

            if task.output and task.output.strip():
                archive.writestr(f"{root_folder}/outputs/{base_name}.txt", task.output)

    buffer.seek(0)
    headers = {
        "Content-Disposition": f'attachment; filename="{download_name}_export.zip"',
    }
    return StreamingResponse(buffer, media_type="application/zip", headers=headers)


# -- Budget Endpoints --

@app.post("/api/budget/estimate")
def estimate_budget(request: ExecuteRequest):
    """
    Pre-execution cost estimation.

    Estimates per-task and total project cost from agent pricing and token
    estimates. Identifies cheaper alternatives. Returns budget overview
    with warning thresholds.
    """
    brain_plan_dict = {
        "tasks": [
            {
                "description": t.description,
                "task_type": t.task_type,
                "recommended_agent": t.recommended_agent,
                "estimated_tokens": t.estimated_tokens,
                "estimated_cost": t.estimated_cost,
                "dependencies": t.dependencies,
            }
            for t in request.plan.tasks
        ],
    }

    registry = load_registry()
    estimates = budget_estimate_plan_cost(brain_plan_dict["tasks"], registry)
    total_estimated = sum(e.estimated_cost_usd for e in estimates)

    overview = get_budget_overview(
        budget_cap=request.budget_cap,
        spent=0.0,
        tasks_completed=0,
        tasks_remaining=len(estimates),
        plan_estimates=estimates,
    )

    return {
        "estimates": [
            {
                "task_index": e.task_index,
                "agent_id": e.agent_id,
                "estimated_cost_usd": e.estimated_cost_usd,
                "cheaper_alternative": e.cheaper_alternative,
                "cheaper_cost_usd": e.cheaper_cost_usd,
            }
            for e in estimates
        ],
        "total_estimated_cost": round(total_estimated, 6),
        "budget_overview": overview,
    }


@app.get("/api/projects/{project_id}/budget")
def get_project_budget(project_id: str, db: Session = Depends(get_db)):
    """
    Get budget overview for a project.

    Returns current spend, remaining budget, status thresholds,
    and cost savings summary.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    tasks = (
        db.query(Task)
        .filter(Task.project_id == project_id)
        .all()
    )

    spent = sum(t.actual_cost or 0.0 for t in tasks)
    completed = sum(1 for t in tasks if t.status == "completed")
    pending = sum(1 for t in tasks if t.status in ("pending", "dispatched"))

    overview = get_budget_overview(
        budget_cap=project.budget_cap,
        spent=spent,
        tasks_completed=completed,
        tasks_remaining=pending,
    )

    # Cost savings summary
    task_results = [
        {
            "input_tokens": t.input_tokens or 0,
            "output_tokens": t.output_tokens or 0,
            "cost_usd": t.actual_cost or 0.0,
            "agent_id": t.assigned_agent or "",
        }
        for t in tasks
        if t.status == "completed"
    ]
    savings = compute_savings_summary(task_results)

    return {
        "project_id": project_id,
        "budget_overview": overview,
        "savings_summary": {
            "actual_cost": savings.actual_cost,
            "single_agent_cost": savings.single_agent_cost,
            "cheapest_single_cost": savings.cheapest_single_cost,
            "savings_vs_expensive": savings.savings_vs_expensive,
            "savings_pct": savings.savings_pct,
            "agents_used": savings.agents_used,
            "total_tasks": savings.total_tasks,
            "avg_cost_per_task": savings.avg_cost_per_task,
        },
    }


# -- Explain Mode (Session 16) --

@app.post("/api/explain/ranking")
def explain_ranking_endpoint(request: ExplainRankingRequest):
    """
    Explain agent ranking for a task type in plain language.

    Returns the chosen agent, alternatives with tradeoff explanations,
    reasoning, and dial impact analysis showing how changing the mode
    would change the selection.
    """
    mode_or_weights = request.mode
    if request.mode == "custom" and request.custom_weights:
        mode_or_weights = request.custom_weights

    return explain_ranking(
        task_type=request.task_type,
        mode_or_weights=mode_or_weights,
        budget_remaining=request.budget_remaining,
        budget_cap=request.budget_cap,
        lock_weights=request.lock_weights,
        top_n=request.top_n,
    )


@app.post("/api/explain/plan")
def explain_plan_endpoint(request: ExplainPlanRequest):
    """
    Explain a full execution plan in plain language.

    Returns plan summary, per-task explanations, cost projections,
    and risk notes.
    """
    tasks = [
        {
            "description": t.description,
            "task_type": t.task_type,
            "recommended_agent": t.recommended_agent,
            "estimated_tokens": t.estimated_tokens,
            "estimated_cost": t.estimated_cost,
            "dependencies": t.dependencies,
        }
        for t in request.tasks
    ]

    return explain_plan(
        tasks=tasks,
        weight_mode=request.weight_mode,
        budget_cap=request.budget_cap,
    )


# -- Project Dial Configuration (Session 16) --

@app.get("/api/projects/{project_id}/dial")
def get_project_dial(project_id: str, db: Session = Depends(get_db)):
    """
    Get the current quality/speed/cost dial setting for a project.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    config = project.weight_config or {"mode": "balanced", "lock_weights": False}
    dial = DialConfig.from_dict(config)
    response = dial.to_dict()
    if "rule_fitness_tracking_enabled" in config:
        response["rule_fitness_tracking_enabled"] = config.get("rule_fitness_tracking_enabled")
    return response


@app.put("/api/projects/{project_id}/dial")
def set_project_dial(
    project_id: str,
    request: DialConfigRequest,
    db: Session = Depends(get_db),
):
    """
    Set the quality/speed/cost dial for a project.

    Accepts a mode name (budget | balanced | quality | speed | custom)
    and optional custom weights.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    existing_config = project.weight_config or {"mode": "balanced", "lock_weights": False}
    existing_dial = DialConfig.from_dict(existing_config)
    fields_set = set(request.model_fields_set)

    mode = request.mode if "mode" in fields_set else existing_dial.mode
    lock_weights = request.lock_weights if "lock_weights" in fields_set else existing_dial.lock_weights

    if mode == "custom":
        if "custom_weights" in fields_set:
            custom_weights = request.custom_weights
        else:
            custom_weights = existing_config.get("custom_weights")
            if custom_weights is None:
                custom_weights = existing_dial.weights
    else:
        custom_weights = request.custom_weights if "custom_weights" in fields_set else None

    dial = DialConfig(
        mode=mode,
        custom_weights=custom_weights,
        lock_weights=lock_weights,
    )

    project.weight_config = {
        "mode": dial.mode,
        "weights": dial.weights,
        "lock_weights": dial.lock_weights,
    }

    if dial.mode == "custom" and custom_weights is not None:
        project.weight_config["custom_weights"] = custom_weights

    if "rule_fitness_tracking_enabled" in fields_set:
        if request.rule_fitness_tracking_enabled is not None:
            project.weight_config["rule_fitness_tracking_enabled"] = request.rule_fitness_tracking_enabled
    elif "rule_fitness_tracking_enabled" in existing_config:
        project.weight_config["rule_fitness_tracking_enabled"] = existing_config.get(
            "rule_fitness_tracking_enabled"
        )

    db.commit()
    db.refresh(project)

    response = dial.to_dict()
    if "rule_fitness_tracking_enabled" in project.weight_config:
        response["rule_fitness_tracking_enabled"] = project.weight_config.get(
            "rule_fitness_tracking_enabled"
        )
    return response


# -- Task Decomposition Transparency (Session 17) --

@app.post("/api/plan/preview")
def plan_preview_endpoint(request: PlanPreviewRequest):
    """
    Generate a detailed task decomposition preview before execution.

    Shows per-task cost estimates, agent assignments, fallback chains,
    risk warnings, and dependency visualization. User must approve
    before execution begins.
    """
    brain_plan_dict = {
        "project_summary": request.plan.project_summary,
        "tasks": [
            {
                "description": t.description,
                "task_type": t.task_type,
                "recommended_agent": t.recommended_agent,
                "estimated_tokens": t.estimated_tokens,
                "estimated_cost": t.estimated_cost,
                "dependencies": t.dependencies,
                "reasoning": t.reasoning,
            }
            for t in request.plan.tasks
        ],
    }

    preview = build_plan_preview(
        brain_plan=brain_plan_dict,
        project_id=request.project_id,
        weight_mode=request.weight_mode,
        budget_cap=request.budget_cap,
    )

    return preview_to_dict(preview)


@app.post("/api/plan/approve")
def plan_approve_endpoint(
    request: PlanPreviewRequest,
    approval: PlanApprovalRequest = Body(...),
):
    """
    Process user's approval decision for a plan preview.

    After reviewing the preview, user submits approved/rejected/modified.
    """
    brain_plan_dict = {
        "project_summary": request.plan.project_summary,
        "tasks": [
            {
                "description": t.description,
                "task_type": t.task_type,
                "recommended_agent": t.recommended_agent,
                "estimated_tokens": t.estimated_tokens,
                "estimated_cost": t.estimated_cost,
                "dependencies": t.dependencies,
                "reasoning": t.reasoning,
            }
            for t in request.plan.tasks
        ],
    }

    preview = build_plan_preview(
        brain_plan=brain_plan_dict,
        project_id=request.project_id,
        weight_mode=request.weight_mode,
        budget_cap=request.budget_cap,
    )

    result = validate_approval(
        preview,
        approval.approval,
        modifications=approval.modifications,
    )

    return result


# -- Internet Scanner (Session 17) --

@app.post("/api/scan")
def scan_endpoint(request: ScanRequest, http_request: Request):
    """
    Scan GitHub for similar projects based on project description.

    Returns similar repos, relevant libraries, and patterns.
    Falls back to offline heuristic scan if GitHub is unreachable.
    """
    _enforce_rate_limit(http_request, "scan", user_id=request.user_id)

    report = scan_for_similar_projects(
        project_description=request.project_description,
        project_name=request.project_name,
        task_types=request.task_types,
        language=request.language,
        min_stars=request.min_stars,
        max_total_results=request.max_results,
    )

    # If online scan returned no results, try offline
    if report.total_results_found == 0 and report.scan_status == "completed":
        offline = scan_offline(
            project_description=request.project_description,
            project_name=request.project_name,
            task_types=request.task_types,
        )
        # Merge offline suggestions into report
        report.libraries_found = offline.libraries_found
        report.patterns_found = offline.patterns_found

    return scan_report_to_dict(report)


@app.post("/api/scan/offline")
def scan_offline_endpoint(request: ScanRequest):
    """
    Offline heuristic scan — no network required.

    Returns library suggestions and pattern recommendations
    based on keyword analysis of the project description.
    """
    report = scan_offline(
        project_description=request.project_description,
        project_name=request.project_name,
        task_types=request.task_types,
    )
    return scan_report_to_dict(report)


# -- Rule Learning (Session 17) --

@app.post("/api/rules/learn")
def learn_rules_endpoint(request: ScanRequest):
    """
    Scan for similar projects and extract proposed rules.

    Combines internet scanner + rule learner pipeline.
    Returns proposed rules for user approval.
    """
    # First scan
    scan_report = scan_for_similar_projects(
        project_description=request.project_description,
        project_name=request.project_name,
        task_types=request.task_types,
        language=request.language,
        min_stars=request.min_stars,
        max_total_results=request.max_results,
    )

    # If no online results, use offline
    if scan_report.total_results_found == 0:
        scan_report = scan_offline(
            project_description=request.project_description,
            project_name=request.project_name,
            task_types=request.task_types,
        )

    scan_dict = scan_report_to_dict(scan_report)

    # Extract rules
    existing_rules = _get_existing_rule_files()
    learning_report = extract_rules_from_scan(
        scan_dict,
        project_description=request.project_description,
        existing_rules=existing_rules,
    )

    return learning_report_to_dict(learning_report)


@app.post("/api/rules/approve")
def approve_rules_endpoint(request: RuleApprovalRequest):
    """
    Approve or reject proposed rules.

    Approved rules are persisted to the rules/ directory.
    """
    # Re-run learning to get the rule objects (stateless)
    # In production, we'd cache the learning report
    # For now, approve_rules needs the full rule list
    # The frontend sends the rule IDs that were shown in /api/rules/learn
    rules_dir = str(Path(__file__).resolve().parent.parent.parent / "rules")

    return {
        "message": "Rule approval processed.",
        "approved_ids": request.approved_rule_ids,
        "rules_dir": rules_dir,
        "note": "Full rule persistence requires learning context. "
                "Use /api/rules/learn first, then approve in the same session.",
    }


def _get_existing_rule_files() -> list[str]:
    """Get list of existing rule files in the rules/ directory."""
    rules_dir = Path(__file__).resolve().parent.parent.parent / "rules"
    if not rules_dir.exists():
        return []
    return [f.name for f in rules_dir.iterdir() if f.suffix == ".md"]


def _classify_rule_tier_from_filename(filename: str) -> str:
    if filename == "fundamental.md":
        return "tier1"
    if filename.startswith("learned_"):
        return "learned"
    return "tier2"


def _rule_id_from_filename(filename: str) -> str:
    if filename == "fundamental.md":
        return "fundamental:*"
    return Path(filename).stem


def _classify_rule_tier_from_rule_id(rule_id: str) -> str:
    if rule_id == "fundamental:*":
        return "tier1"
    if rule_id.startswith("learned_"):
        return "learned"
    return "tier2"


def _get_disabled_rule_ids(db: Session) -> set[str]:
    """Query RuleFitnessStat for rules with enabled_state='disabled'."""
    rows = db.query(RuleFitnessStat.rule_id).filter(
        RuleFitnessStat.enabled_state == "disabled"
    ).all()
    return {row.rule_id for row in rows}


@app.get("/api/rules/list")
def list_rules(db: Session = Depends(get_db)):
    """List all rule files and their enable/disable state."""
    files = sorted(
        filename for filename in _get_existing_rule_files()
        if filename != "README.md"
    )
    rule_ids = [_rule_id_from_filename(filename) for filename in files]
    enabled_lookup: dict[str, str] = {}

    if rule_ids:
        rows = (
            db.query(RuleFitnessStat.rule_id, RuleFitnessStat.enabled_state)
            .filter(RuleFitnessStat.rule_id.in_(rule_ids))
            .all()
        )
        enabled_lookup = {row.rule_id: row.enabled_state for row in rows}

    rules = []
    for filename in files:
        rule_id = _rule_id_from_filename(filename)
        tier = _classify_rule_tier_from_filename(filename)
        locked = filename == "fundamental.md"
        enabled_state = enabled_lookup.get(rule_id, "enabled")
        enabled = True if locked else enabled_state != "disabled"
        rules.append(
            {
                "rule_id": rule_id,
                "filename": filename,
                "tier": tier,
                "enabled": enabled,
                "locked": locked,
            }
        )

    return {"rules": rules}


@app.put("/api/rules/{rule_id}/toggle")
def toggle_rule(
    rule_id: str,
    enabled: bool = Body(..., embed=True),
    db: Session = Depends(get_db),
):
    """Enable or disable a specific non-fundamental rule."""
    if rule_id == "fundamental:*":
        raise HTTPException(status_code=400, detail="Fundamental rules cannot be disabled.")

    next_state = "enabled" if enabled else "disabled"
    row = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == rule_id).first()
    if row:
        row.enabled_state = next_state
    else:
        row = RuleFitnessStat(
            rule_id=rule_id,
            source_file=f"{rule_id}.md",
            rule_kind="learned" if rule_id.startswith("learned_") else "authored",
            tier=_classify_rule_tier_from_rule_id(rule_id),
            enabled_state=next_state,
            trigger_count_lifetime=0,
            rolling_trigger_count=0,
            sample_count=0,
            rule_mean_outcome=0.0,
            cohort_baseline_outcome=0.0,
            outcome_correlation_score=0.5,
            trigger_score=0.0,
            recency_score=0.0,
            fitness_score=0.0,
            recommended_action="healthy",
            reason_summary="",
            review_streak=0,
        )
        db.add(row)

    db.commit()
    return {
        "rule_id": rule_id,
        "enabled": enabled,
        "message": "Rule enabled." if enabled else "Rule disabled.",
    }


@app.get("/api/rules/fitness")
def get_rule_fitness(
    limit: int = 200,
    db: Session = Depends(get_db),
):
    """Inspect current rule-fitness stats."""
    capped_limit = max(1, min(limit, 1000))
    rows = (
        db.query(RuleFitnessStat)
        .order_by(
            RuleFitnessStat.fitness_score.asc(),
            RuleFitnessStat.sample_count.desc(),
            RuleFitnessStat.rule_id.asc(),
        )
        .limit(capped_limit)
        .all()
    )
    return {
        "count": len(rows),
        "stats": [
            {
                "rule_id": row.rule_id,
                "source_file": row.source_file,
                "rule_kind": row.rule_kind,
                "tier": row.tier,
                "enabled_state": row.enabled_state,
                "trigger_count_lifetime": row.trigger_count_lifetime,
                "rolling_trigger_count": row.rolling_trigger_count,
                "last_triggered_at": row.last_triggered_at,
                "sample_count": row.sample_count,
                "rule_mean_outcome": row.rule_mean_outcome,
                "cohort_baseline_outcome": row.cohort_baseline_outcome,
                "outcome_correlation_score": row.outcome_correlation_score,
                "trigger_score": row.trigger_score,
                "recency_score": row.recency_score,
                "fitness_score": row.fitness_score,
                "recommended_action": row.recommended_action,
                "reason_summary": row.reason_summary,
                "last_evaluated_at": row.last_evaluated_at,
            }
            for row in rows
        ],
    }


# -- Skill Adaptation (Session 18) --

@app.get("/api/users/{user_id}/profile")
def get_user_adaptation_profile(user_id: str, db: Session = Depends(get_db)):
    """
    Get the full adaptation context for a user.

    Returns skill level, active guardrail profile, learning log summary,
    and progression signals.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    ctx = build_context(
        skill_level=user.skill_level,
        skill_dimensions=user.skill_dimensions,
        learning_log=user.learning_log or [],
    )

    progression = check_progression(ctx)
    log_stats = get_user_log_summary(user.learning_log or [])

    return {
        "adaptation": ctx.to_dict(),
        "progression": progression,
        "log_summary": log_stats,
    }


@app.get("/api/profiles")
def list_guardrail_profiles():
    """
    List all available guardrail profiles.

    Returns beginner, intermediate, and advanced profiles
    with their full configuration.
    """
    profiles = get_all_profiles()
    return {
        level: profile_to_dict(profile)
        for level, profile in profiles.items()
    }


@app.post("/api/users/{user_id}/gate-check")
def gate_check_endpoint(
    user_id: str,
    request: GateCheckRequest,
    db: Session = Depends(get_db),
):
    """
    Check whether an action requires user confirmation
    based on the user's skill level and guardrail profile.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    ctx = build_context(
        skill_level=user.skill_level,
        learning_log=user.learning_log or [],
    )

    context = {}
    if request.estimated_cost is not None:
        context["estimated_cost"] = request.estimated_cost
    if request.budget_used_pct is not None:
        context["budget_used_pct"] = request.budget_used_pct

    return check_gate_for_user(request.action, ctx, context=context)


@app.post("/api/users/{user_id}/adapt-prompt")
def adapt_prompt_endpoint(
    user_id: str,
    request: PromptAdaptRequest,
    db: Session = Depends(get_db),
):
    """
    Adapt a prompt for the user's skill level.

    Adds/removes context headers, glossary, examples based on profile.
    Strips glossary terms the user has already learned.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    ctx = build_context(
        skill_level=user.skill_level,
        learning_log=user.learning_log or [],
    )

    adapted = adapt_prompt_for_user(
        request.prompt, ctx,
        task_type=request.task_type,
        agent_name=request.agent_name,
    )

    return {
        "original_prompt": request.prompt,
        "adapted_prompt": adapted,
        "profile_used": user.skill_level,
    }


@app.post("/api/users/{user_id}/adapt-explanation")
def adapt_explanation_endpoint(
    user_id: str,
    request: ExplanationAdaptRequest,
    db: Session = Depends(get_db),
):
    """
    Adapt an explanation for the user's skill level.

    Filters detail, adds analogies, strips technical scores
    based on profile.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    ctx = build_context(
        skill_level=user.skill_level,
        learning_log=user.learning_log or [],
    )

    adapted = adapt_explanation_for_user(request.explanation, ctx)

    return {
        "adapted_explanation": adapted,
        "profile_used": user.skill_level,
    }


@app.post("/api/users/{user_id}/learning-event")
def record_learning_event(
    user_id: str,
    request: LearningEventRequest,
    db: Session = Depends(get_db),
):
    """
    Record a learning event in the user's log.

    The learning log tracks explanations viewed, concepts learned,
    gate decisions, and other interactions to drive skill progression.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    existing_log = user.learning_log or []
    updated_log = record_event(existing_log, request.event_type, request.payload)

    # Prune if needed
    updated_log = maintain_log(updated_log)

    user.learning_log = updated_log
    db.commit()

    return {
        "event_recorded": request.event_type,
        "log_size": len(updated_log),
    }


@app.get("/api/users/{user_id}/progression")
def check_user_progression(user_id: str, db: Session = Depends(get_db)):
    """
    Check whether the user should be suggested a skill level change.

    Analyses the learning log for progression signals:
    completed tasks, gate skips, glossary dismissals, plan modifications.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    ctx = build_context(
        skill_level=user.skill_level,
        learning_log=user.learning_log or [],
    )

    return check_progression(ctx)


@app.put("/api/users/{user_id}/level")
def change_user_level(
    user_id: str,
    request: LevelChangeRequest,
    db: Session = Depends(get_db),
):
    """
    Apply a skill level change.

    Updates the user's skill level and records the change in the learning log.
    """
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    valid_levels = ("beginner", "intermediate", "advanced")
    if request.new_level not in valid_levels:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid level. Must be one of: {', '.join(valid_levels)}",
        )

    old_level = user.skill_level
    if old_level == request.new_level:
        return {
            "message": "No change needed.",
            "level": old_level,
        }

    # Record in learning log
    existing_log = user.learning_log or []
    updated_log = apply_level_change(existing_log, old_level, request.new_level)
    updated_log = maintain_log(updated_log)

    # Update user
    user.skill_level = request.new_level
    user.learning_log = updated_log
    db.commit()
    db.refresh(user)

    return {
        "old_level": old_level,
        "new_level": request.new_level,
        "profile": profile_to_dict(get_profile(request.new_level)),
    }


# ── Experience-Based Rule Generation (Session 19) ──

@app.post("/api/rules/analyze-failure")
def analyze_task_failure(request: FailureAnalysisRequest):
    """Analyze a single task failure and propose rules."""
    failure = FailureContext(
        task_description=request.task_description,
        task_type=request.task_type,
        agent_id=request.agent_id,
        failure_category=request.failure_category,
        error_message=request.error_message,
        output_snippet=request.output_snippet,
        confidence_score=request.confidence_score,
        validation_issues=request.validation_issues,
        attempt_count=request.attempt_count,
        tokens_used=request.tokens_used,
        project_description=request.project_description,
    )

    # Get existing rule filenames
    rules_dir = BASE_DIR.parent / "rules"
    existing = []
    if rules_dir.exists():
        existing = [f.name for f in rules_dir.iterdir() if f.suffix == ".md"]

    report = exp_analyze_failure(failure, existing_rules=existing)
    return experience_report_to_dict(report)


@app.post("/api/rules/analyze-failures")
def analyze_multiple_task_failures(request: MultiFailureAnalysisRequest):
    """Analyze multiple failures for patterns and propose rules."""
    failures = []
    for req in request.failures:
        failures.append(FailureContext(
            task_description=req.task_description,
            task_type=req.task_type,
            agent_id=req.agent_id,
            failure_category=req.failure_category,
            error_message=req.error_message,
            output_snippet=req.output_snippet,
            confidence_score=req.confidence_score,
            validation_issues=req.validation_issues,
            attempt_count=req.attempt_count,
            tokens_used=req.tokens_used,
            project_description=req.project_description,
        ))

    rules_dir = BASE_DIR.parent / "rules"
    existing = []
    if rules_dir.exists():
        existing = [f.name for f in rules_dir.iterdir() if f.suffix == ".md"]

    report = exp_analyze_multiple(failures, existing_rules=existing)
    return experience_report_to_dict(report)


@app.post("/api/rules/approve-experience")
def approve_experience_rules(
    request: ExperienceRuleApprovalRequest,
):
    """Approve or reject experience-generated rules."""
    from .modules.rule_learner import ProposedRule as PLR, approve_rules as ar

    rules_dir = str(BASE_DIR.parent / "rules")

    # Reconstruct ProposedRule objects from the request
    proposed = []
    for rule_data in request.rules:
        proposed.append(PLR(
            rule_id=rule_data.get("rule_id", ""),
            category=rule_data.get("category", ""),
            title=rule_data.get("title", ""),
            description=rule_data.get("description", ""),
            source=rule_data.get("source", ""),
            confidence=rule_data.get("confidence", 0.0),
            tags=rule_data.get("tags", []),
            rule_text=rule_data.get("rule_text", ""),
        ))

    result = ar(proposed, request.approved_ids, rules_dir)
    return result


# -- Auto-Handoff (Full Pipeline) --

MULTI_PLAN_LABELS = {
    "budget": "Cost first",
    "balanced": "Balanced",
    "quality": "Quality first",
    "speed": "Speed first",
}

MULTI_PLAN_ALIASES = {
    "budget": "budget",
    "cost": "budget",
    "cost_first": "budget",
    "budget_first": "budget",
    "balanced": "balanced",
    "quality": "quality",
    "quality_first": "quality",
    "speed": "speed",
    "speed_first": "speed",
}


def _normalize_multi_plan_modes(modes: list[str]) -> list[str]:
    """Normalize requested multi-plan modes, preserving order and uniqueness."""
    normalized = []
    seen = set()
    for mode in modes:
        key = MULTI_PLAN_ALIASES.get(mode.strip().lower())
        if not key or key in seen:
            continue
        normalized.append(key)
        seen.add(key)
    return normalized


def _select_recommended_proposal(
    proposals: list[MultiPlanProposal],
    preferred_mode: Optional[str] = None,
    budget_cap: Optional[float] = None,
) -> Optional[str]:
    """Pick the best proposal id for the current request context."""
    ready = [proposal for proposal in proposals if proposal.status == "ready"]
    if not ready:
        return None

    if preferred_mode:
        for proposal in ready:
            if proposal.mode == preferred_mode:
                return proposal.proposal_id

    if budget_cap is not None:
        for proposal in ready:
            if proposal.mode == "budget" and proposal.preview and proposal.preview.get("budget_ok", True):
                return proposal.proposal_id
        budget_ok = [
            proposal for proposal in ready
            if proposal.preview and proposal.preview.get("budget_ok", True)
        ]
        if budget_ok:
            return min(
                budget_ok,
                key=lambda proposal: (
                    proposal.estimated_cost_high,
                    proposal.estimated_cost_low,
                ),
            ).proposal_id

    for proposal in ready:
        if proposal.mode == "balanced":
            return proposal.proposal_id

    return ready[0].proposal_id


@app.post("/api/auto/plans", response_model=MultiPlanResponse)
def auto_multi_plan(
    request: MultiPlanRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """
    Generate multiple plan variants server-side without executing them.

    Each mode triggers an independent brain call so routing can change
    materially across budget / balanced / quality / speed proposals.
    """
    _enforce_rate_limit(http_request, "auto_plans", user_id=request.user_id)

    from .modules.api_adapter import AdapterRequest as AReq, get_adapter_for_agent
    from .modules.key_manager import get_key_for_dispatch

    modes = _normalize_multi_plan_modes(request.modes)
    if not modes:
        raise HTTPException(
            status_code=400,
            detail="No supported modes requested. Use budget, balanced, quality, or speed.",
        )

    user_skill = "beginner"
    project_name = "New Project"
    budget_spent = 0.0
    project_budget_cap = request.budget_cap

    if request.project_id:
        project = db.query(Project).filter(
            Project.project_id == request.project_id
        ).first()
        if project:
            project_name = project.name
            budget_spent = project.total_actual_cost
            if project_budget_cap is None:
                project_budget_cap = project.budget_cap
            user = db.query(User).filter(
                User.user_id == project.user_id
            ).first()
            if user:
                user_skill = user.skill_level

    brain_agent = get_agent(request.brain_agent_id)
    if not brain_agent:
        raise HTTPException(
            status_code=400,
            detail=f"Brain agent '{request.brain_agent_id}' not found in registry.",
        )

    brain_key = get_key_for_dispatch(
        request.user_id,
        brain_agent.get("provider", ""),
        vault=None,
    )
    brain_adapter = get_adapter_for_agent(brain_agent, api_key=brain_key)

    proposals = []
    total_brain_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    base_preferences = (
        request.planning_preferences.model_dump(exclude_none=True)
        if request.planning_preferences else {}
    )
    disabled_rules = _get_disabled_rule_ids(db)

    for mode in modes:
        planning_prefs = dict(base_preferences)
        planning_prefs["mode"] = mode

        budget_cap = project_budget_cap
        if planning_prefs.get("budget_cap") is not None:
            budget_cap = planning_prefs["budget_cap"]
        elif budget_cap is not None:
            planning_prefs["budget_cap"] = budget_cap

        meta_result = generate_meta_prompt(
            user_message=request.user_message,
            project_id=request.project_id,
            project_name=project_name,
            user_skill_level=user_skill,
            budget_cap=budget_cap,
            budget_spent=budget_spent,
            planning_preferences=planning_prefs,
            disabled_rules=disabled_rules,
        )

        brain_req = AReq(
            prompt=meta_result["meta_prompt"],
            model_id=brain_agent.get("model_id", ""),
            provider=brain_agent.get("provider", ""),
            system_prompt="You are a task planning AI. Respond ONLY with valid JSON.",
            max_tokens=min(brain_agent.get("max_output", 8192), 16384),
            temperature=0.3,
        )

        brain_response = brain_adapter.dispatch(brain_req)
        total_input_tokens += brain_response.input_tokens
        total_output_tokens += brain_response.output_tokens

        brain_cost = 0.0
        pricing = brain_agent.get("pricing")
        if pricing and brain_response.input_tokens + brain_response.output_tokens > 0:
            brain_cost = round(
                (brain_response.input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
                + (brain_response.output_tokens / 1_000_000) * pricing.get("output_per_million", 0),
                6,
            )
        total_brain_cost += brain_cost

        proposal = MultiPlanProposal(
            proposal_id=mode,
            mode=mode,
            label=MULTI_PLAN_LABELS[mode],
            status="plan_failed",
            planning_preferences=planning_prefs,
            brain_cost_usd=brain_cost,
            total_input_tokens=brain_response.input_tokens,
            total_output_tokens=brain_response.output_tokens,
        )

        if not brain_response.success:
            proposal.error = brain_response.error or "Brain dispatch failed."
            proposals.append(proposal)
            continue

        parsed = parse_brain_response(brain_response.content)
        if not parsed.get("success"):
            proposal.error = parsed.get("error") or "Brain response could not be parsed."
            proposals.append(proposal)
            continue

        proposal.plan = parsed.get("plan")
        if parsed.get("needs_clarification"):
            proposal.status = "clarification_needed"
            proposal.clarification = parsed.get("clarification_question")
            proposals.append(proposal)
            continue

        plan_data = parsed["plan"]
        cost_estimate = parsed.get("cost_estimate") or {}
        proposal.status = "ready"
        proposal.cost_estimate = cost_estimate
        proposal.estimated_cost_low = cost_estimate.get("total_low", 0.0)
        proposal.estimated_cost_high = cost_estimate.get("total_high", 0.0)

        preview_tasks = []
        per_task_estimates = cost_estimate.get("per_task", [])
        for idx, task in enumerate(plan_data.get("tasks", [])):
            estimate = per_task_estimates[idx] if idx < len(per_task_estimates) else {}
            preview_tasks.append({
                "description": task.get("description", ""),
                "task_type": task.get("task_type", "other"),
                "recommended_agent": task.get("recommended_agent", ""),
                "estimated_tokens": estimate.get("estimated_tokens", task.get("estimated_tokens", 0)),
                "estimated_cost": estimate.get("cost_mid", task.get("estimated_cost", 0.0)),
                "dependencies": task.get("dependencies", []),
                "reasoning": task.get("reasoning", ""),
            })

        preview = build_plan_preview(
            brain_plan={
                "project_summary": plan_data.get("project_summary", ""),
                "tasks": preview_tasks,
            },
            project_id=request.project_id,
            weight_mode=mode,
            budget_cap=budget_cap,
        )
        proposal.preview = preview_to_dict(preview)
        proposals.append(proposal)

    if proposals and all(proposal.status == "ready" for proposal in proposals):
        status = "ready"
    elif any(proposal.status == "ready" for proposal in proposals):
        status = "partial"
    elif any(proposal.status == "clarification_needed" for proposal in proposals):
        status = "clarification_needed"
    else:
        status = "failed"

    preferred_mode = base_preferences.get("mode")
    recommended = _select_recommended_proposal(
        proposals,
        preferred_mode=preferred_mode,
        budget_cap=project_budget_cap,
    )

    return MultiPlanResponse(
        project_id=request.project_id,
        status=status,
        proposals=proposals,
        recommended_proposal_id=recommended,
        total_brain_cost_usd=round(total_brain_cost, 6),
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
    )

@app.post("/api/auto", response_model=AutoResponse)
def auto_handoff(
    request: AutoRequest,
    http_request: Request,
    db: Session = Depends(get_db),
):
    """
    Full auto-handoff: user message → brain plan → execute → results.

    Eliminates manual copy-paste. The brain LLM call happens server-side.
    Flow: generate meta-prompt → call brain LLM → parse plan → build
          execution plan → dispatch to agents → persist → return.
    """
    _enforce_rate_limit(http_request, "auto", user_id=request.user_id)

    from .modules.api_adapter import AdapterRequest as AReq, get_adapter_for_agent
    from .modules.key_manager import get_key_for_dispatch

    # ── Step 1: Build meta-prompt ──
    user_skill = "beginner"
    project_name = "New Project"
    budget_spent = 0.0
    project_weight_config = {}

    if request.project_id:
        project = db.query(Project).filter(
            Project.project_id == request.project_id
        ).first()
        if project:
            project_name = project.name
            budget_spent = project.total_actual_cost
            project_weight_config = project.weight_config or {}
            user = db.query(User).filter(
                User.user_id == project.user_id
            ).first()
            if user:
                user_skill = user.skill_level

    planning_prefs = (
        request.planning_preferences.model_dump(exclude_none=True)
        if request.planning_preferences else {}
    )
    budget_cap = request.budget_cap
    if planning_prefs.get("budget_cap") is not None:
        budget_cap = planning_prefs["budget_cap"]
    weight_mode = normalize_weight_mode(
        planning_prefs.get("mode") or project_weight_config.get("mode")
    )
    rule_fitness_mode = resolve_rule_fitness_mode(
        weight_mode=weight_mode,
        explicit_enabled=project_weight_config.get("rule_fitness_tracking_enabled"),
    )
    disabled_rules = _get_disabled_rule_ids(db)

    meta_result = generate_meta_prompt(
        user_message=request.user_message,
        project_id=request.project_id,
        project_name=project_name,
        user_skill_level=user_skill,
        budget_cap=budget_cap,
        budget_spent=budget_spent,
        planning_preferences=planning_prefs,
        disabled_rules=disabled_rules,
    )

    # ── Step 2: Call brain LLM ──
    brain_agent = get_agent(request.brain_agent_id)
    if not brain_agent:
        raise HTTPException(
            status_code=400,
            detail=f"Brain agent '{request.brain_agent_id}' not found in registry.",
        )

    brain_key = get_key_for_dispatch(
        request.user_id,
        brain_agent.get("provider", ""),
        vault=None,
    )

    brain_adapter = get_adapter_for_agent(brain_agent, api_key=brain_key)
    brain_req = AReq(
        prompt=meta_result["meta_prompt"],
        model_id=brain_agent.get("model_id", ""),
        provider=brain_agent.get("provider", ""),
        system_prompt="You are a task planning AI. Respond ONLY with valid JSON.",
        max_tokens=min(brain_agent.get("max_output", 8192), 16384),
        temperature=0.3,  # Lower temperature for structured output
    )

    brain_response = brain_adapter.dispatch(brain_req)

    # Track brain call cost
    brain_cost = 0.0
    pricing = brain_agent.get("pricing")
    if pricing and brain_response.input_tokens + brain_response.output_tokens > 0:
        brain_cost = round(
            (brain_response.input_tokens / 1_000_000) * pricing.get("input_per_million", 0)
            + (brain_response.output_tokens / 1_000_000) * pricing.get("output_per_million", 0),
            6,
        )

    if not brain_response.success:
        return AutoResponse(
            project_id=request.project_id,
            status="plan_failed",
            brain_cost_usd=brain_cost,
            total_input_tokens=brain_response.input_tokens,
            total_output_tokens=brain_response.output_tokens,
        )

    # ── Step 3: Parse brain response ──
    parsed = parse_brain_response(brain_response.content)

    if not parsed.get("success"):
        return AutoResponse(
            project_id=request.project_id,
            status="plan_failed",
            plan=parsed,
            brain_cost_usd=brain_cost,
            total_input_tokens=brain_response.input_tokens,
            total_output_tokens=brain_response.output_tokens,
        )

    if parsed.get("needs_clarification"):
        return AutoResponse(
            project_id=request.project_id,
            status="clarification_needed",
            clarification=parsed.get("clarification_question"),
            plan=parsed.get("plan"),
            brain_cost_usd=brain_cost,
            total_input_tokens=brain_response.input_tokens,
            total_output_tokens=brain_response.output_tokens,
        )

    # ── Step 4: Build and execute plan ──
    plan_data = parsed["plan"]
    brain_plan_dict = {
        "project_summary": plan_data.get("project_summary", ""),
        "tasks": plan_data.get("tasks", []),
    }

    if not brain_plan_dict["tasks"]:
        return AutoResponse(
            project_id=request.project_id,
            status="completed",
            plan=plan_data,
            brain_cost_usd=brain_cost,
            total_input_tokens=brain_response.input_tokens,
            total_output_tokens=brain_response.output_tokens,
        )

    try:
        execution_plan = build_execution_plan(
            brain_plan_dict,
            request.project_id,
            request.user_id,
            budget_cap=budget_cap,
        )
    except Exception as e:
        _raise_internal_error("Failed to build execution plan.", e)

    tracker = CostTracker()

    # Prompt assembler with agent-to-agent context
    def _auto_prompt_assembler(desc, task_type, agent_id, project_summary, upstream_context=""):
        from .modules.context_loader import assemble_agent_prompt
        return assemble_agent_prompt(
            role=task_type if task_type in (
                "code_generation", "debugging", "testing", "documentation", "review"
            ) else "code_generation",
            task_description=desc,
            task_context=upstream_context or None,
            user_original_request=request.user_message,
            plan_summary=project_summary,
            disabled_rules=disabled_rules,
        )

    try:
        execution_plan = execute_plan(
            execution_plan,
            brain_plan_dict,
            vault=None,
            prompt_assembler=_auto_prompt_assembler,
            tracker=tracker,
            weight_vector=weight_mode,
            execution_brain_id=request.execution_brain_id,
        )
    except Exception as e:
        _raise_internal_error("Execution failed.", e)

    # ── Step 5: Persist and build response ──
    task_id_map = _persist_execution_results(db, execution_plan, request.project_id)
    _record_rule_fitness_samples(
        db=db,
        execution_plan=execution_plan,
        project_id=request.project_id,
        task_id_map=task_id_map,
        weight_mode=weight_mode,
        tracking_mode=rule_fitness_mode,
    )

    task_results = [
        TaskExecutionResult(
            task_index=t.task_index,
            description=t.description,
            status=t.status.value if hasattr(t.status, "value") else str(t.status),
            assigned_agent=t.assigned_agent,
            provider_used=t.provider_used,
            model_used=t.model_used,
            attempts=t.attempts,
            output=t.output or None,
            error=t.error or None,
            confidence_score=t.confidence_score,
            cost_usd=t.cost_usd,
            input_tokens=t.input_tokens,
            output_tokens=t.output_tokens,
            total_tokens=t.total_tokens,
            latency_ms=t.latency_ms,
            verification_status=t.verification_status,
            verification_agent=t.verification_agent or None,
            verification_notes=t.verification_notes,
            verification_cost_usd=t.verification_cost_usd,
        )
        for t in execution_plan.tasks
    ]

    project_summary = tracker.get_project_summary(request.project_id)
    cost_summary = {
        "total_tasks": project_summary.total_tasks,
        "completed_tasks": project_summary.completed_tasks,
        "failed_tasks": project_summary.failed_tasks,
        "retries": project_summary.retries,
        "overhead_ratio": project_summary.overhead_ratio,
        "cost_per_completed_task": project_summary.cost_per_completed_task,
    }

    budget_overview = get_budget_overview(
        budget_cap=execution_plan.budget_cap,
        spent=execution_plan.total_cost_usd + brain_cost,
        tasks_completed=sum(
            1 for t in execution_plan.tasks if t.status.value == "completed"
        ),
        tasks_remaining=0,
    )

    savings_results = [
        {
            "input_tokens": t.input_tokens,
            "output_tokens": t.output_tokens,
            "cost_usd": t.cost_usd,
            "agent_id": t.assigned_agent,
        }
        for t in execution_plan.tasks
        if t.status.value == "completed"
    ]
    savings = compute_savings_summary(savings_results)
    savings_dict = {
        "actual_cost": savings.actual_cost,
        "single_agent_cost": savings.single_agent_cost,
        "cheapest_single_cost": savings.cheapest_single_cost,
        "savings_vs_expensive": savings.savings_vs_expensive,
        "savings_pct": savings.savings_pct,
        "agents_used": savings.agents_used,
        "total_tasks": savings.total_tasks,
        "avg_cost_per_task": savings.avg_cost_per_task,
    }

    return AutoResponse(
        project_id=request.project_id,
        status=execution_plan.status,
        plan=plan_data,
        tasks=task_results,
        total_cost_usd=execution_plan.total_cost_usd + brain_cost,
        brain_cost_usd=brain_cost,
        total_input_tokens=execution_plan.total_input_tokens + brain_response.input_tokens,
        total_output_tokens=execution_plan.total_output_tokens + brain_response.output_tokens,
        budget_cap=execution_plan.budget_cap,
        cost_summary=cost_summary,
        budget_status=budget_overview,
        savings_summary=savings_dict,
    )


# -- Health Check --

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "version": "0.9.25",
        "phase": "Phase 2: Full MVP",
    }
