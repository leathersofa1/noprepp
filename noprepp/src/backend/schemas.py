"""
NOPREPP — Pydantic Schemas

Request/response validation models for the FastAPI layer.
Validation models for the NOPREPP API layer.
"""

from datetime import datetime
import re
from typing import Optional

from pydantic import BaseModel, Field, field_validator


CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
ALLOWED_WEIGHT_MODES = {"budget", "balanced", "quality", "speed", "custom"}
ALLOWED_CONSTRAINT_MODES = {"budget", "balanced", "quality", "speed"}


def _sanitize_text(value: Optional[str]) -> Optional[str]:
    if value is None or not isinstance(value, str):
        return value
    sanitized = CONTROL_CHAR_RE.sub(" ", value)
    return sanitized.strip()


# ── User ──

class SkillDimensions(BaseModel):
    code_literacy: str = "beginner"
    ai_interaction: str = "beginner"
    project_experience: str = "beginner"


class CalibrationAnswer(BaseModel):
    """Single calibration question response."""
    question_id: int  # 1, 2, or 3
    answer: str  # beginner | intermediate | advanced


class CalibrationRequest(BaseModel):
    """All 3 calibration answers submitted together."""
    answers: list[CalibrationAnswer]


class WeightVector(BaseModel):
    """Multi-dimensional ranking weight vector. Values are normalized to sum to 1.0."""
    capability: float = 0.5
    cost: float = 0.3
    speed: float = 0.2


class WeightConfig(BaseModel):
    """User's ranking weight configuration."""
    mode: str = "balanced"  # budget | balanced | quality | speed | custom
    custom_weights: Optional[WeightVector] = None
    lock_weights: bool = False  # if True, skip dynamic budget adjustment
    rule_fitness_tracking_enabled: Optional[bool] = None


class AgentPricing(BaseModel):
    input_per_million: float = Field(..., ge=0)
    output_per_million: float = Field(..., ge=0)


class AgentCreateRequest(BaseModel):
    agent_id: str = Field(..., min_length=1, max_length=128)
    display_name: str = Field(..., min_length=1, max_length=160)
    provider: str = Field(..., min_length=1, max_length=64)
    model_id: str = Field(..., min_length=1, max_length=128)
    pricing: AgentPricing
    capabilities: dict[str, float] = Field(...)
    status: str = "available"
    agentic: bool = False
    context_window: int = Field(default=128000, gt=0)
    max_output: int = Field(default=4096, gt=0)
    latency_estimate_ms: int = Field(default=5000, gt=0)
    fallback_agent: Optional[str] = None
    manual_handoff_url: Optional[str] = None
    manual_handoff_name: Optional[str] = None

    _sanitize_agent_id = field_validator("agent_id", mode="before")(_sanitize_text)
    _sanitize_display_name = field_validator("display_name", mode="before")(_sanitize_text)
    _sanitize_provider = field_validator("provider", mode="before")(_sanitize_text)
    _sanitize_model_id = field_validator("model_id", mode="before")(_sanitize_text)
    _sanitize_status = field_validator("status", mode="before")(_sanitize_text)
    _sanitize_fallback_agent = field_validator("fallback_agent", mode="before")(_sanitize_text)
    _sanitize_manual_handoff_url = field_validator("manual_handoff_url", mode="before")(_sanitize_text)
    _sanitize_manual_handoff_name = field_validator("manual_handoff_name", mode="before")(_sanitize_text)

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("capabilities must include at least one entry.")
        for name, score in value.items():
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"Capability '{name}' must be between 0.0 and 1.0.")
        return value


class AgentUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    provider: Optional[str] = None
    model_id: Optional[str] = None
    pricing: Optional[dict[str, float]] = None
    capabilities: Optional[dict[str, float]] = None
    status: Optional[str] = None
    agentic: Optional[bool] = None
    context_window: Optional[int] = Field(default=None, gt=0)
    max_output: Optional[int] = Field(default=None, gt=0)
    latency_estimate_ms: Optional[int] = Field(default=None, gt=0)
    fallback_agent: Optional[str] = None
    manual_handoff_url: Optional[str] = None
    manual_handoff_name: Optional[str] = None

    _sanitize_display_name = field_validator("display_name", mode="before")(_sanitize_text)
    _sanitize_provider = field_validator("provider", mode="before")(_sanitize_text)
    _sanitize_model_id = field_validator("model_id", mode="before")(_sanitize_text)
    _sanitize_status = field_validator("status", mode="before")(_sanitize_text)
    _sanitize_fallback_agent = field_validator("fallback_agent", mode="before")(_sanitize_text)
    _sanitize_manual_handoff_url = field_validator("manual_handoff_url", mode="before")(_sanitize_text)
    _sanitize_manual_handoff_name = field_validator("manual_handoff_name", mode="before")(_sanitize_text)

    @field_validator("capabilities")
    @classmethod
    def validate_capability_updates(cls, value: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if value is None:
            return value
        for name, score in value.items():
            if not (0.0 <= float(score) <= 1.0):
                raise ValueError(f"Capability '{name}' must be between 0.0 and 1.0.")
        return value

    @field_validator("pricing")
    @classmethod
    def validate_pricing_updates(cls, value: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if value is None:
            return value
        for key, amount in value.items():
            if key not in {"input_per_million", "output_per_million"}:
                raise ValueError(f"Unknown pricing key: {key}.")
            if float(amount) < 0:
                raise ValueError(f"pricing.{key} must be non-negative.")
        return value


class UserCreate(BaseModel):
    skill_level: str = "beginner"
    quality_default: str = "balanced"
    budget_default: Optional[float] = None
    weight_config: Optional[WeightConfig] = None


class UserResponse(BaseModel):
    user_id: str
    skill_level: str
    skill_dimensions: SkillDimensions
    quality_default: str
    budget_default: Optional[float]
    weight_config: Optional[dict] = None
    usage_stats: dict
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Project ──

class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    user_id: str = Field(..., min_length=1, max_length=128)
    budget_cap: Optional[float] = None
    weight_config: Optional[WeightConfig] = None

    _sanitize_name = field_validator("name", mode="before")(_sanitize_text)
    _sanitize_user_id = field_validator("user_id", mode="before")(_sanitize_text)


class ProjectResponse(BaseModel):
    project_id: str
    name: str
    status: str
    user_id: str
    budget_cap: Optional[float]
    weight_config: Optional[dict] = None
    total_estimated_cost: float
    total_actual_cost: float
    handoff_notes: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ── Task ──

class TaskCreate(BaseModel):
    description: str = Field(..., min_length=1, max_length=1500)
    task_type: str = Field(..., min_length=1, max_length=64)  # code_generation | debugging | testing | documentation | design | review | other
    assigned_agent: Optional[str] = Field(default=None, max_length=128)
    dependencies: list[str] = Field(default_factory=list, max_length=10)
    quality_setting: str = "balanced"

    _sanitize_description = field_validator("description", mode="before")(_sanitize_text)
    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)
    _sanitize_agent = field_validator("assigned_agent", mode="before")(_sanitize_text)


class TaskResponse(BaseModel):
    task_id: str
    project_id: str
    description: str
    task_type: str
    assigned_agent: Optional[str]
    status: str
    dependencies: list[str]
    quality_setting: str
    estimated_tokens: int
    actual_tokens: Optional[int]
    estimated_cost: float
    actual_cost: Optional[float]
    confidence_score: Optional[float]
    attempts: int
    output: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]

    model_config = {"from_attributes": True}


# ── Task Plan (Central Brain output) ──

class PlannedTask(BaseModel):
    """A single task in the brain's decomposition plan."""
    description: str = Field(..., min_length=1, max_length=1500)
    task_type: str = Field(..., min_length=1, max_length=64)
    recommended_agent: str = Field(..., min_length=1, max_length=128)
    estimated_tokens: int = 0
    estimated_cost: float = 0.0
    dependencies: list[int] = Field(default_factory=list, max_length=10)  # indices into the plan list
    reasoning: str = Field(default="", max_length=1000)  # why this agent was chosen
    weight_override: Optional[dict] = None  # per-task weight vector override

    _sanitize_description = field_validator("description", mode="before")(_sanitize_text)
    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)
    _sanitize_recommended_agent = field_validator("recommended_agent", mode="before")(_sanitize_text)
    _sanitize_reasoning = field_validator("reasoning", mode="before")(_sanitize_text)


class TaskPlan(BaseModel):
    """The full plan output from the central brain."""
    project_summary: str = Field(..., max_length=2000)
    tasks: list[PlannedTask] = Field(..., max_length=25)
    total_estimated_cost_low: float = 0.0
    total_estimated_cost_high: float = 0.0
    clarification_needed: Optional[str] = Field(default=None, max_length=1000)  # if brain needs more info
    deployment_note: Optional[str] = Field(default=None, max_length=1000)  # if project needs hosting

    _sanitize_project_summary = field_validator("project_summary", mode="before")(_sanitize_text)
    _sanitize_clarification = field_validator("clarification_needed", mode="before")(_sanitize_text)
    _sanitize_deployment_note = field_validator("deployment_note", mode="before")(_sanitize_text)


# ── Brain Request/Response ──

class TaskPromptRequest(BaseModel):
    """Request for generating a sub-agent task prompt."""
    task_description: str = Field(..., min_length=1, max_length=1500)
    task_type: str = Field(..., min_length=1, max_length=64)
    agent_id: str = Field(..., min_length=1, max_length=128)
    task_context: str = Field(default="", max_length=6000)
    user_original_request: str = Field(default="", max_length=4000)
    plan_summary: str = Field(default="", max_length=3000)

    _sanitize_task_description = field_validator("task_description", mode="before")(_sanitize_text)
    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)
    _sanitize_agent_id = field_validator("agent_id", mode="before")(_sanitize_text)
    _sanitize_task_context = field_validator("task_context", mode="before")(_sanitize_text)
    _sanitize_user_original_request = field_validator("user_original_request", mode="before")(_sanitize_text)
    _sanitize_plan_summary = field_validator("plan_summary", mode="before")(_sanitize_text)


class PlanningPreferences(BaseModel):
    """Orchestration preferences that guide planning without rewriting user intent."""
    mode: str = Field(default="balanced", max_length=32)
    budget_min: Optional[float] = None
    budget_cap: Optional[float] = None

    @field_validator("mode", mode="before")
    @classmethod
    def validate_mode(cls, value: str) -> str:
        value = _sanitize_text(value) or "balanced"
        if value not in ALLOWED_CONSTRAINT_MODES:
            raise ValueError(f"Unsupported planning mode: {value}")
        return value


class BrainRequest(BaseModel):
    """User's input to the central brain."""
    user_message: str = Field(..., max_length=4000)
    project_id: Optional[str] = Field(default=None, max_length=128)
    planning_preferences: Optional[PlanningPreferences] = None

    _sanitize_user_message = field_validator("user_message", mode="before")(_sanitize_text)
    _sanitize_project_id = field_validator("project_id", mode="before")(_sanitize_text)


class BrainResponse(BaseModel):
    """Platform's response after brain processing."""
    meta_prompt: str  # the assembled prompt to copy to claude.ai
    instructions: list[str]  # step-by-step for the user
    phase: str = "brain_planning"  # brain_planning | task_dispatch | validation


class HandoffInstruction(BaseModel):
    """Instructions for a single manual handoff step."""
    step_number: int
    agent_name: str  # e.g., "Claude (claude.ai)" or "ChatGPT (chatgpt.com)"
    agent_url: str  # e.g., "https://claude.ai"
    prompt_to_paste: str
    what_to_copy_back: str = "Copy Claude's full response and paste it back here."
    task_description: str  # plain-language what this step accomplishes


# ── Manifest (Tier 1 context) ──

class ManifestSchema(BaseModel):
    """Tier 1 context — always loaded, ~300-500 tokens."""
    project_id: str
    project_name: str
    current_phase: str = "Phase 0: Foundation"
    active_tasks: list[str] = Field(default_factory=list)
    budget_status: dict = Field(default_factory=lambda: {
        "cap": None, "spent": 0.0, "remaining": None
    })
    user_skill_level: str = "beginner"
    recent_log: list[dict] = Field(default_factory=list)  # last 3 entries
    active_rule_modules: list[str] = Field(default_factory=list)
    last_updated: str = ""


# ── Execution Request/Response ──

class ExecuteRequest(BaseModel):
    """Request to execute a pre-parsed brain plan via automated dispatch."""
    plan: TaskPlan
    project_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    budget_cap: Optional[float] = None

    _sanitize_project_id = field_validator("project_id", mode="before")(_sanitize_text)
    _sanitize_user_id = field_validator("user_id", mode="before")(_sanitize_text)

class TaskExecutionResult(BaseModel):
    """Result for a single executed task."""
    task_index: int
    description: str
    status: str  # pending | dispatched | completed | failed | stuck | skipped
    assigned_agent: str
    provider_used: str = ""
    model_used: str = ""
    attempts: int = 0
    output: Optional[str] = None
    error: Optional[str] = None
    confidence_score: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    verification_status: Optional[str] = None
    verification_agent: Optional[str] = None
    verification_notes: list[str] = Field(default_factory=list)
    verification_cost_usd: float = 0.0

class ExecuteResponse(BaseModel):
    """Full response from /api/execute."""
    project_id: str
    status: str  # running | completed | failed | budget_exceeded
    tasks: list[TaskExecutionResult]
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    budget_cap: Optional[float] = None
    cost_summary: dict = Field(default_factory=dict)
    budget_status: Optional[dict] = None  # Budget state with thresholds
    savings_summary: Optional[dict] = None  # Cost savings vs single agent


# ── Execution History (Session Persistence) ──

class ExecutionAttemptResponse(BaseModel):
    """Response schema for a single execution attempt record."""
    attempt_id: str
    task_id: str
    agent_id: str
    provider: Optional[str] = None
    model_id: Optional[str] = None
    attempt_number: int
    status: str
    output: Optional[str] = None
    error: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    confidence_score: Optional[float] = None
    validation_verdict: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class TaskHistoryResponse(BaseModel):
    """A task record with its execution attempts."""
    task_id: str
    project_id: str
    description: str
    task_type: str
    assigned_agent: Optional[str] = None
    status: str
    confidence_score: Optional[float] = None
    validation_verdict: Optional[str] = None
    attempts: int = 0
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    actual_cost: Optional[float] = None
    latency_ms: int = 0
    output: Optional[str] = None
    error: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    execution_attempts: list[ExecutionAttemptResponse] = Field(default_factory=list)

    model_config = {"from_attributes": True}


class ExecutionHistoryResponse(BaseModel):
    """Full execution history for a project."""
    project_id: str
    project_name: str
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    total_cost_usd: float
    tasks: list[TaskHistoryResponse]


# ── Explain Mode (Session 16) ──

class ExplainRankingRequest(BaseModel):
    """Request for explain-mode ranking explanation."""
    task_type: str = Field(..., min_length=1, max_length=64)
    mode: str = Field(default="balanced", max_length=32)  # budget | balanced | quality | speed | custom
    custom_weights: Optional[dict] = None
    budget_remaining: Optional[float] = None
    budget_cap: Optional[float] = None
    lock_weights: bool = False
    top_n: int = 3

    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)

    @field_validator("mode", mode="before")
    @classmethod
    def validate_explain_mode(cls, value: str) -> str:
        value = _sanitize_text(value) or "balanced"
        if value not in ALLOWED_WEIGHT_MODES:
            raise ValueError(f"Unsupported explain mode: {value}")
        return value


class ExplainPlanRequest(BaseModel):
    """Request for explain-mode plan explanation."""
    tasks: list[PlannedTask] = Field(..., max_length=25)
    weight_mode: str = Field(default="balanced", max_length=32)
    budget_cap: Optional[float] = None

    @field_validator("weight_mode", mode="before")
    @classmethod
    def validate_weight_mode(cls, value: str) -> str:
        value = _sanitize_text(value) or "balanced"
        if value not in ALLOWED_WEIGHT_MODES:
            raise ValueError(f"Unsupported weight mode: {value}")
        return value


class DialConfigRequest(BaseModel):
    """Request to set project-level dial configuration."""
    mode: str = Field(default="balanced", max_length=32)
    custom_weights: Optional[dict] = None
    lock_weights: bool = False
    rule_fitness_tracking_enabled: Optional[bool] = None

    @field_validator("mode", mode="before")
    @classmethod
    def validate_dial_mode(cls, value: str) -> str:
        value = _sanitize_text(value) or "balanced"
        if value not in ALLOWED_WEIGHT_MODES:
            raise ValueError(f"Unsupported dial mode: {value}")
        return value


# ── Task Decomposition Transparency (Session 17) ──

class PlanPreviewRequest(BaseModel):
    """Request for task decomposition preview before execution."""
    plan: TaskPlan
    project_id: str = Field(..., min_length=1, max_length=128)
    weight_mode: str = Field(default="balanced", max_length=32)
    budget_cap: Optional[float] = None

    _sanitize_project_id = field_validator("project_id", mode="before")(_sanitize_text)

    @field_validator("weight_mode", mode="before")
    @classmethod
    def validate_preview_mode(cls, value: str) -> str:
        value = _sanitize_text(value) or "balanced"
        if value not in ALLOWED_WEIGHT_MODES:
            raise ValueError(f"Unsupported preview mode: {value}")
        return value


class PlanApprovalRequest(BaseModel):
    """User's approval decision for a plan preview."""
    approval: str = Field(default="approved", max_length=32)  # approved | rejected | modified
    modifications: Optional[dict] = None  # {"reassign": {idx: agent_id}, "remove": [idx]}

    @field_validator("approval", mode="before")
    @classmethod
    def validate_approval(cls, value: str) -> str:
        value = _sanitize_text(value) or "approved"
        if value not in {"approved", "rejected", "modified"}:
            raise ValueError(f"Unsupported approval status: {value}")
        return value


# ── Internet Scanner (Session 17) ──

class ScanRequest(BaseModel):
    """Request to scan for similar projects."""
    project_description: str = Field(..., max_length=4000)
    project_name: str = Field(default="", max_length=120)
    task_types: list[str] = Field(default_factory=list, max_length=10)
    language: Optional[str] = Field(default=None, max_length=64)
    min_stars: int = 5
    max_results: int = 15
    user_id: Optional[str] = Field(default=None, max_length=128)

    _sanitize_project_description = field_validator("project_description", mode="before")(_sanitize_text)
    _sanitize_project_name = field_validator("project_name", mode="before")(_sanitize_text)
    _sanitize_language = field_validator("language", mode="before")(_sanitize_text)
    _sanitize_user_id = field_validator("user_id", mode="before")(_sanitize_text)


# ── Rule Learning (Session 17) ──

class RuleApprovalRequest(BaseModel):
    """User's approval for proposed rules."""
    approved_rule_ids: list[str] = Field(default_factory=list)


# ── Skill Adaptation (Session 18) ──

class GateCheckRequest(BaseModel):
    """Check whether an action requires user confirmation."""
    action: str = Field(..., min_length=1, max_length=64)  # plan_approval | cost_confirmation | agent_confirmation | execution_start | budget_warning
    estimated_cost: Optional[float] = None
    budget_used_pct: Optional[float] = None

    _sanitize_action = field_validator("action", mode="before")(_sanitize_text)


class PromptAdaptRequest(BaseModel):
    """Request to adapt a prompt for the user's skill level."""
    prompt: str = Field(..., max_length=4000)
    task_type: Optional[str] = Field(default=None, max_length=64)
    agent_name: Optional[str] = Field(default=None, max_length=128)

    _sanitize_prompt = field_validator("prompt", mode="before")(_sanitize_text)
    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)
    _sanitize_agent_name = field_validator("agent_name", mode="before")(_sanitize_text)


class ExplanationAdaptRequest(BaseModel):
    """Request to adapt an explanation for the user's skill level."""
    explanation: dict


class LearningEventRequest(BaseModel):
    """Record a learning event."""
    event_type: str
    payload: Optional[dict] = None


class LevelChangeRequest(BaseModel):
    """Apply a skill level change."""
    new_level: str  # beginner | intermediate | advanced


# ── Experience-Based Rule Generation (Session 19) ──

class FailureAnalysisRequest(BaseModel):
    """Analyze a task failure to propose rules."""
    task_description: str = Field(..., min_length=1, max_length=1500)
    task_type: str = Field(..., min_length=1, max_length=64)
    agent_id: str = Field(..., min_length=1, max_length=128)
    failure_category: str = Field(..., min_length=1, max_length=64)
    error_message: str = Field(default="", max_length=1000)
    output_snippet: str = Field(default="", max_length=3000)
    confidence_score: float = 0.0
    validation_issues: list[str] = Field(default_factory=list)
    attempt_count: int = 1
    tokens_used: int = 0
    project_description: str = Field(default="", max_length=2000)

    _sanitize_task_description = field_validator("task_description", mode="before")(_sanitize_text)
    _sanitize_task_type = field_validator("task_type", mode="before")(_sanitize_text)
    _sanitize_agent_id = field_validator("agent_id", mode="before")(_sanitize_text)
    _sanitize_failure_category = field_validator("failure_category", mode="before")(_sanitize_text)
    _sanitize_error_message = field_validator("error_message", mode="before")(_sanitize_text)
    _sanitize_output_snippet = field_validator("output_snippet", mode="before")(_sanitize_text)
    _sanitize_project_description = field_validator("project_description", mode="before")(_sanitize_text)


class MultiFailureAnalysisRequest(BaseModel):
    """Analyze multiple failures for patterns."""
    failures: list[FailureAnalysisRequest]


class ExperienceRuleApprovalRequest(BaseModel):
    """Approve/reject experience-generated rules."""
    rules: list[dict] = Field(default_factory=list)
    approved_ids: list[str] = Field(default_factory=list)


# ── Auto-Handoff (Session 20+) ──

class AutoRequest(BaseModel):
    """Full auto-handoff: user message → plan → execute → results, no copy-paste."""
    user_message: str = Field(..., max_length=5000)
    project_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    budget_cap: Optional[float] = None
    planning_preferences: Optional[PlanningPreferences] = None
    brain_agent_id: str = Field(default="claude-sonnet-4-5", max_length=128)  # Which agent plans the tasks
    execution_brain_id: Optional[str] = Field(default=None, max_length=128)  # Optional coordinator / verifier during execution

    _sanitize_user_message = field_validator("user_message", mode="before")(_sanitize_text)
    _sanitize_project_id = field_validator("project_id", mode="before")(_sanitize_text)
    _sanitize_user_id = field_validator("user_id", mode="before")(_sanitize_text)
    _sanitize_brain_agent_id = field_validator("brain_agent_id", mode="before")(_sanitize_text)
    _sanitize_execution_brain_id = field_validator("execution_brain_id", mode="before")(_sanitize_text)


class MultiPlanRequest(BaseModel):
    """Generate multiple planning variants before execution."""
    user_message: str = Field(..., max_length=5000)
    project_id: str = Field(..., min_length=1, max_length=128)
    user_id: str = Field(..., min_length=1, max_length=128)
    budget_cap: Optional[float] = None
    planning_preferences: Optional[PlanningPreferences] = None
    brain_agent_id: str = Field(default="claude-sonnet-4-5", max_length=128)
    modes: list[str] = Field(default_factory=lambda: ["budget", "balanced", "quality", "speed"], max_length=4)

    _sanitize_user_message = field_validator("user_message", mode="before")(_sanitize_text)
    _sanitize_project_id = field_validator("project_id", mode="before")(_sanitize_text)
    _sanitize_user_id = field_validator("user_id", mode="before")(_sanitize_text)
    _sanitize_brain_agent_id = field_validator("brain_agent_id", mode="before")(_sanitize_text)

    @field_validator("modes")
    @classmethod
    def validate_modes(cls, values: list[str]) -> list[str]:
        sanitized = []
        for value in values:
            clean = _sanitize_text(value) or ""
            if clean not in ALLOWED_CONSTRAINT_MODES:
                raise ValueError(f"Unsupported proposal mode: {clean}")
            sanitized.append(clean)
        return sanitized


class MultiPlanProposal(BaseModel):
    """Single plan proposal variant returned by multi-plan generation."""
    proposal_id: str
    mode: str
    label: str
    status: str  # ready | plan_failed | clarification_needed
    planning_preferences: dict = Field(default_factory=dict)
    plan: Optional[dict] = None
    preview: Optional[dict] = None
    clarification: Optional[str] = None
    error: Optional[str] = None
    cost_estimate: Optional[dict] = None
    estimated_cost_low: float = 0.0
    estimated_cost_high: float = 0.0
    brain_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class MultiPlanResponse(BaseModel):
    """Response for generated plan variants before execution."""
    project_id: str
    status: str  # ready | partial | clarification_needed | failed
    proposals: list[MultiPlanProposal] = Field(default_factory=list)
    recommended_proposal_id: Optional[str] = None
    total_brain_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class AutoResponse(BaseModel):
    """Response from auto-handoff — includes planning + execution results."""
    project_id: str
    status: str  # completed | failed | budget_exceeded | plan_failed | clarification_needed
    plan: Optional[dict] = None  # The brain's parsed plan
    clarification: Optional[str] = None  # If brain needs more info
    tasks: list[TaskExecutionResult] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    brain_cost_usd: float = 0.0  # Cost of the planning LLM call itself
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    budget_cap: Optional[float] = None
    cost_summary: dict = Field(default_factory=dict)
    budget_status: Optional[dict] = None
    savings_summary: Optional[dict] = None
