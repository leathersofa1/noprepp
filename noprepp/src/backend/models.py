"""
NOPREPP — SQLAlchemy Models

Database tables matching Project_Spec Section 5 data model.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column, String, Float, Integer, Boolean, Text, DateTime, ForeignKey, JSON
)
from sqlalchemy.orm import relationship

from .database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    user_id = Column(String, primary_key=True, default=generate_uuid)
    skill_level = Column(String, default="beginner")  # beginner | intermediate | advanced
    skill_dimensions = Column(JSON, default=lambda: {
        "code_literacy": "beginner",
        "ai_interaction": "beginner",
        "project_experience": "beginner",
    })
    quality_default = Column(String, default="balanced")  # fast | balanced | thorough (legacy)
    budget_default = Column(Float, nullable=True)
    weight_config = Column(JSON, default=lambda: {"mode": "balanced", "lock_weights": False})
    use_platform_keys = Column(Boolean, default=True)
    learning_log = Column(JSON, default=list)
    usage_stats = Column(JSON, default=lambda: {
        "total_tokens": 0,
        "total_cost": 0.0,
        "sessions_count": 0,
        "tasks_completed": 0,
    })
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    projects = relationship("Project", back_populates="user")


class Project(Base):
    __tablename__ = "projects"

    project_id = Column(String, primary_key=True, default=generate_uuid)
    name = Column(String, nullable=False)
    status = Column(String, default="active")  # active | paused | completed
    user_id = Column(String, ForeignKey("users.user_id"), nullable=False)
    budget_cap = Column(Float, nullable=True)
    weight_config = Column(JSON, default=lambda: {"mode": "balanced", "lock_weights": False})
    total_estimated_cost = Column(Float, default=0.0)
    total_actual_cost = Column(Float, default=0.0)
    handoff_notes = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    user = relationship("User", back_populates="projects")
    tasks = relationship("Task", back_populates="project", cascade="all, delete-orphan")


class Task(Base):
    __tablename__ = "tasks"

    task_id = Column(String, primary_key=True, default=generate_uuid)
    project_id = Column(String, ForeignKey("projects.project_id"), nullable=False)
    description = Column(Text, nullable=False)
    task_type = Column(String, nullable=False)  # code_generation | debugging | testing | documentation | design | review | other
    assigned_agent = Column(String, nullable=True)
    status = Column(String, default="pending")  # pending | dispatched | completed | failed | stuck
    dependencies = Column(JSON, default=list)  # list of task_ids
    quality_setting = Column(String, default="balanced")  # fast | balanced | thorough (legacy)
    weight_override = Column(JSON, nullable=True)  # per-task weight vector override
    estimated_tokens = Column(Integer, default=0)
    actual_tokens = Column(Integer, nullable=True)
    estimated_cost = Column(Float, default=0.0)
    actual_cost = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)  # 0.0 to 1.0
    validation_verdict = Column(String, nullable=True)  # pass | low | fail | stuck
    attempts = Column(Integer, default=0)
    output = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    provider_used = Column(String, nullable=True)
    model_used = Column(String, nullable=True)
    fallback_agents_tried = Column(JSON, default=list)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)
    completed_at = Column(DateTime, nullable=True)

    # Relationships
    project = relationship("Project", back_populates="tasks")
    execution_attempts = relationship(
        "ExecutionAttempt", back_populates="task", cascade="all, delete-orphan"
    )


class ExecutionAttempt(Base):
    """Records each individual agent dispatch attempt for a task."""
    __tablename__ = "execution_attempts"

    attempt_id = Column(String, primary_key=True, default=generate_uuid)
    task_id = Column(String, ForeignKey("tasks.task_id"), nullable=False)
    agent_id = Column(String, nullable=False)
    provider = Column(String, nullable=True)
    model_id = Column(String, nullable=True)
    attempt_number = Column(Integer, nullable=False)
    status = Column(String, nullable=False)  # success | failure | stuck | skipped
    output = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    latency_ms = Column(Integer, default=0)
    confidence_score = Column(Float, nullable=True)
    validation_verdict = Column(String, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    # Relationships
    task = relationship("Task", back_populates="execution_attempts")


class RuleFitnessSample(Base):
    """Rolling task outcomes used for rule-fitness evaluation."""
    __tablename__ = "rule_fitness_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String, nullable=False, index=True)
    project_id = Column(String, nullable=False, index=True)
    task_type = Column(String, nullable=False)
    role = Column(String, nullable=False)
    weight_mode = Column(String, nullable=False, default="balanced")
    completed_at = Column(DateTime, default=utcnow, index=True)
    confidence_score = Column(Float, default=0.0)
    verification_verdict = Column(String, nullable=True)
    task_outcome_score = Column(Float, default=0.0)
    loaded_rule_ids_json = Column(JSON, default=list)


class RuleFitnessStat(Base):
    """Per-rule aggregated fitness metrics and recommendations."""
    __tablename__ = "rule_fitness_stats"

    rule_id = Column(String, primary_key=True)
    source_file = Column(String, nullable=False)
    rule_kind = Column(String, nullable=False, default="authored")
    tier = Column(String, nullable=False, default="tier2")
    enabled_state = Column(String, nullable=False, default="enabled")
    trigger_count_lifetime = Column(Integer, default=0)
    rolling_trigger_count = Column(Integer, default=0)
    last_triggered_at = Column(DateTime, nullable=True)
    sample_count = Column(Integer, default=0)
    rule_mean_outcome = Column(Float, default=0.0)
    cohort_baseline_outcome = Column(Float, default=0.0)
    outcome_correlation_score = Column(Float, default=0.5)
    trigger_score = Column(Float, default=0.0)
    recency_score = Column(Float, default=0.0)
    fitness_score = Column(Float, default=0.0)
    last_evaluated_at = Column(DateTime, nullable=True)
    recommended_action = Column(String, default="healthy")
    reason_summary = Column(Text, default="")
    review_streak = Column(Integer, default=0)
