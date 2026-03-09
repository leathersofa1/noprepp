"""
NOPREPP — Tests for Auto-Handoff Endpoint and Agent-to-Agent Output Passing

Tests POST /api/auto (full pipeline: brain LLM → plan → execute → results)
and agent-to-agent context injection (upstream task outputs fed to dependent tasks).
"""

import os
import sys
import json
import pytest
from unittest.mock import patch, MagicMock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from src.backend.database import Base, get_db
from src.backend.app import app
from src.backend.modules.api_adapter import AdapterResponse
from src.backend.modules.task_executor import (
    build_execution_plan, execute_plan, TaskStatus, _collect_upstream_outputs,
    ExecutionPlan, TaskExecution,
)
from src.backend.modules.cost_tracker import CostTracker


# ── Test Database Setup ──

TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def setup_db():
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=TEST_ENGINE)
    yield
    Base.metadata.drop_all(bind=TEST_ENGINE)
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client():
    return TestClient(app)


# ── Mock Helpers ──

def make_adapter_response(content="test output", success=True,
                          input_tokens=100, output_tokens=50):
    """Create a fake AdapterResponse."""
    return AdapterResponse(
        success=success,
        content=content if success else "",
        error="" if success else "API error",
        model_id="test-model",
        provider="test-provider",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=100,
    )


BRAIN_PLAN_JSON = json.dumps({
    "project_summary": "Build a hello world app",
    "tasks": [
        {
            "description": "Write hello.py",
            "task_type": "code_generation",
            "recommended_agent": "claude-sonnet-4-5",
            "estimated_tokens": 500,
            "estimated_cost": 0.01,
            "dependencies": [],
            "reasoning": "Simple code task"
        },
        {
            "description": "Write tests for hello.py",
            "task_type": "testing",
            "recommended_agent": "claude-sonnet-4-5",
            "estimated_tokens": 300,
            "estimated_cost": 0.005,
            "dependencies": [0],
            "reasoning": "Tests depend on code output"
        }
    ],
    "total_estimated_cost_low": 0.01,
    "total_estimated_cost_high": 0.02,
})


BRAIN_CLARIFICATION_JSON = json.dumps({
    "project_summary": "",
    "tasks": [],
    "clarification_needed": "What language should the app be written in?"
})


MULTI_PLAN_VARIANTS = {
    "budget": json.dumps({
        "project_summary": "Budget-first hello world app",
        "tasks": [
            {
                "description": "Build the leanest possible starter app",
                "task_type": "code_generation",
                "recommended_agent": "claude-haiku-4-5",
                "estimated_tokens": 400,
                "estimated_cost": 0.004,
                "dependencies": [],
                "reasoning": "Cheapest viable route.",
            }
        ],
        "total_estimated_cost_low": 0.004,
        "total_estimated_cost_high": 0.008,
    }),
    "balanced": json.dumps({
        "project_summary": "Balanced hello world app",
        "tasks": [
            {
                "description": "Build a maintainable starter app",
                "task_type": "code_generation",
                "recommended_agent": "claude-sonnet-4-5",
                "estimated_tokens": 600,
                "estimated_cost": 0.01,
                "dependencies": [],
                "reasoning": "Balanced capability and cost.",
            }
        ],
        "total_estimated_cost_low": 0.01,
        "total_estimated_cost_high": 0.02,
    }),
    "quality": json.dumps({
        "project_summary": "Quality-first hello world app",
        "tasks": [
            {
                "description": "Build a polished starter app with stronger review depth",
                "task_type": "code_generation",
                "recommended_agent": "gpt-5.4",
                "estimated_tokens": 800,
                "estimated_cost": 0.03,
                "dependencies": [],
                "reasoning": "Higher-quality output route.",
            }
        ],
        "total_estimated_cost_low": 0.03,
        "total_estimated_cost_high": 0.05,
    }),
    "speed": json.dumps({
        "project_summary": "Speed-first hello world app",
        "tasks": [
            {
                "description": "Build a fast-turnaround starter app",
                "task_type": "code_generation",
                "recommended_agent": "grok-code-fast-1",
                "estimated_tokens": 500,
                "estimated_cost": 0.012,
                "dependencies": [],
                "reasoning": "Fastest likely turnaround.",
            }
        ],
        "total_estimated_cost_low": 0.012,
        "total_estimated_cost_high": 0.018,
    }),
}


# ════════════════════════════════════════════════
# Test Class: Agent-to-Agent Output Passing (Unit)
# ════════════════════════════════════════════════

class TestCollectUpstreamOutputs:
    """Unit tests for _collect_upstream_outputs()."""

    def _make_plan(self, tasks_data):
        """Build a minimal ExecutionPlan with given task states."""
        plan = ExecutionPlan(
            project_id="test-proj",
            user_id="test-user",
            tasks=[],
            budget_cap=None,
            status="running",
        )
        for i, td in enumerate(tasks_data):
            te = TaskExecution(
                task_index=i,
                description=td.get("description", f"Task {i}"),
                task_type=td.get("task_type", "code_generation"),
                assigned_agent=td.get("agent", "claude-sonnet-4-5"),
                fallback_chain=[],
            )
            te.status = td.get("status", TaskStatus.PENDING)
            te.output = td.get("output", None)
            plan.tasks.append(te)
        return plan

    def test_no_dependencies_returns_empty(self):
        """Task with no dependencies gets no upstream context."""
        plan = self._make_plan([
            {"description": "Task A", "status": TaskStatus.COMPLETED, "output": "A output"},
            {"description": "Task B"},
        ])
        tasks_dict = [
            {"dependencies": []},
            {"dependencies": []},
        ]
        result = _collect_upstream_outputs(plan, 1, tasks_dict)
        assert result == ""

    def test_single_dependency_output_injected(self):
        """Task with one completed dependency gets that dependency's output."""
        plan = self._make_plan([
            {"description": "Generate code", "status": TaskStatus.COMPLETED, "output": "def hello(): pass"},
            {"description": "Write tests"},
        ])
        tasks_dict = [
            {"dependencies": []},
            {"dependencies": [0]},
        ]
        result = _collect_upstream_outputs(plan, 1, tasks_dict)
        assert "Output from task 0" in result
        assert "Generate code" in result
        assert "def hello(): pass" in result

    def test_multiple_dependencies_all_injected(self):
        """Task with multiple dependencies gets all completed outputs."""
        plan = self._make_plan([
            {"description": "Task A", "status": TaskStatus.COMPLETED, "output": "output A"},
            {"description": "Task B", "status": TaskStatus.COMPLETED, "output": "output B"},
            {"description": "Task C"},
        ])
        tasks_dict = [
            {"dependencies": []},
            {"dependencies": []},
            {"dependencies": [0, 1]},
        ]
        result = _collect_upstream_outputs(plan, 2, tasks_dict)
        assert "output A" in result
        assert "output B" in result

    def test_incomplete_dependency_skipped(self):
        """Pending/failed dependencies do not contribute output."""
        plan = self._make_plan([
            {"description": "Task A", "status": TaskStatus.PENDING, "output": None},
            {"description": "Task B"},
        ])
        tasks_dict = [
            {"dependencies": []},
            {"dependencies": [0]},
        ]
        result = _collect_upstream_outputs(plan, 1, tasks_dict)
        assert result == ""

    def test_completed_no_output_skipped(self):
        """Completed dependency with None output is skipped."""
        plan = self._make_plan([
            {"description": "Task A", "status": TaskStatus.COMPLETED, "output": None},
            {"description": "Task B"},
        ])
        tasks_dict = [
            {"dependencies": []},
            {"dependencies": [0]},
        ]
        result = _collect_upstream_outputs(plan, 1, tasks_dict)
        assert result == ""

    def test_out_of_bounds_dependency_ignored(self):
        """Dependency index beyond plan length is safely ignored."""
        plan = self._make_plan([
            {"description": "Task A"},
        ])
        tasks_dict = [
            {"dependencies": [5, 10]},
        ]
        result = _collect_upstream_outputs(plan, 0, tasks_dict)
        assert result == ""

    def test_task_idx_out_of_bounds(self):
        """task_idx beyond tasks_dict returns empty."""
        plan = self._make_plan([])
        result = _collect_upstream_outputs(plan, 5, [])
        assert result == ""


# ════════════════════════════════════════════════
# Test Class: Agent-to-Agent in execute_plan
# ════════════════════════════════════════════════

class TestAgentToAgentExecution:
    """Integration tests: verify upstream context appears in dispatched prompts."""

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    def test_dependent_task_receives_upstream_output(self, mock_key, mock_dispatch):
        """When task 1 depends on task 0, task 1's prompt includes task 0's output."""
        mock_key.return_value = "test-key"

        call_prompts = []

        def capture_dispatch(task, prompt, agent_config=None, api_key=None):
            call_prompts.append(prompt)
            return make_adapter_response(
                content=f"Output for {task.description}",
                success=True,
            )

        mock_dispatch.side_effect = capture_dispatch

        brain_plan = {
            "project_summary": "Test project",
            "tasks": [
                {
                    "description": "Generate the module",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "dependencies": [],
                },
                {
                    "description": "Write tests for the module",
                    "task_type": "testing",
                    "recommended_agent": "claude-sonnet-4-5",
                    "dependencies": [0],
                },
            ],
        }

        plan = build_execution_plan(brain_plan, "proj-1", "user-1")
        tracker = CostTracker()

        plan = execute_plan(
            plan, brain_plan, vault=None,
            prompt_assembler=None, tracker=tracker,
        )

        # Task 0 should have been dispatched with just its description (no upstream)
        assert len(call_prompts) == 2
        assert "CONTEXT FROM PREVIOUS TASKS" not in call_prompts[0]

        # Task 1 should have upstream context from task 0
        assert "CONTEXT FROM PREVIOUS TASKS" in call_prompts[1]
        assert "Output for Generate the module" in call_prompts[1]

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    def test_prompt_assembler_receives_upstream(self, mock_key, mock_dispatch):
        """Custom prompt_assembler gets upstream_context parameter."""
        mock_key.return_value = "test-key"
        mock_dispatch.return_value = make_adapter_response(
            content="Code output here", success=True
        )

        assembler_calls = []

        def track_assembler(desc, task_type, agent_id, proj_summary, upstream_ctx=""):
            assembler_calls.append({
                "desc": desc,
                "upstream": upstream_ctx,
            })
            return f"Assembled: {desc} | Context: {upstream_ctx}"

        brain_plan = {
            "project_summary": "Test",
            "tasks": [
                {
                    "description": "Task A",
                    "task_type": "code_generation",
                    "recommended_agent": "claude-sonnet-4-5",
                    "dependencies": [],
                },
                {
                    "description": "Task B",
                    "task_type": "testing",
                    "recommended_agent": "claude-sonnet-4-5",
                    "dependencies": [0],
                },
            ],
        }

        plan = build_execution_plan(brain_plan, "proj-1", "user-1")
        tracker = CostTracker()

        plan = execute_plan(
            plan, brain_plan, vault=None,
            prompt_assembler=track_assembler, tracker=tracker,
        )

        # First task: no upstream context
        assert assembler_calls[0]["upstream"] == ""

        # Second task: should have upstream context from Task A
        assert "Code output here" in assembler_calls[1]["upstream"]

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    def test_no_context_when_no_dependencies(self, mock_key, mock_dispatch):
        """Independent tasks get no upstream context."""
        mock_key.return_value = "test-key"

        prompts = []
        def capture(task, prompt, agent_config=None, api_key=None):
            prompts.append(prompt)
            return make_adapter_response(content="result", success=True)

        mock_dispatch.side_effect = capture

        brain_plan = {
            "project_summary": "Independent tasks",
            "tasks": [
                {"description": "A", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
                {"description": "B", "task_type": "testing",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
            ],
        }

        plan = build_execution_plan(brain_plan, "proj-1", "user-1")
        plan = execute_plan(
            plan, brain_plan, vault=None,
            prompt_assembler=None, tracker=CostTracker(),
        )

        for p in prompts:
            assert "CONTEXT FROM PREVIOUS TASKS" not in p


# ════════════════════════════════════════════════
# Test Class: Auto-Handoff Endpoint (POST /api/auto)
# ════════════════════════════════════════════════

class TestAutoHandoff:
    """Integration tests for the POST /api/auto endpoint."""

    # Patch targets:
    # - get_agent: top-level import in app.py → patch src.backend.app.get_agent
    # - get_adapter_for_agent: local import in auto_handoff → patch at source module
    # - get_key_for_dispatch (brain): local import in auto_handoff → patch at source
    # - dispatch_single_task: top-level in task_executor → patch there
    # - get_key_for_dispatch (exec): top-level in task_executor → patch there

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_full_auto_pipeline(self, mock_get_agent, mock_brain_key,
                                mock_adapter_factory, mock_exec_key,
                                mock_dispatch, client):
        """Full pipeline: brain returns plan → tasks execute → results returned."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "display_name": "Claude Sonnet 4.5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }

        mock_brain_key.return_value = "test-brain-key"
        mock_exec_key.return_value = "test-exec-key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=BRAIN_PLAN_JSON, success=True,
            input_tokens=500, output_tokens=300,
        )
        mock_adapter_factory.return_value = brain_adapter

        mock_dispatch.return_value = make_adapter_response(
            content="print('hello world')", success=True,
        )

        # Create user + project in DB
        user_res = client.post("/api/users", json={
            "skill_level": "beginner",
            "quality_default": "balanced",
        })
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Auto Test Project",
            "user_id": user_id,
        })
        project_id = proj_res.json()["project_id"]

        res = client.post("/api/auto", json={
            "user_message": "Build a hello world Python app",
            "project_id": project_id,
            "user_id": user_id,
            "budget_cap": 1.0,
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] in ("completed", "running")
        assert data["project_id"] == project_id
        assert len(data["tasks"]) == 2
        assert data["brain_cost_usd"] > 0
        assert data["total_cost_usd"] > 0
        assert data["plan"] is not None
        assert data["plan"]["project_summary"] == "Build a hello world app"

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_brain_failure_returns_plan_failed(self, mock_get_agent,
                                               mock_key, mock_adapter, client):
        """When brain LLM call fails, return status='plan_failed'."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content="", success=False,
        )
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto", json={
            "user_message": "Build something",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "plan_failed"

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_clarification_needed(self, mock_get_agent, mock_key,
                                  mock_adapter, client):
        """When brain asks for clarification, return status='clarification_needed'."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=BRAIN_CLARIFICATION_JSON, success=True,
        )
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto", json={
            "user_message": "Build an app",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "clarification_needed"
        assert "language" in data["clarification"].lower()

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_invalid_json_from_brain(self, mock_get_agent, mock_key,
                                     mock_adapter, client):
        """When brain returns invalid JSON, status='plan_failed'."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "test",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content="This is not JSON at all, just some text.",
            success=True,
        )
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto", json={
            "user_message": "Build something",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "plan_failed"

    def test_brain_agent_not_found(self, client):
        """When brain_agent_id is not in registry, returns 400."""
        res = client.post("/api/auto", json={
            "user_message": "Build something",
            "project_id": "proj-1",
            "user_id": "user-1",
            "brain_agent_id": "nonexistent-agent-xyz",
        })

        assert res.status_code == 400
        assert "not found" in res.json()["detail"].lower()

    @patch("src.backend.app._persist_execution_results")
    @patch("src.backend.app.execute_plan")
    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_passes_execution_brain_id_to_execute_plan(
        self,
        mock_get_agent,
        mock_key,
        mock_adapter,
        mock_execute,
        mock_persist,
        client,
    ):
        """execution_brain_id from AutoRequest is passed into execute_plan()."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=BRAIN_PLAN_JSON,
            success=True,
        )
        mock_adapter.return_value = brain_adapter

        execution_plan = build_execution_plan(
            json.loads(BRAIN_PLAN_JSON),
            "proj-1",
            "user-1",
        )
        mock_execute.return_value = execution_plan

        res = client.post("/api/auto", json={
            "user_message": "Build a hello world Python app",
            "project_id": "proj-1",
            "user_id": "user-1",
            "execution_brain_id": "claude-haiku-4-5",
        })

        assert res.status_code == 200
        assert mock_execute.call_args.kwargs["execution_brain_id"] == "claude-haiku-4-5"

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_tracks_brain_cost_separately(self, mock_get_agent,
                                                mock_brain_key, mock_adapter,
                                                mock_exec_key, mock_dispatch,
                                                client):
        """Brain LLM cost is tracked in brain_cost_usd separately from task costs."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "test",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_brain_key.return_value = "key"
        mock_exec_key.return_value = "key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=BRAIN_PLAN_JSON, success=True,
            input_tokens=1000, output_tokens=500,
        )
        mock_adapter.return_value = brain_adapter

        mock_dispatch.return_value = make_adapter_response(
            content="done", success=True,
            input_tokens=200, output_tokens=100,
        )

        res = client.post("/api/auto", json={
            "user_message": "Build hello world",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        # Brain cost: (1000/1M * 3.0) + (500/1M * 15.0) = 0.003 + 0.0075 = 0.0105
        assert data["brain_cost_usd"] > 0
        assert data["total_cost_usd"] > data["brain_cost_usd"]

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_empty_plan_returns_completed(self, mock_get_agent, mock_key,
                                          mock_adapter, client):
        """Brain returns valid JSON with zero tasks → completed with no task results."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "test",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "key"

        empty_plan = json.dumps({
            "project_summary": "Nothing to do",
            "tasks": [],
            "total_estimated_cost_low": 0,
            "total_estimated_cost_high": 0,
        })

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=empty_plan, success=True,
        )
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto", json={
            "user_message": "Do nothing",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "completed"
        assert len(data["tasks"]) == 0

    @patch("src.backend.modules.task_executor.dispatch_single_task")
    @patch("src.backend.modules.task_executor.get_key_for_dispatch")
    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_persists_results_to_db(self, mock_get_agent, mock_brain_key,
                                          mock_adapter, mock_exec_key,
                                          mock_dispatch, client):
        """Execution results should be persisted to the database."""
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "test",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_brain_key.return_value = "key"
        mock_exec_key.return_value = "key"

        brain_adapter = MagicMock()
        brain_adapter.dispatch.return_value = make_adapter_response(
            content=BRAIN_PLAN_JSON, success=True,
        )
        mock_adapter.return_value = brain_adapter

        mock_dispatch.return_value = make_adapter_response(
            content="done", success=True,
        )

        # Create user + project
        user_res = client.post("/api/users", json={"skill_level": "beginner"})
        user_id = user_res.json()["user_id"]

        proj_res = client.post("/api/projects", json={
            "name": "Persist Test", "user_id": user_id,
        })
        project_id = proj_res.json()["project_id"]

        res = client.post("/api/auto", json={
            "user_message": "Build hello world",
            "project_id": project_id,
            "user_id": user_id,
        })
        assert res.status_code == 200

        # Verify history endpoint returns data
        history_res = client.get(f"/api/projects/{project_id}/history")
        assert history_res.status_code == 200
        history = history_res.json()
        assert history["total_tasks"] >= 2


class TestMultiPlanGeneration:
    """Endpoint tests for generating multiple plan proposals before execution."""

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_plans_returns_multiple_ready_proposals(
        self,
        mock_get_agent,
        mock_key,
        mock_adapter,
        client,
    ):
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()

        def dispatch_variant(req):
            for mode, payload in MULTI_PLAN_VARIANTS.items():
                if f"Routing preference: {mode}" in req.prompt:
                    return make_adapter_response(
                        content=payload,
                        success=True,
                        input_tokens=1000,
                        output_tokens=500,
                    )
            raise AssertionError(f"Unexpected prompt: {req.prompt}")

        brain_adapter.dispatch.side_effect = dispatch_variant
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto/plans", json={
            "user_message": "Build a hello world app",
            "project_id": "proj-1",
            "user_id": "user-1",
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ready"
        assert [p["mode"] for p in data["proposals"]] == [
            "budget", "balanced", "quality", "speed"
        ]
        assert data["recommended_proposal_id"] == "balanced"
        assert data["total_brain_cost_usd"] > 0
        for proposal in data["proposals"]:
            assert proposal["status"] == "ready"
            assert proposal["preview"]["total_tasks"] == 1
            assert proposal["estimated_cost_high"] >= proposal["estimated_cost_low"]

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_plans_prefers_requested_mode_when_available(
        self,
        mock_get_agent,
        mock_key,
        mock_adapter,
        client,
    ):
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()

        def dispatch_variant(req):
            if "Routing preference: quality" in req.prompt:
                return make_adapter_response(content=MULTI_PLAN_VARIANTS["quality"], success=True)
            if "Routing preference: balanced" in req.prompt:
                return make_adapter_response(content=MULTI_PLAN_VARIANTS["balanced"], success=True)
            raise AssertionError(f"Unexpected prompt: {req.prompt}")

        brain_adapter.dispatch.side_effect = dispatch_variant
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto/plans", json={
            "user_message": "Build a hello world app",
            "project_id": "proj-1",
            "user_id": "user-1",
            "modes": ["quality", "balanced"],
            "planning_preferences": {"mode": "quality"},
        })

        assert res.status_code == 200
        data = res.json()
        assert data["recommended_proposal_id"] == "quality"

    @patch("src.backend.modules.api_adapter.get_adapter_for_agent")
    @patch("src.backend.modules.key_manager.get_key_for_dispatch")
    @patch("src.backend.app.get_agent")
    def test_auto_plans_returns_partial_when_variants_mixed(
        self,
        mock_get_agent,
        mock_key,
        mock_adapter,
        client,
    ):
        mock_get_agent.return_value = {
            "agent_id": "claude-sonnet-4-5",
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250514",
            "max_output": 8192,
            "pricing": {"input_per_million": 3.0, "output_per_million": 15.0},
        }
        mock_key.return_value = "test-key"

        brain_adapter = MagicMock()

        def dispatch_variant(req):
            if "Routing preference: budget" in req.prompt:
                return make_adapter_response(content=MULTI_PLAN_VARIANTS["budget"], success=True)
            if "Routing preference: balanced" in req.prompt:
                return make_adapter_response(content="not valid json", success=True)
            if "Routing preference: quality" in req.prompt:
                return make_adapter_response(content=BRAIN_CLARIFICATION_JSON, success=True)
            raise AssertionError(f"Unexpected prompt: {req.prompt}")

        brain_adapter.dispatch.side_effect = dispatch_variant
        mock_adapter.return_value = brain_adapter

        res = client.post("/api/auto/plans", json={
            "user_message": "Build a hello world app",
            "project_id": "proj-1",
            "user_id": "user-1",
            "modes": ["budget", "balanced", "quality"],
        })

        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "partial"
        by_mode = {proposal["mode"]: proposal for proposal in data["proposals"]}
        assert by_mode["budget"]["status"] == "ready"
        assert by_mode["balanced"]["status"] == "plan_failed"
        assert by_mode["quality"]["status"] == "clarification_needed"
        assert data["recommended_proposal_id"] == "budget"

    def test_auto_plans_rejects_unknown_modes(self, client):
        res = client.post("/api/auto/plans", json={
            "user_message": "Build a hello world app",
            "project_id": "proj-1",
            "user_id": "user-1",
            "modes": ["unknown-mode"],
        })

        assert res.status_code == 422
        assert "unsupported proposal mode" in json.dumps(res.json()["detail"]).lower()
