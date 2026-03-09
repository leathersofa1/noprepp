"""
NOPREPP — Multi-Agent Dispatch Tests

Tests: parallel group identification, multi-agent strategies (race, consensus,
best-of-N), context handoff, strategy selection, and v2 execution engine.
Uses mock dispatch functions — no live API calls.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.modules.api_adapter import AdapterResponse
from src.backend.modules.multi_dispatch import (
    identify_parallel_groups,
    dispatch_multi_agent,
    select_strategy,
    build_task_context,
    execute_plan_v2,
    DispatchStrategy,
    ParallelGroup,
    MultiAgentResult,
)
from src.backend.modules.task_executor import (
    TaskExecution,
    TaskStatus,
    ExecutionPlan,
    build_execution_plan,
)


# ── Helpers ──

def make_response(content="output", success=True, provider="anthropic",
                   model_id="test", input_tokens=100, output_tokens=50):
    """Create a test AdapterResponse."""
    return AdapterResponse(
        success=success,
        content=content if success else "",
        error="" if success else content,
        provider=provider,
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def make_agent(agent_id, provider="anthropic", pricing=None):
    """Create a minimal agent config dict."""
    return {
        "agent_id": agent_id,
        "display_name": agent_id,
        "provider": provider,
        "model_id": f"{agent_id}-model",
        "context_window": 100000,
        "max_output": 4096,
        "latency_estimate_ms": 2000,
        "pricing": pricing or {"input_per_million": 3.0, "output_per_million": 15.0},
        "capabilities": {
            "code_generation": 0.8, "debugging": 0.7, "testing": 0.7,
            "documentation": 0.7, "architecture": 0.7, "frontend": 0.7,
            "backend": 0.8, "design": 0.5, "review": 0.7,
            "refactoring": 0.7, "algorithm": 0.7,
        },
        "status": "available",
    }


# ── Parallel Groups ──

class TestIdentifyParallelGroups:
    """Test parallel group identification from dependency DAG."""

    def test_empty_tasks(self):
        assert identify_parallel_groups([]) == []

    def test_single_task(self):
        tasks = [{"description": "task 0", "dependencies": []}]
        groups = identify_parallel_groups(tasks)
        assert len(groups) == 1
        assert groups[0].task_indices == [0]
        assert groups[0].level == 0

    def test_all_independent(self):
        """Three independent tasks should be in one group."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": []},
            {"description": "task 2", "dependencies": []},
        ]
        groups = identify_parallel_groups(tasks)
        assert len(groups) == 1
        assert sorted(groups[0].task_indices) == [0, 1, 2]

    def test_linear_chain(self):
        """Sequential chain: each task in its own group."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": [0]},
            {"description": "task 2", "dependencies": [1]},
        ]
        groups = identify_parallel_groups(tasks)
        assert len(groups) == 3
        assert groups[0].task_indices == [0]
        assert groups[1].task_indices == [1]
        assert groups[2].task_indices == [2]

    def test_diamond_pattern(self):
        """Diamond: 0 → (1,2) → 3. Groups: [0], [1,2], [3]."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": [0]},
            {"description": "task 2", "dependencies": [0]},
            {"description": "task 3", "dependencies": [1, 2]},
        ]
        groups = identify_parallel_groups(tasks)
        assert len(groups) == 3
        assert groups[0].task_indices == [0]
        assert sorted(groups[1].task_indices) == [1, 2]
        assert groups[2].task_indices == [3]

    def test_mixed_pattern(self):
        """0,1 independent → 2 depends on 0, 3 depends on 1, 4 depends on 2,3."""
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": []},
            {"description": "task 2", "dependencies": [0]},
            {"description": "task 3", "dependencies": [1]},
            {"description": "task 4", "dependencies": [2, 3]},
        ]
        groups = identify_parallel_groups(tasks)
        assert len(groups) == 3
        assert sorted(groups[0].task_indices) == [0, 1]
        assert sorted(groups[1].task_indices) == [2, 3]
        assert groups[2].task_indices == [4]

    def test_circular_dependency_raises(self):
        tasks = [
            {"description": "task 0", "dependencies": [1]},
            {"description": "task 1", "dependencies": [0]},
        ]
        with pytest.raises(ValueError, match="Circular dependency"):
            identify_parallel_groups(tasks)

    def test_levels_are_correct(self):
        tasks = [
            {"description": "task 0", "dependencies": []},
            {"description": "task 1", "dependencies": [0]},
            {"description": "task 2", "dependencies": [1]},
        ]
        groups = identify_parallel_groups(tasks)
        assert groups[0].level == 0
        assert groups[1].level == 1
        assert groups[2].level == 2


# ── Strategy Selector ──

class TestSelectStrategy:
    """Test dispatch strategy selection."""

    def test_budget_mode_always_single(self):
        strategy, n = select_strategy("code_generation", "budget")
        assert strategy == DispatchStrategy.SINGLE
        assert n == 1

    def test_fast_mode_always_single(self):
        strategy, n = select_strategy("architecture", "fast")
        assert strategy == DispatchStrategy.SINGLE
        assert n == 1

    def test_thorough_mode_high_stakes(self):
        strategy, n = select_strategy("architecture", "thorough")
        assert strategy == DispatchStrategy.BEST_OF_N
        assert n == 3

    def test_thorough_mode_normal_task(self):
        strategy, n = select_strategy("code_generation", "thorough")
        assert strategy == DispatchStrategy.BEST_OF_N
        assert n == 2

    def test_balanced_complex_high_stakes(self):
        strategy, n = select_strategy("architecture", "balanced", "complex")
        assert strategy == DispatchStrategy.BEST_OF_N
        assert n == 2

    def test_balanced_simple_task(self):
        strategy, n = select_strategy("documentation", "balanced", "simple")
        assert strategy == DispatchStrategy.SINGLE
        assert n == 1

    def test_low_budget_forces_single(self):
        strategy, n = select_strategy("architecture", "thorough", budget_remaining=0.05)
        assert strategy == DispatchStrategy.SINGLE
        assert n == 1

    def test_ample_budget_allows_multi(self):
        strategy, n = select_strategy("architecture", "thorough", budget_remaining=10.0)
        assert strategy == DispatchStrategy.BEST_OF_N


# ── Multi-Agent Dispatch ──

class TestMultiAgentDispatch:
    """Test multi-agent dispatch with mock dispatchers."""

    def _mock_dispatch(self, responses):
        """Create a dispatch_fn that returns pre-defined responses per agent."""
        idx = {"count": 0}
        def dispatch(task, prompt, sys_prompt, agent_config, user_id, vault):
            agent_id = agent_config["agent_id"]
            if agent_id in responses:
                return responses[agent_id]
            return make_response(f"output from {agent_id}")
        return dispatch

    def test_single_strategy(self):
        agents = [make_agent("agent-a")]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="agent-a")
        dispatch_fn = self._mock_dispatch({"agent-a": make_response("result A")})
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.SINGLE, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is not None
        assert result.best_response.content == "result A"
        assert result.best_agent_id == "agent-a"

    def test_race_first_success_wins(self):
        agents = [
            make_agent("slow", "openai"),
            make_agent("fast", "google"),
        ]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="slow")
        dispatch_fn = self._mock_dispatch({
            "slow": make_response("slow result", provider="openai"),
            "fast": make_response("fast result", provider="google"),
        })
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.RACE, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is not None
        assert result.best_response.success is True
        assert result.strategy_used == "race"

    def test_race_skips_failures(self):
        agents = [
            make_agent("bad", "openai"),
            make_agent("good", "google"),
        ]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="bad")
        dispatch_fn = self._mock_dispatch({
            "bad": make_response("API error", success=False, provider="openai"),
            "good": make_response("good result", provider="google"),
        })
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.RACE, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is not None
        assert result.best_response.content == "good result"
        assert result.best_agent_id == "good"

    def test_best_of_n_picks_highest_confidence(self):
        agents = [
            make_agent("a", "anthropic"),
            make_agent("b", "openai"),
        ]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="a")
        # Both succeed, validator will score them
        dispatch_fn = self._mock_dispatch({
            "a": make_response("short answer", provider="anthropic"),
            "b": make_response(
                "This is a much more detailed and comprehensive answer that "
                "covers multiple aspects of the problem with clear explanations.",
                provider="openai",
            ),
        })
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.BEST_OF_N, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is not None
        assert result.strategy_used == "best_of_n"

    def test_consensus_picks_agreement(self):
        agents = [
            make_agent("a", "anthropic"),
            make_agent("b", "openai"),
            make_agent("c", "google"),
        ]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="a")
        # a and b agree, c disagrees
        dispatch_fn = self._mock_dispatch({
            "a": make_response("The answer is 42 and the solution works", provider="anthropic"),
            "b": make_response("The answer is 42 and the approach is correct", provider="openai"),
            "c": make_response("Something completely different about cats", provider="google"),
        })
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.CONSENSUS, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is not None
        assert result.strategy_used == "consensus"
        # The consensus result should be from a or b (they agree)
        assert result.best_agent_id in ("a", "b")

    def test_all_failures_returns_no_best(self):
        agents = [make_agent("a"), make_agent("b")]
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="a")
        dispatch_fn = self._mock_dispatch({
            "a": make_response("error", success=False),
            "b": make_response("error", success=False),
        })
        result = dispatch_multi_agent(
            task, agents, DispatchStrategy.BEST_OF_N, "prompt",
            dispatch_fn=dispatch_fn,
        )
        assert result.best_response is None

    def test_empty_agents_returns_empty(self):
        task = TaskExecution(task_index=0, description="test", task_type="code_generation", assigned_agent="x")
        result = dispatch_multi_agent(task, [], DispatchStrategy.RACE, "prompt")
        assert result.best_response is None


# ── Context Handoff ──

class TestBuildTaskContext:
    """Test context building from dependency outputs."""

    def test_no_dependencies(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1")
        tasks_dict = [{"description": "task 0", "dependencies": []}]
        context = build_task_context(plan, 0, tasks_dict)
        assert context == ""

    def test_single_dependency(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1", tasks=[
            TaskExecution(task_index=0, description="Write code", task_type="code_generation",
                         assigned_agent="a", status=TaskStatus.COMPLETED, output="def foo(): pass"),
            TaskExecution(task_index=1, description="Review code", task_type="review",
                         assigned_agent="b"),
        ])
        tasks_dict = [
            {"description": "Write code", "dependencies": []},
            {"description": "Review code", "dependencies": [0]},
        ]
        context = build_task_context(plan, 1, tasks_dict)
        assert "Prior task outputs" in context
        assert "Write code" in context
        assert "def foo(): pass" in context

    def test_multiple_dependencies(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1", tasks=[
            TaskExecution(task_index=0, description="Task A", task_type="code_generation",
                         assigned_agent="a", status=TaskStatus.COMPLETED, output="output A"),
            TaskExecution(task_index=1, description="Task B", task_type="code_generation",
                         assigned_agent="b", status=TaskStatus.COMPLETED, output="output B"),
            TaskExecution(task_index=2, description="Task C", task_type="review",
                         assigned_agent="c"),
        ])
        tasks_dict = [
            {"description": "Task A", "dependencies": []},
            {"description": "Task B", "dependencies": []},
            {"description": "Task C", "dependencies": [0, 1]},
        ]
        context = build_task_context(plan, 2, tasks_dict)
        assert "output A" in context
        assert "output B" in context

    def test_skips_failed_dependency(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1", tasks=[
            TaskExecution(task_index=0, description="Failed task", task_type="code_generation",
                         assigned_agent="a", status=TaskStatus.FAILED, output=""),
            TaskExecution(task_index=1, description="Next task", task_type="review",
                         assigned_agent="b"),
        ])
        tasks_dict = [
            {"description": "Failed task", "dependencies": []},
            {"description": "Next task", "dependencies": [0]},
        ]
        context = build_task_context(plan, 1, tasks_dict)
        assert context == ""

    def test_truncates_long_output(self):
        long_output = "x" * 20000
        plan = ExecutionPlan(project_id="p1", user_id="u1", tasks=[
            TaskExecution(task_index=0, description="Verbose", task_type="code_generation",
                         assigned_agent="a", status=TaskStatus.COMPLETED, output=long_output),
            TaskExecution(task_index=1, description="Next", task_type="review",
                         assigned_agent="b"),
        ])
        tasks_dict = [
            {"description": "Verbose", "dependencies": []},
            {"description": "Next", "dependencies": [0]},
        ]
        context = build_task_context(plan, 1, tasks_dict, max_context_chars=5000)
        assert len(context) <= 5200  # Some overhead for headers
        assert "truncated" in context

    def test_out_of_bounds_task_idx(self):
        plan = ExecutionPlan(project_id="p1", user_id="u1")
        tasks_dict = [{"description": "task 0", "dependencies": []}]
        context = build_task_context(plan, 99, tasks_dict)
        assert context == ""


# ── V2 Execution Engine ──

class TestExecutePlanV2:
    """Test the upgraded execution engine with mocked dispatch."""

    def _success_dispatch(self, task, prompt, sys_prompt, agent_config, user_id, vault):
        """Mock dispatch that always succeeds."""
        return make_response(
            f"Output for: {task.description}",
            provider=agent_config.get("provider", "mock"),
            model_id=agent_config.get("model_id", "mock"),
        )

    def _fail_dispatch(self, task, prompt, sys_prompt, agent_config, user_id, vault):
        """Mock dispatch that always fails."""
        return make_response("API error", success=False, provider="mock")

    def test_single_task_success(self):
        brain_plan = {
            "tasks": [
                {"description": "Write hello world", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=self._success_dispatch,
            weight_vector="balanced",
        )
        assert result.status == "completed"
        assert result.tasks[0].status == TaskStatus.COMPLETED
        assert "hello world" in result.tasks[0].output.lower()

    def test_parallel_tasks_both_complete(self):
        brain_plan = {
            "tasks": [
                {"description": "Task A", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
                {"description": "Task B", "task_type": "testing",
                 "recommended_agent": "gpt-5-2", "dependencies": []},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=self._success_dispatch,
            weight_vector="balanced",
        )
        assert result.status == "completed"
        assert all(t.status == TaskStatus.COMPLETED for t in result.tasks)

    def test_sequential_tasks_with_context(self):
        """Task 1 depends on task 0 — should receive context."""
        brain_plan = {
            "tasks": [
                {"description": "Generate code", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
                {"description": "Review the code", "task_type": "review",
                 "recommended_agent": "gpt-5-2", "dependencies": [0]},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")

        prompts_received = []
        def tracking_dispatch(task, prompt, sys_prompt, agent_config, user_id, vault):
            prompts_received.append(prompt)
            return make_response(
                f"Output for: {task.description}",
                provider=agent_config.get("provider", "mock"),
            )

        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=tracking_dispatch,
            weight_vector="balanced",
        )
        assert result.status == "completed"
        # Second task's prompt should contain context from first task's output
        assert len(prompts_received) == 2
        assert "Prior task outputs" in prompts_received[1]

    def test_diamond_dependency_pattern(self):
        brain_plan = {
            "tasks": [
                {"description": "Base work", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
                {"description": "Path A", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": [0]},
                {"description": "Path B", "task_type": "testing",
                 "recommended_agent": "gpt-5-2", "dependencies": [0]},
                {"description": "Merge", "task_type": "review",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": [1, 2]},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=self._success_dispatch,
            weight_vector="balanced",
        )
        assert result.status == "completed"
        assert all(t.status == TaskStatus.COMPLETED for t in result.tasks)

    def test_budget_exceeded_stops_execution(self):
        brain_plan = {
            "tasks": [
                {"description": "Task A", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": [],
                 "estimated_cost": 0.50},
                {"description": "Task B", "task_type": "code_generation",
                 "recommended_agent": "gpt-5-2", "dependencies": [],
                 "estimated_cost": 0.50},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1", budget_cap=0.30)
        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=self._success_dispatch,
            weight_vector="balanced",
        )
        # At least one task should be skipped due to budget
        skipped = [t for t in result.tasks if t.status == TaskStatus.SKIPPED]
        assert len(skipped) >= 1 or result.status == "budget_exceeded"

    def test_failure_skips_dependents(self):
        brain_plan = {
            "tasks": [
                {"description": "Failing task", "task_type": "code_generation",
                 "recommended_agent": "claude-sonnet-4-5", "dependencies": []},
                {"description": "Dependent task", "task_type": "review",
                 "recommended_agent": "gpt-5-2", "dependencies": [0]},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=self._fail_dispatch,
            weight_vector="balanced",
        )
        assert result.tasks[0].status == TaskStatus.FAILED
        assert result.tasks[1].status == TaskStatus.SKIPPED

    def test_empty_plan_completes(self):
        brain_plan = {"tasks": []}
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(plan, brain_plan)
        assert result.status == "completed"

    def test_circular_dep_fails_gracefully(self):
        brain_plan = {
            "tasks": [
                {"description": "A", "task_type": "code_generation",
                 "recommended_agent": "x", "dependencies": [1]},
                {"description": "B", "task_type": "code_generation",
                 "recommended_agent": "x", "dependencies": [0]},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")
        result = execute_plan_v2(plan, brain_plan, dispatch_fn=self._success_dispatch)
        assert result.status == "failed"
        assert all(t.status == TaskStatus.FAILED for t in result.tasks)

    def test_thorough_mode_uses_multi_agent(self):
        """In thorough mode with high-stakes task, multi-agent should trigger."""
        brain_plan = {
            "tasks": [
                {"description": "Architecture review", "task_type": "architecture",
                 "recommended_agent": "claude-opus-4-6", "dependencies": [],
                 "complexity": "complex"},
            ],
        }
        plan = build_execution_plan(brain_plan, "p1", "u1")

        agents_called = set()
        def tracking_dispatch(task, prompt, sys_prompt, agent_config, user_id, vault):
            agents_called.add(agent_config["agent_id"])
            return make_response(
                "Comprehensive architecture analysis with detailed recommendations.",
                provider=agent_config.get("provider", "mock"),
            )

        result = execute_plan_v2(
            plan, brain_plan,
            dispatch_fn=tracking_dispatch,
            weight_vector="thorough",
        )
        assert result.tasks[0].status == TaskStatus.COMPLETED
        # Thorough + architecture + complex → should try multiple agents
        assert len(agents_called) >= 2


class TestDispatchStrategyEnum:
    """Test DispatchStrategy enum values."""

    def test_all_strategies(self):
        assert DispatchStrategy.SINGLE.value == "single"
        assert DispatchStrategy.RACE.value == "race"
        assert DispatchStrategy.CONSENSUS.value == "consensus"
        assert DispatchStrategy.BEST_OF_N.value == "best_of_n"
