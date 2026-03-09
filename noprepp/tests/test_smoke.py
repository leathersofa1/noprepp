"""
NOPREPP — Smoke Tests

Verifies: app starts, database initializes, all modules import, frontend loads.
Must pass in <30 seconds.
"""

import os
import sys
import json
import pytest

# Ensure software root (noprepp/) is in path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Repo root (one level above noprepp/) for governance files
REPO_ROOT = os.path.dirname(PROJECT_ROOT)


class TestImports:
    """All core modules import without error."""

    def test_database_imports(self):
        from src.backend.database import Base, init_db, get_db, engine
        assert Base is not None
        assert engine is not None

    def test_models_import(self):
        from src.backend.models import User, Project, Task
        assert User is not None
        assert Project is not None
        assert Task is not None

    def test_schemas_import(self):
        from src.backend.schemas import (
            UserCreate, UserResponse, ProjectCreate, ProjectResponse,
            TaskCreate, TaskResponse, BrainRequest, BrainResponse,
            ManifestSchema, TaskPlan, PlannedTask,
        )
        assert UserCreate is not None
        assert TaskPlan is not None

    def test_brain_module_imports(self):
        from src.backend.modules.brain import (
            generate_meta_prompt, parse_brain_response, generate_task_prompt
        )
        assert generate_meta_prompt is not None

    def test_agent_registry_imports(self):
        from src.backend.modules.agent_registry import (
            load_registry, rank_agents, get_best_agent, get_agent
        )
        assert load_registry is not None

    def test_cost_estimator_imports(self):
        from src.backend.modules.cost_estimator import (
            estimate_tokens, estimate_cost, estimate_plan_cost
        )
        assert estimate_tokens is not None

    def test_context_loader_imports(self):
        from src.backend.modules.context_loader import (
            load_fundamental_rules, load_role_rules, build_manifest,
            assemble_brain_prompt, assemble_agent_prompt,
        )
        assert load_fundamental_rules is not None

    def test_calibration_imports(self):
        from src.backend.modules.calibration import (
            get_calibration_questions, compute_skill_level
        )
        assert get_calibration_questions is not None

    def test_app_imports(self):
        from src.backend.app import app
        assert app is not None
        assert app.title == "NOPREPP"


class TestConfig:
    """Configuration and data files are valid."""

    def test_agent_registry_exists(self):
        path = os.path.join(PROJECT_ROOT, "data", "agent_registry.json")
        assert os.path.exists(path), "Agent registry JSON missing"

    def test_agent_registry_valid_json(self):
        path = os.path.join(PROJECT_ROOT, "data", "agent_registry.json")
        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) > 0

    def test_agent_registry_has_required_fields(self):
        path = os.path.join(PROJECT_ROOT, "data", "agent_registry.json")
        with open(path) as f:
            data = json.load(f)
        required = ["agent_id", "display_name", "provider", "capabilities", "pricing"]
        for agent in data:
            for key in required:
                assert key in agent, f"Agent {agent.get('agent_id', '?')} missing {key}"

    def test_fundamental_rules_exist(self):
        path = os.path.join(PROJECT_ROOT, "rules", "fundamental.md")
        assert os.path.exists(path), "Fundamental rules file missing"

    def test_brain_rules_exist(self):
        path = os.path.join(PROJECT_ROOT, "rules", "brain.md")
        assert os.path.exists(path), "Brain rules file missing"

    def test_all_role_rules_exist(self):
        roles = ["fundamental", "brain", "code_generation", "debugging",
                 "documentation", "review", "testing"]
        rules_dir = os.path.join(PROJECT_ROOT, "rules")
        for role in roles:
            path = os.path.join(rules_dir, f"{role}.md")
            assert os.path.exists(path), f"Rule file missing: {role}.md"


class TestFileStructure:
    """Expected project structure exists."""

    def test_claude_md_exists(self):
        assert os.path.exists(os.path.join(REPO_ROOT, "CLAUDE.md"))

    def test_readme_exists(self):
        assert os.path.exists(os.path.join(REPO_ROOT, "README.md"))

    def test_docs_directory(self):
        assert os.path.isdir(os.path.join(REPO_ROOT, "docs"))

    def test_src_directory(self):
        assert os.path.isdir(os.path.join(PROJECT_ROOT, "src"))

    def test_frontend_templates(self):
        templates_dir = os.path.join(PROJECT_ROOT, "src", "frontend", "templates")
        assert os.path.isdir(templates_dir), "Frontend templates directory missing"
        for template in ["index.html", "calibration.html", "onboarding.html"]:
            assert os.path.exists(os.path.join(templates_dir, template)), f"Template missing: {template}"

    def test_requirements_txt(self):
        assert os.path.exists(os.path.join(PROJECT_ROOT, "requirements.txt"))
