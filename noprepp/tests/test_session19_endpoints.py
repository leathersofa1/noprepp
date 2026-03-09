"""
Tests for Session 19 endpoints: experience-based rule generation + React SPA.

Uses in-memory SQLite with TestClient.
"""

import os
from pathlib import Path

import pytest
import warnings
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend.app import app
from src.backend.database import Base, get_db

# ── In-memory test database ──

TEST_ENGINE = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(bind=TEST_ENGINE, autocommit=False, autoflush=False)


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


client = TestClient(app)


_BUNDLE_PATH = Path(__file__).resolve().parent.parent / "src" / "frontend" / "static" / "app" / "noprepp-app.bundle.js"
_BUNDLE_EXISTS = _BUNDLE_PATH.exists()


def get_frontend_shell_bundle():
    bundle = client.get("/static/app/noprepp-app.bundle.js")
    assert bundle.status_code == 200
    return bundle.text


# ── TestReactSPA ──

@pytest.mark.skipif(not _BUNDLE_EXISTS, reason="Frontend bundle not built — run 'npm run build:frontend' first")
class TestReactSPA:
    """Test that the React SPA is served."""

    def test_root_serves_react_app(self):
        res = client.get("/")
        assert res.status_code == 200
        assert "/static/app/noprepp-app.bundle.js" in res.text

    def test_root_serves_noprepp_command_shell(self):
        bundle = get_frontend_shell_bundle()
        assert "noprepp" in bundle
        assert "Project command center" in bundle

    def test_settings_is_not_primary_tab(self):
        bundle = get_frontend_shell_bundle()
        assert ">Settings</button>" not in bundle
        assert "Open Settings" in bundle

    def test_root_uses_noprepp_branding_and_top_help_links(self):
        bundle = get_frontend_shell_bundle()
        assert "noprepp" in bundle
        assert "Tips &amp; onboarding" in bundle or "Tips & onboarding" in bundle
        assert "Examples" in bundle
        assert "Signal Studio" not in bundle

    def test_root_uses_task_repository_and_not_navigation_or_brain_handoff(self):
        bundle = get_frontend_shell_bundle()
        assert "Task repository" in bundle
        assert "Navigation" not in bundle
        assert "Brain handoff" not in bundle

    def test_classic_route_still_works(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = client.get("/classic")
        assert res.status_code == 200
        assert "NOPREPP" in res.text
        assert not [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]

    def test_calibration_still_works(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = client.get("/calibration")
        assert res.status_code == 200
        assert "Profile recalibration" in res.text
        assert "Quick Setup" not in res.text
        assert not [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]

    def test_onboarding_still_works(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = client.get("/onboarding")
        assert res.status_code == 200
        assert "Command center guide" in res.text
        assert "copy-paste" not in res.text
        assert not [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]

    def test_root_exposes_cost_workspace(self):
        """React SPA includes cost workspace and budget estimate components."""
        bundle = get_frontend_shell_bundle()
        assert "CostWorkspace" in bundle
        assert "budgetEstimate" in bundle
        assert "InsightRail" in bundle

    def test_root_exposes_build_and_explain_workspaces(self):
        """React SPA includes build and explain workspace components."""
        bundle = get_frontend_shell_bundle()
        assert "BuildWorkspace" in bundle
        assert "ExplainWorkspace" in bundle

    def test_root_uses_explicit_review_lane_mapping(self):
        bundle = get_frontend_shell_bundle()
        assert "const REVIEW_LANES = [" in bundle
        assert 'id: "budget", label: "Cost first"' in bundle
        assert 'id: "balanced", label: "Balanced"' in bundle

    def test_root_uses_review_lanes_and_settings(self):
        """React SPA includes REVIEW_LANES config and SettingsDrawer."""
        bundle = get_frontend_shell_bundle()
        assert "REVIEW_LANES" in bundle
        assert "SettingsDrawer" in bundle

    def test_settings_drawer_exposes_rule_fitness_toggle(self):
        bundle = get_frontend_shell_bundle()
        assert "Rule fitness tracking" in bundle
        assert "AUTO" in bundle
        assert "ON" in bundle
        assert "OFF" in bundle
        assert "Full tracking enabled (manual override)" in bundle
        assert "Passive tracking only (manual override)" in bundle

    def test_completion_workspace_exposes_export_download_action(self):
        bundle = get_frontend_shell_bundle()
        assert "Download project artifacts" in bundle
        assert "/export" in bundle

    def test_root_uses_auto_plan_proposals_not_manual_planner_packet(self):
        bundle = get_frontend_shell_bundle()
        assert "/api/auto/plans" in bundle
        assert "Planner packet" not in bundle
        assert "Copy planning packet" not in bundle
        assert "Paste the planner response" not in bundle

    def test_root_uses_profile_recalibration_label(self):
        bundle = get_frontend_shell_bundle()
        assert "Profile recalibration" in bundle
        assert "Recalibration profile" not in bundle

    def test_root_surfaces_proposal_review_and_verification_states(self):
        bundle = get_frontend_shell_bundle()
        assert "Recommended proposal" in bundle
        assert "Verification status" in bundle
        assert "pass" in bundle.lower()

    def test_root_surfaces_clarification_before_proposal_selection(self):
        bundle = get_frontend_shell_bundle()
        assert "Clarify request" in bundle
        assert "Select proposal" in bundle
        assert "Reply to clarification" in bundle

    def test_root_keeps_relevant_projects_available_during_clarification_and_selection(self):
        bundle = get_frontend_shell_bundle()
        assert "Check relevant projects" in bundle
        assert "Relevant projects can help before and during proposal selection." in bundle

    def test_root_does_not_use_heuristic_lane_range_or_queued_repository_copy(self):
        bundle = get_frontend_shell_bundle()
        assert "getLaneRange" not in bundle
        assert 'status || "queued"' not in bundle
        assert "No budget yet" not in bundle

    def test_root_repository_is_read_only_until_memory_wiring_exists(self):
        bundle = get_frontend_shell_bundle()
        assert "Execution history lives here" in bundle
        assert "onSelectTask" not in bundle
        assert "Tasks queued" not in bundle

    def test_root_uses_extracted_frontend_assets(self):
        res = client.get("/")
        assert res.status_code == 200
        assert '/static/app/noprepp-shell.css' in res.text
        assert '/static/app/noprepp-app.bundle.js' in res.text
        assert 'babel-standalone' not in res.text
        assert 'cdnjs.cloudflare.com/ajax/libs/react' not in res.text
        assert '.jsx' not in res.text

    def test_root_no_longer_inlines_the_full_react_shell_source(self):
        res = client.get("/")
        assert res.status_code == 200
        assert '<script type="text/babel">' not in res.text
        assert "function App()" not in res.text
        assert "function PlanWorkspace(" not in res.text

    def test_root_uses_bundled_frontend_without_runtime_babel_or_cdn_react(self):
        res = client.get("/")
        assert res.status_code == 200
        assert "/static/app/noprepp-app.bundle.js" in res.text
        assert "babel.min.js" not in res.text
        assert "react.production.min.js" not in res.text
        assert "react-dom.production.min.js" not in res.text

    def test_app_uses_lifespan_instead_of_startup_event(self):
        assert app.router.on_startup == []


# ── TestAnalyzeFailure ──

class TestAnalyzeFailure:
    """Test POST /api/rules/analyze-failure."""

    def test_basic_failure_analysis(self):
        res = client.post("/api/rules/analyze-failure", json={
            "task_description": "Generate unit tests",
            "task_type": "testing",
            "agent_id": "claude-sonnet-4.5",
            "failure_category": "low_confidence",
            "confidence_score": 0.3,
        })
        assert res.status_code == 200
        data = res.json()
        assert "proposed_rules" in data
        assert data["generation_status"] in ("completed", "no_rules")

    def test_stuck_loop_analysis(self):
        res = client.post("/api/rules/analyze-failure", json={
            "task_description": "Debug auth flow",
            "task_type": "debugging",
            "agent_id": "gpt-5-nano",
            "failure_category": "stuck_loop",
            "attempt_count": 4,
            "tokens_used": 25000,
        })
        assert res.status_code == 200
        data = res.json()
        assert data["total_proposed"] > 0

    def test_agent_error_analysis(self):
        res = client.post("/api/rules/analyze-failure", json={
            "task_description": "Write docs",
            "task_type": "documentation",
            "agent_id": "gemini-flash",
            "failure_category": "agent_error",
            "error_message": "Rate limit exceeded (429)",
        })
        data = res.json()
        assert data["generation_status"] == "completed"
        titles = [r["title"] for r in data["proposed_rules"]]
        assert any("rate" in t.lower() for t in titles)

    def test_missing_fields_use_defaults(self):
        res = client.post("/api/rules/analyze-failure", json={
            "task_description": "Some task",
            "task_type": "code_generation",
            "agent_id": "test-agent",
            "failure_category": "timeout",
        })
        assert res.status_code == 200


# ── TestAnalyzeMultipleFailures ──

class TestAnalyzeMultipleFailures:
    """Test POST /api/rules/analyze-failures."""

    def test_multiple_failures(self):
        res = client.post("/api/rules/analyze-failures", json={
            "failures": [
                {
                    "task_description": "Task A",
                    "task_type": "testing",
                    "agent_id": "agent-1",
                    "failure_category": "low_confidence",
                    "confidence_score": 0.2,
                },
                {
                    "task_description": "Task B",
                    "task_type": "testing",
                    "agent_id": "agent-2",
                    "failure_category": "stuck_loop",
                    "attempt_count": 3,
                },
            ]
        })
        assert res.status_code == 200
        data = res.json()
        assert "proposed_rules" in data
        assert data["total_proposed"] > 0

    def test_empty_failures_list(self):
        res = client.post("/api/rules/analyze-failures", json={
            "failures": []
        })
        assert res.status_code == 200
        data = res.json()
        assert data["total_proposed"] == 0

    def test_pattern_detection(self):
        res = client.post("/api/rules/analyze-failures", json={
            "failures": [
                {
                    "task_description": "Task 1",
                    "task_type": "code_generation",
                    "agent_id": "bad-agent",
                    "failure_category": "low_confidence",
                    "confidence_score": 0.1,
                },
                {
                    "task_description": "Task 2",
                    "task_type": "debugging",
                    "agent_id": "bad-agent",
                    "failure_category": "agent_error",
                    "error_message": "Connection refused",
                },
            ]
        })
        data = res.json()
        # Should detect the pattern of same agent failing
        titles = [r["title"] for r in data["proposed_rules"]]
        assert any("bad-agent" in t for t in titles)


# ── TestApproveExperienceRules ──

class TestApproveExperienceRules:
    """Test POST /api/rules/approve-experience."""

    def test_approve_no_rules(self):
        res = client.post("/api/rules/approve-experience", json={
            "rules": [],
            "approved_ids": [],
        })
        assert res.status_code == 200
        data = res.json()
        assert data["approved_count"] == 0

    def test_approve_with_rules(self):
        res = client.post("/api/rules/approve-experience", json={
            "rules": [
                {
                    "rule_id": "exp_1",
                    "category": "guardrail",
                    "title": "Test Rule",
                    "description": "A test rule",
                    "source": "test",
                    "confidence": 0.8,
                    "tags": ["test"],
                    "rule_text": "## Test Rule\n\nThis is a test.",
                },
            ],
            "approved_ids": ["exp_1"],
        })
        assert res.status_code == 200
        data = res.json()
        assert data["approved_count"] == 1

    def test_reject_rules(self):
        res = client.post("/api/rules/approve-experience", json={
            "rules": [
                {
                    "rule_id": "exp_1",
                    "category": "guardrail",
                    "title": "Test Rule",
                    "description": "A test rule",
                    "source": "test",
                    "confidence": 0.8,
                    "tags": [],
                    "rule_text": "content",
                },
            ],
            "approved_ids": [],  # reject all
        })
        data = res.json()
        assert data["approved_count"] == 0
        assert data["rejected_count"] == 1


# ── TestExistingEndpointsUnchanged ──

class TestExistingEndpointsUnchanged:
    """Verify existing endpoints still work after Session 19 changes."""

    def test_health_check(self):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"

    def test_agents_list(self):
        res = client.get("/api/agents")
        assert res.status_code == 200

    def test_calibration_questions(self):
        res = client.get("/api/calibration/questions")
        assert res.status_code == 200

    def test_profiles_list(self):
        res = client.get("/api/profiles")
        assert res.status_code == 200
