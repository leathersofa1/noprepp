"""
NOPREPP — Editable Rule Repository Tests

Tests API toggles/listing + context-loader filtering behavior.
"""

import inspect
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.backend.app import app
from src.backend.database import Base, get_db
from src.backend.models import RuleFitnessStat
from src.backend.modules.context_loader import (
    assemble_agent_prompt,
    assemble_brain_prompt,
    build_manifest,
    load_fundamental_rules,
    load_learned_rules,
    load_role_rules,
)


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


def _rules_dir() -> Path:
    return Path(PROJECT_ROOT) / "rules"


def _rule_files_excluding_readme() -> list[Path]:
    return sorted(
        [
            path for path in _rules_dir().iterdir()
            if path.suffix == ".md" and path.name != "README.md"
        ]
    )


def _learned_rule_files() -> list[Path]:
    return sorted(_rules_dir().glob("learned_*.md"))


def _get_rule_entry(rules: list[dict], filename: str) -> dict:
    for entry in rules:
        if entry["filename"] == filename:
            return entry
    raise AssertionError(f"Missing rule entry for {filename}")


def test_rules_list_returns_all_files(client):
    res = client.get("/api/rules/list")
    assert res.status_code == 200
    payload = res.json()
    assert "rules" in payload

    rules = payload["rules"]
    expected_files = _rule_files_excluding_readme()
    assert len(rules) == len(expected_files)

    for rule in rules:
        assert "rule_id" in rule
        assert "filename" in rule
        assert "tier" in rule
        assert "enabled" in rule
        assert "locked" in rule


def test_rules_list_fundamental_is_locked(client):
    res = client.get("/api/rules/list")
    assert res.status_code == 200
    fundamental = _get_rule_entry(res.json()["rules"], "fundamental.md")
    assert fundamental["locked"] is True
    assert fundamental["enabled"] is True


def test_rules_list_default_enabled(client):
    res = client.get("/api/rules/list")
    assert res.status_code == 200
    for entry in res.json()["rules"]:
        assert entry["enabled"] is True


def test_toggle_rule_disables(client):
    res = client.put("/api/rules/brain/toggle", json={"enabled": False})
    assert res.status_code == 200

    db = TestSession()
    row = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "brain").first()
    assert row is not None
    assert row.enabled_state == "disabled"
    db.close()


def test_toggle_rule_enables(client):
    first = client.put("/api/rules/brain/toggle", json={"enabled": False})
    assert first.status_code == 200

    second = client.put("/api/rules/brain/toggle", json={"enabled": True})
    assert second.status_code == 200

    db = TestSession()
    row = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "brain").first()
    assert row is not None
    assert row.enabled_state == "enabled"
    db.close()


def test_toggle_fundamental_rejected(client):
    res = client.put("/api/rules/fundamental:*/toggle", json={"enabled": False})
    assert res.status_code == 400
    assert "cannot be disabled" in res.json().get("detail", "").lower()


def test_toggle_creates_stat_row(client):
    res = client.put("/api/rules/custom_rule_new/toggle", json={"enabled": False})
    assert res.status_code == 200

    db = TestSession()
    row = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "custom_rule_new").first()
    assert row is not None
    assert row.source_file == "custom_rule_new.md"
    assert row.tier == "tier2"
    assert row.rule_kind == "authored"
    db.close()


def test_rules_list_reflects_toggle(client):
    toggle = client.put("/api/rules/testing/toggle", json={"enabled": False})
    assert toggle.status_code == 200

    res = client.get("/api/rules/list")
    assert res.status_code == 200
    testing_entry = _get_rule_entry(res.json()["rules"], "testing.md")
    assert testing_entry["enabled"] is False


def test_load_role_rules_skips_disabled():
    rules = load_role_rules("testing", disabled_rules={"testing"})
    assert rules == ""


def test_load_role_rules_loads_when_not_disabled():
    expected = (_rules_dir() / "testing.md").read_text()
    rules = load_role_rules("testing", disabled_rules={"debugging"})
    assert rules == expected


def test_load_role_rules_loads_when_no_disabled_set():
    expected = (_rules_dir() / "testing.md").read_text()
    rules = load_role_rules("testing", disabled_rules=None)
    assert rules == expected


def test_load_learned_rules_skips_disabled():
    learned_files = _learned_rule_files()
    if not learned_files:
        pytest.skip("No learned rule files present.")

    disabled_stem = learned_files[0].stem
    combined = load_learned_rules(disabled_rules={disabled_stem})
    assert f"### {learned_files[0].name}" not in combined
    for learned in learned_files[1:]:
        assert f"### {learned.name}" in combined


def test_load_learned_rules_loads_all_when_no_disabled():
    learned_files = _learned_rule_files()
    if not learned_files:
        pytest.skip("No learned rule files present.")

    combined = load_learned_rules(disabled_rules=None)
    for learned in learned_files:
        assert f"### {learned.name}" in combined


def test_fundamental_rules_never_filtered():
    signature = inspect.signature(load_fundamental_rules)
    assert "disabled_rules" not in signature.parameters
    assert load_fundamental_rules().strip() != ""


def test_assemble_brain_prompt_respects_disabled():
    manifest = build_manifest(project_id="proj-1", project_name="Test")
    prompt = assemble_brain_prompt(
        manifest=manifest,
        user_message="Build feature",
        disabled_rules={"brain"},
    )
    assert "=== YOUR ROLE: CENTRAL BRAIN ===" not in prompt


def test_assemble_agent_prompt_respects_disabled():
    prompt = assemble_agent_prompt(
        role="testing",
        task_description="Write tests",
        disabled_rules={"testing"},
    )
    assert "=== YOUR ROLE: TESTING ===" not in prompt


def test_toggle_nonexistent_rule_id(client):
    res = client.put("/api/rules/nonexistent_xyz/toggle", json={"enabled": False})
    assert res.status_code == 200

    db = TestSession()
    row = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == "nonexistent_xyz").first()
    assert row is not None
    assert row.enabled_state == "disabled"
    db.close()


def test_disabled_set_empty():
    expected = (_rules_dir() / "testing.md").read_text()
    rules = load_role_rules("testing", disabled_rules=set())
    assert rules == expected


def test_rules_list_includes_learned_files(client):
    res = client.get("/api/rules/list")
    assert res.status_code == 200
    rules = res.json()["rules"]

    for learned in _learned_rule_files():
        entry = _get_rule_entry(rules, learned.name)
        assert entry["tier"] == "learned"
