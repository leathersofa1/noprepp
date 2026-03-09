"""
Tests for project artifact export endpoint.
"""

import io
import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.backend.app import app
from src.backend.database import Base, get_db
from src.backend.models import Task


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


client = TestClient(app)


def _create_user_and_project(name: str = "Export Demo Project") -> tuple[str, str]:
    user_res = client.post("/api/users", json={"skill_level": "beginner"})
    user_id = user_res.json()["user_id"]
    project_res = client.post("/api/projects", json={"name": name, "user_id": user_id})
    project_id = project_res.json()["project_id"]
    return user_id, project_id


def _insert_task(
    project_id: str,
    description: str,
    output: str | None = None,
    status: str = "completed",
) -> None:
    db = TestSession()
    db.add(
        Task(
            project_id=project_id,
            description=description,
            task_type="code_generation",
            assigned_agent="claude-haiku-4.5",
            status=status,
            confidence_score=0.86,
            validation_verdict="pass",
            attempts=1,
            provider_used="anthropic",
            model_used="claude-haiku-4.5-20250514",
            input_tokens=120,
            output_tokens=240,
            actual_cost=0.0042,
            latency_ms=850,
            output=output,
            completed_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    db.close()


def _zip_entries(response_content: bytes) -> tuple[str, list[str], dict[str, bytes]]:
    import zipfile

    with zipfile.ZipFile(io.BytesIO(response_content), "r") as archive:
        names = archive.namelist()
        root = names[0].split("/")[0]
        payloads = {name: archive.read(name) for name in names if not name.endswith("/")}
    return root, names, payloads


def test_export_returns_zip():
    _, project_id = _create_user_and_project()
    res = client.get(f"/api/projects/{project_id}/export")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/zip")


def test_export_zip_structure():
    _, project_id = _create_user_and_project()
    _insert_task(project_id, "First task", output="hello world")

    res = client.get(f"/api/projects/{project_id}/export")
    root, names, _ = _zip_entries(res.content)

    assert f"{root}/README.md" in names
    assert f"{root}/summary.json" in names
    assert f"{root}/tasks/" in names
    assert f"{root}/outputs/" in names


def test_export_readme_contains_project_info():
    _, project_id = _create_user_and_project(name="Project Phoenix")
    res = client.get(f"/api/projects/{project_id}/export")
    root, _, payloads = _zip_entries(res.content)
    readme = payloads[f"{root}/README.md"].decode("utf-8")
    assert "Project Phoenix" in readme


def test_export_summary_json_valid():
    _, project_id = _create_user_and_project()
    _insert_task(project_id, "Generate API spec", output="spec")

    res = client.get(f"/api/projects/{project_id}/export")
    root, _, payloads = _zip_entries(res.content)
    summary = json.loads(payloads[f"{root}/summary.json"].decode("utf-8"))

    assert summary["project_id"] == project_id
    assert summary["project_name"] == "Export Demo Project"
    assert isinstance(summary["tasks"], list)


def test_export_task_files_match_count():
    _, project_id = _create_user_and_project()
    _insert_task(project_id, "Task one", output="1")
    _insert_task(project_id, "Task two", output="2")
    _insert_task(project_id, "Task three", output=None)

    res = client.get(f"/api/projects/{project_id}/export")
    root, names, _ = _zip_entries(res.content)
    task_files = [name for name in names if name.startswith(f"{root}/tasks/") and name.endswith(".md")]
    assert len(task_files) == 3


def test_export_output_files_only_for_nonempty():
    _, project_id = _create_user_and_project()
    _insert_task(project_id, "Has output", output="output text")
    _insert_task(project_id, "Empty output", output="")
    _insert_task(project_id, "Whitespace output", output="   ")
    _insert_task(project_id, "None output", output=None)

    res = client.get(f"/api/projects/{project_id}/export")
    root, names, _ = _zip_entries(res.content)
    output_files = [name for name in names if name.startswith(f"{root}/outputs/") and name.endswith(".txt")]
    assert len(output_files) == 1


def test_export_project_not_found():
    res = client.get("/api/projects/not-real/export")
    assert res.status_code == 404


def test_export_empty_project():
    _, project_id = _create_user_and_project(name="Empty Export")

    res = client.get(f"/api/projects/{project_id}/export")
    root, names, payloads = _zip_entries(res.content)

    assert f"{root}/README.md" in names
    assert f"{root}/summary.json" in names
    summary = json.loads(payloads[f"{root}/summary.json"].decode("utf-8"))
    assert summary["total_tasks"] == 0
    assert summary["tasks"] == []
