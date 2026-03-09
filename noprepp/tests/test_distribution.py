"""
Tests for the GitHub distribution copy script.
"""

import tempfile
from datetime import datetime
from pathlib import Path

from scripts.create_distribution import (
    create_distribution_copy,
    ignore_runtime_artifacts,
    sanitize_hardcoded_paths,
    USER_HOME_MARKER,
)


def _build_source_tree(base_dir: Path) -> tuple[Path, Path]:
    source_root = base_dir / "source"
    engine_root = source_root / "noprepp"

    # Root files
    source_root.mkdir(parents=True, exist_ok=True)
    (source_root / "README.md").write_text("# Root README\n", encoding="utf-8")
    (source_root / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    (source_root / "AGENTS.md").write_text("internal", encoding="utf-8")
    (source_root / "CLAUDE.md").write_text("internal", encoding="utf-8")
    (source_root / "outputs").mkdir(parents=True, exist_ok=True)
    (source_root / "outputs" / "secret.md").write_text("do not copy", encoding="utf-8")
    (source_root / "docs").mkdir(parents=True, exist_ok=True)
    (source_root / "docs" / "Roadmap.md").write_text("internal", encoding="utf-8")
    (source_root / "docs" / "Work_Log.md").write_text("internal", encoding="utf-8")
    (source_root / "docs" / "Handoff_Notes.md").write_text("internal", encoding="utf-8")

    # Engine include files
    (engine_root / "src" / "backend").mkdir(parents=True, exist_ok=True)
    (engine_root / "tests").mkdir(parents=True, exist_ok=True)
    (engine_root / "rules").mkdir(parents=True, exist_ok=True)
    (engine_root / "data").mkdir(parents=True, exist_ok=True)
    (engine_root / "scripts").mkdir(parents=True, exist_ok=True)
    (engine_root / "src" / "backend" / "app.py").write_text("app = 'ok'\n", encoding="utf-8")
    (engine_root / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (engine_root / "rules" / "README.md").write_text("rules", encoding="utf-8")
    (engine_root / "data" / "agent_registry.json").write_text("[]\n", encoding="utf-8")
    (engine_root / "scripts" / "build_frontend.mjs").write_text("console.log('build')\n", encoding="utf-8")
    (engine_root / ".env.example").write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    (engine_root / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    (engine_root / "package.json").write_text('{"name":"noprepp"}\n', encoding="utf-8")

    # Engine excluded files
    (engine_root / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (engine_root / "package-lock.json").write_text("{}", encoding="utf-8")
    (engine_root / "noprepp.db").write_text("db", encoding="utf-8")
    (engine_root / "tmp.db-journal").write_text("journal", encoding="utf-8")
    (engine_root / "venv").mkdir(parents=True, exist_ok=True)
    (engine_root / "node_modules").mkdir(parents=True, exist_ok=True)
    (engine_root / "__pycache__").mkdir(parents=True, exist_ok=True)
    (engine_root / ".pytest_cache").mkdir(parents=True, exist_ok=True)
    (engine_root / "pytest-cache-files-abc").write_text("cache", encoding="utf-8")
    (engine_root / "src" / "frontend" / "static" / "app").mkdir(parents=True, exist_ok=True)
    (engine_root / "src" / "frontend" / "static" / "app" / "noprepp-app.bundle.js").write_text("bundle", encoding="utf-8")
    (engine_root / "src" / "frontend" / "static" / "app" / "noprepp-app.bundle.js.map").write_text("map", encoding="utf-8")

    return source_root, engine_root


def test_exclude_patterns_match():
    names = [
        ".env",
        "noprepp.db",
        "foo.db-journal",
        "__pycache__",
        "node_modules",
        "venv",
        ".pytest_cache",
        "pytest-cache-files-abc",
        "package-lock.json",
        "noprepp-app.bundle.js",
        "noprepp-app.bundle.js.map",
        "src",
    ]
    ignored = ignore_runtime_artifacts(".", names)
    assert ".env" in ignored
    assert "noprepp.db" in ignored
    assert "foo.db-journal" in ignored
    assert "__pycache__" in ignored
    assert "node_modules" in ignored
    assert "venv" in ignored
    assert ".pytest_cache" in ignored
    assert "pytest-cache-files-abc" in ignored
    assert "package-lock.json" in ignored
    assert "noprepp-app.bundle.js" in ignored
    assert "noprepp-app.bundle.js.map" in ignored
    assert "src" not in ignored


def test_include_correct_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        assert (target_root / "README.md").exists()
        assert (target_root / ".gitignore").exists()
        assert (target_root / "noprepp" / "src").exists()
        assert (target_root / "noprepp" / "tests").exists()
        assert (target_root / "noprepp" / "rules").exists()
        assert (target_root / "noprepp" / "data").exists()
        assert (target_root / "noprepp" / "scripts").exists()
        assert (target_root / "noprepp" / "requirements.txt").exists()
        assert (target_root / "noprepp" / "package.json").exists()


def test_no_internal_docs_in_target():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        assert not (target_root / "docs" / "Roadmap.md").exists()
        assert not (target_root / "docs" / "Work_Log.md").exists()
        assert not (target_root / "docs" / "Handoff_Notes.md").exists()
        assert not (target_root / "AGENTS.md").exists()
        assert not (target_root / "CLAUDE.md").exists()


def test_path_sanitizer_finds_hardcoded_paths():
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir)
        text_file = target / "sample.py"
        text_file.write_text(f'ROOT = "{USER_HOME_MARKER}example/Desktop/foo"\n', encoding="utf-8")
        replacements = sanitize_hardcoded_paths(target)
        assert len(replacements) == 1
        updated = text_file.read_text(encoding="utf-8")
        assert USER_HOME_MARKER not in updated
        assert "~/Desktop/foo" in updated


def test_path_sanitizer_handles_clean_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir)
        text_file = target / "clean.md"
        text_file.write_text("Nothing to sanitize.\n", encoding="utf-8")
        replacements = sanitize_hardcoded_paths(target)
        assert replacements == []
        assert text_file.read_text(encoding="utf-8") == "Nothing to sanitize.\n"


def test_env_example_at_target_root():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        assert (target_root / ".env.example").exists()
        assert not (target_root / "noprepp" / ".env.example").exists()


def test_license_file_created():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        license_text = (target_root / "LICENSE").read_text(encoding="utf-8")
        assert "MIT License" in license_text
        assert str(datetime.now().year) in license_text


def test_bundle_files_excluded():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        app_static = target_root / "noprepp" / "src" / "frontend" / "static" / "app"
        assert not (app_static / "noprepp-app.bundle.js").exists()
        assert not (app_static / "noprepp-app.bundle.js.map").exists()


def test_docs_directory_empty_with_gitkeep():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        docs_dir = target_root / "docs"
        assert docs_dir.exists()
        files = sorted(p.name for p in docs_dir.iterdir())
        assert files == [".gitkeep"]


def test_outputs_directory_excluded():
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        source_root, engine_root = _build_source_tree(base)
        target_root = base / "target"

        create_distribution_copy(
            source_root=source_root,
            engine_root=engine_root,
            target_root=target_root,
            force=True,
            initialize_git=False,
        )

        assert not (target_root / "outputs").exists()
