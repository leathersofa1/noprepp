"""
Create a clean GitHub distribution copy of NOPREPP.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional


TEXT_EXTENSIONS = {".py", ".js", ".jsx", ".json", ".md", ".css", ".html", ".mjs", ".txt"}
USER_HOME_MARKER = "/" + "Users/"
USER_PATH_RE = re.compile(
    rf"{re.escape(USER_HOME_MARKER)}[A-Za-z][A-Za-z0-9._-]*(?:/[^\s\"'`)]*)?"
)
VERSION_RE = re.compile(r'version\s*=\s*"([^"]+)"')


def ignore_runtime_artifacts(_: str, names: list[str]) -> set[str]:
    """Ignore runtime and generated artifacts during engine copy."""
    ignored: set[str] = set()
    literal_ignores = {
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "package-lock.json",
        ".DS_Store",
        ".env",
        ".env.example",
    }
    for name in names:
        if name in literal_ignores:
            ignored.add(name)
            continue
        if name.startswith("pytest-cache-files-"):
            ignored.add(name)
            continue
        if name.endswith(".db") or name.endswith(".db-journal"):
            ignored.add(name)
            continue
        if name.endswith(".bundle.js") or name.endswith(".bundle.js.map"):
            ignored.add(name)
            continue
    return ignored


def create_license_text(year: int) -> str:
    return f"""MIT License

Copyright (c) {year} NOPREPP Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _is_path_comment_line(line: str) -> bool:
    stripped = line.lstrip()
    comment_prefixes = ("#", "//", "/*", "*", "--")
    if not any(stripped.startswith(prefix) for prefix in comment_prefixes):
        return False
    lowered = stripped.lower()
    return "path" in lowered and ("config" in lowered or "configuration" in lowered or "example" in lowered)


def sanitize_hardcoded_paths(
    target_root: Path,
    print_fn: Callable[[str], None] = print,
) -> list[dict]:
    """
    Replace hardcoded absolute user-home paths with ~/... in text files.
    Returns a list of replacements made.
    """
    replacements: list[dict] = []
    for file_path in target_root.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        lines = content.splitlines(keepends=True)
        changed = False

        for line_index, line in enumerate(lines, start=1):
            if USER_HOME_MARKER not in line or _is_path_comment_line(line):
                continue

            def _replace(match: re.Match[str]) -> str:
                original = match.group(0)
                replacement = re.sub(
                    rf"^{re.escape(USER_HOME_MARKER)}[A-Za-z][A-Za-z0-9._-]*",
                    "~",
                    original,
                )
                if replacement != original:
                    replacements.append(
                        {
                            "file": str(file_path),
                            "line": line_index,
                            "original": original,
                            "replacement": replacement,
                        }
                    )
                return replacement

            new_line = USER_PATH_RE.sub(_replace, line)
            if new_line != line:
                lines[line_index - 1] = new_line
                changed = True

        if changed:
            file_path.write_text("".join(lines), encoding="utf-8")

    for item in replacements:
        print_fn(
            "Sanitized path: "
            f"{item['file']}:{item['line']} | {item['original']} -> {item['replacement']}"
        )
    return replacements


def _read_version(engine_root: Path) -> str:
    app_path = engine_root / "src" / "backend" / "app.py"
    if not app_path.exists():
        return "0.9.x"
    content = app_path.read_text(encoding="utf-8")
    match = VERSION_RE.search(content)
    return match.group(1) if match else "0.9.x"


def _count_files_and_size(target_root: Path) -> tuple[int, int]:
    total_files = 0
    total_bytes = 0
    for file_path in target_root.rglob("*"):
        if not file_path.is_file():
            continue
        total_files += 1
        total_bytes += file_path.stat().st_size
    return total_files, total_bytes


def _human_bytes(total_bytes: int) -> str:
    size = float(total_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    unit_index = 0
    while size >= 1024 and unit_index < len(units) - 1:
        size /= 1024
        unit_index += 1
    return f"{size:.2f} {units[unit_index]}"


def _initialize_git_repo(target_root: Path, version: str) -> None:
    subprocess.run(["git", "init"], cwd=target_root, check=True)
    subprocess.run(["git", "config", "user.name", "NOPREPP Contributors"], cwd=target_root, check=True)
    subprocess.run(["git", "config", "user.email", "contributors@noprepp.local"], cwd=target_root, check=True)
    subprocess.run(["git", "add", "."], cwd=target_root, check=True)
    subprocess.run(
        ["git", "commit", "-m", f"Initial commit — NOPREPP v{version}"],
        cwd=target_root,
        check=True,
    )


def create_distribution_copy(
    source_root: Path,
    engine_root: Path,
    target_root: Path,
    force: bool = False,
    initialize_git: bool = True,
    prompt_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> dict:
    """
    Create a fresh distribution copy at target_root.
    """
    source_root = source_root.resolve()
    engine_root = engine_root.resolve()
    target_root = target_root.expanduser().resolve()

    if target_root.exists():
        if not force:
            answer = prompt_fn(f"Target exists at {target_root}. Overwrite? [y/N]: ").strip().lower()
            if answer not in {"y", "yes"}:
                raise RuntimeError("Aborted by user.")
        shutil.rmtree(target_root)

    target_root.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source_root / "README.md", target_root / "README.md")
    shutil.copy2(source_root / ".gitignore", target_root / ".gitignore")
    shutil.copy2(engine_root / ".env.example", target_root / ".env.example")

    docs_dir = target_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".gitkeep").write_text("", encoding="utf-8")

    (target_root / "LICENSE").write_text(
        create_license_text(datetime.now().year),
        encoding="utf-8",
    )

    shutil.copytree(
        engine_root,
        target_root / "noprepp",
        ignore=ignore_runtime_artifacts,
    )

    sanitized_paths = sanitize_hardcoded_paths(target_root, print_fn=print_fn)
    version = _read_version(engine_root)
    if initialize_git:
        _initialize_git_repo(target_root, version)

    total_files, total_size = _count_files_and_size(target_root)
    summary = {
        "target": str(target_root),
        "total_files": total_files,
        "total_size_bytes": total_size,
        "total_size_human": _human_bytes(total_size),
        "paths_sanitized": len(sanitized_paths),
        "version": version,
    }

    print_fn(
        "Distribution copy complete: "
        f"files={summary['total_files']}, size={summary['total_size_human']}, "
        f"paths_sanitized={summary['paths_sanitized']}, target={summary['target']}"
    )
    return summary


def _resolve_roots() -> tuple[Path, Path]:
    script_path = Path(__file__).resolve()
    engine_root = script_path.parent.parent
    source_root = script_path.parent.parent.parent
    return source_root, engine_root


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create clean NOPREPP GitHub distribution copy.")
    parser.add_argument(
        "--target",
        default=str(Path("~/Desktop/products/github/noprepp").expanduser()),
        help="Target directory for the distribution copy.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite target without confirmation.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    source_root, engine_root = _resolve_roots()
    create_distribution_copy(
        source_root=source_root,
        engine_root=engine_root,
        target_root=Path(args.target),
        force=args.force,
        initialize_git=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
