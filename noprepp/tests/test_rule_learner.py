"""
Tests for Module L: Browse-Based Rule Learning.

Tests rule extraction from scan results, approval pipeline,
rule persistence, and deduplication.
"""

import os
import pytest
import tempfile
from pathlib import Path

from src.backend.modules.rule_learner import (
    extract_rules_from_scan,
    approve_rules,
    learning_report_to_dict,
    ProposedRule,
    RuleLearningReport,
    _extract_language_conventions,
    _extract_library_rules,
    _extract_pattern_rules,
    _extract_guardrails,
    _is_duplicate,
    _rule_filename,
)


# ── Fixtures ──

@pytest.fixture
def scan_report_with_results():
    """Simulated scan report with multiple Python repos."""
    return {
        "query_used": "multi-agent orchestration",
        "total_results_found": 5,
        "results": [
            {
                "repo_name": "agent-framework",
                "owner": "dev1",
                "description": "A Python framework for multi-agent systems",
                "url": "https://github.com/dev1/agent-framework",
                "stars": 2000,
                "language": "Python",
                "topics": ["multi-agent", "python", "rest-api", "docker"],
                "relevance_score": 0.8,
            },
            {
                "repo_name": "task-orchestrator",
                "owner": "dev2",
                "description": "Orchestrate tasks across multiple AI models",
                "url": "https://github.com/dev2/task-orchestrator",
                "stars": 500,
                "language": "Python",
                "topics": ["orchestration", "ai", "python", "rest-api"],
                "relevance_score": 0.7,
            },
            {
                "repo_name": "agent-router",
                "owner": "dev3",
                "description": "Route requests to different AI agents",
                "url": "https://github.com/dev3/agent-router",
                "stars": 300,
                "language": "Python",
                "topics": ["routing", "ai", "python"],
                "relevance_score": 0.6,
            },
            {
                "repo_name": "ml-pipeline",
                "owner": "dev4",
                "description": "Machine learning pipeline library",
                "url": "https://github.com/dev4/ml-pipeline",
                "stars": 1500,
                "language": "Python",
                "topics": ["machine-learning", "python"],
                "relevance_score": 0.4,
            },
            {
                "repo_name": "web-dashboard",
                "owner": "dev5",
                "description": "A React tool for monitoring",
                "url": "https://github.com/dev5/web-dashboard",
                "stars": 100,
                "language": "JavaScript",
                "topics": ["react", "dashboard"],
                "relevance_score": 0.3,
            },
        ],
        "libraries_found": [
            {
                "name": "agent-framework",
                "owner": "dev1",
                "description": "A Python framework for multi-agent systems",
                "url": "https://github.com/dev1/agent-framework",
                "stars": 2000,
                "language": "Python",
            },
            {
                "name": "ml-pipeline",
                "owner": "dev4",
                "description": "Machine learning pipeline library",
                "url": "https://github.com/dev4/ml-pipeline",
                "stars": 1500,
                "language": "Python",
            },
        ],
        "patterns_found": [
            "Most similar projects use Python",
            "Common topics: multi-agent, python, rest-api",
        ],
        "scan_status": "completed",
    }


@pytest.fixture
def empty_scan_report():
    return {
        "query_used": "obscure query",
        "total_results_found": 0,
        "results": [],
        "libraries_found": [],
        "patterns_found": [],
        "scan_status": "completed",
    }


# ── Rule Extraction ──

class TestExtractRulesFromScan:

    def test_extracts_rules(self, scan_report_with_results):
        report = extract_rules_from_scan(scan_report_with_results)
        assert report.learning_status == "completed"
        assert report.total_proposed > 0
        assert len(report.proposed_rules) == report.total_proposed

    def test_rules_sorted_by_confidence(self, scan_report_with_results):
        report = extract_rules_from_scan(scan_report_with_results)
        if len(report.proposed_rules) >= 2:
            for i in range(len(report.proposed_rules) - 1):
                assert (
                    report.proposed_rules[i].confidence
                    >= report.proposed_rules[i + 1].confidence
                )

    def test_rules_have_ids(self, scan_report_with_results):
        report = extract_rules_from_scan(scan_report_with_results)
        ids = [r.rule_id for r in report.proposed_rules]
        assert all(id.startswith("proposed_") for id in ids)
        # All IDs unique
        assert len(ids) == len(set(ids))

    def test_empty_scan(self, empty_scan_report):
        report = extract_rules_from_scan(empty_scan_report)
        assert report.learning_status == "completed"
        assert report.total_proposed == 0

    def test_with_project_description(self, scan_report_with_results):
        report = extract_rules_from_scan(
            scan_report_with_results,
            project_description="Build a REST API with authentication and database",
        )
        # Should extract guardrails for security (authentication keyword)
        categories = [r.category for r in report.proposed_rules]
        assert "guardrail" in categories

    def test_deduplication(self, scan_report_with_results):
        existing = ["learned_conv_use_python_as_primary_language.md"]
        report = extract_rules_from_scan(
            scan_report_with_results,
            existing_rules=existing,
        )
        # Should not propose a Python language rule (already exists)
        titles = [r.title.lower() for r in report.proposed_rules]
        assert not any("python" in t and "primary language" in t for t in titles)


# ── Language Conventions ──

class TestLanguageConventions:

    def test_dominant_language(self):
        results = [
            {"language": "Python"} for _ in range(4)
        ] + [{"language": "JavaScript"}]
        rules = _extract_language_conventions(results)
        assert len(rules) >= 1
        assert "Python" in rules[0].title

    def test_no_dominant_language(self):
        results = [
            {"language": "Python"},
            {"language": "JavaScript"},
            {"language": "Go"},
        ]
        rules = _extract_language_conventions(results)
        # No language has >= 50% dominance
        assert len(rules) == 0

    def test_empty_results(self):
        rules = _extract_language_conventions([])
        assert len(rules) == 0

    def test_no_languages(self):
        results = [{"language": ""}, {"language": ""}]
        rules = _extract_language_conventions(results)
        assert len(rules) == 0


# ── Library Rules ──

class TestLibraryRules:

    def test_creates_library_rules(self):
        libs = [
            {"name": "FastAPI", "language": "Python", "stars": 5000, "description": "Web framework", "owner": "tiangolo"},
        ]
        rules = _extract_library_rules(libs, "Build an API")
        assert len(rules) == 1
        assert "FastAPI" in rules[0].title
        assert rules[0].category == "library"

    def test_max_3_rules(self):
        libs = [
            {"name": f"lib-{i}", "language": "Python", "stars": 100, "description": "A library", "owner": "dev"}
            for i in range(5)
        ]
        rules = _extract_library_rules(libs, "test")
        assert len(rules) <= 3

    def test_empty_libraries(self):
        rules = _extract_library_rules([], "test")
        assert len(rules) == 0


# ── Pattern Rules ──

class TestPatternRules:

    def test_docker_pattern(self):
        results = [
            {"topics": ["docker", "ci-cd"], "language": "Python"} for _ in range(3)
        ]
        rules = _extract_pattern_rules([], results)
        titles = [r.title for r in rules]
        assert any("Container" in t or "CI/CD" in t for t in titles)

    def test_no_common_topics(self):
        results = [
            {"topics": ["topic-a"], "language": "Python"},
            {"topics": ["topic-b"], "language": "Python"},
        ]
        rules = _extract_pattern_rules([], results)
        # No topic appears 2+ times from architecture_topics
        assert len(rules) == 0

    def test_empty_results(self):
        rules = _extract_pattern_rules([], [])
        assert len(rules) == 0


# ── Guardrails ──

class TestGuardrails:

    def test_security_guardrail(self):
        rules = _extract_guardrails(
            [],
            "Build an API with authentication and login",
        )
        assert len(rules) >= 1
        assert any(r.category == "guardrail" for r in rules)
        assert any("security" in r.title.lower() for r in rules)

    def test_data_guardrail(self):
        rules = _extract_guardrails(
            [],
            "Database-backed application with persistent storage",
        )
        assert any("data" in r.title.lower() for r in rules)

    def test_no_guardrails(self):
        rules = _extract_guardrails([], "Simple calculator")
        assert len(rules) == 0


# ── Duplicate Detection ──

class TestDuplicateDetection:

    def test_detects_duplicate(self):
        rule = ProposedRule(
            rule_id="1",
            category="convention",
            title="Use Python as primary language",
            description="",
            source="",
        )
        existing = ["learned_conv_use_python_as_primary_language.md"]
        assert _is_duplicate(rule, existing) is True

    def test_no_duplicate(self):
        rule = ProposedRule(
            rule_id="1",
            category="convention",
            title="Use Python as primary language",
            description="",
            source="",
        )
        existing = ["fundamental.md", "brain.md"]
        assert _is_duplicate(rule, existing) is False


# ── Rule Filename ──

class TestRuleFilename:

    def test_convention(self):
        rule = ProposedRule(
            rule_id="1",
            category="convention",
            title="Use Python 3.11",
            description="",
            source="",
        )
        name = _rule_filename(rule)
        assert name.startswith("learned_conv_")
        assert name.endswith(".md")

    def test_guardrail(self):
        rule = ProposedRule(
            rule_id="1",
            category="guardrail",
            title="Security-sensitive project",
            description="",
            source="",
        )
        name = _rule_filename(rule)
        assert name.startswith("learned_guard_")

    def test_sanitizes_title(self):
        rule = ProposedRule(
            rule_id="1",
            category="pattern",
            title="Use REST API / Design Patterns!",
            description="",
            source="",
        )
        name = _rule_filename(rule)
        assert "/" not in name
        assert "!" not in name


# ── Rule Persistence ──

class TestRulePersistence:

    def test_approve_and_write(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rules = [
                ProposedRule(
                    rule_id="proposed_1",
                    category="convention",
                    title="Use Python",
                    description="Use Python for this project",
                    source="scan",
                    confidence=0.8,
                    rule_text="## Convention\n\nUse Python.\n",
                ),
                ProposedRule(
                    rule_id="proposed_2",
                    category="guardrail",
                    title="Security checks",
                    description="Add security checks",
                    source="scan",
                    confidence=0.7,
                    rule_text="## Guardrail\n\nSecurity.\n",
                ),
            ]

            result = approve_rules(rules, ["proposed_1"], tmpdir)
            assert result["approved_count"] == 1
            assert result["rejected_count"] == 1
            assert len(result["written_files"]) == 1

            # Verify file was written
            written = result["written_files"][0]
            filepath = Path(tmpdir) / written["filename"]
            assert filepath.exists()
            content = filepath.read_text()
            assert "Python" in content

    def test_approve_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rules = [
                ProposedRule(
                    rule_id="proposed_1",
                    category="convention",
                    title="Use Python",
                    description="",
                    source="",
                    rule_text="content",
                ),
            ]
            result = approve_rules(rules, [], tmpdir)
            assert result["approved_count"] == 0
            assert result["rejected_count"] == 1

    def test_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rules_dir = os.path.join(tmpdir, "new_rules")
            rules = [
                ProposedRule(
                    rule_id="proposed_1",
                    category="pattern",
                    title="Test Pattern",
                    description="",
                    source="",
                    rule_text="content",
                ),
            ]
            result = approve_rules(rules, ["proposed_1"], rules_dir)
            assert result["approved_count"] == 1
            assert Path(rules_dir).exists()


# ── Report Serialization ──

class TestReportSerialization:

    def test_to_dict(self, scan_report_with_results):
        report = extract_rules_from_scan(scan_report_with_results)
        d = learning_report_to_dict(report)
        assert d["learning_status"] == "completed"
        assert d["total_proposed"] == len(d["proposed_rules"])
        assert all("rule_id" in r for r in d["proposed_rules"])
        assert all("category" in r for r in d["proposed_rules"])
        assert all("confidence" in r for r in d["proposed_rules"])

    def test_empty_report(self, empty_scan_report):
        report = extract_rules_from_scan(empty_scan_report)
        d = learning_report_to_dict(report)
        assert d["total_proposed"] == 0
        assert d["proposed_rules"] == []
