"""
NOPREPP — Module L: Browse-Based Rule Learning

Extracts patterns, conventions, and guardrails from similar projects
found by the internet scanner. Proposes new rules for user approval.
Approved rules persist to the rules/ directory.

Session 17: Internet scanner + browse-based rule learning + task
decomposition transparency.

Pipeline:
1. Internet scanner finds similar projects (ScanReport)
2. Rule learner analyzes scan results for extractable patterns
3. Proposes rules categorized by type (convention, guardrail, pattern)
4. User approves/rejects each proposed rule
5. Approved rules are written to rules/ directory

Note: In Phase 2, rule extraction is heuristic-based (keyword + topic
analysis from repo metadata). In Phase 3, it could use LLM analysis
of actual repo contents.
"""

import os
import json
import time
import logging
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


# ── Data Classes ──

@dataclass
class ProposedRule:
    """A rule proposed by the learner for user approval."""
    rule_id: str
    category: str  # convention | guardrail | pattern | library | architecture
    title: str
    description: str
    source: str  # Where this rule was derived from
    confidence: float = 0.0  # 0.0-1.0 how confident we are this is useful
    tags: list[str] = field(default_factory=list)
    approval_status: str = "pending"  # pending | approved | rejected
    rule_text: str = ""  # The actual rule content to persist


@dataclass
class RuleLearningReport:
    """Full report from a rule learning session."""
    scan_query: str
    proposed_rules: list[ProposedRule] = field(default_factory=list)
    total_proposed: int = 0
    source_repos_analyzed: int = 0
    learning_status: str = "pending"  # pending | completed | error
    learning_duration_ms: int = 0


# ── Rule Extraction ──

def extract_rules_from_scan(
    scan_report: dict,
    project_description: str = "",
    existing_rules: Optional[list[str]] = None,
) -> RuleLearningReport:
    """
    Analyze scan results and extract proposed rules.

    Args:
        scan_report: Dict from scan_report_to_dict() (internet scanner)
        project_description: The user's project description
        existing_rules: List of existing rule file names to avoid duplicates

    Returns:
        RuleLearningReport with proposed rules
    """
    start_time = time.time()
    existing_rules = existing_rules or []

    proposed = []
    rule_counter = 0

    results = scan_report.get("results", [])
    libraries = scan_report.get("libraries_found", [])
    patterns = scan_report.get("patterns_found", [])

    # 1. Extract language convention rules
    language_rules = _extract_language_conventions(results)
    for rule in language_rules:
        rule_counter += 1
        rule.rule_id = f"proposed_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # 2. Extract library recommendation rules
    lib_rules = _extract_library_rules(libraries, project_description)
    for rule in lib_rules:
        rule_counter += 1
        rule.rule_id = f"proposed_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # 3. Extract pattern-based rules
    pattern_rules = _extract_pattern_rules(patterns, results)
    for rule in pattern_rules:
        rule_counter += 1
        rule.rule_id = f"proposed_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # 4. Extract topic-based guardrails
    guardrail_rules = _extract_guardrails(results, project_description)
    for rule in guardrail_rules:
        rule_counter += 1
        rule.rule_id = f"proposed_{rule_counter}"
        if not _is_duplicate(rule, existing_rules):
            proposed.append(rule)

    # Sort by confidence
    proposed.sort(key=lambda r: r.confidence, reverse=True)

    duration_ms = int((time.time() - start_time) * 1000)

    return RuleLearningReport(
        scan_query=scan_report.get("query_used", ""),
        proposed_rules=proposed,
        total_proposed=len(proposed),
        source_repos_analyzed=len(results),
        learning_status="completed",
        learning_duration_ms=duration_ms,
    )


def _extract_language_conventions(results: list[dict]) -> list[ProposedRule]:
    """Extract language convention rules from scan results."""
    rules = []

    # Count languages
    lang_counts = {}
    for r in results:
        lang = r.get("language", "")
        if lang:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    if not lang_counts:
        return rules

    # Dominant language rule
    top_lang = max(lang_counts, key=lang_counts.get)
    count = lang_counts[top_lang]
    total = len(results)

    if count >= total * 0.5 and total >= 3:
        confidence = min(count / total, 0.9)
        rules.append(ProposedRule(
            rule_id="",
            category="convention",
            title=f"Use {top_lang} as primary language",
            description=(
                f"{count}/{total} similar projects use {top_lang}. "
                "This suggests it's the most common choice for this type of project."
            ),
            source=f"Language analysis of {total} similar GitHub projects",
            confidence=confidence,
            tags=["language", top_lang.lower()],
            rule_text=(
                f"## Language Convention\n\n"
                f"Primary language: **{top_lang}**\n\n"
                f"Based on analysis of similar projects, {top_lang} is the "
                f"most commonly used language for this type of project "
                f"({count}/{total} repos).\n"
            ),
        ))

    return rules


def _extract_library_rules(
    libraries: list[dict],
    description: str,
) -> list[ProposedRule]:
    """Extract library recommendation rules."""
    rules = []

    for lib in libraries[:3]:  # Top 3 libraries
        name = lib.get("name", "")
        lang = lib.get("language", "")
        stars = lib.get("stars", 0)
        desc = lib.get("description", "")

        if not name:
            continue

        confidence = min(0.3 + (stars / 10000), 0.85)

        rules.append(ProposedRule(
            rule_id="",
            category="library",
            title=f"Consider using {name}",
            description=(
                f"{name} ({lang}) — {desc}. "
                f"Found in similar projects ({stars} stars)."
            ),
            source=f"GitHub scan: {lib.get('owner', '')}/{name}",
            confidence=confidence,
            tags=["library", lang.lower() if lang else "unknown"],
            rule_text=(
                f"## Library Recommendation: {name}\n\n"
                f"**Language:** {lang}\n"
                f"**Description:** {desc}\n"
                f"**Stars:** {stars}\n\n"
                f"Consider using {name} for this project based on "
                f"its popularity in similar projects.\n"
            ),
        ))

    return rules


def _extract_pattern_rules(
    patterns: list[str],
    results: list[dict],
) -> list[ProposedRule]:
    """Extract architecture/design pattern rules."""
    rules = []

    # Topic-derived patterns
    topic_patterns = {}
    for r in results:
        for topic in r.get("topics", []):
            topic_patterns[topic] = topic_patterns.get(topic, 0) + 1

    # Filter to common topics (appear in 2+ repos)
    common = {t: c for t, c in topic_patterns.items() if c >= 2}

    # Map topics to architectural patterns
    architecture_topics = {
        "rest-api": ("REST API Architecture", "Use RESTful API design patterns with proper HTTP methods, status codes, and resource naming."),
        "graphql": ("GraphQL API", "Consider GraphQL for flexible data querying and reduced over-fetching."),
        "microservices": ("Microservice Architecture", "Structure as independent, loosely coupled services with clear API boundaries."),
        "docker": ("Containerization", "Use Docker containers for consistent development and deployment environments."),
        "ci-cd": ("CI/CD Pipeline", "Set up continuous integration and deployment pipelines for automated testing and releases."),
        "typescript": ("Type Safety", "Use TypeScript or type annotations for better code quality and maintainability."),
        "testing": ("Test Coverage", "Maintain comprehensive test coverage — similar projects prioritize testing."),
    }

    for topic, count in common.items():
        normalized = topic.lower().replace(" ", "-")
        if normalized in architecture_topics:
            title, desc = architecture_topics[normalized]
            confidence = min(0.4 + (count / len(results)), 0.8)
            rules.append(ProposedRule(
                rule_id="",
                category="pattern",
                title=title,
                description=f"{desc} ({count}/{len(results)} similar projects use this pattern.)",
                source=f"Topic analysis of {len(results)} GitHub projects",
                confidence=confidence,
                tags=["architecture", normalized],
                rule_text=(
                    f"## Architecture Pattern: {title}\n\n"
                    f"{desc}\n\n"
                    f"**Evidence:** {count}/{len(results)} similar projects "
                    f"use this pattern.\n"
                ),
            ))

    return rules


def _extract_guardrails(
    results: list[dict],
    description: str,
) -> list[ProposedRule]:
    """Extract guardrail rules based on project characteristics."""
    rules = []
    desc_lower = description.lower()

    # Security guardrails for sensitive projects
    security_keywords = {"auth", "login", "payment", "credential", "secret", "encrypt"}
    if any(kw in desc_lower for kw in security_keywords):
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title="Security-sensitive project",
            description=(
                "This project involves security-sensitive features. "
                "All code should undergo security review, secrets must "
                "never be committed, and authentication should follow "
                "industry standards (OWASP)."
            ),
            source="Keyword analysis of project description",
            confidence=0.85,
            tags=["security", "guardrail"],
            rule_text=(
                "## Guardrail: Security-Sensitive Project\n\n"
                "- Never commit secrets, API keys, or credentials to version control\n"
                "- Use environment variables for all sensitive configuration\n"
                "- Follow OWASP guidelines for authentication and authorization\n"
                "- All security-related code requires review before merge\n"
                "- Enable dependency vulnerability scanning\n"
            ),
        ))

    # Data handling guardrails
    data_keywords = {"database", "data", "storage", "persist", "migration"}
    if any(kw in desc_lower for kw in data_keywords):
        rules.append(ProposedRule(
            rule_id="",
            category="guardrail",
            title="Data handling practices",
            description=(
                "This project involves data storage. Use migrations for "
                "schema changes, validate all inputs, and maintain backups."
            ),
            source="Keyword analysis of project description",
            confidence=0.7,
            tags=["data", "guardrail"],
            rule_text=(
                "## Guardrail: Data Handling\n\n"
                "- Use schema migrations for all database changes\n"
                "- Validate all user inputs before processing\n"
                "- Implement proper error handling for data operations\n"
                "- Plan for data backup and recovery\n"
            ),
        ))

    return rules


def _is_duplicate(rule: ProposedRule, existing_rules: list[str]) -> bool:
    """Check if a proposed rule duplicates an existing one."""
    title_normalized = rule.title.lower().replace(" ", "_").replace("-", "_")
    for existing in existing_rules:
        existing_normalized = existing.lower().replace(" ", "_").replace("-", "_").replace(".md", "")
        if title_normalized in existing_normalized or existing_normalized in title_normalized:
            return True
    return False


# ── Rule Persistence ──

def approve_rules(
    rules: list[ProposedRule],
    approved_ids: list[str],
    rules_dir: str,
) -> dict:
    """
    Persist approved rules to the rules directory.

    Args:
        rules: Full list of proposed rules
        approved_ids: IDs of rules the user approved
        rules_dir: Path to the rules/ directory

    Returns:
        dict with counts of approved, rejected, written files
    """
    rules_path = Path(rules_dir)
    if not rules_path.exists():
        rules_path.mkdir(parents=True, exist_ok=True)

    written = []
    rejected = []

    for rule in rules:
        if rule.rule_id in approved_ids:
            rule.approval_status = "approved"
            filename = _rule_filename(rule)
            filepath = rules_path / filename

            try:
                filepath.write_text(rule.rule_text, encoding="utf-8")
                written.append({
                    "rule_id": rule.rule_id,
                    "title": rule.title,
                    "filename": filename,
                })
            except OSError as e:
                logger.error(f"Failed to write rule {rule.rule_id}: {e}")
        else:
            rule.approval_status = "rejected"
            rejected.append(rule.rule_id)

    return {
        "approved_count": len(written),
        "rejected_count": len(rejected),
        "written_files": written,
        "rejected_ids": rejected,
    }


def _rule_filename(rule: ProposedRule) -> str:
    """Generate a filename for a rule."""
    # Sanitize title for filename
    safe = rule.title.lower()
    safe = safe.replace(" ", "_").replace("-", "_")
    safe = "".join(c for c in safe if c.isalnum() or c == "_")
    safe = safe[:50]  # Truncate

    category_prefix = {
        "convention": "conv",
        "guardrail": "guard",
        "pattern": "pat",
        "library": "lib",
        "architecture": "arch",
    }
    prefix = category_prefix.get(rule.category, "rule")

    return f"learned_{prefix}_{safe}.md"


# ── Serialization ──

def learning_report_to_dict(report: RuleLearningReport) -> dict:
    """Convert RuleLearningReport to JSON-serializable dict."""
    return {
        "scan_query": report.scan_query,
        "proposed_rules": [
            {
                "rule_id": r.rule_id,
                "category": r.category,
                "title": r.title,
                "description": r.description,
                "source": r.source,
                "confidence": r.confidence,
                "tags": r.tags,
                "approval_status": r.approval_status,
                "rule_text": r.rule_text,
            }
            for r in report.proposed_rules
        ],
        "total_proposed": report.total_proposed,
        "source_repos_analyzed": report.source_repos_analyzed,
        "learning_status": report.learning_status,
        "learning_duration_ms": report.learning_duration_ms,
    }
