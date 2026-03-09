"""
NOPREPP — Module K: Internet Scanner

Searches GitHub API for similar projects based on project descriptions.
Surfaces existing solutions, relevant libraries, and patterns that
the brain can incorporate into task planning.

Session 17: Internet scanner + browse-based rule learning + task
decomposition transparency.

Phase 2 design: Uses GitHub Search API (no auth required for basic
search, rate-limited to 10 req/min unauthenticated). When GitHub
token is available, rate limit increases to 30 req/min.
"""

import os
import re
import time
import json
import logging
from typing import Optional
from dataclasses import dataclass, field
from urllib.parse import quote_plus

logger = logging.getLogger(__name__)


# ── Data Classes ──

@dataclass
class ScanResult:
    """A single project/repository found by the scanner."""
    repo_name: str
    owner: str
    description: str
    url: str
    stars: int = 0
    language: str = ""
    topics: list[str] = field(default_factory=list)
    last_updated: str = ""
    relevance_score: float = 0.0
    relevance_reason: str = ""


@dataclass
class ScanReport:
    """Full scan report for a project description."""
    query_used: str
    total_results_found: int = 0
    results: list[ScanResult] = field(default_factory=list)
    libraries_found: list[dict] = field(default_factory=list)
    patterns_found: list[str] = field(default_factory=list)
    scan_status: str = "pending"  # pending | completed | error | rate_limited
    error_message: str = ""
    scan_duration_ms: int = 0


# ── Query Builder ──

def build_search_queries(
    project_description: str,
    project_name: str = "",
    task_types: Optional[list[str]] = None,
    max_queries: int = 3,
) -> list[str]:
    """
    Build GitHub search queries from a project description.

    Extracts key concepts and generates multiple focused queries
    for better coverage.

    Args:
        project_description: User's project description
        project_name: Optional project name for additional context
        task_types: Optional list of task types to focus on
        max_queries: Maximum number of queries to generate

    Returns:
        List of search query strings
    """
    # Extract key terms from description
    terms = _extract_key_terms(project_description)

    if not terms:
        # Fallback: use raw description words
        words = project_description.split()
        terms = [w.lower() for w in words if len(w) > 3][:5]

    queries = []

    # Query 1: Most relevant terms combined
    if len(terms) >= 2:
        primary = " ".join(terms[:4])
        queries.append(primary)

    # Query 2: Project name + key terms (if name provided)
    if project_name and project_name.lower() not in ("new project", "untitled"):
        name_query = f"{project_name} {' '.join(terms[:2])}"
        if name_query not in queries:
            queries.append(name_query)

    # Query 3: Task-type-specific query
    if task_types:
        type_terms = {
            "code_generation": "framework library",
            "debugging": "debugging tools",
            "testing": "testing framework",
            "documentation": "documentation generator",
            "design": "architecture design pattern",
            "review": "code review linter",
        }
        for tt in task_types[:1]:
            type_suffix = type_terms.get(tt, tt.replace("_", " "))
            type_query = f"{' '.join(terms[:2])} {type_suffix}"
            if type_query not in queries:
                queries.append(type_query)

    # Ensure at least one query
    if not queries:
        queries.append(project_description[:100])

    return queries[:max_queries]


def _extract_key_terms(text: str) -> list[str]:
    """
    Extract key technical terms from a project description.

    Filters out common stop words and short words.
    Returns terms ordered by likely relevance.
    """
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "must", "shall",
        "can", "need", "dare", "ought", "used", "to", "of", "in",
        "for", "on", "with", "at", "by", "from", "as", "into",
        "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same",
        "so", "than", "too", "very", "just", "don", "now", "and",
        "but", "or", "if", "while", "this", "that", "these", "those",
        "i", "me", "my", "we", "our", "you", "your", "it", "its",
        "they", "them", "their", "what", "which", "who", "whom",
        "want", "make", "create", "build", "help", "use", "get",
        "like", "also", "about", "app", "project", "system",
    }

    # Clean text
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-_]", " ", text)
    words = text.split()

    # Filter
    terms = []
    seen = set()
    for word in words:
        clean = word.strip("-_")
        if (
            clean
            and clean not in stop_words
            and len(clean) > 2
            and clean not in seen
        ):
            terms.append(clean)
            seen.add(clean)

    return terms


# ── GitHub Search (Offline-Compatible) ──

def search_github(
    query: str,
    language: Optional[str] = None,
    min_stars: int = 5,
    max_results: int = 10,
    github_token: Optional[str] = None,
) -> list[dict]:
    """
    Search GitHub repositories via the GitHub Search API.

    This function makes real HTTP requests to GitHub. In Phase 2,
    we run this offline-safe: if requests fail, we return empty
    results instead of crashing.

    Args:
        query: Search query string
        language: Optional language filter
        min_stars: Minimum star count
        max_results: Max results to return
        github_token: Optional GitHub PAT for higher rate limits

    Returns:
        List of repository dicts from GitHub API
    """
    try:
        import httpx
    except ImportError:
        logger.warning("httpx not installed — GitHub search unavailable")
        return []

    # Build GitHub Search API URL
    search_query = f"{query} stars:>={min_stars}"
    if language:
        search_query += f" language:{language}"

    url = "https://api.github.com/search/repositories"
    params = {
        "q": search_query,
        "sort": "stars",
        "order": "desc",
        "per_page": min(max_results, 30),
    }

    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "NOPREPP-Scanner/0.9",
    }

    # Use token if available (env var or param)
    token = github_token or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, params=params, headers=headers)

        if response.status_code == 403:
            logger.warning("GitHub API rate limit hit")
            return []

        if response.status_code != 200:
            logger.warning(f"GitHub API returned {response.status_code}")
            return []

        data = response.json()
        return data.get("items", [])[:max_results]

    except Exception as e:
        logger.warning(f"GitHub search failed: {e}")
        return []


# ── Scan Orchestrator ──

def scan_for_similar_projects(
    project_description: str,
    project_name: str = "",
    task_types: Optional[list[str]] = None,
    language: Optional[str] = None,
    min_stars: int = 5,
    max_results_per_query: int = 10,
    max_total_results: int = 15,
    github_token: Optional[str] = None,
) -> ScanReport:
    """
    Scan GitHub for projects similar to the user's description.

    Orchestrates query building, searching, deduplication, and
    relevance scoring.

    Args:
        project_description: What the user wants to build
        project_name: Optional project name
        task_types: Task types in the plan (for focused queries)
        language: Preferred programming language
        min_stars: Minimum star count for results
        max_results_per_query: Max results per search query
        max_total_results: Max unique results to return
        github_token: Optional GitHub PAT

    Returns:
        ScanReport with ranked similar projects
    """
    start_time = time.time()

    queries = build_search_queries(
        project_description,
        project_name=project_name,
        task_types=task_types,
    )

    if not queries:
        return ScanReport(
            query_used="",
            scan_status="error",
            error_message="Could not generate search queries from description.",
        )

    all_results = []
    seen_repos = set()

    for query in queries:
        raw_results = search_github(
            query=query,
            language=language,
            min_stars=min_stars,
            max_results=max_results_per_query,
            github_token=github_token,
        )

        for repo in raw_results:
            repo_id = repo.get("full_name", "")
            if repo_id and repo_id not in seen_repos:
                seen_repos.add(repo_id)
                result = _parse_github_result(repo, project_description)
                all_results.append(result)

    # Sort by relevance
    all_results.sort(key=lambda r: r.relevance_score, reverse=True)
    all_results = all_results[:max_total_results]

    # Extract libraries and patterns
    libraries = _extract_libraries(all_results)
    patterns = _extract_patterns(all_results, project_description)

    duration_ms = int((time.time() - start_time) * 1000)

    status = "completed" if all_results else "completed"
    if not all_results and not queries:
        status = "error"

    return ScanReport(
        query_used=queries[0] if queries else "",
        total_results_found=len(all_results),
        results=all_results,
        libraries_found=libraries,
        patterns_found=patterns,
        scan_status=status,
        scan_duration_ms=duration_ms,
    )


# ── Offline Scan (No Network) ──

def scan_offline(
    project_description: str,
    project_name: str = "",
    task_types: Optional[list[str]] = None,
) -> ScanReport:
    """
    Generate scan suggestions without network access.

    Uses heuristics to suggest common tools and patterns
    based on keywords in the project description.

    Useful for testing and when GitHub is unreachable.
    """
    terms = _extract_key_terms(project_description)
    queries = build_search_queries(project_description, project_name, task_types)

    suggestions = []
    patterns = []

    # Keyword-based suggestions
    keyword_map = {
        "api": {
            "libraries": [
                {"name": "FastAPI", "language": "Python", "category": "web framework"},
                {"name": "Express", "language": "JavaScript", "category": "web framework"},
            ],
            "patterns": ["REST API design", "OpenAPI specification"],
        },
        "database": {
            "libraries": [
                {"name": "SQLAlchemy", "language": "Python", "category": "ORM"},
                {"name": "Prisma", "language": "TypeScript", "category": "ORM"},
            ],
            "patterns": ["Schema migration", "Connection pooling"],
        },
        "frontend": {
            "libraries": [
                {"name": "React", "language": "JavaScript", "category": "UI framework"},
                {"name": "Vue", "language": "JavaScript", "category": "UI framework"},
            ],
            "patterns": ["Component architecture", "State management"],
        },
        "machine-learning": {
            "libraries": [
                {"name": "scikit-learn", "language": "Python", "category": "ML"},
                {"name": "PyTorch", "language": "Python", "category": "deep learning"},
            ],
            "patterns": ["Train/test split", "Model evaluation pipeline"],
        },
        "authentication": {
            "libraries": [
                {"name": "Passport.js", "language": "JavaScript", "category": "auth"},
                {"name": "python-jose", "language": "Python", "category": "JWT"},
            ],
            "patterns": ["JWT token flow", "OAuth2 integration"],
        },
        "testing": {
            "libraries": [
                {"name": "pytest", "language": "Python", "category": "testing"},
                {"name": "Jest", "language": "JavaScript", "category": "testing"},
            ],
            "patterns": ["TDD workflow", "Fixture patterns"],
        },
        "orchestration": {
            "libraries": [
                {"name": "CrewAI", "language": "Python", "category": "agent framework"},
                {"name": "LangGraph", "language": "Python", "category": "agent framework"},
            ],
            "patterns": ["Multi-agent coordination", "Task dependency DAG"],
        },
    }

    matched_libs = []
    for term in terms:
        for keyword, data in keyword_map.items():
            if term in keyword or keyword in term:
                matched_libs.extend(data["libraries"])
                patterns.extend(data["patterns"])

    # Deduplicate
    seen_libs = set()
    unique_libs = []
    for lib in matched_libs:
        if lib["name"] not in seen_libs:
            seen_libs.add(lib["name"])
            unique_libs.append(lib)

    seen_patterns = set()
    unique_patterns = []
    for p in patterns:
        if p not in seen_patterns:
            seen_patterns.add(p)
            unique_patterns.append(p)

    return ScanReport(
        query_used=queries[0] if queries else project_description[:50],
        total_results_found=0,
        results=[],
        libraries_found=unique_libs,
        patterns_found=unique_patterns,
        scan_status="completed",
        scan_duration_ms=0,
    )


# ── Result Parsing & Scoring ──

def _parse_github_result(repo: dict, description: str) -> ScanResult:
    """Parse a GitHub API repo result into a ScanResult."""
    repo_desc = repo.get("description", "") or ""
    topics = repo.get("topics", []) or []

    relevance = _compute_relevance(repo_desc, topics, description)

    return ScanResult(
        repo_name=repo.get("name", ""),
        owner=repo.get("owner", {}).get("login", ""),
        description=repo_desc[:200],
        url=repo.get("html_url", ""),
        stars=repo.get("stargazers_count", 0),
        language=repo.get("language", "") or "",
        topics=topics,
        last_updated=repo.get("updated_at", ""),
        relevance_score=relevance,
        relevance_reason=_relevance_reason(relevance),
    )


def _compute_relevance(
    repo_desc: str,
    topics: list[str],
    user_desc: str,
) -> float:
    """
    Compute relevance score (0.0-1.0) between a repo and user description.

    Simple term-overlap scoring. Phase 3 could use embeddings.
    """
    user_terms = set(_extract_key_terms(user_desc))
    if not user_terms:
        return 0.0

    # Check description overlap
    repo_terms = set(_extract_key_terms(repo_desc))
    topic_terms = {t.lower().replace("-", " ") for t in topics}

    all_repo_terms = repo_terms | topic_terms

    overlap = user_terms & all_repo_terms
    if not overlap:
        return 0.0

    # Score = overlap ratio, weighted by matched term count
    score = len(overlap) / max(len(user_terms), 1)

    # Boost for topic matches (topics are curated)
    topic_overlap = user_terms & topic_terms
    if topic_overlap:
        score = min(score + 0.1 * len(topic_overlap), 1.0)

    return round(min(score, 1.0), 3)


def _relevance_reason(score: float) -> str:
    """Generate human-readable relevance description."""
    if score >= 0.7:
        return "Highly relevant — strong keyword overlap"
    elif score >= 0.4:
        return "Moderately relevant — some shared concepts"
    elif score > 0:
        return "Loosely related — few matching terms"
    return "Low relevance"


def _extract_libraries(results: list[ScanResult]) -> list[dict]:
    """Extract likely libraries/tools from scan results."""
    libraries = []
    seen = set()

    for r in results:
        # Look for repos that seem like libraries (lower star threshold,
        # description mentions "library", "framework", "tool", "sdk")
        desc_lower = r.description.lower()
        is_library = any(
            w in desc_lower
            for w in ("library", "framework", "tool", "sdk", "package", "module")
        )

        if is_library and r.repo_name not in seen:
            seen.add(r.repo_name)
            libraries.append({
                "name": r.repo_name,
                "owner": r.owner,
                "description": r.description[:100],
                "url": r.url,
                "stars": r.stars,
                "language": r.language,
            })

    return libraries[:5]


def _extract_patterns(results: list[ScanResult], description: str) -> list[str]:
    """Extract common patterns from scan results."""
    patterns = []

    if not results:
        return patterns

    # Language distribution
    languages = {}
    for r in results:
        if r.language:
            languages[r.language] = languages.get(r.language, 0) + 1

    if languages:
        top_lang = max(languages, key=languages.get)
        patterns.append(f"Most similar projects use {top_lang}")

    # Topic frequency
    topic_counts = {}
    for r in results:
        for t in r.topics:
            topic_counts[t] = topic_counts.get(t, 0) + 1

    common_topics = sorted(
        topic_counts.items(), key=lambda x: x[1], reverse=True
    )[:3]
    if common_topics:
        topic_str = ", ".join(t[0] for t in common_topics)
        patterns.append(f"Common topics: {topic_str}")

    # Star range
    stars = [r.stars for r in results if r.stars > 0]
    if stars:
        patterns.append(
            f"Similar projects have {min(stars)}-{max(stars)} stars"
        )

    return patterns


# ── Serialization ──

def scan_report_to_dict(report: ScanReport) -> dict:
    """Convert ScanReport to JSON-serializable dict."""
    return {
        "query_used": report.query_used,
        "total_results_found": report.total_results_found,
        "results": [
            {
                "repo_name": r.repo_name,
                "owner": r.owner,
                "description": r.description,
                "url": r.url,
                "stars": r.stars,
                "language": r.language,
                "topics": r.topics,
                "last_updated": r.last_updated,
                "relevance_score": r.relevance_score,
                "relevance_reason": r.relevance_reason,
            }
            for r in report.results
        ],
        "libraries_found": report.libraries_found,
        "patterns_found": report.patterns_found,
        "scan_status": report.scan_status,
        "error_message": report.error_message,
        "scan_duration_ms": report.scan_duration_ms,
    }
