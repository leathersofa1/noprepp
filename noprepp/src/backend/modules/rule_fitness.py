"""
NOPREPP — Rule Fitness Tracking

Tracks which rules are loaded for tasks, stores task-outcome samples, and
periodically recomputes per-rule fitness scores with batched evaluation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..models import RuleFitnessSample, RuleFitnessStat

RULES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "rules"

EVALUATION_TASK_BATCH = 25
EVALUATION_MAX_AGE = timedelta(hours=24)
ROLLING_WINDOW_SIZE = 50

VERIFICATION_SCORES = {
    "pass": 1.00,
    "flag": 0.55,
    "fail": 0.00,
    "skipped": 0.70,
    "none": 0.70,
    None: 0.70,
}

FITNESS_WEIGHTS = {
    "tier1": {"trigger": 0.25, "recency": 0.20, "outcome": 0.55},
    "tier2": {"trigger": 0.25, "recency": 0.20, "outcome": 0.55},
    "learned": {"trigger": 0.15, "recency": 0.15, "outcome": 0.70},
}

TARGET_TRIGGER_COUNTS = {"tier1": 20, "tier2": 12, "learned": 8}
RECENCY_HALF_LIFE_DAYS = {"tier1": 30, "tier2": 21, "learned": 14}

_RULE_CACHE_LOCK = Lock()
_RULE_CACHE: dict = {"fingerprint": None, "catalog": None}


@dataclass(frozen=True)
class RuleUnit:
    rule_id: str
    source_file: str
    rule_kind: str
    tier: str
    text: str


@dataclass(frozen=True)
class RuleTriggerEvent:
    rule_ids: list[str]
    triggered_at: datetime


@dataclass(frozen=True)
class RecommendationResult:
    recommended_action: str
    reason_summary: str
    next_review_streak: int


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def normalize_weight_mode(weight_mode: Optional[str]) -> str:
    if isinstance(weight_mode, str) and weight_mode.strip():
        mode = weight_mode.strip().lower()
        if mode in {"budget", "balanced", "quality", "speed", "custom"}:
            return mode
    return "balanced"


def resolve_rule_fitness_mode(weight_mode: Optional[str], explicit_enabled: Optional[bool]) -> str:
    """
    Resolve rule-fitness runtime mode.

    Modes:
    - full: trigger + samples + correlation + evaluation
    - passive: trigger only
    """
    if explicit_enabled is True:
        return "full"
    if explicit_enabled is False:
        return "passive"
    return "full" if normalize_weight_mode(weight_mode) == "quality" else "passive"


def parse_fundamental_rule_units() -> list[RuleUnit]:
    """Return deterministic logical rule units for fundamental.md."""
    path = RULES_DIR / "fundamental.md"
    if not path.exists():
        return []

    content = path.read_text(encoding="utf-8")
    units: list[RuleUnit] = []

    numbered = re.findall(r"^\s*(\d+)\.\s+(.+?)\s*$", content, flags=re.MULTILINE)
    if numbered:
        for number, text in sorted(((int(n), t.strip()) for n, t in numbered), key=lambda x: x[0]):
            units.append(
                RuleUnit(
                    rule_id=f"fundamental:{number}",
                    source_file="fundamental.md",
                    rule_kind="authored",
                    tier="tier1",
                    text=text,
                )
            )
        return units

    fallback_lines = [
        line.strip() for line in content.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for idx, line in enumerate(fallback_lines, start=1):
        units.append(
            RuleUnit(
                rule_id=f"fundamental:{idx}",
                source_file="fundamental.md",
                rule_kind="authored",
                tier="tier1",
                text=line,
            )
        )
    return units


def _parse_authored_units(path: Path) -> list[RuleUnit]:
    source = path.name
    stem = path.stem
    content = path.read_text(encoding="utf-8")

    lines = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^\d+\.\s+", stripped) or stripped.startswith("- "):
            lines.append(re.sub(r"^\d+\.\s+|- ", "", stripped).strip())

    if not lines:
        lines = [content.strip()]

    units = []
    for idx, line in enumerate(lines, start=1):
        units.append(
            RuleUnit(
                rule_id=f"{stem}:{idx}",
                source_file=source,
                rule_kind="authored",
                tier="tier2",
                text=line,
            )
        )
    return units


def _load_rule_catalog() -> dict:
    with _RULE_CACHE_LOCK:
        md_files = sorted(RULES_DIR.glob("*.md"))
        fingerprint = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in md_files)
        if _RULE_CACHE["fingerprint"] == fingerprint and _RULE_CACHE["catalog"] is not None:
            return _RULE_CACHE["catalog"]

        fundamental = parse_fundamental_rule_units()
        by_role: dict[str, list[RuleUnit]] = {}
        learned: list[RuleUnit] = []
        by_id: dict[str, RuleUnit] = {unit.rule_id: unit for unit in fundamental}

        for file in md_files:
            if file.name == "fundamental.md":
                continue
            if file.name.startswith("learned_"):
                unit = RuleUnit(
                    rule_id=f"learned:{file.stem}",
                    source_file=file.name,
                    rule_kind="learned",
                    tier="learned",
                    text=file.read_text(encoding="utf-8").strip(),
                )
                learned.append(unit)
                by_id[unit.rule_id] = unit
                continue

            units = _parse_authored_units(file)
            by_role[file.stem] = units
            for unit in units:
                by_id[unit.rule_id] = unit

        catalog = {
            "fundamental": fundamental,
            "by_role": by_role,
            "learned": learned,
            "by_id": by_id,
        }
        _RULE_CACHE["fingerprint"] = fingerprint
        _RULE_CACHE["catalog"] = catalog
        return catalog


def get_loaded_rule_units_for_role(role: str) -> list[RuleUnit]:
    """Rules loaded into a task prompt for a role."""
    catalog = _load_rule_catalog()
    role_units = catalog["by_role"].get(role, [])
    combined = [*catalog["fundamental"], *role_units, *catalog["learned"]]
    seen = set()
    deduped = []
    for unit in combined:
        if unit.rule_id in seen:
            continue
        seen.add(unit.rule_id)
        deduped.append(unit)
    return deduped


def get_loaded_rule_ids_for_role(role: str) -> list[str]:
    return [unit.rule_id for unit in get_loaded_rule_units_for_role(role)]


def get_rule_unit(rule_id: str) -> Optional[RuleUnit]:
    catalog = _load_rule_catalog()
    return catalog["by_id"].get(rule_id)


def compute_trigger_score(rolling_trigger_count: int, tier: str) -> float:
    target = TARGET_TRIGGER_COUNTS.get(tier, TARGET_TRIGGER_COUNTS["tier2"])
    if target <= 0:
        return 1.0
    score = math.log1p(max(0, rolling_trigger_count)) / math.log1p(target)
    return round(_clamp(score), 6)


def compute_recency_score(days_since_last_trigger: Optional[float], tier: str) -> float:
    if days_since_last_trigger is None:
        return 0.0
    half_life = RECENCY_HALF_LIFE_DAYS.get(tier, RECENCY_HALF_LIFE_DAYS["tier2"])
    score = math.exp(-max(0.0, days_since_last_trigger) / half_life)
    return round(_clamp(score), 6)


def compute_task_outcome_score(
    confidence_score: Optional[float],
    verification_verdict: Optional[str],
    validator_verdict: Optional[str],
    task_status: str,
) -> float:
    if task_status != "completed":
        return 0.0

    conf = _clamp(float(confidence_score or 0.0))
    verdict_key = (verification_verdict or "none")
    if isinstance(verdict_key, str):
        verdict_key = verdict_key.strip().lower()
    verification = VERIFICATION_SCORES.get(verdict_key, VERIFICATION_SCORES["none"])
    score = _clamp(0.65 * conf + 0.35 * verification)

    validator_key = (validator_verdict or "").strip().lower() if isinstance(validator_verdict, str) else ""
    if validator_key in {"fail", "stuck"}:
        score = min(score, 0.25)
    return round(score, 6)


def compute_outcome_correlation_score(
    rule_mean_outcome: float,
    cohort_baseline_outcome: float,
    sample_count: int,
) -> float:
    lift = float(rule_mean_outcome) - float(cohort_baseline_outcome)
    raw_correlation = _clamp(0.5 + (lift / 0.30))
    shrink = min(1.0, max(0, sample_count) / 12.0)
    score = 0.5 + (raw_correlation - 0.5) * shrink
    return round(_clamp(score), 6)


def compute_fitness_score(
    tier: str,
    trigger_score: float,
    recency_score: float,
    outcome_correlation_score: float,
) -> float:
    weights = FITNESS_WEIGHTS.get(tier, FITNESS_WEIGHTS["tier2"])
    score = (
        weights["trigger"] * _clamp(trigger_score)
        + weights["recency"] * _clamp(recency_score)
        + weights["outcome"] * _clamp(outcome_correlation_score)
    )
    return round(_clamp(score), 6)


def resolve_recommended_action(
    tier: str,
    fitness_score: float,
    sample_count: int,
    previous_review_streak: int = 0,
) -> RecommendationResult:
    """
    Tier-aware recommendation policy.

    Always flags for review/watch only; does not auto-remove rules.
    """
    fitness = float(fitness_score)
    samples = int(sample_count)
    streak = int(previous_review_streak or 0)

    if tier == "tier1":
        if samples >= 15 and fitness < 0.40:
            next_streak = streak + 1
            action = "review" if next_streak >= 2 else "watch"
            return RecommendationResult(
                recommended_action=action,
                reason_summary=f"Tier 1 low fitness ({fitness:.3f}) with {samples} samples.",
                next_review_streak=next_streak,
            )
    elif tier == "tier2":
        if samples >= 10 and fitness < 0.35:
            next_streak = streak + 1
            action = "review" if next_streak >= 2 else "watch"
            return RecommendationResult(
                recommended_action=action,
                reason_summary=f"Tier 2 low fitness ({fitness:.3f}) with {samples} samples.",
                next_review_streak=next_streak,
            )
    elif tier == "learned":
        if samples >= 12 and fitness < 0.40:
            next_streak = streak + 1
            action = "review" if next_streak >= 2 else "watch"
            return RecommendationResult(
                recommended_action=action,
                reason_summary=f"Learned rule review threshold met ({fitness:.3f}, {samples} samples).",
                next_review_streak=next_streak,
            )
        if samples >= 8 and fitness < 0.50:
            return RecommendationResult(
                recommended_action="watch",
                reason_summary=f"Learned rule watch threshold met ({fitness:.3f}, {samples} samples).",
                next_review_streak=0,
            )

    if fitness >= 0.60:
        return RecommendationResult("healthy", f"Healthy fitness ({fitness:.3f}).", 0)
    if fitness >= 0.45:
        return RecommendationResult("watch", f"Watch band fitness ({fitness:.3f}).", 0)
    return RecommendationResult("watch", f"Below healthy threshold ({fitness:.3f}).", 0)


class RuleFitnessTracker:
    """Batched, async-safe rule-fitness tracker."""

    def __init__(self) -> None:
        self._pending_counts: dict[str, int] = {}
        self._pending_last: dict[str, datetime] = {}
        self._lock = Lock()

    def note_rules_loaded(self, event: RuleTriggerEvent) -> None:
        if not event.rule_ids:
            return
        triggered_at = _ensure_utc(event.triggered_at) or _utcnow()
        with self._lock:
            for rule_id in event.rule_ids:
                self._pending_counts[rule_id] = self._pending_counts.get(rule_id, 0) + 1
                previous = self._pending_last.get(rule_id)
                if previous is None or triggered_at > previous:
                    self._pending_last[rule_id] = triggered_at

    def flush_pending_triggers(self, db: Session) -> None:
        with self._lock:
            if not self._pending_counts:
                return
            counts = dict(self._pending_counts)
            last_seen = dict(self._pending_last)
            self._pending_counts.clear()
            self._pending_last.clear()

        for rule_id, count in counts.items():
            unit = get_rule_unit(rule_id)
            source_file = unit.source_file if unit else "unknown.md"
            rule_kind = unit.rule_kind if unit else "authored"
            tier = unit.tier if unit else "tier2"
            triggered_at = last_seen.get(rule_id, _utcnow())

            stat = db.query(RuleFitnessStat).filter(RuleFitnessStat.rule_id == rule_id).first()
            if not stat:
                stat = RuleFitnessStat(
                    rule_id=rule_id,
                    source_file=source_file,
                    rule_kind=rule_kind,
                    tier=tier,
                    enabled_state="enabled",
                    trigger_count_lifetime=0,
                    rolling_trigger_count=0,
                )
                db.add(stat)

            stat.trigger_count_lifetime = int(stat.trigger_count_lifetime or 0) + int(count)
            prior = _ensure_utc(stat.last_triggered_at)
            if prior is None or triggered_at > prior:
                stat.last_triggered_at = triggered_at

        db.flush()

    def record_task_sample(
        self,
        db: Session,
        task_id: str,
        project_id: str,
        task_type: str,
        role: str,
        weight_mode: Optional[str],
        confidence_score: Optional[float],
        verification_verdict: Optional[str],
        validator_verdict: Optional[str],
        task_status: str,
        loaded_rule_ids: list[str],
        completed_at: Optional[datetime] = None,
        tracking_mode: str = "full",
    ) -> Optional[RuleFitnessSample]:
        self.flush_pending_triggers(db)

        if tracking_mode != "full":
            return None

        ts = _ensure_utc(completed_at) or _utcnow()
        mode = normalize_weight_mode(weight_mode)
        unique_rule_ids = list(dict.fromkeys(loaded_rule_ids or []))

        outcome = compute_task_outcome_score(
            confidence_score=confidence_score,
            verification_verdict=verification_verdict,
            validator_verdict=validator_verdict,
            task_status=task_status,
        )

        sample = RuleFitnessSample(
            task_id=task_id,
            project_id=project_id,
            task_type=task_type,
            role=role,
            weight_mode=mode,
            completed_at=ts,
            confidence_score=float(confidence_score or 0.0),
            verification_verdict=(verification_verdict.lower() if isinstance(verification_verdict, str) else verification_verdict),
            task_outcome_score=outcome,
            loaded_rule_ids_json=unique_rule_ids,
        )
        db.add(sample)
        db.flush()

        self.maybe_recompute(db, now=ts)
        return sample

    def maybe_recompute(self, db: Session, now: Optional[datetime] = None) -> bool:
        current = _ensure_utc(now) or _utcnow()
        last_eval = _ensure_utc(
            db.query(func.max(RuleFitnessStat.last_evaluated_at)).scalar()
        )

        if last_eval is None:
            self.recompute_fitness(db, evaluated_at=current)
            return True

        count_since_eval = db.query(RuleFitnessSample).filter(
            RuleFitnessSample.completed_at > last_eval
        ).count()

        if count_since_eval >= EVALUATION_TASK_BATCH or (current - last_eval) >= EVALUATION_MAX_AGE:
            self.recompute_fitness(db, evaluated_at=current)
            return True
        return False

    def recompute_fitness(self, db: Session, evaluated_at: Optional[datetime] = None) -> None:
        now = _ensure_utc(evaluated_at) or _utcnow()
        samples = (
            db.query(RuleFitnessSample)
            .order_by(RuleFitnessSample.completed_at.desc(), RuleFitnessSample.id.desc())
            .limit(ROLLING_WINDOW_SIZE)
            .all()
        )

        if not samples:
            stats = db.query(RuleFitnessStat).all()
            for stat in stats:
                stat.rolling_trigger_count = 0
                stat.trigger_score = 0.0
                stat.recency_score = compute_recency_score(None, stat.tier)
                stat.outcome_correlation_score = 0.5
                stat.fitness_score = compute_fitness_score(stat.tier, stat.trigger_score, stat.recency_score, stat.outcome_correlation_score)
                stat.sample_count = 0
                stat.rule_mean_outcome = 0.0
                stat.cohort_baseline_outcome = 0.0
                stat.recommended_action = "healthy"
                stat.reason_summary = "No recent samples."
                stat.review_streak = 0
                stat.last_evaluated_at = now
            db.flush()
            return

        sample_outcomes = [float(s.task_outcome_score or 0.0) for s in samples]
        global_baseline = sum(sample_outcomes) / len(sample_outcomes) if sample_outcomes else 0.0

        cohorts_full: dict[tuple[str, str, str], list[float]] = {}
        cohorts_pair: dict[tuple[str, str], list[float]] = {}
        rolling_counts: dict[str, int] = {}

        for sample in samples:
            outcome = float(sample.task_outcome_score or 0.0)
            full_key = (sample.task_type, sample.role, sample.weight_mode)
            pair_key = (sample.task_type, sample.role)
            cohorts_full.setdefault(full_key, []).append(outcome)
            cohorts_pair.setdefault(pair_key, []).append(outcome)
            for rule_id in sample.loaded_rule_ids_json or []:
                rolling_counts[rule_id] = rolling_counts.get(rule_id, 0) + 1

        cohort_full_means = {k: (sum(v) / len(v)) for k, v in cohorts_full.items() if v}
        cohort_pair_means = {k: (sum(v) / len(v)) for k, v in cohorts_pair.items() if v}

        existing_stats = {s.rule_id: s for s in db.query(RuleFitnessStat).all()}

        # Ensure all window rules have stats rows.
        for rule_id in rolling_counts:
            if rule_id in existing_stats:
                continue
            unit = get_rule_unit(rule_id)
            stat = RuleFitnessStat(
                rule_id=rule_id,
                source_file=unit.source_file if unit else "unknown.md",
                rule_kind=unit.rule_kind if unit else "authored",
                tier=unit.tier if unit else "tier2",
                enabled_state="enabled",
                trigger_count_lifetime=0,
                rolling_trigger_count=0,
            )
            db.add(stat)
            existing_stats[rule_id] = stat

        for stat in existing_stats.values():
            loaded = [s for s in samples if stat.rule_id in (s.loaded_rule_ids_json or [])]
            sample_count = len(loaded)

            rule_mean = (
                sum(float(s.task_outcome_score or 0.0) for s in loaded) / sample_count
                if sample_count > 0 else 0.0
            )

            baselines = []
            for sample in loaded:
                full_key = (sample.task_type, sample.role, sample.weight_mode)
                pair_key = (sample.task_type, sample.role)
                baseline = cohort_full_means.get(full_key)
                if baseline is None:
                    baseline = cohort_pair_means.get(pair_key, global_baseline)
                baselines.append(baseline)
            cohort_baseline = (sum(baselines) / len(baselines)) if baselines else global_baseline

            correlation = (
                compute_outcome_correlation_score(rule_mean, cohort_baseline, sample_count)
                if sample_count > 0 else 0.5
            )

            rolling_count = int(rolling_counts.get(stat.rule_id, 0))
            trigger_score = compute_trigger_score(rolling_count, stat.tier)

            last_triggered = _ensure_utc(stat.last_triggered_at)
            days_since = None
            if last_triggered is not None:
                days_since = max(0.0, (now - last_triggered).total_seconds() / 86400.0)
            recency_score = compute_recency_score(days_since, stat.tier)

            fitness = compute_fitness_score(
                tier=stat.tier,
                trigger_score=trigger_score,
                recency_score=recency_score,
                outcome_correlation_score=correlation,
            )

            recommendation = resolve_recommended_action(
                tier=stat.tier,
                fitness_score=fitness,
                sample_count=sample_count,
                previous_review_streak=int(stat.review_streak or 0),
            )

            stat.rolling_trigger_count = rolling_count
            stat.sample_count = sample_count
            stat.rule_mean_outcome = round(rule_mean, 6)
            stat.cohort_baseline_outcome = round(cohort_baseline, 6)
            stat.outcome_correlation_score = correlation
            stat.trigger_score = trigger_score
            stat.recency_score = recency_score
            stat.fitness_score = fitness
            stat.recommended_action = recommendation.recommended_action
            stat.reason_summary = recommendation.reason_summary
            stat.review_streak = recommendation.next_review_streak
            stat.last_evaluated_at = now

        db.flush()


_TRACKER = RuleFitnessTracker()


def get_rule_fitness_tracker() -> RuleFitnessTracker:
    return _TRACKER
