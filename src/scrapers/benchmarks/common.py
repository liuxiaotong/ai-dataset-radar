"""Shared utilities for P1 pure-static frontier benchmark collectors.

Provides:
  - Anonymized cumulative SOTA frontier & saturation timing metrics (50%->80%, 50%->85%,
    recent 3-month slope) with zero model or organization names in external outputs.
  - Saturation quadrant classification (<40% low saturation, 40%-80% climbing, >=80% near/saturated).
  - Canonical model release date lookup (joining Every Eval Ever's models.parquet dimension table).
  - Local ``*_last_ok.json`` cache read/write helpers for graceful single-source degradation.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import aiohttp

from halflife_sanitizer import find_forbidden_company_mentions
from utils.logging_config import get_logger

logger = get_logger("benchmarks.common")

DEFAULT_BENCHMARK_UA = "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/)"
LARGE_DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=60, connect=10, sock_read=45)
_ISO_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")
_COMPACT_DATE_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")


def today_iso(snapshot_date: Optional[str] = None) -> str:
    if snapshot_date:
        return str(snapshot_date)[:10]
    return datetime.now(timezone.utc).date().isoformat()


def parse_iso_date(raw: Any) -> Optional[str]:
    """Extract a validated ``YYYY-MM-DD`` string from ISO timestamps, strings, or compact dates."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    txt = str(raw).strip()
    if not txt:
        return None
    m = _ISO_DATE_RE.search(txt)
    if m:
        cand = m.group(1)
        try:
            date.fromisoformat(cand)
            return cand
        except ValueError:
            return None
    m2 = _COMPACT_DATE_RE.search(txt)
    if m2:
        cand = f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
        try:
            date.fromisoformat(cand)
            return cand
        except ValueError:
            return None
    return None


def classify_saturation_quadrant(peak_sota: Optional[float]) -> str:
    """Classify a 0-100 percentage SOTA score into one of 3 canonical saturation quadrants."""
    if peak_sota is None:
        return "unknown"
    val = float(peak_sota)
    if val < 40.0:
        return "low_saturation"
    if val < 80.0:
        return "climbing"
    return "near_saturated"


def sanitize_benchmark_label(label: str, fallback: str = "Frontier Benchmark") -> str:
    """Ensure a benchmark display label contains zero forbidden vendor/non-commercial tokens."""
    cleaned = str(label or "").strip()
    if not cleaned:
        return fallback
    if find_forbidden_company_mentions(cleaned, include_hosts=True, include_noncommercial=True):
        return fallback
    return cleaned


def normalize_model_key(raw: str) -> str:
    """Normalize a model identifier into a lowercase alphanumeric token for release-date joins."""
    text = str(raw or "").strip().lower()
    if not text:
        return ""
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    return _SLUG_STRIP_RE.sub("-", text).strip("-")


def lookup_model_release_date(
    model_name: str,
    release_dates: Optional[Mapping[str, str]],
) -> Optional[str]:
    """Look up a model's ``YYYY-MM-DD`` release date from the global dimension map."""
    if not model_name or not release_dates:
        return None
    raw = str(model_name).strip()
    if raw in release_dates:
        return release_dates[raw]
    low = raw.lower()
    if low in release_dates:
        return release_dates[low]
    norm = normalize_model_key(raw)
    if norm and norm in release_dates:
        return release_dates[norm]
    # Try stripping common effort/thinking suffixes (e.g., "-max-effort", "-high", "-thinking")
    if norm:
        for suffix in (
            "-max-effort",
            "-xhigh-effort",
            "-high-effort",
            "-medium-effort",
            "-low-effort",
            "-thinking",
            "-xhigh",
            "-high",
            "-medium",
            "-low",
            "-max",
            "-preview",
        ):
            if norm.endswith(suffix):
                trimmed = norm[: -len(suffix)].rstrip("-")
                if trimmed in release_dates:
                    return release_dates[trimmed]
    return None


def compute_frontier_trajectory(
    points: Sequence[tuple[Optional[str], float]],
    *,
    snapshot_date: Optional[str] = None,
    window_days: int = 91,
    is_percentage: bool = True,
) -> dict[str, Any]:
    """Compute anonymized cumulative SOTA frontier, saturation durations, and 3-month slope.

    Never stores model names, organizations, or vendor identifiers.
    """
    as_of_str = today_iso(snapshot_date)
    as_of_d = date.fromisoformat(as_of_str)

    valid_dated: list[tuple[date, float]] = []
    all_scores: list[float] = []
    for raw_d, raw_s in points:
        try:
            score = float(raw_s)
        except (TypeError, ValueError):
            continue
        all_scores.append(score)
        ds = parse_iso_date(raw_d)
        if not ds:
            continue
        try:
            valid_dated.append((date.fromisoformat(ds), score))
        except ValueError:
            continue

    if not all_scores:
        return {
            "n_total_points": 0,
            "n_dated_points": 0,
            "earliest_date": None,
            "latest_date": None,
            "peak_sota": None,
            "peak_date": None,
            "cross_40_date": None,
            "cross_50_date": None,
            "cross_80_date": None,
            "cross_85_date": None,
            "days_50_to_80": None,
            "months_50_to_80": None,
            "days_50_to_85": None,
            "months_50_to_85": None,
            "sota_3m_cutoff": (as_of_d - timedelta(days=window_days)).isoformat(),
            "sota_3m_ago": None,
            "slope_3m": None,
            "frontier_points": [],
        }

    if not valid_dated:
        peak_val = round(max(all_scores), 2)
        return {
            "n_total_points": len(all_scores),
            "n_dated_points": 0,
            "earliest_date": None,
            "latest_date": None,
            "peak_sota": peak_val,
            "peak_date": None,
            "cross_40_date": None,
            "cross_50_date": None,
            "cross_80_date": None,
            "cross_85_date": None,
            "days_50_to_80": None,
            "months_50_to_80": None,
            "days_50_to_85": None,
            "months_50_to_85": None,
            "sota_3m_cutoff": (as_of_d - timedelta(days=window_days)).isoformat(),
            "sota_3m_ago": None,
            "slope_3m": None,
            "frontier_points": [],
        }

    # Deduplicate same-date entries by keeping the best score on each date first so
    # within-day ordering does not create artificial intermediate steps.
    daily_max: dict[date, float] = {}
    for d, s in valid_dated:
        prev = daily_max.get(d)
        if prev is None or s > prev:
            daily_max[d] = s

    sorted_days = sorted(daily_max.items(), key=lambda x: x[0])
    frontier: list[tuple[date, float]] = []
    best = -1e12
    for d, s in sorted_days:
        if s > best:
            best = s
            frontier.append((d, best))

    def _first_cross(threshold: float) -> Optional[date]:
        if not is_percentage:
            return None
        for d, s in frontier:
            if s >= threshold:
                return d
        return None

    c40 = _first_cross(40.0)
    c50 = _first_cross(50.0)
    c80 = _first_cross(80.0)
    c85 = _first_cross(85.0)

    d_50_80 = (c80 - c50).days if (c50 is not None and c80 is not None) else None
    m_50_80 = round(d_50_80 / 30.44, 1) if d_50_80 is not None else None
    d_50_85 = (c85 - c50).days if (c50 is not None and c85 is not None) else None
    m_50_85 = round(d_50_85 / 30.44, 1) if d_50_85 is not None else None

    # 3-month slope relative to snapshot_date (e.g. 2026-12-19 -> 2026-09-19)
    cutoff_d = as_of_d - timedelta(days=window_days)
    sota_at_cutoff: Optional[float] = None
    for d, s in frontier:
        if d <= cutoff_d:
            sota_at_cutoff = s
        else:
            break

    peak_d, peak_s = frontier[-1]
    slope_3m = round(peak_s - sota_at_cutoff, 2) if sota_at_cutoff is not None else None

    return {
        "n_total_points": len(all_scores),
        "n_dated_points": len(valid_dated),
        "earliest_date": sorted_days[0][0].isoformat(),
        "latest_date": sorted_days[-1][0].isoformat(),
        "peak_sota": round(peak_s, 2),
        "peak_date": peak_d.isoformat(),
        "cross_40_date": c40.isoformat() if c40 else None,
        "cross_50_date": c50.isoformat() if c50 else None,
        "cross_80_date": c80.isoformat() if c80 else None,
        "cross_85_date": c85.isoformat() if c85 else None,
        "days_50_to_80": d_50_80,
        "months_50_to_80": m_50_80,
        "days_50_to_85": d_50_85,
        "months_50_to_85": m_50_85,
        "sota_3m_cutoff": cutoff_d.isoformat(),
        "sota_3m_ago": round(sota_at_cutoff, 2) if sota_at_cutoff is not None else None,
        "slope_3m": slope_3m,
        "frontier_points": [[d.isoformat(), round(s, 2)] for d, s in frontier],
    }


def load_json_cache(
    cache_path: Path,
    *,
    required_key: str,
    reason: str,
    snapshot_date: str,
) -> Optional[dict[str, Any]]:
    """Load a cached ``*_last_ok.json`` payload and annotate it as degraded fallback."""
    if not cache_path.is_file():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get(required_key):
            cached["status"] = "degraded_fallback"
            cached["is_stale_fallback"] = True
            cached["degrade_reason"] = reason
            cached["snapshot_date"] = snapshot_date
            return cached
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read cache %s: %s", cache_path, exc)
    return None


def save_json_cache(cache_path: Path, payload: Mapping[str, Any]) -> None:
    """Persist a successful collector payload to ``data/cache/*_last_ok.json``."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Failed to write cache %s: %s", cache_path, exc)
