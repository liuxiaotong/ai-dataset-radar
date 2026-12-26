#!/usr/bin/env python3
"""Standalone lightweight Half-Life Observatory refresh pipeline (zero Playwright, zero LLM).

Collects all 14 public live observatory feeds (12 benchmark feeds + 20 public ATS
boards + 1 public expert marketplace sitemap), builds ``halflife_snapshot.json``,
runs 4 deterministic validation & anomaly-circuit-breaker gates, and optionally
opens a pure-data PR against ``liuxiaotong/knowlyr-website`` updating ONLY
``insights/.halflife_snapshot.json``.

4 Validation Gates:
  1. Schema + Sanitization / License / Internal-copy hard block
  2. Core source coverage hard block: Epoch AI & Every Eval Ever MUST be ``ok``;
     at least 10 / 12 benchmark sources MUST be ``ok``
  3. Anomaly jump circuit breaker (soft -> adds ``needs-human`` label, still opens PR):
     - 2025-2026 cohort median_months_50_to_70 change > +/-30%
     - Benchmark count (total_pct_benchmarks or total_parsed_curves) change > +/-25%
     - ATS data/eval roles drop > 50% or jump > 100%
     - Expert marketplace active projects drop > 50% or jump > 100%
  4. Substantive diff gate:
     - If no substantive change vs. website ``main`` AND < 7 days since baseline -> skip PR
     - If >= 7 days since baseline -> open heartbeat refresh PR even when numbers unchanged
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from db import RadarDatabase
from halflife_sanitizer import assert_payload_external_clean
from halflife_snapshot import SCHEMA_VERSION, build_halflife_snapshot
from scrapers.benchmarks import (
    ARCPrizeScraper,
    CyberGymScraper,
    EveryEvalEverScraper,
    GenerationalAnchorsScraper,
    KernelBenchScraper,
    LiveBenchScraper,
    LMArenaScraper,
    MedHELMScraper,
    METRHorizonsScraper,
    OpenCompassVLMScraper,
    OSWorldV2Scraper,
    TauBenchScraper,
    TerminalBenchScraper,
)
from scrapers.epoch_benchmarks import EpochBenchmarksScraper
from scrapers.swebench import SWEBenchScraper
from trackers.ats_jobs_tracker import ATSJobsTracker
from trackers.expert_marketplace_tracker import ExpertMarketplaceTracker
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("refresh_observatory")

CORE_BENCHMARK_SOURCE_KEYS: tuple[str, ...] = (
    "epoch_ai",
    "swebench",
    "every_eval_ever",
    "arc_prize",
    "livebench_v2",
    "tau_bench",
    "lmarena",
    "terminal_bench",
    "osworld_v2",
    "kernelbench",
    "cybergym",
    "generational_anchors",
)
P2_BENCHMARK_SOURCE_KEYS: tuple[str, ...] = (
    "opencompass_vlm",
    "medhelm",
    "metr_time_horizons",
)
BENCHMARK_SOURCE_KEYS: tuple[str, ...] = CORE_BENCHMARK_SOURCE_KEYS + P2_BENCHMARK_SOURCE_KEYS
CORE_REQUIRED_SOURCES: tuple[str, ...] = ("epoch_ai", "every_eval_ever")
DEFAULT_MIN_BENCHMARK_OK = 10
DEFAULT_MIN_BENCHMARK_OK_P2 = 12
DEFAULT_HEARTBEAT_DAYS = 7

# Thresholds for Gate 3 anomaly jump circuit breaker
MEDIAN_MONTHS_MAX_REL_DELTA = 0.30
BENCHMARK_COUNT_MAX_REL_DELTA = 0.25
DEMAND_MAX_DROP_RATIO = 0.50
DEMAND_MAX_JUMP_RATIO = 1.00

REQUIRED_SNAPSHOT_TOP_KEYS: tuple[str, ...] = (
    "schema_version",
    "saturation_threshold_pct",
    "generated_at",
    "snapshot_date",
    "scope_note",
    "benchmark_saturation",
    "p1_benchmarks",
    "p3_benchmarks",
    "slope_sota_quadrant",
    "generational_swimlanes",
    "environment_rotation",
    "generational_compression",
    "saturation_quadrants",
    "demand_highlights",
    "demand_signals_public",
    "transmission_lanes",
)

# Fields that advance purely with wall-clock time rather than upstream data changes
_VOLATILE_DIFF_KEYS = frozenset(
    {
        "generated_at",
        "snapshot_date",
        "last_success_date",
        "as_of",
        "fetched_at",
        "fallback_attempt_date",
        "oldest_source_date",
        "stalled_days",
        "sota_3m_cutoff",
    }
)

AUTO_DATA_REFRESH_LABEL = "auto-data-refresh"
NEEDS_HUMAN_LABEL = "needs-human"
WEBSITE_SNAPSHOT_RELPATH = "insights/.halflife_snapshot.json"
BEIJING_OFFSET = timedelta(hours=8)


def _today_beijing_iso() -> str:
    return (datetime.now(timezone.utc) + BEIJING_OFFSET).date().isoformat()


def _parse_iso_date(raw: Any) -> Optional[date]:
    if not raw:
        return None
    s = str(raw).strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _extract_benchmark_statuses(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract normalized status records for all benchmark feeds (12 legacy or 15 with P2)."""
    out: dict[str, dict[str, Any]] = {}
    sh_sources = ((snapshot.get("source_health") or {}).get("sources") or {}) if isinstance(
        snapshot.get("source_health"), Mapping
    ) else {}

    bench = snapshot.get("benchmark_saturation") if isinstance(snapshot.get("benchmark_saturation"), Mapping) else {}
    swe = bench.get("swebench_summary") if isinstance(bench.get("swebench_summary"), Mapping) else {}
    p1_sources = ((snapshot.get("p1_benchmarks") or {}).get("sources") or {}) if isinstance(
        snapshot.get("p1_benchmarks"), Mapping
    ) else {}
    p2_sources = ((snapshot.get("p2_benchmarks") or {}).get("sources") or {}) if isinstance(
        snapshot.get("p2_benchmarks"), Mapping
    ) else {}
    p3_sources = ((snapshot.get("p3_benchmarks") or {}).get("sources") or {}) if isinstance(
        snapshot.get("p3_benchmarks"), Mapping
    ) else {}

    lookup: dict[str, Any] = {
        "epoch_ai": bench,
        "swebench": swe,
        "every_eval_ever": p1_sources.get("every_eval_ever"),
        "arc_prize": p1_sources.get("arc_prize"),
        "livebench_v2": p1_sources.get("livebench_v2"),
        "tau_bench": p1_sources.get("tau_bench"),
        "lmarena": p1_sources.get("lmarena"),
        "terminal_bench": p3_sources.get("terminal_bench"),
        "osworld_v2": p3_sources.get("osworld_v2"),
        "kernelbench": p3_sources.get("kernelbench"),
        "cybergym": p3_sources.get("cybergym"),
        "generational_anchors": p3_sources.get("generational_anchors"),
        "opencompass_vlm": p2_sources.get("opencompass_vlm"),
        "medhelm": p2_sources.get("medhelm"),
        "metr_time_horizons": p2_sources.get("metr_time_horizons"),
    }

    has_p2 = any(
        (k in sh_sources and isinstance(sh_sources.get(k), Mapping))
        or isinstance(p2_sources.get(k), Mapping)
        for k in P2_BENCHMARK_SOURCE_KEYS
    )
    active_keys = BENCHMARK_SOURCE_KEYS if has_p2 else CORE_BENCHMARK_SOURCE_KEYS

    for key in active_keys:
        src = sh_sources.get(key) if isinstance(sh_sources.get(key), Mapping) else lookup.get(key)
        if not isinstance(src, Mapping):
            out[key] = {
                "status": "unavailable",
                "is_stale_fallback": False,
                "last_success_date": None,
                "degrade_reason": "missing_source_block",
            }
            continue
        status = str(src.get("status") or "unavailable")
        is_stale = bool(src.get("is_stale_fallback", False)) or status == "degraded_fallback"
        out[key] = {
            "status": status,
            "is_stale_fallback": is_stale,
            "last_success_date": src.get("last_success_date") or src.get("as_of") or src.get("snapshot_date"),
            "degrade_reason": str(src.get("degrade_reason") or ""),
        }
    return out


# ---------------------------------------------------------------------------
# Gate 1: Schema + Sanitization / License / Internal-copy hard block
# ---------------------------------------------------------------------------


def validate_gate1_schema_and_sanitization(snapshot: Mapping[str, Any]) -> list[str]:
    """Gate 1: Validate schema invariants, drift fixes, and external sanitization."""
    errors: list[str] = []
    if not isinstance(snapshot, Mapping):
        return ["snapshot_not_a_mapping"]

    if str(snapshot.get("schema_version") or "") != SCHEMA_VERSION:
        errors.append(
            f"schema_version mismatch: expected {SCHEMA_VERSION!r}, got {snapshot.get('schema_version')!r}"
        )

    for key in REQUIRED_SNAPSHOT_TOP_KEYS:
        if key not in snapshot or snapshot[key] is None:
            errors.append(f"missing_required_key:{key}")

    if _parse_iso_date(snapshot.get("snapshot_date")) is None:
        errors.append(f"invalid_snapshot_date:{snapshot.get('snapshot_date')!r}")

    scope = snapshot.get("scope_note")
    if isinstance(scope, Mapping):
        for lang in ("zh", "en"):
            txt = str(scope.get(lang) or "")
            if not txt.strip():
                errors.append(f"empty_scope_note:{lang}")
                continue
            if "pass^1" in txt or "pass^4" in txt:
                errors.append(f"scope_note_contains_caret_pass:{lang}")
            if "pass¹" not in txt or "pass⁴" not in txt:
                errors.append(f"scope_note_missing_superscript_pass:{lang}")
            if "SWE-rebench V2" not in txt:
                errors.append(f"scope_note_missing_swe_rebench_v2:{lang}")
    else:
        errors.append("invalid_scope_note_block")

    # Custom System tau3 must NEVER carry single-model consistency_decay;
    # non-percentage METR Time Horizons must NEVER enter 0-100% saturation quadrants or KM.
    quads = snapshot.get("saturation_quadrants")
    if isinstance(quads, Mapping):
        for band in ("low_saturation", "climbing", "warning", "near_saturated"):
            for item in quads.get(band) or []:
                if not isinstance(item, Mapping):
                    continue
                if "Custom System" in str(item.get("name") or ""):
                    if item.get("consistency_decay") is not None:
                        errors.append("custom_system_tau3_has_consistency_decay")
                if (
                    str(item.get("source_id") or "") == "metr_time_horizons"
                    or str(item.get("metric_unit") or "") == "minutes"
                ):
                    errors.append(f"non_pct_time_horizon_leaked_into_quadrant:{band}")

    ms_km = snapshot.get("multi_source_km")
    if isinstance(ms_km, Mapping):
        sb = ms_km.get("source_breakdown")
        if isinstance(sb, Mapping) and sb.get("metr_time_horizons"):
            errors.append("non_pct_time_horizon_leaked_into_multi_source_km")

    # Optional additive blocks: validate structural invariants when present
    pr = snapshot.get("prediction_radar")
    if pr is not None:
        if not isinstance(pr, Mapping):
            errors.append("invalid_prediction_radar_block")
        else:
            if pr.get("threshold_pct") != 70.0:
                errors.append(f"prediction_radar_threshold_mismatch:{pr.get('threshold_pct')!r}")
            for list_key in ("forecasts", "near_threshold_watchlist"):
                for fc in pr.get(list_key) or []:
                    if not isinstance(fc, Mapping):
                        continue
                    if str(fc.get("source_id") or "") == "metr_time_horizons":
                        errors.append(f"non_pct_time_horizon_leaked_into_prediction_radar:{list_key}")
                    fstatus = str(fc.get("fit_status") or "")
                    if fstatus == "fitted":
                        if _parse_iso_date(fc.get("predicted_saturation_date")) is None:
                            errors.append(f"prediction_radar_fitted_missing_date:{fc.get('id')}")
                        if fc.get("months_to_70") is None or float(fc["months_to_70"]) < 0.0:
                            errors.append(f"prediction_radar_fitted_invalid_months:{fc.get('id')}")
                    else:
                        if fc.get("predicted_saturation_date") is not None or fc.get("months_to_70") is not None:
                            errors.append(f"prediction_radar_unfitted_fabricated_value:{fc.get('id')}")

    rc = snapshot.get("recent_changes")
    if rc is not None:
        if not isinstance(rc, Mapping):
            errors.append("invalid_recent_changes_block")
        else:
            for list_key in ("sota_jumps", "newly_saturated", "added_benchmarks"):
                if list_key in rc and not isinstance(rc.get(list_key), list):
                    errors.append(f"invalid_recent_changes_list:{list_key}")

    # Website banned English copy literalism check
    serialized_low = json.dumps(snapshot, ensure_ascii=False).lower()
    if "public overseas expert annotation" in serialized_low:
        errors.append("forbidden_copy:public_overseas_expert_annotation")

    # Canonical external sanitization (forbidden companies/hosts, CC BY-NC / BenchLM / BenchGap, internal terms)
    try:
        assert_payload_external_clean(snapshot, context="observatory halflife_snapshot.json")
    except ValueError as exc:
        errors.append(f"sanitization_failed:{exc}")

    return errors


# ---------------------------------------------------------------------------
# Gate 2: Core source & 10/12 benchmark coverage hard block
# ---------------------------------------------------------------------------


def validate_gate2_source_coverage(
    snapshot: Mapping[str, Any],
    *,
    min_benchmark_ok: Optional[int] = None,
) -> tuple[list[str], dict[str, Any]]:
    """Gate 2: Core sources (Epoch AI / Every Eval Ever) must be ``ok`` and >= threshold ok."""
    statuses = _extract_benchmark_statuses(snapshot)
    total_sources = len(statuses)
    effective_min_ok = (
        min_benchmark_ok
        if min_benchmark_ok is not None
        else (DEFAULT_MIN_BENCHMARK_OK_P2 if total_sources > len(CORE_BENCHMARK_SOURCE_KEYS) else DEFAULT_MIN_BENCHMARK_OK)
    )
    ok_sources = [
        k for k, v in statuses.items() if v["status"] == "ok" and not v["is_stale_fallback"]
    ]
    degraded_sources = [k for k, v in statuses.items() if v["is_stale_fallback"]]
    unavailable_sources = [
        k for k, v in statuses.items() if v["status"] != "ok" and not v["is_stale_fallback"]
    ]

    errors: list[str] = []
    for core in CORE_REQUIRED_SOURCES:
        info = statuses.get(core) or {}
        if info.get("status") != "ok" or info.get("is_stale_fallback"):
            errors.append(
                f"core_source_not_ok:{core} (status={info.get('status')}, reason={info.get('degrade_reason') or 'unknown'})"
            )

    if len(ok_sources) < effective_min_ok:
        errors.append(
            f"benchmark_coverage_below_threshold: {len(ok_sources)}/{total_sources} ok "
            f"(required >= {effective_min_ok}; degraded={degraded_sources}, unavailable={unavailable_sources})"
        )

    metrics = {
        "benchmark_sources_total": total_sources,
        "benchmark_sources_ok_count": len(ok_sources),
        "min_benchmark_ok_required": effective_min_ok,
        "ok_sources": ok_sources,
        "degraded_sources": degraded_sources,
        "unavailable_sources": unavailable_sources,
        "statuses": statuses,
    }
    return errors, metrics


# ---------------------------------------------------------------------------
# Gate 3: Anomaly jump circuit breaker (soft -> needs-human)
# ---------------------------------------------------------------------------


def _extract_key_metrics(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    bench = snapshot.get("benchmark_saturation") if isinstance(snapshot.get("benchmark_saturation"), Mapping) else {}
    headline = bench.get("headline_metrics") if isinstance(bench.get("headline_metrics"), Mapping) else {}
    latest_med = headline.get("latest_median_months_50_to_70")
    if latest_med is None:
        for c in bench.get("cohorts") or []:
            if isinstance(c, Mapping) and str(c.get("era") or "") in ("2025-2026", "2025–2026"):
                latest_med = c.get("median_months_50_to_70")
                break

    quads = snapshot.get("saturation_quadrants") if isinstance(snapshot.get("saturation_quadrants"), Mapping) else {}
    q_counts = quads.get("counts") if isinstance(quads.get("counts"), Mapping) else {}
    demand = snapshot.get("demand_signals_public") if isinstance(snapshot.get("demand_signals_public"), Mapping) else {}
    ats = demand.get("ats") if isinstance(demand.get("ats"), Mapping) else {}
    mkt = demand.get("expert_marketplace") if isinstance(demand.get("expert_marketplace"), Mapping) else {}

    return {
        "snapshot_date": snapshot.get("snapshot_date"),
        "latest_eval_date": bench.get("latest_eval_date"),
        "latest_median_months_50_to_70": float(latest_med) if isinstance(latest_med, (int, float)) else None,
        "total_parsed_curves": int(bench["total_parsed_curves"])
        if isinstance(bench.get("total_parsed_curves"), (int, float))
        else None,
        "total_pct_benchmarks": int(q_counts["total_pct_benchmarks"])
        if isinstance(q_counts.get("total_pct_benchmarks"), (int, float))
        else None,
        "ats_status": str(ats.get("status") or "unavailable"),
        "ats_roles_total": int(ats["data_eval_roles_total"])
        if isinstance(ats.get("data_eval_roles_total"), (int, float))
        else None,
        "marketplace_status": str(mkt.get("status") or "unavailable"),
        "marketplace_projects_total": int(mkt["active_projects_total"])
        if isinstance(mkt.get("active_projects_total"), (int, float))
        else None,
    }


def validate_gate3_anomaly_circuit_breaker(
    snapshot: Mapping[str, Any],
    baseline_snapshot: Optional[Mapping[str, Any]],
) -> list[str]:
    """Gate 3: Detect abnormal single-run metric swings requiring human review (``needs-human``)."""
    if not isinstance(baseline_snapshot, Mapping):
        return []

    cur = _extract_key_metrics(snapshot)
    old = _extract_key_metrics(baseline_snapshot)
    anomalies: list[str] = []

    # 1. 2025-2026 median 50%->70% duration swing > +/-30%
    old_med = old["latest_median_months_50_to_70"]
    cur_med = cur["latest_median_months_50_to_70"]
    if old_med and old_med > 0 and cur_med is not None:
        rel = (cur_med - old_med) / old_med
        if abs(rel) > MEDIAN_MONTHS_MAX_REL_DELTA:
            anomalies.append(
                f"2025–2026 中位时长单次变动 {rel * 100:+.1f}%（{old_med:.1f} → {cur_med:.1f} 个月，阈值 ±30%）"
            )

    # 2. Benchmark totals swing > +/-25%
    for field_key, label in (
        ("total_pct_benchmarks", "饱和雷达基准总数"),
        ("total_parsed_curves", "Epoch 解析曲线总数"),
    ):
        old_v = old[field_key]
        cur_v = cur[field_key]
        if old_v and old_v > 0 and cur_v is not None:
            rel = (cur_v - old_v) / old_v
            if abs(rel) > BENCHMARK_COUNT_MAX_REL_DELTA:
                anomalies.append(
                    f"{label}单次变动 {rel * 100:+.1f}%（{old_v} → {cur_v}，阈值 ±25%）"
                )

    # 3. ATS & Expert Marketplace drop > 50% or jump > 100%
    for field_key, status_key, label in (
        ("ats_roles_total", "ats_status", "ATS 招聘岗位数"),
        ("marketplace_projects_total", "marketplace_status", "专家市场活跃项目数"),
    ):
        old_v = old[field_key]
        cur_v = cur[field_key]
        if old_v and old_v > 0:
            if cur[status_key] == "unavailable" or cur_v is None:
                anomalies.append(f"{label}变为不可用（原基线 {old_v}，当前 {cur[status_key]}）")
                continue
            rel = (cur_v - old_v) / old_v
            if rel < -DEMAND_MAX_DROP_RATIO:
                anomalies.append(
                    f"{label}单次暴跌 {rel * 100:+.1f}%（{old_v} → {cur_v}，阈值 -50%）"
                )
            elif rel > DEMAND_MAX_JUMP_RATIO:
                anomalies.append(
                    f"{label}单次暴涨 {rel * 100:+.1f}%（{old_v} → {cur_v}，阈值 +100%）"
                )

    return anomalies


# ---------------------------------------------------------------------------
# Gate 4: Substantive diff & 7-day heartbeat gate
# ---------------------------------------------------------------------------


def _strip_volatile_fields(obj: Any, *, _is_root: bool = False) -> Any:
    """Recursively strip wall-clock / calendar-ticking fields for substantive diffing."""
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _VOLATILE_DIFF_KEYS:
                continue
            # source_health and recent_changes are derived telemetry/diff blocks whose
            # underlying benchmark/source fields already live in the main snapshot sections;
            # omitting them here prevents false positives across unchanged days.
            if _is_root and k in {"source_health", "recent_changes"}:
                continue
            cleaned[k] = _strip_volatile_fields(v, _is_root=False)
        return cleaned
    if isinstance(obj, list):
        return [_strip_volatile_fields(item, _is_root=False) for item in obj]
    return obj


def _summarize_substantive_changes(
    snapshot: Mapping[str, Any],
    baseline_snapshot: Mapping[str, Any],
) -> list[str]:
    """Produce a short human-readable list of top-level sections and headline metrics that changed."""
    changes: list[str] = []
    cur_m = _extract_key_metrics(snapshot)
    old_m = _extract_key_metrics(baseline_snapshot)
    for key, label in (
        ("latest_eval_date", "最新评测日期"),
        ("latest_median_months_50_to_70", "2025–2026 中位时长（月）"),
        ("total_parsed_curves", "Epoch 曲线数"),
        ("total_pct_benchmarks", "饱和雷达基准数"),
        ("ats_roles_total", "ATS 数据/评测在招岗"),
        ("marketplace_projects_total", "专家市场活跃项目"),
    ):
        if cur_m.get(key) != old_m.get(key):
            changes.append(f"{label}: {old_m.get(key)} → {cur_m.get(key)}")

    cur_norm = _strip_volatile_fields(snapshot, _is_root=True)
    old_norm = _strip_volatile_fields(baseline_snapshot, _is_root=True)
    changed_sections = sorted(
        k
        for k in (set(cur_norm.keys()) | set(old_norm.keys()))
        if cur_norm.get(k) != old_norm.get(k)
    )
    if changed_sections:
        changes.append("变更区块: " + ", ".join(changed_sections))
    return changes


def validate_gate4_substantive_diff(
    snapshot: Mapping[str, Any],
    baseline_snapshot: Optional[Mapping[str, Any]],
    *,
    heartbeat_days: int = DEFAULT_HEARTBEAT_DAYS,
    force_pr: bool = False,
) -> dict[str, Any]:
    """Gate 4: Decide whether to open a PR based on substantive diff and 7-day heartbeat."""
    if baseline_snapshot is None or not isinstance(baseline_snapshot, Mapping):
        return {
            "has_substantive_changes": True,
            "days_since_baseline": None,
            "should_open_pr": True,
            "reason": "no_baseline_snapshot",
            "change_summary": ["官网 main 尚无基线快照，首次建立"],
        }

    cur_d = _parse_iso_date(snapshot.get("snapshot_date"))
    old_d = _parse_iso_date(baseline_snapshot.get("snapshot_date"))
    days_since = (cur_d - old_d).days if (cur_d and old_d) else None

    cur_norm = _strip_volatile_fields(snapshot, _is_root=True)
    old_norm = _strip_volatile_fields(baseline_snapshot, _is_root=True)
    has_changes = cur_norm != old_norm
    change_summary = _summarize_substantive_changes(snapshot, baseline_snapshot) if has_changes else []

    if force_pr:
        return {
            "has_substantive_changes": has_changes,
            "days_since_baseline": days_since,
            "should_open_pr": True,
            "reason": "force_pr_requested",
            "change_summary": change_summary or ["手动强制刷新快照日期"],
        }
    if has_changes:
        return {
            "has_substantive_changes": True,
            "days_since_baseline": days_since,
            "should_open_pr": True,
            "reason": "substantive_changes",
            "change_summary": change_summary,
        }
    if days_since is not None and days_since >= heartbeat_days:
        return {
            "has_substantive_changes": False,
            "days_since_baseline": days_since,
            "should_open_pr": True,
            "reason": "heartbeat_refresh_7d",
            "change_summary": [f"距上次快照已达 {days_since} 天（>= {heartbeat_days} 天），执行保活日期刷新"],
        }

    return {
        "has_substantive_changes": False,
        "days_since_baseline": days_since,
        "should_open_pr": False,
        "reason": "no_substantive_changes_within_7d",
        "change_summary": [],
    }


def evaluate_observatory_gates(
    snapshot: Mapping[str, Any],
    baseline_snapshot: Optional[Mapping[str, Any]] = None,
    *,
    min_benchmark_ok: Optional[int] = None,
    heartbeat_days: int = DEFAULT_HEARTBEAT_DAYS,
    force_pr: bool = False,
) -> dict[str, Any]:
    """Run all 4 validation & circuit-breaker gates and return a unified decision report."""
    gate1_errors = validate_gate1_schema_and_sanitization(snapshot)
    gate2_errors, coverage = validate_gate2_source_coverage(
        snapshot, min_benchmark_ok=min_benchmark_ok
    )
    gate3_anomalies = validate_gate3_anomaly_circuit_breaker(snapshot, baseline_snapshot)
    gate4 = validate_gate4_substantive_diff(
        snapshot,
        baseline_snapshot,
        heartbeat_days=heartbeat_days,
        force_pr=force_pr,
    )

    hard_block_reasons = [*gate1_errors, *gate2_errors]
    hard_blocked = bool(hard_block_reasons)
    needs_human = bool(gate3_anomalies)
    should_open_pr = (not hard_blocked) and bool(gate4["should_open_pr"])

    labels = [AUTO_DATA_REFRESH_LABEL]
    if needs_human:
        labels.append(NEEDS_HUMAN_LABEL)

    return {
        "ok": not hard_blocked,
        "hard_blocked": hard_blocked,
        "hard_block_reasons": hard_block_reasons,
        "gate1_errors": gate1_errors,
        "gate2_errors": gate2_errors,
        "coverage": coverage,
        "needs_human": needs_human,
        "anomaly_reasons": gate3_anomalies,
        "diff": gate4,
        "should_open_pr": should_open_pr,
        "labels": labels,
        "metrics": _extract_key_metrics(snapshot),
    }


# ---------------------------------------------------------------------------
# Async collection of all 14 public feeds (zero Playwright, zero LLM)
# ---------------------------------------------------------------------------


async def collect_observatory_sources(
    config: Mapping[str, Any],
    *,
    snapshot_date: str,
    data_dir: Optional[Path] = None,
    http_client: Optional[AsyncHTTPClient] = None,
    previous_snapshot: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Collect all 14 public Half-Life Observatory feeds and assemble ``halflife_snapshot``."""
    cfg = dict(config or {})
    if data_dir is not None:
        report_cfg = dict(cfg.get("report") or {})
        report_cfg["output_dir"] = str(data_dir)
        cfg["report"] = report_cfg
        effective_data_dir = Path(data_dir)
    else:
        effective_data_dir = Path((cfg.get("report") or {}).get("output_dir", "data"))

    effective_data_dir.mkdir(parents=True, exist_ok=True)
    db_path = effective_data_dir / "radar.db"
    bench_cfg = cfg.get("benchmark_saturation") or {}
    ats_cfg = cfg.get("ats_jobs_tracker") or {}
    mkt_cfg = cfg.get("expert_marketplace_tracker") or {}

    http_cache_dir = effective_data_dir / "cache" / "http_conditional"
    client = http_client or AsyncHTTPClient(cache_dir=http_cache_dir)
    owns_client = http_client is None
    started = time.monotonic()

    try:
        epoch_scraper = (
            EpochBenchmarksScraper(cfg, http_client=client)
            if (bench_cfg.get("epoch_ai") or {}).get("enabled", True)
            else None
        )
        swebench_scraper = (
            SWEBenchScraper(cfg, http_client=client)
            if (bench_cfg.get("swebench") or {}).get("enabled", True)
            else None
        )
        eee_scraper = (
            EveryEvalEverScraper(cfg, http_client=client)
            if (bench_cfg.get("every_eval_ever") or {}).get("enabled", True)
            else None
        )
        arc_prize_scraper = (
            ARCPrizeScraper(cfg, http_client=client)
            if (bench_cfg.get("arc_prize") or {}).get("enabled", True)
            else None
        )
        livebench_scraper = (
            LiveBenchScraper(cfg, http_client=client)
            if (bench_cfg.get("livebench_v2") or {}).get("enabled", True)
            else None
        )
        tau_bench_scraper = (
            TauBenchScraper(cfg, http_client=client)
            if (bench_cfg.get("tau_bench") or {}).get("enabled", True)
            else None
        )
        lmarena_scraper = (
            LMArenaScraper(cfg, http_client=client)
            if (bench_cfg.get("lmarena") or {}).get("enabled", True)
            else None
        )
        terminal_bench_scraper = (
            TerminalBenchScraper(cfg, http_client=client)
            if (bench_cfg.get("terminal_bench") or {}).get("enabled", True)
            else None
        )
        osworld_v2_scraper = (
            OSWorldV2Scraper(cfg, http_client=client)
            if (bench_cfg.get("osworld_v2") or {}).get("enabled", True)
            else None
        )
        kernelbench_scraper = (
            KernelBenchScraper(cfg, http_client=client)
            if (bench_cfg.get("kernelbench") or {}).get("enabled", True)
            else None
        )
        cybergym_scraper = (
            CyberGymScraper(cfg, http_client=client)
            if (bench_cfg.get("cybergym") or {}).get("enabled", True)
            else None
        )
        generational_anchors_scraper = (
            GenerationalAnchorsScraper(cfg, http_client=client)
            if (bench_cfg.get("generational_anchors") or {}).get("enabled", True)
            else None
        )
        opencompass_vlm_scraper = (
            OpenCompassVLMScraper(cfg, http_client=client)
            if (bench_cfg.get("opencompass_vlm") or {}).get("enabled", True)
            else None
        )
        medhelm_scraper = (
            MedHELMScraper(cfg, http_client=client)
            if (bench_cfg.get("medhelm") or {}).get("enabled", True)
            else None
        )
        metr_horizons_scraper = (
            METRHorizonsScraper(cfg, http_client=client)
            if (bench_cfg.get("metr_time_horizons") or {}).get("enabled", True)
            else None
        )
        ats_tracker = (
            ATSJobsTracker(cfg, http_client=client)
            if ats_cfg.get("enabled", True)
            else None
        )
        marketplace_tracker = (
            ExpertMarketplaceTracker(cfg, http_client=client)
            if mkt_cfg.get("enabled", True)
            else None
        )

        source_timings: dict[str, float] = {}

        async def _timed_call(src_key: str, coro: Any) -> Any:
            t0 = time.monotonic()
            try:
                return await coro
            finally:
                source_timings[src_key] = round(time.monotonic() - t0, 2)

        # Stage 1: fetch independent benchmark feeds concurrently
        stage1_tasks: dict[str, Any] = {}
        if epoch_scraper:
            stage1_tasks["epoch_ai"] = _timed_call("epoch_ai", epoch_scraper.fetch(snapshot_date=snapshot_date))
        if swebench_scraper:
            stage1_tasks["swebench"] = _timed_call("swebench", swebench_scraper.fetch(snapshot_date=snapshot_date))
        if eee_scraper:
            stage1_tasks["every_eval_ever"] = _timed_call("every_eval_ever", eee_scraper.fetch(snapshot_date=snapshot_date))
        if tau_bench_scraper:
            stage1_tasks["tau_bench"] = _timed_call("tau_bench", tau_bench_scraper.fetch(snapshot_date=snapshot_date))
        if lmarena_scraper:
            stage1_tasks["lmarena"] = _timed_call("lmarena", lmarena_scraper.fetch(snapshot_date=snapshot_date))
        if terminal_bench_scraper:
            stage1_tasks["terminal_bench"] = _timed_call("terminal_bench", terminal_bench_scraper.fetch(snapshot_date=snapshot_date))
        if osworld_v2_scraper:
            stage1_tasks["osworld_v2"] = _timed_call("osworld_v2", osworld_v2_scraper.fetch(snapshot_date=snapshot_date))
        if kernelbench_scraper:
            stage1_tasks["kernelbench"] = _timed_call("kernelbench", kernelbench_scraper.fetch(snapshot_date=snapshot_date))
        if cybergym_scraper:
            stage1_tasks["cybergym"] = _timed_call("cybergym", cybergym_scraper.fetch(snapshot_date=snapshot_date))
        if generational_anchors_scraper:
            stage1_tasks["generational_anchors"] = _timed_call(
                "generational_anchors",
                generational_anchors_scraper.fetch(snapshot_date=snapshot_date),
            )
        if opencompass_vlm_scraper:
            stage1_tasks["opencompass_vlm"] = _timed_call(
                "opencompass_vlm",
                opencompass_vlm_scraper.fetch(snapshot_date=snapshot_date),
            )
        if medhelm_scraper:
            stage1_tasks["medhelm"] = _timed_call(
                "medhelm",
                medhelm_scraper.fetch(snapshot_date=snapshot_date),
            )
        if metr_horizons_scraper:
            stage1_tasks["metr_time_horizons"] = _timed_call(
                "metr_time_horizons",
                metr_horizons_scraper.fetch(snapshot_date=snapshot_date),
            )

        results: dict[str, Any] = {}
        if stage1_tasks:
            keys1 = list(stage1_tasks.keys())
            vals1 = await asyncio.gather(*stage1_tasks.values(), return_exceptions=True)
            for k, v in zip(keys1, vals1):
                if isinstance(v, Exception):
                    logger.warning("Observatory source %s raised exception: %s", k, v)
                    results[k] = {"status": "unavailable", "degrade_reason": str(v)}
                else:
                    results[k] = v

        # Stage 2: EEE-date-dependent benchmarks + DB-backed demand trackers concurrently
        release_dates_map = (
            (eee_scraper.last_model_release_dates or eee_scraper.load_cached_model_release_dates())
            if eee_scraper
            else {}
        )
        with RadarDatabase(str(db_path)) as db:
            stage2_tasks: dict[str, Any] = {}
            if arc_prize_scraper:
                stage2_tasks["arc_prize"] = _timed_call(
                    "arc_prize",
                    arc_prize_scraper.fetch(
                        snapshot_date=snapshot_date,
                        model_release_dates=release_dates_map,
                    ),
                )
            if livebench_scraper:
                stage2_tasks["livebench_v2"] = _timed_call(
                    "livebench_v2",
                    livebench_scraper.fetch(
                        snapshot_date=snapshot_date,
                        model_release_dates=release_dates_map,
                    ),
                )
            if ats_tracker:
                ats_tracker._db = db
                stage2_tasks["ats"] = _timed_call(
                    "ats",
                    ats_tracker.fetch_all(
                        snapshot_date=snapshot_date, persist_db=True
                    ),
                )
            if marketplace_tracker:
                marketplace_tracker._db = db
                stage2_tasks["expert_marketplace"] = _timed_call(
                    "expert_marketplace",
                    marketplace_tracker.fetch(
                        snapshot_date=snapshot_date, persist_db=True
                    ),
                )

            if stage2_tasks:
                keys2 = list(stage2_tasks.keys())
                vals2 = await asyncio.gather(*stage2_tasks.values(), return_exceptions=True)
                for k, v in zip(keys2, vals2):
                    if isinstance(v, Exception):
                        logger.warning("Observatory source %s raised exception: %s", k, v)
                        results[k] = {"status": "unavailable", "degrade_reason": str(v)}
                    else:
                        results[k] = v

            snapshot = build_halflife_snapshot(
                epoch_data=results.get("epoch_ai"),
                swebench_data=results.get("swebench"),
                ats_data=results.get("ats"),
                marketplace_data=results.get("expert_marketplace"),
                eee_data=results.get("every_eval_ever"),
                arc_prize_data=results.get("arc_prize"),
                livebench_data=results.get("livebench_v2"),
                tau_bench_data=results.get("tau_bench"),
                lmarena_data=results.get("lmarena"),
                terminal_bench_data=results.get("terminal_bench"),
                osworld_v2_data=results.get("osworld_v2"),
                kernelbench_data=results.get("kernelbench"),
                cybergym_data=results.get("cybergym"),
                generational_anchors_data=results.get("generational_anchors"),
                opencompass_vlm_data=results.get("opencompass_vlm"),
                medhelm_data=results.get("medhelm"),
                metr_horizons_data=results.get("metr_time_horizons"),
                snapshot_date=snapshot_date,
                previous_snapshot=previous_snapshot,
            )

            epoch_res = results.get("epoch_ai")
            if isinstance(epoch_res, Mapping) and epoch_res.get("status") == "ok":
                db.save_benchmark_saturation_snapshot(
                    snapshot_date, snapshot["benchmark_saturation"]
                )

        elapsed = round(time.monotonic() - started, 2)
        return {
            "snapshot": snapshot,
            "sources": results,
            "source_timings_seconds": source_timings,
            "elapsed_seconds": elapsed,
        }
    finally:
        if owns_client:
            await client.close()


# ---------------------------------------------------------------------------
# Website pure-data PR creation (updates ONLY insights/.halflife_snapshot.json)
# ---------------------------------------------------------------------------


def build_observatory_pr_body(
    snapshot: Mapping[str, Any],
    gate_report: Mapping[str, Any],
    *,
    elapsed_seconds: Optional[float] = None,
) -> str:
    """Build structured Markdown PR body for an observatory pure-data refresh PR."""
    snap_date = str(snapshot.get("snapshot_date") or "")
    cov = gate_report.get("coverage") or {}
    diff = gate_report.get("diff") or {}
    metrics = gate_report.get("metrics") or {}
    anomalies = gate_report.get("anomaly_reasons") or []
    sh = snapshot.get("source_health") or {}

    lines = [
        "## Summary",
        f"- Refresh Half-Life Observatory snapshot (`{WEBSITE_SNAPSHOT_RELPATH}`) for `{snap_date}`",
        "- Pure data update only (no template, code, or editorial changes; website CI rebuilds `llms*` and static HTML)",
        f"- Trigger reason: `{diff.get('reason', 'unknown')}`",
    ]
    if elapsed_seconds is not None:
        lines.append(f"- Collection duration: `{elapsed_seconds:.1f}s` (zero Playwright / zero LLM)")

    lines.extend(
        [
            "",
            "## 4-Gate Validation Summary",
            "- **Gate 1 (Schema + Sanitization + Copy)**: PASSED",
            f"- **Gate 2 (Source Coverage)**: PASSED — {cov.get('benchmark_sources_ok_count', 0)}/{cov.get('benchmark_sources_total', 12)} benchmark feeds `ok` (core: Epoch AI + Every Eval Ever `ok`)",
        ]
    )
    if anomalies:
        lines.append(
            f"- **Gate 3 (Anomaly Circuit Breaker)**: TRIGGERED (`{NEEDS_HUMAN_LABEL}` added — manual review required)"
        )
        for item in anomalies:
            lines.append(f"  - ⚠ {item}")
    else:
        lines.append("- **Gate 3 (Anomaly Circuit Breaker)**: PASSED (no abnormal metric swings)")

    lines.append(
        f"- **Gate 4 (Substantive Diff / Heartbeat)**: `{diff.get('reason', 'unknown')}`"
    )
    for ch in diff.get("change_summary") or []:
        lines.append(f"  - {ch}")

    degraded = sh.get("degraded_sources") or []
    if degraded:
        lines.extend(["", "## Degraded Sources (Using Cached Last-OK Timestamps)"])
        for d in degraded:
            lines.append(
                f"- `{d.get('source')}`: 沿用 `{d.get('last_success_date')}` 数据（原因：{d.get('degrade_reason') or 'unknown'}）"
            )

    lines.extend(
        [
            "",
            "## Key Snapshot Metrics",
            f"- `snapshot_date`: `{metrics.get('snapshot_date')}`",
            f"- `latest_eval_date`: `{metrics.get('latest_eval_date')}`",
            f"- `2025–2026 median 50%→70%`: `{metrics.get('latest_median_months_50_to_70')}` months",
            f"- `total_pct_benchmarks`: `{metrics.get('total_pct_benchmarks')}`",
            f"- `ATS data/eval roles`: `{metrics.get('ats_roles_total')}` (`{metrics.get('ats_status')}`)",
            f"- `Expert marketplace active projects`: `{metrics.get('marketplace_projects_total')}` (`{metrics.get('marketplace_status')}`)",
        ]
    )
    return "\n".join(lines) + "\n"


def _ensure_repo_label(website_repo: str, label: str, color: str, description: str) -> None:
    subprocess.run(
        [
            "gh",
            "label",
            "create",
            label,
            "--repo",
            website_repo,
            "--color",
            color,
            "--description",
            description,
            "--force",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def _find_open_observatory_pr(website_repo: str, snapshot_date: str) -> Optional[str]:
    """Return URL of an already-open observatory PR for ``snapshot_date``, if any."""
    proc = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            website_repo,
            "--state",
            "open",
            "--label",
            AUTO_DATA_REFRESH_LABEL,
            "--limit",
            "20",
            "--json",
            "number,title,url,headRefName",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        prs = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    for pr in prs or []:
        if not isinstance(pr, Mapping):
            continue
        title = str(pr.get("title") or "")
        head = str(pr.get("headRefName") or "")
        if snapshot_date in title or snapshot_date.replace("-", "") in head:
            return str(pr.get("url") or "")
    return None


def open_observatory_pr(
    *,
    website_dir: Path,
    website_repo: str,
    snapshot: Mapping[str, Any],
    gate_report: Mapping[str, Any],
    elapsed_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Open a pure-data PR on ``website_repo`` modifying ONLY ``insights/.halflife_snapshot.json``."""
    snap_date = str(snapshot.get("snapshot_date") or _today_beijing_iso())
    existing_url = _find_open_observatory_pr(website_repo, snap_date)
    if existing_url:
        return {
            "opened": False,
            "skipped_reason": "existing_open_pr_for_date",
            "pr_url": existing_url,
        }

    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    branch = f"observatory-refresh-{snap_date.replace('-', '')}-{ts_slug}"
    worktree_dir = Path(tempfile.mkdtemp(prefix=f"knowlyr-observatory-{snap_date}."))
    try:
        subprocess.run(
            ["git", "-C", str(website_dir), "fetch", "origin", "main", "--quiet"],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(website_dir),
                "worktree",
                "add",
                "-b",
                branch,
                str(worktree_dir),
                "origin/main",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        dest = worktree_dir / WEBSITE_SNAPSHOT_RELPATH
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        subprocess.run(
            ["git", "-C", str(worktree_dir), "add", WEBSITE_SNAPSHOT_RELPATH],
            check=True,
        )
        diff_check = subprocess.run(
            ["git", "-C", str(worktree_dir), "diff", "--cached", "--quiet"],
            check=False,
        )
        if diff_check.returncode == 0:
            return {
                "opened": False,
                "skipped_reason": "git_diff_empty",
                "pr_url": "",
            }

        subprocess.run(
            [
                "git",
                "-C",
                str(worktree_dir),
                "config",
                "user.name",
                os.environ.get("GIT_AUTHOR_NAME", "github-actions[bot]"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(worktree_dir),
                "config",
                "user.email",
                os.environ.get(
                    "GIT_AUTHOR_EMAIL",
                    "41898282+github-actions[bot]@users.noreply.github.com",
                ),
            ],
            check=True,
        )
        title = f"chore(insights): 刷新半衰期观测台数据快照（{snap_date}）"
        subprocess.run(
            ["git", "-C", str(worktree_dir), "commit", "-m", title],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "-C", str(worktree_dir), "push", "-u", "origin", branch],
            check=True,
            capture_output=True,
            text=True,
        )

        _ensure_repo_label(
            website_repo,
            AUTO_DATA_REFRESH_LABEL,
            "0e8a16",
            "Pure data refresh eligible for Merge Controller fast-track",
        )
        if gate_report.get("needs_human"):
            _ensure_repo_label(
                website_repo,
                NEEDS_HUMAN_LABEL,
                "d93f0b",
                "Requires manual review before merge",
            )

        body = build_observatory_pr_body(
            snapshot, gate_report, elapsed_seconds=elapsed_seconds
        )
        cmd = [
            "gh",
            "pr",
            "create",
            "--repo",
            website_repo,
            "--base",
            "main",
            "--head",
            branch,
            "--title",
            title,
            "--body",
            body,
        ]
        for lbl in gate_report.get("labels") or [AUTO_DATA_REFRESH_LABEL]:
            cmd.extend(["--label", lbl])
        pr_proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        pr_url = pr_proc.stdout.strip().splitlines()[-1].strip()
        return {
            "opened": True,
            "skipped_reason": "",
            "pr_url": pr_url,
            "branch": branch,
            "labels": list(gate_report.get("labels") or [AUTO_DATA_REFRESH_LABEL]),
        }
    finally:
        subprocess.run(
            ["git", "-C", str(website_dir), "worktree", "remove", "--force", str(worktree_dir)],
            check=False,
            capture_output=True,
        )
        shutil.rmtree(worktree_dir, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(website_dir), "worktree", "prune"],
            check=False,
            capture_output=True,
        )


def _load_json_if_exists(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load JSON from %s: %s", path, exc)
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--data-dir", default=None, help="Override data/ directory for radar.db and cache/")
    parser.add_argument("--date", default=None, help="Snapshot date YYYY-MM-DD (default: Beijing today)")
    parser.add_argument("--website-dir", default=None, help="Path to knowlyr-website checkout (read baseline + open PR)")
    parser.add_argument("--website-repo", default=os.environ.get("WEBSITE_REPO", "liuxiaotong/knowlyr-website"))
    parser.add_argument("--baseline-snapshot", default=None, help="Explicit baseline .halflife_snapshot.json path")
    parser.add_argument("--output", default=None, help="Write generated halflife_snapshot.json here")
    parser.add_argument("--summary-out", default=None, help="Write gate validation summary JSON here")
    parser.add_argument("--min-benchmark-ok", type=int, default=None)
    parser.add_argument("--heartbeat-days", type=int, default=DEFAULT_HEARTBEAT_DAYS)
    parser.add_argument("--dry-run", action="store_true", help="Collect & validate only; never push or open PR")
    parser.add_argument("--open-pr", action="store_true", help="Open pure-data PR on website if gates allow")
    parser.add_argument("--force-pr", action="store_true", help="Open PR even if Gate 4 sees no substantive diff")
    args = parser.parse_args(argv)

    snap_date = args.date or _today_beijing_iso()
    config = _load_yaml_config(Path(args.config))
    data_dir = Path(args.data_dir) if args.data_dir else Path((config.get("report") or {}).get("output_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir

    website_dir = Path(args.website_dir) if args.website_dir else None
    baseline_path: Optional[Path] = None
    if args.baseline_snapshot:
        baseline_path = Path(args.baseline_snapshot)
    elif website_dir is not None:
        baseline_path = website_dir / WEBSITE_SNAPSHOT_RELPATH
    baseline_snapshot = _load_json_if_exists(baseline_path)

    collected = asyncio.run(
        collect_observatory_sources(
            config,
            snapshot_date=snap_date,
            data_dir=data_dir,
            previous_snapshot=baseline_snapshot,
        )
    )
    snapshot = collected["snapshot"]
    elapsed = collected["elapsed_seconds"]

    gate_report = evaluate_observatory_gates(
        snapshot,
        baseline_snapshot,
        min_benchmark_ok=args.min_benchmark_ok,
        heartbeat_days=args.heartbeat_days,
        force_pr=args.force_pr,
    )

    out_path = Path(args.output) if args.output else (data_dir / "observatory" / f"halflife_snapshot_{snap_date}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pr_result: dict[str, Any] = {
        "opened": False,
        "skipped_reason": "dry_run" if args.dry_run else "open_pr_not_requested",
        "pr_url": "",
    }
    if not args.dry_run and args.open_pr and gate_report["should_open_pr"]:
        if website_dir is None or not website_dir.is_dir():
            raise SystemExit("✗ --open-pr requires a valid --website-dir checkout")
        pr_result = open_observatory_pr(
            website_dir=website_dir,
            website_repo=args.website_repo,
            snapshot=snapshot,
            gate_report=gate_report,
            elapsed_seconds=elapsed,
        )
    elif not gate_report["should_open_pr"]:
        pr_result["skipped_reason"] = (
            "hard_blocked" if gate_report["hard_blocked"] else gate_report["diff"]["reason"]
        )

    summary_payload = {
        "snapshot_date": snap_date,
        "elapsed_seconds": elapsed,
        "source_timings_seconds": collected.get("source_timings_seconds") or {},
        "snapshot_path": str(out_path),
        "baseline_path": str(baseline_path) if baseline_path else None,
        "gate_report": gate_report,
        "pr_result": pr_result,
    }
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cov = gate_report["coverage"]
    print(
        f"Observatory refresh ({snap_date}) completed in {elapsed:.1f}s: "
        f"{cov['benchmark_sources_ok_count']}/{cov['benchmark_sources_total']} benchmarks ok, "
        f"hard_blocked={gate_report['hard_blocked']}, needs_human={gate_report['needs_human']}, "
        f"should_open_pr={gate_report['should_open_pr']} ({gate_report['diff']['reason']})"
    )
    if gate_report["hard_block_reasons"]:
        print("✗ Hard-block gate failures:", file=sys.stderr)
        for r in gate_report["hard_block_reasons"]:
            print(f"  - {r}", file=sys.stderr)
        return 1

    if gate_report["anomaly_reasons"]:
        print("⚠ Anomaly circuit breaker triggered (needs-human):")
        for a in gate_report["anomaly_reasons"]:
            print(f"  - {a}")

    if pr_result.get("opened"):
        print(f"✓ Opened observatory PR: {pr_result['pr_url']} (labels={pr_result.get('labels')})")
    else:
        print(f"ℹ PR not opened ({pr_result.get('skipped_reason')})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
