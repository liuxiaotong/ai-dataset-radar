"""Unit tests for P0-1/P0-2: drift fixes, anti-silent-staleness caches, 4-gate observatory refresh, and observatory-state."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from halflife_snapshot import SCOPE_NOTE, build_halflife_snapshot
from refresh_observatory import (
    AUTO_DATA_REFRESH_LABEL,
    NEEDS_HUMAN_LABEL,
    build_observatory_pr_body,
    evaluate_observatory_gates,
    validate_gate1_schema_and_sanitization,
    validate_gate2_source_coverage,
    validate_gate3_anomaly_circuit_breaker,
    validate_gate4_substantive_diff,
)
from scrapers.benchmarks.common import load_json_cache, save_json_cache
from scrapers.benchmarks.osworld_v2 import OSWorldV2Scraper
from scrapers.benchmarks.terminal_bench import TerminalBenchScraper
from scrapers.epoch_benchmarks import EpochBenchmarksScraper
from scrapers.swebench import SWEBenchScraper
from trackers.ats_jobs_tracker import ATSJobsTracker
from trackers.expert_marketplace_tracker import SOURCE_LABEL_EN, ExpertMarketplaceTracker
from weekly_state import (
    OBSERVATORY_STATE_ARTIFACT_NAME,
    OBSERVATORY_WORKFLOW_PATH,
    restore_state,
    select_auto_resume_run_id,
    select_latest_state_run_id,
    stage_state,
)


def _make_healthy_snapshot(
    *,
    snapshot_date: str = "2026-12-24",
    median_25_26: float = 4.1,
    total_parsed_curves: int = 74,
    total_pct_benchmarks: int = 36,
    ats_roles: int = 110,
    marketplace_projects: int = 378,
    degraded_bench: tuple[str, ...] = (),
    unavailable_bench: tuple[str, ...] = (),
) -> dict:
    """Build a realistic, schema-valid 3.0 snapshot for gate testing."""
    def _src(sid: str, extra: dict | None = None) -> dict:
        if sid in unavailable_bench:
            base = {
                "status": "unavailable",
                "is_stale_fallback": False,
                "degrade_reason": "http_500",
                "last_success_date": None,
                "as_of": None,
                "fetched_at": None,
            }
        elif sid in degraded_bench:
            base = {
                "status": "degraded_fallback",
                "is_stale_fallback": True,
                "degrade_reason": "HTTP 500",
                "last_success_date": "2026-12-12",
                "as_of": "2026-12-12",
                "snapshot_date": "2026-12-12",
                "fetched_at": "2026-12-12T01:00:00+00:00",
                "fallback_attempt_date": snapshot_date,
            }
        else:
            base = {
                "status": "ok",
                "is_stale_fallback": False,
                "degrade_reason": "",
                "last_success_date": snapshot_date,
                "as_of": snapshot_date,
                "snapshot_date": snapshot_date,
                "fetched_at": f"{snapshot_date}T01:00:00+00:00",
            }
        if extra:
            base.update(extra)
        return base

    snap = {
        "schema_version": "3.0",
        "saturation_threshold_pct": 70.0,
        "generated_at": f"{snapshot_date}T01:02:03+00:00",
        "snapshot_date": snapshot_date,
        "scope_note": dict(SCOPE_NOTE),
        "benchmark_saturation": _src(
            "epoch_ai",
            {
                "source_attribution": "Epoch AI (CC BY 4.0), SWE-bench, SWE-rebench V2, Every Eval Ever (CC BY 4.0)",
                "source_urls": {"epoch_ai": "https://epoch.ai/data/benchmark_data.zip"},
                "latest_eval_date": "2026-12-23",
                "total_parsed_curves": total_parsed_curves,
                "cohorts": [
                    {"era": "2019-2022", "n_50_to_70": 5, "median_months_50_to_70": 5.7},
                    {"era": "2025-2026", "n_50_to_70": 11, "median_months_50_to_70": median_25_26},
                ],
                "headline_metrics": {
                    "latest_era": "2025-2026",
                    "latest_median_months_50_to_70": median_25_26,
                    "baseline_era": "2019-2022",
                    "baseline_median_months_50_to_70": 5.7,
                },
                "swebench_summary": _src("swebench", {"stalled_days": 301}),
            },
        ),
        "p1_benchmarks": {
            "configured_sources_count": 5,
            "active_sources_count": 5,
            "sources": {
                "every_eval_ever": _src("every_eval_ever"),
                "arc_prize": _src("arc_prize"),
                "livebench_v2": _src("livebench_v2"),
                "tau_bench": _src("tau_bench"),
                "lmarena": _src("lmarena"),
            },
        },
        "p3_benchmarks": {
            "configured_sources_count": 5,
            "active_sources_count": 5,
            "sources": {
                "terminal_bench": _src("terminal_bench"),
                "osworld_v2": _src("osworld_v2"),
                "kernelbench": _src("kernelbench"),
                "cybergym": _src("cybergym"),
                "generational_anchors": _src("generational_anchors"),
            },
        },
        "slope_sota_quadrant": {"points": []},
        "generational_swimlanes": {"lanes": []},
        "environment_rotation": {"pairs": []},
        "generational_compression": {},
        "saturation_quadrants": {
            "counts": {"total_pct_benchmarks": total_pct_benchmarks},
            "low_saturation": [],
            "climbing": [],
            "warning": [],
            "near_saturated": [
                {
                    "id": "tau3_banking_knowledge",
                    "name": "τ³ Banking Knowledge (Custom System)",
                    "peak_sota": 72.1,
                    "consistency_decay": None,
                }
            ],
        },
        "demand_highlights": {},
        "demand_signals_public": {
            "ats": {
                "status": "ok",
                "is_stale_fallback": False,
                "snapshot_date": snapshot_date,
                "last_success_date": snapshot_date,
                "as_of": snapshot_date,
                "data_eval_roles_total": ats_roles,
            },
            "expert_marketplace": {
                "status": "ok",
                "is_stale_fallback": False,
                "snapshot_date": snapshot_date,
                "last_success_date": snapshot_date,
                "as_of": snapshot_date,
                "source_label_en": SOURCE_LABEL_EN,
                "active_projects_total": marketplace_projects,
            },
        },
        "transmission_lanes": [],
    }
    return snap


# ---------------------------------------------------------------------------
# 1. Upstream drift fixes (PR #239 & PR #265)
# ---------------------------------------------------------------------------


def test_drift_fixes_scope_note_tau3_custom_system_and_marketplace_label() -> None:
    assert "pass^1" not in SCOPE_NOTE["zh"] and "pass^4" not in SCOPE_NOTE["zh"]
    assert "pass^1" not in SCOPE_NOTE["en"] and "pass^4" not in SCOPE_NOTE["en"]
    assert "pass¹" in SCOPE_NOTE["zh"] and "pass⁴" in SCOPE_NOTE["zh"]
    assert "pass¹" in SCOPE_NOTE["en"] and "pass⁴" in SCOPE_NOTE["en"]
    assert "SWE-rebench V2" in SCOPE_NOTE["zh"] and "SWE-rebench V2" in SCOPE_NOTE["en"]
    assert SOURCE_LABEL_EN == "Public expert annotation marketplace"
    assert "overseas" not in SOURCE_LABEL_EN.lower()

    tau_data = {
        "status": "ok",
        "snapshot_date": "2026-12-24",
        "last_success_date": "2026-12-24",
        "as_of": "2026-12-24",
        "latest_eval_date": "2026-12-18",
        "consistency_decay": {
            "tau3_banking_knowledge": {"best_pass_1": 55.15, "best_pass_4": 35.05, "best_drop_pp": 20.1}
        },
        "tracks": [
            {
                "id": "tau3_banking_single_model",
                "name": "τ³ Banking Knowledge (Single-Model)",
                "peak_sota": 55.15,
                "latest_date": "2026-12-18",
                "consistency_decay": {"best_pass_1": 55.15, "best_pass_4": 35.05, "best_drop_pp": 20.1},
            },
            {
                "id": "tau3_banking_knowledge",
                "name": "τ³ Banking Knowledge",
                "peak_sota": 72.16,
                "latest_date": "2026-12-18",
                "consistency_decay": {"best_pass_1": 55.15, "best_pass_4": 35.05, "best_drop_pp": 20.1},
            },
        ],
    }
    snap = build_halflife_snapshot(
        epoch_data={
            "status": "ok",
            "snapshot_date": "2026-12-24",
            "last_success_date": "2026-12-24",
            "cohorts": [],
            "headline_metrics": {},
            "edi_benchmarks": [
                {
                    "name": "DemoBench",
                    "file": "demo.csv",
                    "peak_sota": 42.0,
                    "peak_stderr": 1.5,
                    "edi": 150.0,
                    "edi_slope": 0.18,
                    "latest_eval_date": "2026-12-18",
                }
            ],
        },
        tau_bench_data=tau_data,
        terminal_bench_data={"status": "ok", "peak_sota": 68.2, "latest_eval_date": "2026-12-18"},
        marketplace_data={
            "status": "ok",
            "source_label_zh": "海外公开专家标注平台",
            "source_label_en": SOURCE_LABEL_EN,
            "active_projects_total": 378,
            "hourly_rate_usd": {},
        },
        snapshot_date="2026-12-24",
    )

    assert "SWE-rebench V2" in snap["benchmark_saturation"]["source_attribution"]
    assert "重点标注基准中上游报告标准误者" in snap["slope_sota_quadrant"]["methodology_note_zh"]
    assert "featured benchmarks reporting upstream error bars" in snap["slope_sota_quadrant"]["methodology_note_en"]

    near_sat = snap["saturation_quadrants"]["near_saturated"]
    custom = [x for x in near_sat if "Custom System" in x["name"]]
    assert len(custom) == 1
    assert custom[0]["consistency_decay"] is None

    climbing = snap["saturation_quadrants"]["climbing"]
    single = [x for x in climbing if x["id"] == "tau3_banking_single_model"]
    assert len(single) == 1
    assert single[0]["consistency_decay"]["best_pass_4"] == pytest.approx(35.05)

    assert "public overseas expert annotation" not in json.dumps(snap, ensure_ascii=False).lower()


# ---------------------------------------------------------------------------
# 2. Anti-silent-staleness cache fallback timestamps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_source_500_or_timeout_preserves_last_success_timestamp_and_cache(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "osworld_v2_last_ok.json"
    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(
        return_value={
            "releaseVersions": ["v2.1"],
            "defaultResultDatasetScope": "full",
            "datasetSize": 108,
            "updatedAt": "2026-12-10",
            "results": [
                {
                    "releaseVersion": "v2.1",
                    "datasetScope": "full",
                    "binaryAccuracy": 0.444,
                    "partialScore": 0.55,
                    "modelType": "e2e",
                    "date": "2026-12-10",
                }
            ],
        }
    )
    scraper = OSWorldV2Scraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"
    assert ok_res["last_success_date"] == "2026-12-12"
    assert ok_res["as_of"] == "2026-12-12"
    assert ok_res["fetched_at"]
    saved_before = cache_path.read_text(encoding="utf-8")

    # Simulate HTTP 500 / timeout on 2026-12-24
    mock_http.get_json = AsyncMock(side_effect=TimeoutError("HTTP 500 / timed out"))
    fb = await scraper.fetch(snapshot_date="2026-12-24")
    assert fb["status"] == "degraded_fallback"
    assert fb["is_stale_fallback"] is True
    assert fb["last_success_date"] == "2026-12-12"
    assert fb["as_of"] == "2026-12-12"
    assert fb["snapshot_date"] == "2026-12-12"
    assert fb["fetched_at"] == ok_res["fetched_at"]
    assert fb["fallback_attempt_date"] == "2026-12-24"
    # Disk cache MUST NOT be polluted by the failed run
    assert cache_path.read_text(encoding="utf-8") == saved_before

    # Defensive guard in save_json_cache also blocks writing degraded payloads
    save_json_cache(cache_path, fb)
    assert cache_path.read_text(encoding="utf-8") == saved_before


@pytest.mark.asyncio
async def test_ats_and_marketplace_fallback_preserve_real_timestamps(tmp_path: Path) -> None:
    ats_cache = tmp_path / "ats_last_ok.json"
    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(
        return_value={"jobs": [{"id": "j1", "title": "Post-Training Data Engineer", "departments": []}]}
    )
    ats = ATSJobsTracker(
        {"ats_jobs_tracker": {"enabled": True, "boards": [{"provider": "greenhouse", "slug": "demo", "org_group": "frontier_labs"}]}},
        http_client=mock_http,
        cache_path=ats_cache,
    )
    ok_ats = await ats.fetch_all(snapshot_date="2026-12-10", persist_db=False)
    assert ok_ats["status"] == "ok"
    assert ok_ats["last_success_date"] == "2026-12-10"
    assert ok_ats["fetched_at"]
    ats_disk = ats_cache.read_text(encoding="utf-8")

    mock_http.get_json = AsyncMock(return_value=None)
    fb_ats = await ats.fetch_all(snapshot_date="2026-12-24", persist_db=False)
    assert fb_ats["status"] == "degraded_fallback"
    assert fb_ats["is_stale_fallback"] is True
    assert fb_ats["last_success_date"] == "2026-12-10"
    assert fb_ats["as_of"] == "2026-12-10"
    assert fb_ats["snapshot_date"] == "2026-12-10"
    assert fb_ats["fallback_attempt_date"] == "2026-12-24"
    assert ats_cache.read_text(encoding="utf-8") == ats_disk

    # Marketplace fallback
    mkt_cache = tmp_path / "mkt_last_ok.json"
    mkt_cache.write_text(
        json.dumps(
            {
                "status": "ok",
                "snapshot_date": "2026-12-09",
                "last_success_date": "2026-12-09",
                "as_of": "2026-12-09",
                "fetched_at": "2026-12-09T01:00:00+00:00",
                "active_projects_total": 320,
                "hourly_rate_usd": {},
                "by_domain": [],
            }
        ),
        encoding="utf-8",
    )
    mock_http_mkt = MagicMock()
    mock_http_mkt.get = AsyncMock(return_value=None)
    mkt = ExpertMarketplaceTracker(
        {"expert_marketplace_tracker": {"enabled": True, "sitemap_url": "https://example.test/sitemap.xml"}},
        http_client=mock_http_mkt,
        cache_path=mkt_cache,
    )
    fb_mkt = await mkt.fetch(snapshot_date="2026-12-24", persist_db=False)
    assert fb_mkt["status"] == "degraded_fallback"
    assert fb_mkt["last_success_date"] == "2026-12-09"
    assert fb_mkt["snapshot_date"] == "2026-12-09"
    assert fb_mkt["source_label_en"] == "Public expert annotation marketplace"


def test_build_snapshot_preserves_degraded_source_real_date_and_source_health() -> None:
    snap = build_halflife_snapshot(
        epoch_data={"status": "ok", "snapshot_date": "2026-12-24", "last_success_date": "2026-12-24", "as_of": "2026-12-24"},
        eee_data={
            "status": "degraded_fallback",
            "is_stale_fallback": True,
            "degrade_reason": "HTTP 503",
            "snapshot_date": "2026-12-10",
            "last_success_date": "2026-12-10",
            "as_of": "2026-12-10",
            "fetched_at": "2026-12-10T01:00:00+00:00",
            "benchmarks": [],
        },
        snapshot_date="2026-12-24",
    )
    assert snap["snapshot_date"] == "2026-12-24"
    eee_blk = snap["p1_benchmarks"]["sources"]["every_eval_ever"]
    assert eee_blk["is_stale_fallback"] is True
    assert eee_blk["last_success_date"] == "2026-12-10"
    assert eee_blk["as_of"] == "2026-12-10"
    assert snap["source_health"]["oldest_source_date"] == "2026-12-10"
    assert any(d["source"] == "every_eval_ever" and d["last_success_date"] == "2026-12-10" for d in snap["source_health"]["degraded_sources"])


# ---------------------------------------------------------------------------
# 3. Observatory 4-gate validation & circuit breaker tests
# ---------------------------------------------------------------------------


def test_gate2_allows_10_of_12_and_blocks_core_source_failure() -> None:
    # 2 non-core degraded (10/12 ok) -> PASSES Gate 2
    snap_10 = _make_healthy_snapshot(degraded_bench=("lmarena", "cybergym"))
    errs, cov = validate_gate2_source_coverage(snap_10)
    assert errs == []
    assert cov["benchmark_sources_ok_count"] == 10

    # 3 non-core degraded (9/12 ok) -> HARD BLOCK
    snap_9 = _make_healthy_snapshot(degraded_bench=("lmarena", "cybergym", "kernelbench"))
    errs_9, _ = validate_gate2_source_coverage(snap_9)
    assert any("benchmark_coverage_below_threshold" in e for e in errs_9)

    # Core source (Epoch AI or EEE) degraded even with 11/12 ok -> HARD BLOCK
    snap_eee = _make_healthy_snapshot(degraded_bench=("every_eval_ever",))
    errs_eee, _ = validate_gate2_source_coverage(snap_eee)
    assert any("core_source_not_ok:every_eval_ever" in e for e in errs_eee)


def test_gate3_50_percent_drop_triggers_needs_human_but_still_opens_pr() -> None:
    baseline = _make_healthy_snapshot(
        snapshot_date="2026-12-20",
        median_25_26=4.1,
        ats_roles=120,
        marketplace_projects=380,
    )
    # 55% drop in ATS roles + 60% drop in marketplace projects
    dropped = _make_healthy_snapshot(
        snapshot_date="2026-12-24",
        median_25_26=4.1,
        ats_roles=50,
        marketplace_projects=150,
    )
    report = evaluate_observatory_gates(dropped, baseline)
    assert report["ok"] is True
    assert report["hard_blocked"] is False
    assert report["needs_human"] is True
    assert report["should_open_pr"] is True
    assert AUTO_DATA_REFRESH_LABEL in report["labels"]
    assert NEEDS_HUMAN_LABEL in report["labels"]
    assert len(report["anomaly_reasons"]) >= 2

    body = build_observatory_pr_body(dropped, report, elapsed_seconds=42.5)
    assert NEEDS_HUMAN_LABEL in body
    assert "TRIGGERED" in body


def test_gate3_median_duration_and_benchmark_count_and_100pct_jump_circuit_breakers() -> None:
    baseline = _make_healthy_snapshot(
        snapshot_date="2026-12-20",
        median_25_26=4.0,
        total_pct_benchmarks=36,
        ats_roles=100,
    )
    spiked = _make_healthy_snapshot(
        snapshot_date="2026-12-24",
        median_25_26=5.5,  # +37.5% > 30%
        total_pct_benchmarks=20,  # -44.4% > 25%
        ats_roles=220,  # +120% > 100%
    )
    anomalies = validate_gate3_anomaly_circuit_breaker(spiked, baseline)
    assert len(anomalies) == 3


def test_gate4_no_substantive_change_skips_pr_within_7d_and_opens_heartbeat_at_7d() -> None:
    baseline = _make_healthy_snapshot(snapshot_date="2026-12-20")
    # Same numbers 3 days later (only snapshot_date / generated_at / stalled_days changed)
    same_3d = _make_healthy_snapshot(snapshot_date="2026-12-23")
    same_3d["benchmark_saturation"]["swebench_summary"]["stalled_days"] = 304
    rep_3d = evaluate_observatory_gates(same_3d, baseline)
    assert rep_3d["ok"] is True
    assert rep_3d["should_open_pr"] is False
    assert rep_3d["diff"]["reason"] == "no_substantive_changes_within_7d"

    # Same numbers 7 days later -> heartbeat PR opened
    same_7d = _make_healthy_snapshot(snapshot_date="2026-12-27")
    rep_7d = evaluate_observatory_gates(same_7d, baseline)
    assert rep_7d["ok"] is True
    assert rep_7d["should_open_pr"] is True
    assert rep_7d["diff"]["reason"] == "heartbeat_refresh_7d"


def test_gate1_blocks_sanitization_and_drift_regressions() -> None:
    bad = _make_healthy_snapshot()
    bad["scope_note"]["en"] = bad["scope_note"]["en"].replace("pass⁴", "pass^4")
    bad["demand_signals_public"]["expert_marketplace"]["source_label_en"] = (
        "Public overseas expert annotation marketplace"
    )
    bad["saturation_quadrants"]["near_saturated"][0]["consistency_decay"] = {"best_pass_4": 35.1}
    errs = validate_gate1_schema_and_sanitization(bad)
    assert any("scope_note_contains_caret_pass" in e for e in errs)
    assert any("custom_system_tau3_has_consistency_decay" in e for e in errs)
    assert any("public_overseas_expert_annotation" in e for e in errs)


# ---------------------------------------------------------------------------
# 4. Observatory state persistence & Saturday 12:00 auto-resume selection
# ---------------------------------------------------------------------------


def test_observatory_state_stage_restore_and_any_conclusion_selection(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "epoch_benchmarks_last_ok.json").write_text('{"status":"ok"}', encoding="utf-8")
    (data_dir / "watermarks.json").write_text('{"labs":"2026-12-20"}', encoding="utf-8")
    reports_dir = data_dir / "reports" / "2026-12-20"
    reports_dir.mkdir(parents=True)
    (reports_dir / "intel_report_2026-12-20.json").write_text("{}", encoding="utf-8")

    staged = tmp_path / "staged"
    res = stage_state(data_dir, staged, include_reports=False)
    assert "cache/epoch_benchmarks_last_ok.json" in res["staged"]
    assert not (staged / "reports").exists()
    assert not (staged / "watermarks.json").exists()

    restored_dir = tmp_path / "restored"
    r = restore_state(staged, restored_dir)
    assert "cache/epoch_benchmarks_last_ok.json" in r["restored"]

    # allow_any_conclusion=True lets observatory-state restore caches from a Gate-2-failed run
    arts = [
        {
            "id": 10,
            "name": OBSERVATORY_STATE_ARTIFACT_NAME,
            "expired": False,
            "created_at": "2026-12-24T01:05:00Z",
            "workflow_run": {"id": 999, "head_branch": "main"},
        }
    ]
    run_map = {
        999: {
            "status": "completed",
            "conclusion": "failure",
            "head_branch": "main",
            "path": OBSERVATORY_WORKFLOW_PATH,
        }
    }
    assert (
        select_latest_state_run_id(
            arts,
            fetch_run=lambda rid: run_map.get(rid),
            artifact_name=OBSERVATORY_STATE_ARTIFACT_NAME,
            workflow_path=OBSERVATORY_WORKFLOW_PATH,
            allow_any_conclusion=False,
        )
        is None
    )
    assert (
        select_latest_state_run_id(
            arts,
            fetch_run=lambda rid: run_map.get(rid),
            artifact_name=OBSERVATORY_STATE_ARTIFACT_NAME,
            workflow_path=OBSERVATORY_WORKFLOW_PATH,
            allow_any_conclusion=True,
        )
        == 999
    )


def test_select_auto_resume_run_id_logic() -> None:
    wf_path = ".github/workflows/weekly-insights.yml"

    # Case 1: Today's 10:00 BJ scheduled run failed & has evidence artifact -> resume it
    runs_failed = [
        {
            "id": 5001,
            "event": "schedule",
            "status": "completed",
            "conclusion": "failure",
            "head_branch": "main",
            "path": wf_path,
            "created_at": "2026-12-26T02:01:00Z",  # 10:01 BJ
        }
    ]
    res = select_auto_resume_run_id(
        runs_failed,
        fetch_artifacts=lambda rid: [{"name": f"weekly-insights-{rid}", "expired": False, "size_in_bytes": 12345}],
        today_bj="2026-12-26",
    )
    assert res["run_id"] == 5001

    # Case 2: Already succeeded today -> skip
    runs_ok = runs_failed + [
        {
            "id": 5002,
            "event": "workflow_dispatch",
            "status": "completed",
            "conclusion": "success",
            "head_branch": "main",
            "path": wf_path,
            "created_at": "2026-12-26T02:45:00Z",
        }
    ]
    res_ok = select_auto_resume_run_id(
        runs_ok,
        fetch_artifacts=lambda rid: [{"name": f"weekly-insights-{rid}", "expired": False, "size_in_bytes": 12345}],
        today_bj="2026-12-26",
    )
    assert res_ok["run_id"] is None
    assert res_ok["reason"] == "already_succeeded_today"

    # Case 3: No evidence artifact -> skip
    res_no_art = select_auto_resume_run_id(
        runs_failed,
        fetch_artifacts=lambda rid: [],
        today_bj="2026-12-26",
    )
    assert res_no_art["run_id"] is None
    assert res_no_art["reason"] == "no_resumable_evidence_artifact"

    # Case 4: Already retried once (2 completed scheduled runs today) -> skip
    runs_two = runs_failed + [
        {
            "id": 5003,
            "event": "schedule",
            "status": "completed",
            "conclusion": "failure",
            "head_branch": "main",
            "path": wf_path,
            "created_at": "2026-12-26T04:01:00Z",
        }
    ]
    res_two = select_auto_resume_run_id(
        runs_two,
        fetch_artifacts=lambda rid: [{"name": f"weekly-insights-{rid}", "expired": False, "size_in_bytes": 12345}],
        today_bj="2026-12-26",
    )
    assert res_two["run_id"] is None
    assert res_two["reason"] == "auto_resume_already_attempted"
