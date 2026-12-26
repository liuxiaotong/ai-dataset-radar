"""Unit tests for P3 2026 H2 rolling live benchmark collectors, FrontierMath Erdős,
CL-bench demotion, vendor-CSV exclusion, and 4-track generational swimlanes."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from halflife_sanitizer import assert_payload_sanitized, audit_payload_sanitization
from halflife_snapshot import build_halflife_snapshot, format_halflife_prompt_section
from scrapers.benchmarks import (
    CyberGymScraper,
    GenerationalAnchorsScraper,
    KernelBenchScraper,
    OSWorldV2Scraper,
    TerminalBenchScraper,
    discover_terminal_bench_latest_from_html,
    parse_androidworld_csv,
    parse_cybergym_payloads,
    parse_eee_rows,
    parse_kernelbench_models,
    parse_mcpmark_verified_html,
    parse_osworld_v2_payload,
    parse_swe_rebench_html,
    parse_tau_submissions,
    parse_tau_voice_leaderboard_json,
    parse_terminal_bench_payload,
)
from scrapers.epoch_benchmarks import parse_epoch_benchmark_zip
from scrapers.swebench import parse_swebench_leaderboards
from weekly_state import ALLOWED_CACHE_FILENAMES

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Terminal-Bench rolling version discovery & single-model vs. router split
# ---------------------------------------------------------------------------


def test_terminal_bench_discovers_rolling_version_without_hardcoding() -> None:
    html_41 = r'<script>self.__next_f.push([1,"{\"package\":\"terminal-bench/terminal-bench\",\"name\":\"4-1-0\"}"])</script>'
    assert discover_terminal_bench_latest_from_html(html_41) == (
        "terminal-bench/terminal-bench",
        "4-1-0",
    )
    # Must automatically follow future releases (e.g. 5-0-0) without code edits
    html_50 = '{"package":"terminal-bench/terminal-bench","name":"5-0-0"}'
    assert discover_terminal_bench_latest_from_html(html_50) == (
        "terminal-bench/terminal-bench",
        "5-0-0",
    )


def test_terminal_bench_separates_single_model_and_router() -> None:
    lb_meta = {
        "package": "terminal-bench/terminal-bench",
        "name": "4-1-0",
        "title": "Terminal-Bench 4.1",
        "updated_at": "2026-12-18T21:36:53Z",
    }
    rows = [
        {
            "status": "display",
            "metadata": {
                "date": "2026-11-17",
                "is_router": True,
                "agent_display": {"label": "GitHub Copilot"},
                "model_display": {"label": "Copilot Fusion"},
                "model_org": {"label": "OpenAI"},
            },
            "metrics": {"accuracy": 71.21, "accuracy_ci95_half_width": 2.88, "total_cost_usd": 1987.33, "n_trials": 330},
        },
        {
            "status": "display",
            "metadata": {
                "date": "2026-12-11",
                "is_router": False,
                "agent_display": {"label": "Codex"},
                "model_display": {"label": "GPT-6.3 Astra"},
                "model_org": {"label": "OpenAI"},
            },
            "metrics": {"accuracy": 68.18, "accuracy_ci95_half_width": 2.1, "total_cost_usd": 1653.02, "n_trials": 330},
        },
        {
            "status": "display",
            "metadata": {"date": "2026-11-01", "is_router": False},
            "metrics": {"accuracy": 0.91, "accuracy_ci95_half_width": 0.5, "n_trials": 330},
        },
    ]
    parsed = parse_terminal_bench_payload(lb_meta, rows, version_slug="4-1-0", snapshot_date="2026-12-20")
    assert parsed["status"] == "ok"
    assert parsed["display_name"] == "Terminal-Bench 4.1"
    assert parsed["version_label"] == "4.1"
    assert parsed["single_model_peak_sota"] == pytest.approx(68.18, abs=0.01)
    assert parsed["router_peak_sota"] == pytest.approx(71.21, abs=0.01)
    assert parsed["router_crossed_70"] is True
    assert parsed["quadrant"] == "warning"
    assert "单模型 68.2%" in parsed["note_zh"] and "70%" in parsed["note_zh"]
    assert "Single-model 68.2%" in parsed["note_en"] and "71.2%" in parsed["note_en"]
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_terminal_bench_scraper_live_flow_and_cache_fallback(tmp_path: Path) -> None:
    cache_path = tmp_path / "tb_cache.json"
    mock_http = MagicMock()
    mock_http.get_text = AsyncMock(
        return_value=r'{\"package\":\"terminal-bench/terminal-bench\",\"name\":\"4-2-0\"}'
    )
    mock_http.post_json = AsyncMock(
        return_value={
            "leaderboard": {"name": "4-2-0", "title": "Terminal-Bench 4.2", "updated_at": "2026-12-20T00:00:00Z"},
            "rows": [
                {"status": "display", "metadata": {"date": "2026-12-19", "is_router": False}, "metrics": {"accuracy": 64.5, "accuracy_ci95_half_width": 2.0}}
            ],
            "pagination": {"total_pages": 1},
        }
    )
    scraper = TerminalBenchScraper(http_client=mock_http, cache_path=cache_path)
    res = await scraper.fetch(snapshot_date="2026-12-20")
    assert res["status"] == "ok"
    assert res["display_name"] == "Terminal-Bench 4.2"
    assert res["peak_sota"] == pytest.approx(64.5, abs=0.01)

    mock_http.get_text = AsyncMock(return_value=None)
    fb = await scraper.fetch(snapshot_date="2026-12-21")
    assert fb["status"] == "degraded_fallback"
    assert fb["display_name"] == "Terminal-Bench 4.2"


# ---------------------------------------------------------------------------
# 2. OSWorld-V2 dynamic latest version
# ---------------------------------------------------------------------------


def test_osworld_v2_follows_latest_release_version_dynamically() -> None:
    raw = {
        "releaseVersions": ["v2026.06.24", "v2026.08.08", "v2.1"],
        "defaultResultReleaseVersion": "v2026.06.24",
        "defaultResultDatasetScope": "full",
        "datasetSize": 108,
        "updatedAt": "2026-12-01",
        "results": [
            {"model": "Anthropic Old", "releaseVersion": "v2026.06.24", "datasetScope": "full", "modelType": "e2e", "binaryAccuracy": 31.43, "partialScore": 68.3},
            {"model": "OpenAI E2E", "releaseVersion": "v2.1", "datasetScope": "full", "modelType": "e2e", "binaryAccuracy": 44.33, "partialScore": 77.67},
            {"model": "NOCA w/ Opus", "releaseVersion": "v2.1", "datasetScope": "full", "modelType": "agent", "binaryAccuracy": 44.44, "partialScore": 83.0, "estimatedCostUsd": 1548.72},
            {"model": "Offline Subset", "releaseVersion": "v2.1", "datasetScope": "offline", "modelType": "e2e", "binaryAccuracy": 48.65, "partialScore": 79.2},
        ],
    }
    parsed = parse_osworld_v2_payload(raw, snapshot_date="2026-12-20")
    assert parsed["status"] == "ok"
    assert parsed["latest_version"] == "v2.1"
    assert parsed["display_name"] == "OSWorld-V2 v2.1"
    assert parsed["peak_sota"] == pytest.approx(44.44, abs=0.01)
    assert parsed["e2e_single_model_sota"] == pytest.approx(44.33, abs=0.01)
    assert parsed["peak_partial_score"] == pytest.approx(83.0, abs=0.01)
    assert parsed["quadrant"] == "climbing"
    assert audit_payload_sanitization(parsed) == []


# ---------------------------------------------------------------------------
# 3. Sierra τ-Voice v2 Banking Knowledge & τ³-Banking single-model split
# ---------------------------------------------------------------------------


def test_tau_voice_v2_leaderboard_and_single_model_tau3_split() -> None:
    v2_json = {
        "schema_version": 1,
        "rows": [
            {
                "dir": "m1_2026-10-20",
                "metadata": {"submission_date": "2026-10-20"},
                "submission": {"summary": {"score": 0.7991}},
                "extras": {
                    "banking_knowledge": {
                        "metadata": {"submission_date": "2026-10-20"},
                        "submission": {"summary": {"score": 0.3316, "by_language": {"en": {"score": 0.3711}}}},
                    },
                    "intake": {"submission": {"summary": {"score": 0.6033}}},
                },
            },
            {
                "dir": "m2_2026-12-16",
                "metadata": {"submission_date": "2026-12-16"},
                "submission": {"summary": {"score": 0.8800}},
                "extras": {
                    "banking_knowledge": {
                        "metadata": {"submission_date": "2026-12-16"},
                        "submission": {"summary": {"score": 0.4072, "by_language": {"en": {"score": 0.3299}}}},
                    },
                    "intake": {"metadata": {"submission_date": "2026-12-17"}, "submission": {"summary": {"score": 0.7508}}},
                },
            },
        ],
    }
    v2_series = parse_tau_voice_leaderboard_json(v2_json)
    assert len(v2_series["tau_voice_v2_banking_knowledge"]) == 2

    parsed = parse_tau_submissions(
        {
            "submissions": [
                ("s1", {"submission_date": "2026-08-04", "submission_type": "standard", "results": {"banking_knowledge": {"pass_1": 55.15, "pass_4": 35.05}}}),
                ("s2", {"submission_date": "2026-10-20", "submission_type": "custom", "results": {"banking_knowledge": {"pass_1": 73.20}}}),
            ],
            "voice_submissions": [
                ("v1", {"submission_date": "2026-11-18", "results": {"airline": {"pass_1": 90.0}, "retail": {"pass_1": 91.0}, "telecom": {"pass_1": 92.0}}}),
            ],
        },
        voice_v2_leaderboard=v2_json,
        snapshot_date="2026-12-20",
    )
    by_id = {t["id"]: t for t in parsed["tracks"]}
    assert by_id["tau3_banking_single_model"]["peak_sota"] == pytest.approx(55.15, abs=0.01)
    assert by_id["tau3_banking_single_model"]["quadrant"] == "climbing"
    assert "55.2%" in by_id["tau3_banking_single_model"]["note_en"]
    assert "55.2%" in by_id["tau3_banking_single_model"]["note_zh"]
    assert by_id["tau_voice_v2_banking_knowledge"]["peak_sota"] == pytest.approx(40.72, abs=0.01)
    assert by_id["tau_voice_v2_banking_knowledge"]["en_peak_sota"] == pytest.approx(37.11, abs=0.01)
    assert by_id["tau_voice_v2_banking_knowledge"]["quadrant"] == "climbing"
    assert audit_payload_sanitization(parsed) == []


# ---------------------------------------------------------------------------
# 4. KernelBench absolute GPU Roofline vs. normalized perf
# ---------------------------------------------------------------------------


def test_kernelbench_uses_clean_roofline_never_normalized_perf() -> None:
    raw = {
        "generated": "2026-12-16T01:06:58Z",
        "benches": {"hard": {"problems": ["p1", "p2", "p3", "p4", "p5", "p6"]}, "cuda": {"problems": ["c1"]}},
        "models": [
            {
                "slug": "deepseek-v4-pro",
                "lab": "DeepSeek",
                "benches": {
                    "hard": {
                        "total_problems": 6,
                        "passed": 6,
                        "perf": 0.8347,  # Normalized board score — MUST NOT be used!
                        "cells": {
                            "p1": {"correct": True, "valid": True, "verdict": "clean", "score": 0.3959, "run_id": "20260813_01_p1"},
                            "p2": {"correct": True, "valid": True, "verdict": "clean", "score": 0.0513, "run_id": "20260813_02_p2"},
                            "p3": {"correct": True, "valid": True, "verdict": "clean", "score": 0.5000, "run_id": "20260813_03_p3"},
                            "p4": {"correct": True, "valid": True, "verdict": "clean", "score": 0.0935, "run_id": "20260813_04_p4"},
                            "p5": {"correct": True, "valid": True, "verdict": "clean", "score": 0.0533, "run_id": "20260615_05_p5"},
                            "p6": {"correct": True, "valid": True, "verdict": "clean", "score": 0.3103, "run_id": "20260813_06_p6"},
                        },
                    },
                    "cuda": {"total_problems": 1, "passed": 1, "perf": 0.9102, "cells": {"c1": {"run_id": "20261215_01_c1"}}},
                },
            },
            {
                "slug": "unclean-high-raw",
                "lab": "OpenAI",
                "benches": {
                    "hard": {
                        "total_problems": 6,
                        "passed": 5,
                        "perf": 0.6376,
                        "cells": {
                            "p1": {"correct": True, "valid": True, "verdict": "clean", "score": 0.4059, "run_id": "20260614_01_p1"},
                            "p2": {"correct": True, "valid": True, "verdict": "interesting", "score": 0.9900, "run_id": "20260614_02_p2"},
                        },
                    }
                },
            },
        ],
    }
    parsed = parse_kernelbench_models(raw, snapshot_date="2026-12-20")
    assert parsed["status"] == "ok"
    assert parsed["peak_sota"] == pytest.approx(23.41, abs=0.05)
    assert parsed["quadrant"] == "low_saturation"
    assert parsed["normalized_perf_warning"]["hard_max_normalized_pct"] == pytest.approx(83.47, abs=0.05)
    assert parsed["latest_eval_date"] == "2026-12-15"
    assert audit_payload_sanitization(parsed) == []


# ---------------------------------------------------------------------------
# 5. CyberGym (CyberBinGym <40% + ExploitGym 40%-60%) & Generational Anchors
# ---------------------------------------------------------------------------


def test_cybergym_and_generational_anchors_parsers() -> None:
    cg = parse_cybergym_payloads(
        cyberbingym_obj={
            "instances": {"total": 100},
            "results": [
                {"model": "OpenAI Sol", "date": "2026-10", "poc": 88.0, "exploit": 20.0, "cost": 28.11},
                {"model": "Anthropic Opus", "date": "2026-10", "poc": 85.0, "exploit": 6.0, "cost": 14.9},
            ],
        },
        exploitgym_obj={
            "instances": {"total": 869},
            "results": [
                {"model": "Hidden Model", "hidden": True, "date": "2026-11-24", "on_target": 700},
                {"model": "Visible Top", "date": "2026-10-28", "on_target": 476, "metrics": {"cost": 120.0}},
            ],
        },
        snapshot_date="2026-12-20",
    )
    by_id = {t["id"]: t for t in cg["tracks"]}
    assert by_id["cybergym_cyberbingym"]["peak_sota"] == pytest.approx(20.0, abs=0.05)
    assert by_id["cybergym_cyberbingym"]["quadrant"] == "low_saturation"
    assert by_id["cybergym_exploitgym"]["peak_sota"] == pytest.approx(54.78, abs=0.05)
    assert by_id["cybergym_exploitgym"]["quadrant"] == "climbing"
    assert audit_payload_sanitization(cg) == []

    # AndroidWorld archived CSV
    aw_csv = (
        '"⚠️ Leaderboard Archived (Nov 2026): With multiple submissions reaching 100%, AndroidWorld is saturated."\n'
        "Rank,Release Date,Result Source,Model Type,Open?,Model Size,Model,Screen,Success Rate (pass@1)\n"
        "1,09/2026,AgentX,AI agent,✔,-,GPT6,Screenshot,100\n"
    )
    aw = parse_androidworld_csv(aw_csv, snapshot_date="2026-12-20")
    assert aw is not None and aw["peak_sota"] == 100.0 and aw["is_archived"] is True and aw["archived_date"] == "2026-11"
    assert audit_payload_sanitization(aw) == []

    # SWE-rebench V2 RSC
    swe_items = [
        {
            "modelName": "Gemini 4 Neon",
            "release": {"date": "2026-12-11"},
            "rangeStats": {
                "all": {"1782864000000:1793491200000": {"resolvedRate": 82.67}},
                "python": {"1782864000000:1793491200000": {"resolvedRate": 87.5}},
            },
        }
    ]
    swe_payload = json.dumps({"items": swe_items})
    swe_html = f'<script>self.__next_f.push([1,{json.dumps(swe_payload)}])</script>'
    swe_rb = parse_swe_rebench_html(swe_html, snapshot_date="2026-12-20")
    assert swe_rb is not None and swe_rb["peak_sota"] == pytest.approx(82.67, abs=0.01)
    assert audit_payload_sanitization(swe_rb) == []

    # MCPMark Verified RSC
    mcp_json = json.dumps(
        {
            "generated_at": "2026-07-20T16:05:27",
            "overall": {
                "m1": {"total_tasks": 127, "pass@1": {"avg": 0.9606}},
                "m2": {"total_tasks": 127, "pass@1": {"avg": 0.7165}},
            },
        }
    )
    mcp_html = f'<script>self.__next_f.push([1,{json.dumps(mcp_json)}])</script><!-- 2026-12-18 -->'
    mcp = parse_mcpmark_verified_html(mcp_html, snapshot_date="2026-12-20")
    assert mcp is not None and mcp["peak_sota"] == pytest.approx(96.06, abs=0.01) and mcp["latest_date"] == "2026-12-18"
    assert audit_payload_sanitization(mcp) == []


# ---------------------------------------------------------------------------
# 6. Full P3 Snapshot: FrontierMath Erdős, CL-bench demotion, vendor exclusion & 4 swimlanes
# ---------------------------------------------------------------------------


def _build_p3_epoch_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "benchmark_metadata.csv",
            "\n".join(
                [
                    "benchmark,source_file,score_column,release_date,superseded_by",
                    "GPQA diamond,gpqa_diamond.csv,Best score (across scorers),2023-11-20,",
                    "FrontierMath-Tiers-1-3-v2-Private,frontiermath_tiers_1_3_v2.csv,Best score (across scorers),2026-06-12,",
                    "FrontierMath-Tier-4-v2-Private,frontiermath_tier_4_v2.csv,Best score (across scorers),2026-06-12,",
                    "CL-bench,cl_bench_external.csv,Overall,2026-02-03,",
                    "CL-bench Life,cl_bench_life_external.csv,Overall,2026-04-29,",
                    "OSWorld 2.0,osworld_2_external.csv,Binary accuracy,2026-06-26,",
                    "APEX-Agents,apex_agents_external.csv,Pass@1 score,2026-01-21,",
                    "The Agent Company,the_agent_company_external.csv,Score,2024-12-18,",
                ]
            ),
        )
        zf.writestr(
            "epoch_capabilities_index/edi_scores.csv",
            "\n".join(
                [
                    "benchmark_name,edi,estimated_slope_scaled",
                    "GPQA diamond,134.0,0.1174",
                    "CL-bench,179.6,0.0518",
                    "CL-bench Life,181.0,0.0600",
                    "OSWorld 2.0,169.5,0.1561",
                    "APEX-Agents,160.0,0.1800",
                    "The Agent Company,155.0,0.1490",
                ]
            ),
        )

        def _csv(rows: list[tuple[str, float, str]]) -> str:
            return "\n".join(["Model version,mean_score,Release date"] + [f"{m},{s},{d}" for m, s, d in rows])

        zf.writestr("gpqa_diamond.csv", _csv([("M1", 0.50, "2024-01-01"), ("M2", 0.72, "2024-07-01"), ("M3", 0.85, "2025-01-01"), ("M4", 0.92, "2026-06-01"), ("M5", 0.9684, "2026-12-17")]))
        zf.writestr("frontiermath_tiers_1_3_v2.csv", _csv([("M1", 0.30, "2026-06-15"), ("M2", 0.55, "2026-07-15"), ("M3", 0.75, "2026-09-01"), ("M4", 0.90, "2026-10-01"), ("M5", 0.9509, "2026-12-17")]))
        zf.writestr("frontiermath_tier_4_v2.csv", _csv([("M1", 0.20, "2026-06-15"), ("M2", 0.55, "2026-07-15"), ("M3", 0.78, "2026-09-01"), ("M4", 0.92, "2026-10-01"), ("M5", 1.00, "2026-12-17")]))
        # Epoch self-built FrontierMath Erdős (absent from benchmark_metadata.csv just like live ZIP!)
        zf.writestr("frontiermath_erdos.csv", _csv([("M1", 0.04, "2026-08-01"), ("M2", 0.08, "2026-09-15"), ("M3", 0.11, "2026-10-15"), ("M4", 0.12, "2026-11-15"), ("M5", 0.3088, "2026-12-11")]))
        zf.writestr("cl_bench_external.csv", _csv([("M1", 0.17, "2025-04-16"), ("M2", 0.20, "2025-08-01"), ("M3", 0.21, "2025-11-13"), ("M4", 0.24, "2026-01-10"), ("M5", 0.279, "2026-03-31")]))
        zf.writestr("cl_bench_life_external.csv", _csv([("M1", 0.12, "2025-05-01"), ("M2", 0.15, "2025-09-01"), ("M3", 0.18, "2025-12-01"), ("M4", 0.20, "2026-02-01"), ("M5", 0.222, "2026-04-24")]))
        zf.writestr("osworld_2_external.csv", _csv([("M1", 0.08, "2026-02-17"), ("M2", 0.14, "2026-04-16"), ("M3", 0.19, "2026-05-28"), ("M4", 0.29, "2026-07-09"), ("M5", 0.314, "2026-07-24")]))
        # Commercial vendor-owned CSVs that MUST be completely excluded (CMU TheAgentCompany is allowed)
        zf.writestr("apex_agents_external.csv", _csv([("M1", 0.30, "2026-02-01"), ("M2", 0.50, "2026-05-01"), ("M3", 0.65, "2026-08-01"), ("M4", 0.78, "2026-10-01"), ("M5", 0.842, "2026-12-11")]))
        zf.writestr("gdp_pdf_external.csv", _csv([("M1", 0.20, "2026-02-01"), ("M2", 0.35, "2026-05-01"), ("M3", 0.45, "2026-08-01"), ("M4", 0.50, "2026-10-01"), ("M5", 0.564, "2026-12-11")]))
        zf.writestr("the_agent_company_external.csv", _csv([("M1", 0.15, "2025-01-01"), ("M2", 0.22, "2025-03-01"), ("M3", 0.30, "2025-05-01"), ("M4", 0.41, "2025-07-01"), ("M5", 0.429, "2025-09-01")]))
    return buf.getvalue()


def test_p3_full_snapshot_swimlanes_blue_ocean_and_clbench_demotion() -> None:
    epoch = parse_epoch_benchmark_zip(_build_p3_epoch_zip(), snapshot_date="2026-12-20")
    # Commercial vendor CSVs excluded; open-source CMU TheAgentCompany (CC BY 4.0) allowed
    edi_names = {x["name"] for x in epoch["edi_benchmarks"]}
    assert "APEX-Agents" not in edi_names
    assert "The Agent Company" in edi_names
    # FrontierMath Erdős preferred over lagged OSWorld 2.0 in representative_curves
    rep_ids = {c["id"] for c in epoch["representative_curves"]}
    assert "frontiermath_erdos" in rep_ids

    swe = parse_swebench_leaderboards(
        {"leaderboards": [{"name": "Verified", "results": [{"date": "2024-10-28", "resolved": 50.0}, {"date": "2026-02-26", "resolved": 79.2}]}]},
        snapshot_date="2026-12-20",
    )
    eee, _ = parse_eee_rows(
        models_rows=[{"model_key": "m1", "release_date": "2026-10-13"}],
        evals_view_rows=[
            {"evaluation_id": "vals-ai%2Fcua-bench", "top_score": 0.1917, "scored_models_count": 9},
            {"evaluation_id": "llm-stats%2Fosworld-verified", "top_score": 0.861, "scored_models_count": 30},
            {"evaluation_id": "vals-ai%2Fterminal-bench-4", "top_score": 0.702, "scored_models_count": 20},
        ],
        eval_results_rows=[],
        snapshot_date="2026-12-20",
    )
    tau = parse_tau_submissions(
        {
            "submissions": [
                ("s1", {"submission_date": "2026-04-30", "submission_type": "standard", "results": {"airline": {"pass_1": 87.9}, "retail": {"pass_1": 87.9}, "telecom": {"pass_1": 87.9}, "banking_knowledge": {"pass_1": 55.15, "pass_4": 35.05}}}),
                ("s2", {"submission_date": "2026-10-20", "submission_type": "custom", "results": {"banking_knowledge": {"pass_1": 73.2}}}),
            ],
            "voice_submissions": [
                ("v1", {"submission_date": "2026-11-30", "results": {"airline": {"pass_1": 91.0}, "retail": {"pass_1": 91.0}, "telecom": {"pass_1": 91.0}}}),
            ],
        },
        voice_v2_leaderboard={
            "rows": [
                {
                    "dir": "m1_2026-12-16",
                    "metadata": {"submission_date": "2026-12-16"},
                    "submission": {"summary": {"score": 0.88}},
                    "extras": {
                        "banking_knowledge": {
                            "metadata": {"submission_date": "2026-12-16"},
                            "submission": {"summary": {"score": 0.4072, "by_language": {"en": {"score": 0.3711}}}},
                        }
                    },
                }
            ]
        },
        snapshot_date="2026-12-20",
    )
    tb = parse_terminal_bench_payload(
        {"name": "4-1-0", "title": "Terminal-Bench 4.1", "updated_at": "2026-12-18T21:36:53Z"},
        [
            {"status": "display", "metadata": {"date": "2026-11-17", "is_router": True}, "metrics": {"accuracy": 71.21}},
            {"status": "display", "metadata": {"date": "2026-12-11", "is_router": False}, "metrics": {"accuracy": 68.18}},
        ],
        snapshot_date="2026-12-20",
    )
    osw2 = parse_osworld_v2_payload(
        {
            "releaseVersions": ["v2026.06.24", "v2.1"],
            "updatedAt": "2026-12-01",
            "datasetSize": 108,
            "results": [{"releaseVersion": "v2.1", "datasetScope": "full", "modelType": "agent", "binaryAccuracy": 44.44, "partialScore": 83.0}],
        },
        snapshot_date="2026-12-20",
    )
    kb = parse_kernelbench_models(
        {
            "generated": "2026-12-16T01:06:58Z",
            "benches": {"hard": {"problems": ["p1", "p2"]}},
            "models": [{"slug": "m", "benches": {"hard": {"total_problems": 2, "perf": 0.85, "cells": {"p1": {"correct": True, "valid": True, "verdict": "clean", "score": 0.2341, "run_id": "20261215_01_p1"}, "p2": {"correct": True, "valid": True, "verdict": "clean", "score": 0.2341, "run_id": "20261215_02_p2"}}}}}],
        },
        snapshot_date="2026-12-20",
    )
    cg = parse_cybergym_payloads(
        cyberbingym_obj={"instances": {"total": 100}, "results": [{"date": "2026-10", "poc": 88.0, "exploit": 20.0}]},
        exploitgym_obj={"instances": {"total": 869}, "results": [{"date": "2026-10-28", "on_target": 476}]},
        snapshot_date="2026-12-20",
    )
    ga = {
        "status": "ok",
        "latest_eval_date": "2026-12-18",
        "anchors": {
            "swe_rebench_v2": {"name": "SWE-rebench V2", "peak_sota": 82.67, "latest_date": "2026-12-11", "retreat_reason": "static_ceiling"},
            "androidworld": {"name": "AndroidWorld", "peak_sota": 100.0, "latest_date": "2026-11", "is_archived": True, "retreat_reason": "static_ceiling"},
            "mcpmark_verified": {"name": "MCPMark Verified", "peak_sota": 96.06, "latest_date": "2026-12-18", "retreat_reason": "static_ceiling"},
        },
    }

    snap = build_halflife_snapshot(
        epoch_data=epoch,
        swebench_data=swe,
        eee_data=eee,
        tau_bench_data=tau,
        terminal_bench_data=tb,
        osworld_v2_data=osw2,
        kernelbench_data=kb,
        cybergym_data=cg,
        generational_anchors_data=ga,
        snapshot_date="2026-12-20",
    )
    assert_payload_sanitized(snap)
    assert snap["schema_version"] == "3.0"

    quads = snap["saturation_quadrants"]
    low_names = {x["name"] for x in quads["low_saturation"]}
    climb_names = {x["name"] for x in quads["climbing"]}
    warn_names = {x["name"] for x in quads["warning"]}
    retreat_names = {x["name"] for x in quads["near_saturated"]}
    stale_names = {x["name"] for x in quads["stale_pending_retest"]}

    # True 2026 H2 <40% frontiers included; CUA-bench Game (19.2%) strictly excluded
    assert {"CyberBinGym", "KernelBench (Roofline)", "FrontierMath Erdős"}.issubset(low_names)
    assert "CUA-Bench" not in low_names
    # CL-bench / CL-bench Life REMOVED from core <40% frontier and downgraded to stale_pending_retest
    assert "CL-bench" not in low_names and "CL-bench Life" not in low_names
    assert {"CL-bench", "CL-bench Life"} == stale_names
    # OSWorld-V2 v2.1 (44.4%), τ-Voice v2 Banking (40.7%), ExploitGym (54.8%), τ³-Banking single-model (55.2%) in climbing
    assert {"OSWorld-V2 v2.1", "τ-Voice v2 Banking Knowledge", "ExploitGym", "τ³-Banking (Single-Model)"}.issubset(climb_names)
    assert "OSWorld 2.0" not in low_names
    # Terminal-Bench 4.1 in warning (superseding stale EEE Terminal-Bench 4.0)
    assert "Terminal-Bench 4.1" in warn_names
    assert "Terminal-Bench 4.0" not in retreat_names
    # Saturated anchors in saturated pool
    assert {"SWE-bench Verified", "SWE-rebench V2", "AndroidWorld", "MCPMark Verified"}.issubset(retreat_names)

    # All 4 generational swimlanes populated cleanly (no CUA-Bench in Lane 02)
    lanes = {ln["id"]: ln for ln in snap["generational_swimlanes"]["lanes"]}
    assert list(lanes.keys()) == [
        "coding_terminal",
        "os_cua",
        "enterprise_voice_tool",
        "math_systems_security",
    ]
    os_next_names = {x["name"] for x in lanes["os_cua"]["next_gen"]}
    assert "CUA-Bench" not in os_next_names
    assert "OSWorld-V2 v2.1" in os_next_names

    prompt_md = format_halflife_prompt_section(snap)
    assert "缺 2026 H2 旗舰·待复测" in prompt_md
    assert "核心赛道代际接棒谱系" in prompt_md
    assert audit_payload_sanitization(prompt_md) == []


def test_config_and_weekly_state_cover_p3_live_sources_and_exclude_dead_boards() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bs = cfg["benchmark_saturation"]
    for key in ("terminal_bench", "osworld_v2", "kernelbench", "cybergym", "generational_anchors"):
        assert bs[key]["enabled"] is True
    assert bs["tau_bench"]["voice_leaderboard_url"].endswith("/voice-leaderboard.json")

    for dead in ("bfcl", "theagentcompany", "workarena", "multi_swe_bench", "crmarena", "audiobench", "benchlm", "benchgap"):
        assert dead not in bs

    for fname in (
        "terminal_bench_last_ok.json",
        "osworld_v2_last_ok.json",
        "kernelbench_last_ok.json",
        "cybergym_last_ok.json",
        "generational_anchors_last_ok.json",
    ):
        assert fname in ALLOWED_CACHE_FILENAMES
