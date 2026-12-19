"""Comprehensive unit tests for P1 Batch 1 frontier benchmark collectors,
time-series metrics, graceful cache fallback, snapshot integration, and weekly_state."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from halflife_sanitizer import assert_payload_sanitized, audit_payload_sanitization
from halflife_snapshot import build_halflife_snapshot, format_halflife_prompt_section
from scrapers.benchmarks import (
    ARCPrizeScraper,
    EveryEvalEverScraper,
    LiveBenchScraper,
    LMArenaScraper,
    TauBenchScraper,
    build_model_release_dates_table,
    discover_livebench_v2_releases_from_js,
    lookup_model_release_date,
    parse_arc_prize_data,
    parse_eee_parquet_bytes,
    parse_eee_rows,
    parse_livebench_v2_releases,
    parse_lmarena_tables,
    parse_tau_submissions,
)
from weekly_state import ALLOWED_CACHE_FILENAMES, restore_state, stage_state


def _to_parquet_bytes(rows: list[dict]) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Every Eval Ever (MIT) + global model_release_dates dimension table
# ---------------------------------------------------------------------------


def test_eee_builds_model_release_dates_and_sanitized_curated_benchmarks() -> None:
    models_rows = [
        {"model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "display_name": "GPT-5", "release_date": "2026-07-01"},
        {"model_key": "anthropic/claude-fable-5-2", "model_id": "anthropic/claude-fable-5-2", "display_name": "Claude Fable 5.2", "release_date": "2026-11-09"},
        {"model_key": "google/gemini-4-neon", "model_id": "google/gemini-4-neon", "display_name": "Gemini 4 Neon", "release_date": "2026-11-18"},
        {"model_key": "undated/model-x", "model_id": "undated/model-x", "display_name": "Model X", "release_date": None},
    ]
    evals_view_rows = [
        {"evaluation_id": "vals-ai%2Fcua-bench", "canonical_display_name": "CUA-Bench", "primary_category": "multimodal", "is_slice": False, "scored_models_count": 9, "top_score": 0.1917, "saturation": {"index": 0.12}},
        {"evaluation_id": "vals-ai%2Fhlab", "canonical_display_name": "HLAB Legal", "primary_category": "legal", "is_slice": False, "scored_models_count": 30, "top_score": 0.2792, "saturation": {"index": 0.18}},
        {"evaluation_id": "vals-ai%2Ffinance-agent", "canonical_display_name": "Finance Agent", "primary_category": "knowledge", "is_slice": False, "scored_models_count": 86, "top_score": 0.6947, "saturation": {"index": 0.45}},
        {"evaluation_id": "artificial-analysis-llms%2Fhle", "canonical_display_name": "HLE", "primary_category": "knowledge", "is_slice": False, "scored_models_count": 534, "top_score": 0.7428, "saturation": {"index": 0.55}},
        {"evaluation_id": "artificial-analysis-llms%2Fgpqa", "canonical_display_name": "GPQA", "primary_category": "natural_sciences", "is_slice": False, "scored_models_count": 508, "top_score": 0.963, "saturation": {"index": 0.97}},
    ]
    eval_results_rows = [
        # Finance Agent (40%-70% climbing band): 55.0% before 2026-09-19 -> 69.47% in Nov (+14.47pp)
        {"evaluation_id": "vals-ai%2Ffinance-agent", "model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "score": 0.55, "score_canonical": 0.55, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-07-10", "collection_id": "vals"},
        {"evaluation_id": "vals-ai%2Ffinance-agent", "model_key": "anthropic/claude-fable-5-2", "model_id": "anthropic/claude-fable-5-2", "score": 0.6947, "score_canonical": 0.6947, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-11-12", "collection_id": "vals"},
        # HLE (>=70% near_saturated under unified 70% threshold): 59.1% -> 74.28% (+15.18pp)
        {"evaluation_id": "artificial-analysis-llms%2Fhle", "model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "score": 0.591, "score_canonical": 0.591, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-07-10", "collection_id": "aa"},
        {"evaluation_id": "artificial-analysis-llms%2Fhle", "model_key": "anthropic/claude-fable-5-2", "model_id": "anthropic/claude-fable-5-2", "score": 0.7428, "score_canonical": 0.7428, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-11-12", "collection_id": "aa"},
        # Non-headline row with inflated score must be ignored
        {"evaluation_id": "artificial-analysis-llms%2Fhle", "model_key": "google/gemini-4-neon", "model_id": "google/gemini-4-neon", "score": 0.99, "score_canonical": 0.99, "lower_is_better": False, "is_slice": False, "is_headline": False, "evaluation_timestamp": "2026-12-01", "collection_id": "aa"},
        # Forbidden BenchLM collection row must be ignored
        {"evaluation_id": "artificial-analysis-llms%2Fhle", "model_key": "google/gemini-4-neon", "model_id": "google/gemini-4-neon", "score": 0.99, "score_canonical": 0.99, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-12-01", "collection_id": "benchlm_nc"},
        # CUA-Bench (video-game benchmark: MUST be excluded from curated list)
        {"evaluation_id": "vals-ai%2Fcua-bench", "model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "score": 0.1917, "score_canonical": 0.1917, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-08-01", "collection_id": "vals"},
        # HLAB Legal (<40% low saturation, attributed to Vals AI)
        {"evaluation_id": "vals-ai%2Fhlab", "model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "score": 0.2792, "score_canonical": 0.2792, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-08-01", "collection_id": "vals"},
        # GPQA (>=70% near_saturated)
        {"evaluation_id": "artificial-analysis-llms%2Fgpqa", "model_key": "openai/gpt-5", "model_id": "openai/gpt-5", "score": 0.963, "score_canonical": 0.963, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-07-05", "collection_id": "aa"},
    ]

    summary, release_map = parse_eee_parquet_bytes(
        models_bytes=_to_parquet_bytes(models_rows),
        evals_view_bytes=_to_parquet_bytes(evals_view_rows),
        eval_results_bytes=_to_parquet_bytes(eval_results_rows),
        snapshot_meta={"built_at": "2026-12-19T00:00:00Z"},
        snapshot_date="2026-12-19",
    )

    assert summary["status"] == "ok"
    assert summary["license"] == "CC BY 4.0"
    assert summary["source_attribution"] == "Every Eval Ever (CC BY 4.0)"
    assert summary["model_release_dates_meta"]["dated_models_count"] == 3
    assert summary["model_release_dates_meta"]["total_models_count"] == 4
    assert lookup_model_release_date("gemini-4-neon", release_map) == "2026-11-18"
    assert lookup_model_release_date("claude-fable-5.2-max-effort", release_map) == "2026-11-09"

    by_id = {b["id"]: b for b in summary["benchmarks"]}
    assert "eee_cua_bench" not in by_id, "CUA-bench Game must never be curated as Desktop CUA"
    assert by_id["eee_hlab_legal"]["quadrant"] == "low_saturation"
    assert by_id["eee_hlab_legal"]["peak_sota"] == pytest.approx(27.92, abs=0.05)
    assert by_id["eee_hlab_legal"]["source_label"] == "Vals AI"
    assert by_id["eee_finance_agent"]["quadrant"] == "warning"
    assert by_id["eee_finance_agent"]["source_label"] == "Vals AI"
    assert by_id["eee_finance_agent"]["peak_sota"] == pytest.approx(69.47, abs=0.05)
    assert by_id["eee_hle"]["quadrant"] == "near_saturated"
    assert by_id["eee_hle"]["peak_sota"] == pytest.approx(74.28, abs=0.05)
    assert by_id["eee_hle"]["slope_3m_pp"] == pytest.approx(15.18, abs=0.05)
    assert by_id["eee_gpqa_diamond"]["quadrant"] == "near_saturated"

    # Zero company names or model orgs leaked in external summary
    assert audit_payload_sanitization(summary) == []


@pytest.mark.asyncio
async def test_eee_scraper_graceful_fallback_on_network_error(tmp_path: Path) -> None:
    cache_path = tmp_path / "eee_last_ok.json"
    dates_cache = tmp_path / "eee_dates.json"
    models_b = _to_parquet_bytes(
        [{"model_key": "m1", "model_id": "m1", "display_name": "M1", "release_date": "2026-06-01"}]
    )
    evals_b = _to_parquet_bytes(
        [{"evaluation_id": "vals-ai%2Fhlab", "canonical_display_name": "HLAB Legal", "primary_category": "legal", "is_slice": False, "scored_models_count": 5, "top_score": 0.279, "saturation": None}]
    )
    results_b = _to_parquet_bytes(
        [{"evaluation_id": "vals-ai%2Fhlab", "model_key": "m1", "model_id": "m1", "score": 0.279, "score_canonical": 0.279, "lower_is_better": False, "is_slice": False, "is_headline": True, "evaluation_timestamp": "2026-06-02", "collection_id": "vals"}]
    )

    async def fake_get(url: str, **kw):
        if "snapshot_meta" in url:
            return b'{"built_at":"2026-12-12"}'
        if "models.parquet" in url:
            return models_b
        if "evals_view" in url:
            return evals_b
        return results_b

    mock_http = MagicMock()
    mock_http.get = AsyncMock(side_effect=fake_get)
    scraper = EveryEvalEverScraper(
        http_client=mock_http, cache_path=cache_path, release_dates_cache_path=dates_cache
    )
    res_ok = await scraper.fetch(snapshot_date="2026-12-12")
    assert res_ok["status"] == "ok"
    assert cache_path.is_file() and dates_cache.is_file()

    # Simulate timeout / outage -> loads cache cleanly
    mock_http.get = AsyncMock(side_effect=asyncio.TimeoutError())
    res_fb = await scraper.fetch(snapshot_date="2026-12-19")
    assert res_fb["status"] == "degraded_fallback"
    assert res_fb["is_stale_fallback"] is True
    assert scraper.last_model_release_dates.get("m1") == "2026-06-01"
    assert audit_payload_sanitization(res_fb) == []


# ---------------------------------------------------------------------------
# 2. ARC Prize (v1 / v2 / v3 strict non-adapter comparable compression)
# ---------------------------------------------------------------------------


def test_arc_prize_excludes_provider_adapter_and_verifies_compression() -> None:
    models = [
        {"id": "human_baseline", "providerId": "Human", "displayName": "Human", "modelReleaseDate": "2024-01-01"},
        {"id": "m_v1_50", "providerId": "OpenAI", "displayName": "OpenAI A", "modelReleaseDate": "2024-11-03"},
        {"id": "m_v1_70", "providerId": "Anthropic", "displayName": "Anthropic B", "modelReleaseDate": "2024-12-20"},
        {"id": "m_v1_peak", "providerId": "OpenAI", "displayName": "OpenAI C", "modelReleaseDate": "2026-06-09"},
        {"id": "m_v2_50", "providerId": "DeepMind", "displayName": "Gemini A", "modelReleaseDate": "2025-12-04"},
        {"id": "m_v2_70", "providerId": "DeepMind", "displayName": "Gemini B", "modelReleaseDate": "2026-02-03"},
        {"id": "m_v2_peak", "providerId": "OpenAI", "displayName": "GPT D", "modelReleaseDate": "2026-11-17"},
        {"id": "m_v3_50", "providerId": "OpenAI", "displayName": "GPT E", "modelReleaseDate": "2026-09-02"},
        {"id": "m_v3_70", "providerId": "Anthropic", "displayName": "Claude F", "modelReleaseDate": "2026-11-09"},
        {"id": "m_v3_peak", "providerId": "OpenAI", "displayName": "GPT G", "modelReleaseDate": "2026-12-11"},
        {"id": "m_v3_provider-adapter-high", "providerId": "OpenAI", "displayName": "GPT - Provider Adapter", "modelReleaseDate": "2026-09-02"},
    ]
    evals = [
        {"datasetId": "v1_Semi_Private", "modelId": "human_baseline", "score": 0.99},
        {"datasetId": "v1_Semi_Private", "modelId": "m_v1_50", "score": 0.56},
        {"datasetId": "v1_Semi_Private", "modelId": "m_v1_70", "score": 0.757},
        {"datasetId": "v1_Semi_Private", "modelId": "m_v1_peak", "score": 0.985},
        {"datasetId": "v2_Semi_Private", "modelId": "m_v2_50", "score": 0.54},
        {"datasetId": "v2_Semi_Private", "modelId": "m_v2_70", "score": 0.729},
        {"datasetId": "v2_Semi_Private", "modelId": "m_v2_peak", "score": 0.9583},
        {"datasetId": "v3_Semi_Private", "modelId": "m_v3_50", "score": 0.6275},
        {"datasetId": "v3_Semi_Private", "modelId": "m_v3_70", "score": 0.8117},
        {"datasetId": "v3_Semi_Private", "modelId": "m_v3_peak", "score": 0.8296},
        # Provider adapter 100% on day 0 MUST be excluded!
        {"datasetId": "v3_Semi_Private", "modelId": "m_v3_provider-adapter-high", "score": 1.0},
    ]

    parsed = parse_arc_prize_data(evals, models, [{"id": "v1_Semi_Private"}], snapshot_date="2026-12-19")
    assert parsed["status"] == "ok"
    assert parsed["excluded_provider_adapter_total"] == 1
    assert parsed["excluded_human_total"] == 1

    gens = {g["generation"]: g for g in parsed["generations"]}
    assert gens["v1"]["days_50_to_70"] == 47
    assert gens["v1"]["months_50_to_70"] == pytest.approx(1.5, abs=0.1)
    assert gens["v2"]["days_50_to_70"] == 61
    assert gens["v2"]["months_50_to_70"] == pytest.approx(2.0, abs=0.1)
    assert gens["v3"]["days_50_to_70"] == 68
    assert gens["v3"]["months_50_to_70"] == pytest.approx(2.2, abs=0.1)
    assert gens["v3"]["peak_sota"] == pytest.approx(82.96, abs=0.01)
    assert gens["v3"]["slope_3m_pp"] == pytest.approx(20.21, abs=0.05)

    summ = parsed["generational_summary"]
    assert summ["metric_window"] == "50_to_70"
    assert summ["saturation_threshold_pct"] == 70.0
    assert summ["v1_to_v2_compression_pct"] == pytest.approx(-29.8, abs=0.1)
    assert summ["v1_to_v3_compression_pct"] == pytest.approx(-44.7, abs=0.1)
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_arc_prize_scraper_fallback_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "arc_cache.json"
    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(
        side_effect=[
            [{"datasetId": "v3_Semi_Private", "modelId": "m1", "score": 0.72}],
            [{"id": "m1", "providerId": "OpenAI", "displayName": "M1", "modelReleaseDate": "2026-10-01"}],
            [{"id": "v3_Semi_Private"}],
        ]
    )
    scraper = ARCPrizeScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"
    assert cache_path.is_file()

    mock_http.get_json = AsyncMock(return_value=None)
    fb_res = await scraper.fetch(snapshot_date="2026-12-19")
    assert fb_res["status"] == "degraded_fallback"
    assert fb_res["is_stale_fallback"] is True
    assert audit_payload_sanitization(fb_res) == []


# ---------------------------------------------------------------------------
# 3. LiveBench 2.0 (livebench.ai direct CSV + JS release discovery)
# ---------------------------------------------------------------------------


def test_livebench_v2_js_discovery_and_weighted_parsing() -> None:
    js_blob = 'var x=1,Yt=["20261014","20261025","20261106","20261216"],Jt=false;'
    assert discover_livebench_v2_releases_from_js(js_blob) == [
        "20261014",
        "20261025",
        "20261106",
        "20261216",
    ]

    cats = {
        "Long Agentic": ["long_agentic"],
        "Coding": ["coding"],
        "Design": ["design"],
        "Browser": ["browser"],
        "_overall_weights": {"Long Agentic": 2.0, "Coding": 1.5, "Design": 1.5},
    }
    csv_prev = "\n".join(
        [
            "model,long_agentic,coding,design,browser",
            "openai-gpt-6,80.0,90.0,82.0,95.0",
        ]
    )
    csv_curr = "\n".join(
        [
            "model,long_agentic,coding,design,browser",
            "google-gemini-4-neon,82.0,88.0,86.0,96.0",
            "anthropic-claude-fable,78.0,84.0,85.0,92.0",
        ]
    )
    cost_csv = "model,long_agentic,coding\ngoogle-gemini-4-neon,12.5,4.5\n"
    time_csv = "model,long_agentic,coding\ngoogle-gemini-4-neon,40.0,20.0\n"

    parsed = parse_livebench_v2_releases(
        {"20261106": csv_prev, "20261216": csv_curr},
        categories=cats,
        cost_csv=cost_csv,
        time_csv=time_csv,
        model_release_dates={"google-gemini-4-neon": "2026-11-18"},
        snapshot_date="2026-12-19",
    )
    assert parsed["status"] == "ok"
    assert parsed["latest_release_id"] == "20261216"
    # Weighted: (82*2 + 88*1.5 + 86*1.5 + 96*1) / (2+1.5+1.5+1) = 521 / 6 = 86.83
    assert parsed["overall_weighted_sota"] == pytest.approx(86.83, abs=0.05)
    assert parsed["slope_3m_pp"] is None  # <5 pre-cutoff models prevents inflated slope
    assert parsed["efficiency_meta"]["median_total_cost_usd"] == pytest.approx(17.0)
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_livebench_scraper_fallback_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "lb_cache.json"
    mock_http = MagicMock()
    mock_http.get_text = AsyncMock(
        side_effect=[
            None,  # home html fails -> uses known_releases
            "model,long_agentic,coding\nmodel-a,82.9,88.6\n",
            None,  # cost.csv optional
            None,  # llm_time.csv optional
        ]
    )
    mock_http.get_json = AsyncMock(return_value={"Long Agentic": ["long_agentic"], "Coding": ["coding"]})
    scraper = LiveBenchScraper(
        config={"benchmark_saturation": {"livebench_v2": {"known_releases": ["20261216"], "max_releases": 1}}},
        http_client=mock_http,
        cache_path=cache_path,
    )
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"

    mock_http.get_text = AsyncMock(return_value=None)
    fb_res = await scraper.fetch(snapshot_date="2026-12-19")
    assert fb_res["status"] == "degraded_fallback"
    assert audit_payload_sanitization(fb_res) == []


# ---------------------------------------------------------------------------
# 4. Sierra τ-bench (τ² saturated vs τ³ climbing vs τ-Voice Banking <40%)
# ---------------------------------------------------------------------------


def test_tau_bench_distinguishes_saturated_core_and_low_saturation_voice_banking() -> None:
    records_by_track = {
        "legacy_submissions": [
            (
                "legacy_2024-09-23",
                {
                    "model_name": "OpenAI GPT-4o",
                    "submission_date": "2024-09-23",
                    "results": {"airline": {"pass_1": 65.0}, "retail": {"pass_1": 75.0}, "telecom": {"pass_1": 76.0}},
                },
            ),
        ],
        "submissions": [
            (
                "sub_core_2026-03-02",
                {
                    "model_name": "Anthropic Claude",
                    "submission_date": "2026-03-02",
                    "results": {
                        "airline": {"pass_1": 81.5},
                        "retail": {"pass_1": 84.43},
                        "telecom": {"pass_1": 97.81},
                        "banking_knowledge": {"pass_1": 55.15},
                    },
                },
            ),
            (
                "sub_bk_2026-10-20",
                {
                    "model_name": "DeepMind Model",
                    "submission_date": "2026-10-20",
                    "results": {"banking_knowledge": {"pass_1": 73.2}},
                },
            ),
        ],
        "voice_submissions": [
            (
                "voice_2026-04-21",
                {
                    "model_name": "Voice A",
                    "submission_date": "2026-04-21",
                    "results": {"airline": {"pass_1": 65.0}, "retail": {"pass_1": 67.0}, "telecom": {"pass_1": 70.0}},
                },
            ),
            (
                "voice_2026-07-07",
                {
                    "model_name": "Voice B",
                    "submission_date": "2026-07-07",
                    "results": {"airline": {"pass_1": 73.0}, "retail": {"pass_1": 75.0}, "telecom": {"pass_1": 76.4}},
                },
            ),
            (
                "voice_2026-11-18",
                {
                    "model_name": "Voice C",
                    "submission_date": "2026-11-18",
                    "results": {"airline": {"pass_1": 94.0}, "retail": {"pass_1": 83.33}, "telecom": {"pass_1": 95.61}},
                },
            ),
            (
                "voice_bk_2026-09-16",
                {
                    "model_name": "OpenAI Voice",
                    "submission_date": "2026-09-16",
                    "results": {"banking_knowledge": {"pass_1": 37.11}},
                },
            ),
        ],
        "voice_v2_domain_submissions": [
            (
                "v2_dom_2026-12-13",
                {
                    "metadata": {"submission_date": "2026-12-13", "model_name": "OpenAI Live"},
                    "submission": {"summary": {"score": 0.7975}},
                },
            )
        ],
    }

    parsed = parse_tau_submissions(records_by_track, snapshot_date="2026-12-19")
    assert parsed["status"] == "ok"
    by_id = {t["id"]: t for t in parsed["tracks"]}

    assert by_id["tau2_core_text"]["is_saturated"] is True
    assert by_id["tau2_core_text"]["peak_sota"] == pytest.approx(87.91, abs=0.05)

    # Under unified 70% threshold, 73.2% banking knowledge is near_saturated (>=70%)
    assert by_id["tau3_banking_knowledge"]["quadrant"] == "near_saturated"
    assert by_id["tau3_banking_knowledge"]["peak_sota"] == pytest.approx(73.2, abs=0.05)
    assert by_id["tau3_banking_knowledge"]["slope_3m_pp"] == pytest.approx(18.05, abs=0.05)

    assert by_id["tau_voice_v1"]["is_saturated"] is True
    assert by_id["tau_voice_v1"]["months_50_to_70"] == pytest.approx(2.5, abs=0.1)

    assert by_id["tau_voice_banking_knowledge"]["is_low_saturation_window"] is True
    assert by_id["tau_voice_banking_knowledge"]["quadrant"] == "low_saturation"
    assert by_id["tau_voice_banking_knowledge"]["peak_sota"] == pytest.approx(37.11, abs=0.05)

    assert by_id["tau_voice_v2_domain"]["peak_sota"] == pytest.approx(79.75, abs=0.05)
    assert by_id["tau_voice_v2_domain"]["quadrant"] == "near_saturated"
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_tau_scraper_falls_back_to_github_and_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "tau_cache.json"
    mock_http = MagicMock()

    async def fake_get_json(url: str, **kw):
        if "s3.us-west-2" in url and "manifest.json" in url:
            return None  # S3 manifest unavailable -> falls back to GitHub mirror
        if "githubusercontent.com" in url and "manifest.json" in url:
            return {"voice_submissions": ["v1_2026-09-16"]}
        if "s3.us-west-2" in url:
            return {"submission_date": "2026-09-16", "results": {"banking_knowledge": {"pass_1": 37.11}}}
        return None

    mock_http.get_json = AsyncMock(side_effect=fake_get_json)
    scraper = TauBenchScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"
    assert cache_path.is_file()

    mock_http.get_json = AsyncMock(return_value=None)
    fb_res = await scraper.fetch(snapshot_date="2026-12-19")
    assert fb_res["status"] == "degraded_fallback"
    assert audit_payload_sanitization(fb_res) == []


# ---------------------------------------------------------------------------
# 5. LMArena HF Parquet (Agent slope ref & WebDev Elo strictly separated)
# ---------------------------------------------------------------------------


def test_lmarena_keeps_elo_separate_from_percentage_saturation() -> None:
    arena_rows = {
        "agent": [
            {"model_name": "OpenAI GPT-5", "organization": "openai", "category": "overall", "score": 0.1371, "leaderboard_publish_date": "2026-09-15", "cost_per_task_p50": 1.2},
            {"model_name": "Anthropic Claude", "organization": "anthropic", "category": "overall", "score": 0.3452, "leaderboard_publish_date": "2026-12-18", "cost_per_task_p50": 0.64},
        ],
        "webdev": [
            {"model_name": "OpenAI GPT-5", "organization": "openai", "category": "overall", "rating": 1800.28, "leaderboard_publish_date": "2026-09-15"},
            {"model_name": "OpenAI GPT-6", "organization": "openai", "category": "overall", "rating": 1942.36, "leaderboard_publish_date": "2026-12-18"},
        ],
    }
    parsed = parse_lmarena_tables(arena_rows, snapshot_date="2026-12-19")
    assert parsed["status"] == "ok"
    assert parsed["mix_into_pct_saturation"] is False
    by_arena = {t["arena"]: t for t in parsed["tracks"]}

    assert by_arena["agent"]["metric_unit"] == "pct_task_success"
    assert by_arena["agent"]["latest_top_score"] == pytest.approx(34.52, abs=0.05)
    assert by_arena["agent"]["delta_3m"] == pytest.approx(20.81, abs=0.05)
    assert by_arena["agent"]["mix_into_pct_saturation"] is False

    assert by_arena["webdev"]["metric_unit"] == "elo"
    assert by_arena["webdev"]["latest_top_score"] == pytest.approx(1942.36, abs=0.05)
    assert by_arena["webdev"]["delta_3m_elo"] == pytest.approx(142.08, abs=0.05)
    assert by_arena["webdev"]["quadrant"] == "elo_preference_only"
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_lmarena_scraper_fallback_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "lma_cache.json"
    agent_pq = _to_parquet_bytes(
        [{"model_name": "M", "organization": "openai", "category": "overall", "score": 0.345, "leaderboard_publish_date": "2026-12-18", "cost_per_task_p50": 0.7}]
    )
    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(return_value=None)  # falls back to direct parquet URL
    mock_http.get = AsyncMock(return_value=agent_pq)
    scraper = LMArenaScraper(
        config={"benchmark_saturation": {"lmarena": {"arenas": ["agent"]}}},
        http_client=mock_http,
        cache_path=cache_path,
    )
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"

    mock_http.get = AsyncMock(return_value=None)
    fb_res = await scraper.fetch(snapshot_date="2026-12-19")
    assert fb_res["status"] == "degraded_fallback"
    assert audit_payload_sanitization(fb_res) == []


# ---------------------------------------------------------------------------
# 6. Unified Snapshot P1 Assembly, Prompt Section, Config, and weekly_state
# ---------------------------------------------------------------------------


def test_unified_p1_snapshot_quadrants_never_mix_elo_and_stay_sanitized() -> None:
    eee_summary, _ = parse_eee_rows(
        models_rows=[{"model_key": "m1", "model_id": "m1", "display_name": "M1", "release_date": "2026-08-01"}],
        evals_view_rows=[
            {"evaluation_id": "vals-ai%2Fhlab", "canonical_display_name": "HLAB Legal", "primary_category": "legal", "is_slice": False, "scored_models_count": 30, "top_score": 0.2792},
            {"evaluation_id": "vals-ai%2Ffinance-agent", "canonical_display_name": "Finance Agent", "primary_category": "knowledge", "is_slice": False, "scored_models_count": 86, "top_score": 0.6947},
            {"evaluation_id": "artificial-analysis-llms%2Fgpqa", "canonical_display_name": "GPQA", "primary_category": "natural_sciences", "is_slice": False, "scored_models_count": 500, "top_score": 0.963},
        ],
        eval_results_rows=[],
        snapshot_date="2026-12-19",
    )
    arc = parse_arc_prize_data(
        [
            {"datasetId": "v1_Semi_Private", "modelId": "a", "score": 0.56, "costPerTask": 0.4},
            {"datasetId": "v1_Semi_Private", "modelId": "b", "score": 0.757, "costPerTask": 12.5},
            {"datasetId": "v3_Semi_Private", "modelId": "c", "score": 0.6275},
            {"datasetId": "v3_Semi_Private", "modelId": "d", "score": 0.8296},
        ],
        [
            {"id": "a", "providerId": "OpenAI", "modelReleaseDate": "2024-11-03"},
            {"id": "b", "providerId": "Anthropic", "modelReleaseDate": "2024-12-20"},
            {"id": "c", "providerId": "OpenAI", "modelReleaseDate": "2026-09-02"},
            {"id": "d", "providerId": "OpenAI", "modelReleaseDate": "2026-12-11"},
        ],
        snapshot_date="2026-12-19",
    )
    assert arc["generations"][0]["cost_summary"]["ge70_max_usd"] == pytest.approx(12.5, abs=0.01)
    assert arc["generations"][2]["cost_summary"] is None

    lma = parse_lmarena_tables(
        {
            "agent": [{"model_name": "X", "organization": "openai", "category": "overall", "score": 0.3452, "leaderboard_publish_date": "2026-12-18"}],
            "webdev": [{"model_name": "Y", "organization": "anthropic", "category": "overall", "rating": 1942.36, "leaderboard_publish_date": "2026-12-18"}],
        },
        snapshot_date="2026-12-19",
    )
    tau = parse_tau_submissions(
        {
            "submissions": [
                (
                    "s1",
                    {
                        "submission_date": "2026-03-02",
                        "results": {
                            "airline": {"pass_1": 84.0, "pass_3": 73.5, "pass_4": 70.0},
                            "retail": {"pass_1": 84.43, "pass_3": 66.45, "pass_4": 59.65},
                            "telecom": {"pass_1": 92.32, "pass_3": 81.36, "pass_4": 78.07},
                            "banking_knowledge": {"pass_1": 55.15, "pass_3": 39.69, "pass_4": 35.05},
                        },
                    },
                ),
                ("s2", {"submission_date": "2026-10-20", "results": {"banking_knowledge": {"pass_1": 73.2}}}),
            ],
            "voice_submissions": [
                ("v1", {"submission_date": "2026-09-16", "results": {"banking_knowledge": {"pass_1": 37.11}}}),
            ],
        },
        snapshot_date="2026-12-19",
    )
    assert tau["consistency_decay"]["tau2_retail"]["best_pass_1"] == pytest.approx(84.43, abs=0.01)
    assert tau["consistency_decay"]["tau2_retail"]["best_pass_4"] == pytest.approx(59.65, abs=0.01)
    assert tau["consistency_decay"]["voice_pass_k_available"] is False

    livebench_mock = {
        "status": "ok",
        "latest_release_id": "20261216",
        "latest_eval_date": "2026-12-16",
        "overall_weighted_sota": 85.69,
        "cross_release_delta_pp": -1.78,
        "quadrant": "near_saturated",
        "suites": [{"suite_key": "long_agentic", "peak_sota": 82.9, "delta_vs_prev_release_pp": 0.0}],
    }

    snap = build_halflife_snapshot(
        eee_data=eee_summary,
        arc_prize_data=arc,
        tau_bench_data=tau,
        lmarena_data=lma,
        livebench_data=livebench_mock,
        snapshot_date="2026-12-19",
    )

    assert_payload_sanitized(snap)
    assert snap["p1_benchmarks"]["configured_sources_count"] == 5
    assert snap["p1_benchmarks"]["active_sources_count"] == 5
    assert snap["p1_benchmarks"]["sources"]["every_eval_ever"]["license"] == "CC BY 4.0"

    quads = snap["saturation_quadrants"]
    assert quads["thresholds"] == {
        "low_max_pct": 40.0,
        "climbing_max_pct": 60.0,
        "warning_max_pct": 70.0,
        "saturation_threshold_pct": 70.0,
    }
    assert quads["excludes_elo_from_pct_quadrants"] is True
    assert quads["excludes_elo_from_primary_view"] is True
    for bucket in ("low_saturation", "climbing", "warning", "near_saturated"):
        for item in quads[bucket]:
            assert item["metric_unit"] == "pct"
            assert item["source_id"] != "lmarena"
    assert all(item["peak_sota"] < 40.0 for item in quads["low_saturation"])
    assert all(40.0 <= item["peak_sota"] < 60.0 for item in quads["climbing"])
    assert all(60.0 <= item["peak_sota"] < 70.0 for item in quads["warning"])
    assert all(item["peak_sota"] >= 70.0 for item in quads["near_saturated"])
    # LiveBench 2.0 moved to rolling_live and NOT inside near_saturated static retreat pool
    assert len(quads["rolling_live"]) == 2
    assert all(x["source_id"] != "livebench_v2" for x in quads["near_saturated"])
    # WebDev Elo removed from primary arena_corroboration (Agent percentage slope ref only)
    assert len(quads["arena_corroboration"]["tracks"]) == 1
    assert quads["arena_corroboration"]["tracks"][0]["arena"] == "agent"
    assert quads["arena_corroboration"]["mix_into_pct_saturation"] is False

    prompt_md = format_halflife_prompt_section(snap)
    assert "6.6 前沿基准饱和分区" in prompt_md
    assert "60%–70%" in prompt_md
    assert "pass^4" in prompt_md
    assert "滚动活基准" in prompt_md
    assert "LMArena Agent" in prompt_md
    assert "1,942" not in prompt_md
    assert audit_payload_sanitization(prompt_md) == []


def test_config_and_weekly_state_cover_all_five_p1_sources(tmp_path: Path) -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    bs = cfg["benchmark_saturation"]
    for key in ("every_eval_ever", "arc_prize", "livebench_v2", "tau_bench", "lmarena"):
        assert bs[key]["enabled"] is True

    for fname in (
        "every_eval_ever_last_ok.json",
        "eee_model_release_dates_last_ok.json",
        "arc_prize_last_ok.json",
        "livebench_v2_last_ok.json",
        "tau_bench_last_ok.json",
        "lmarena_last_ok.json",
    ):
        assert fname in ALLOWED_CACHE_FILENAMES

    # Verify weekly_state stages and restores P1 cache files
    data_dir = tmp_path / "data"
    (data_dir / "cache").mkdir(parents=True)
    for fname in ALLOWED_CACHE_FILENAMES:
        (data_dir / "cache" / fname).write_text('{"ok": true}', encoding="utf-8")

    staged_dir = tmp_path / "staged"
    stage_res = stage_state(data_dir, staged_dir)
    assert "cache/arc_prize_last_ok.json" in stage_res["staged"]
    assert "cache/every_eval_ever_last_ok.json" in stage_res["staged"]

    restored_dir = tmp_path / "restored"
    restore_res = restore_state(staged_dir, restored_dir)
    assert "cache/arc_prize_last_ok.json" in restore_res["restored"]
    assert "cache/lmarena_last_ok.json" in restore_res["restored"]
