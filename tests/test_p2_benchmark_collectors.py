"""Offline mock-fixture unit tests for P2 Wave 1 Observatory benchmark collectors.

Covers (zero network calls, deterministic fixtures):
  1. OpenCompass / VLMEvalKit (``opencompass_vlm.py``): dynamic CDN discovery, OCRBench
     0-1000 normalization, dirty-date & out-of-range score hygiene, strict non-commercial
     dataset exclusion, cache fallback timestamp preservation.
  2. Stanford MedHELM (``medhelm.py``): dynamic ``config.js`` parsing, non-percentage
     (Mean win rate & 1-5 Jury Score) exclusion, dirty-date & out-of-range hygiene,
     per-benchmark verified commercial-safe licenses, cache fallback preservation.
  3. METR Time Horizons (``metr_horizons.py``): dynamic latest YAML version discovery,
     dirty-date / horizon bounds / inverted-CI hygiene, strict model-name anonymization,
     non-percentage isolation flags, cache fallback preservation.
  4. Unified snapshot & 4-gate integration: 15-collector / 17-leaf-source health counts,
     D3-5=A per-source licenses, multi-source KM left-truncation guard & dedup,
     Gate 1 METR isolation enforcement, Gate 2 12/15 coverage threshold, and config.yaml wiring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from halflife_sanitizer import assert_payload_external_clean, audit_payload_sanitization
from halflife_snapshot import build_halflife_snapshot, format_halflife_prompt_section
from refresh_observatory import (
    validate_gate1_schema_and_sanitization,
    validate_gate2_source_coverage,
)
from scrapers.benchmarks import (
    MedHELMScraper,
    METRHorizonsScraper,
    OpenCompassVLMScraper,
    discover_metr_latest_yaml_url,
    extract_latest_cdn_file_from_months_response,
    parse_eee_rows,
    parse_medhelm_config_js,
    parse_medhelm_payloads,
    parse_metr_horizons_yaml,
    parse_opencompass_vlm_payloads,
    validate_medhelm_date,
    validate_metr_date,
    validate_opencompass_date,
    validate_opencompass_score,
)


# ---------------------------------------------------------------------------
# 1. OpenCompass / VLMEvalKit tests
# ---------------------------------------------------------------------------


def _sample_opencompass_fixtures() -> tuple[dict, dict, dict]:
    openvlm = {
        "time": "20250917132916",
        "results": {
            "GPT-4o (0513)": {
                "META": {"Time": "2024/05/13", "Org": "OpenAI"},
                "MMBench_TEST_CN_V11": {"Overall": 82.1},
                "CCBench": {"Overall": 68.5},
                "OCRBench": {"Final Score": 736.0},
                "HallusionBench": {"Overall": 55.0},
                "MMVet": {"Overall": 69.1},
                "BLINK": {"Overall": 61.2},
                # Non-commercial / unstated / excluded benchmarks must NEVER leak into output
                "Chinese-SimpleQA": {"Overall": 70.0},
                "C-Eval": {"Overall": 85.0},
                "RealWorldQA": {"Overall": 75.4},
                "MMStar": {"Overall": 64.7},
            },
            "Model-Early": {
                "META": {"Time": "2023/10/05", "Org": "LabA"},
                "MMBench_TEST_CN_V11": {"Overall": 52.0},
                "CCBench": {"Overall": 41.0},
                "OCRBench": {"Final Score": 510.0},
                "HallusionBench": {"Overall": 38.0},
                "MMVet": {"Overall": 46.0},
                "BLINK": {"Overall": 44.0},
            },
            "Model-Mid": {
                "META": {"Time": "2024/01/10", "Org": "LabB"},
                "MMBench_TEST_CN_V11": {"Overall": 71.5},
                "CCBench": {"Overall": 58.0},
                "OCRBench": {"Final Score": 710.0},
                "HallusionBench": {"Overall": 45.0},
                "MMVet": {"Overall": 58.0},
                "BLINK": {"Overall": 51.0},
            },
            "Model-2024-Late": {
                "META": {"Time": "2024/12/20", "Org": "LabC"},
                "MMBench_TEST_CN_V11": {"Overall": 86.4},
                "CCBench": {"Overall": 84.2},
                "OCRBench": {"Final Score": 865.0},
                "HallusionBench": {"Overall": 62.0},
                "MMVet": {"Overall": 78.4},
                "BLINK": {"Overall": 65.5},
            },
            "Model-2025": {
                "META": {"Time": "2025/06/20", "Org": "LabD"},
                "MMBench_TEST_CN_V11": {"Overall": 88.3},
                "CCBench": {"Overall": 86.9},
                "OCRBench": {"Final Score": 910.0},
                "HallusionBench": {"Overall": 67.1},
                "MMVet": {"Overall": 85.2},
                "BLINK": {"Overall": 68.5},
            },
            # Dirty dates & out-of-range scores (must be cleanly caught by hygiene gates)
            "Model-Dirty": {
                "META": {"Time": "2025/01/01", "Org": "BadDate"},
                "MMBench_TEST_CN_V11": {"Overall": 105.0},
                "OCRBench": {"Final Score": 1250.0},
                "HallusionBench": {"Overall": -5.0},
                "MMVet": {"Overall": float("nan")},
            },
            "Model-Future": {
                "META": {"Time": "2027/05/01", "Org": "FutureLab"},
                "MMBench_TEST_CN_V11": {"Overall": 99.0},
            },
        },
    }
    mmlb = {
        "Main": [
            {
                "Method": ["Frontier-VLM-2026", "https://example.test"],
                "Org": "Anthropic",
                "Time": "2026/08/25",
                "OCRBench": 945.0,
                "HallusionBench": 70.5,
                "MMVet": 89.4,
            },
            {
                "Method": ["Placeholder-Model", "https://example.test"],
                "Org": "OpenAI",
                "Time": "2025/01/01",
                "OCRBench": 880.0,
                "HallusionBench": 64.0,
            },
        ]
    }
    mathlb = {
        "Main": [
            {"Method": ["M1"], "Time": "2024/03/10", "MathVision": 22.5},
            {"Method": ["M2"], "Time": "2024/06/15", "MathVision": 34.0},
            {"Method": ["M3"], "Time": "2024/11/20", "MathVision": 48.0},
            {"Method": ["M4"], "Time": "2025/02/14", "MathVision": 54.0},
            {"Method": ["M5"], "Time": "2025/08/14", "MathVision": 72.0},
            {"Method": ["M-Ancient"], "Time": "2017/05/01", "MathVision": 99.0},
        ]
    }
    return openvlm, mmlb, mathlb


def test_opencompass_vlm_hygiene_normalization_and_license_allowlist() -> None:
    assert validate_opencompass_date("2025/01/01", max_date="2026-12-26") == (None, "placeholder_jan1")
    assert validate_opencompass_date("2027/02/03", max_date="2026-12-26") == (None, "future_date")
    assert validate_opencompass_date("2017/12/31", max_date="2026-12-26") == (None, "pre_2018_date")
    assert validate_opencompass_date("2026/8/5", max_date="2026-12-26") == ("2026-08-05", "")
    assert validate_opencompass_score(945.0, raw_max=1000.0, divisor=10.0) == (94.5, "")
    assert validate_opencompass_score(1200.0, raw_max=1000.0, divisor=10.0) == (None, "out_of_range")
    assert validate_opencompass_score(-1.0) == (None, "out_of_range")
    assert validate_opencompass_score(math.nan) == (None, "non_finite")

    url = extract_latest_cdn_file_from_months_response(
        {"data": [{"fileName": "assets/mm-rank/mmlb-data.REALTIME.20261201.json"}]}
    )
    assert url == "https://cdn.opencompass.org.cn/assets/mm-rank/mmlb-data.REALTIME.20261201.json"

    openvlm, mmlb, mathlb = _sample_opencompass_fixtures()
    parsed = parse_opencompass_vlm_payloads(
        openvlm_obj=openvlm,
        mmlb_obj=mmlb,
        mathlb_obj=mathlb,
        snapshot_date="2026-12-26",
    )
    assert parsed["status"] == "ok"
    assert parsed["license_status"] == "partial_unverified"
    assert parsed["chinese_benchmarks_count"] == 3  # MMBench-CN, CCBench, OCRBench (bilingual)
    assert parsed["latest_eval_date"] == "2026-08-25"
    assert_payload_external_clean(parsed, context="opencompass_vlm_test")

    by_id = {b["id"]: b for b in parsed["benchmarks"]}
    assert set(by_id.keys()) == {
        "oc_mmbench_cn",
        "oc_ccbench",
        "oc_ocrbench",
        "oc_hallusionbench",
        "oc_mmvet",
        "oc_blink",
        "oc_mathvision",
    }
    assert by_id["oc_ocrbench"]["peak_sota"] == pytest.approx(94.5)
    assert by_id["oc_hallusionbench"]["peak_sota"] == pytest.approx(70.5)
    assert by_id["oc_hallusionbench"]["cross_70_date"] == "2026-08-25"
    assert by_id["oc_mmbench_cn"]["peak_sota"] == pytest.approx(88.3)  # future 99.0 & >100 rejected
    assert by_id["oc_mathvision"]["peak_sota"] == pytest.approx(72.0)  # pre-2018 99.0 rejected
    assert by_id["oc_blink"]["quadrant"] == "warning"

    hyg = parsed["hygiene_stats"]
    assert hyg["rejected_placeholder_jan1_count"] == 2
    assert hyg["rejected_future_date_count"] == 1
    assert hyg["rejected_pre_2018_count"] == 1
    assert hyg["rejected_out_of_range_score_count"] == 3
    assert hyg["rejected_non_finite_score_count"] == 1


@pytest.mark.asyncio
async def test_opencompass_vlm_scraper_fetch_and_cache_fallback(tmp_path: Path) -> None:
    openvlm, mmlb, mathlb = _sample_opencompass_fixtures()
    cache_path = tmp_path / "opencompass_vlm_last_ok.json"

    mock_http = MagicMock()
    mock_http.post = AsyncMock(
        side_effect=[
            json.dumps({"data": [{"fileName": "assets/mm-rank/mmlb-data.REALTIME.20260903.json"}]}).encode(),
            json.dumps({"data": [{"fileName": "assets/mmreason-rank/mathlb-data.REALTIME.20251125.json"}]}).encode(),
        ]
    )
    mock_http.get = AsyncMock(
        side_effect=[
            json.dumps(openvlm).encode(),
            json.dumps(mmlb).encode(),
            json.dumps(mathlb).encode(),
        ]
    )
    scraper = OpenCompassVLMScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-20")
    assert ok_res["status"] == "ok"
    assert ok_res["last_success_date"] == "2026-12-20"
    saved_disk = cache_path.read_text(encoding="utf-8")

    # Simulate total upstream outage -> preserves 2026-12-20 timestamp & does not overwrite disk cache
    mock_http.post = AsyncMock(side_effect=TimeoutError("timeout"))
    mock_http.get = AsyncMock(return_value=None)
    fb = await scraper.fetch(snapshot_date="2026-12-26")
    assert fb["status"] == "degraded_fallback"
    assert fb["is_stale_fallback"] is True
    assert fb["last_success_date"] == "2026-12-20"
    assert fb["fallback_attempt_date"] == "2026-12-26"
    assert cache_path.read_text(encoding="utf-8") == saved_disk


# ---------------------------------------------------------------------------
# 2. Stanford MedHELM tests
# ---------------------------------------------------------------------------


def _sample_medhelm_fixtures() -> tuple[list, dict, dict]:
    summary = {"release": "v4.0.0", "suites": ["v4.0.0"], "date": "2026-01-19"}
    schema = {
        "models": [
            {"name": "openai/gpt-4o-2024-05-13", "display_name": "GPT-4o (2024-05-13)", "release_date": "2024-04-09"},
            {"name": "anthropic/claude-3-5-sonnet", "display_name": "Claude 3.5 Sonnet (20241022)", "release_date": "2024-10-22"},
            {"name": "deepseek/r1", "display_name": "DeepSeek R1", "release_date": "2025-01-20"},
            {"name": "anthropic/claude-3-7", "display_name": "Claude 3.7 Sonnet (20250219)", "release_date": "2025-02-24"},
            {"name": "openai/gpt-5", "display_name": "GPT-5 (2025-08-07)", "release_date": "2025-08-07"},
            # Dirty dates in schema (must be rejected)
            {"name": "bad/jan1", "display_name": "Dirty Jan1", "release_date": "2025-01-01"},
            {"name": "bad/future", "display_name": "Dirty Future", "release_date": "2028-03-01"},
        ]
    }
    scenarios = [
        {
            "title": "Accuracy",
            "header": [
                {"value": "Model"},
                {"value": "Mean win rate"},
                {"value": "MedCalc-Bench - MedCalc Accuracy"},
                {"value": "MTSamples - Jury Score"},
                {"value": "Medec - MedecFlagAcc"},
                {"value": "EHRSHOT - EM"},
                {"value": "MedQA - EM"},
                {"value": "MedMCQA - EM"},
                {"value": "PubMedQA - EM"},
                {"value": "EHRSQL - EHRSQLExeAcc"},
                {"value": "DischargeMe - Jury Score"},
            ],
            "rows": [
                [{"value": "GPT-4o (2024-05-13)"}, {"value": 0.40}, {"value": 0.16}, {"value": 4.2}, {"value": 0.52}, {"value": 0.36}, {"value": 0.78}, {"value": 0.67}, {"value": 0.64}, {"value": 0.14}, {"value": 3.8}],
                [{"value": "Claude 3.5 Sonnet (20241022)"}, {"value": 0.54}, {"value": 0.218}, {"value": 4.38}, {"value": 0.56}, {"value": 0.50}, {"value": 0.865}, {"value": 0.74}, {"value": 0.744}, {"value": 0.19}, {"value": 3.9}],
                [{"value": "DeepSeek R1"}, {"value": 0.57}, {"value": 0.348}, {"value": 4.53}, {"value": 0.591}, {"value": 0.65}, {"value": 0.88}, {"value": 0.79}, {"value": 0.75}, {"value": 0.24}, {"value": 4.3}],
                [{"value": "Claude 3.7 Sonnet (20250219)"}, {"value": 0.53}, {"value": 0.25}, {"value": 4.43}, {"value": 0.628}, {"value": 0.74}, {"value": 0.91}, {"value": 0.81}, {"value": 0.755}, {"value": 0.28}, {"value": 4.1}],
                [{"value": "GPT-5 (2025-08-07)"}, {"value": 0.703}, {"value": 0.33}, {"value": 4.72}, {"value": 0.687}, {"value": 0.907}, {"value": 0.968}, {"value": 0.847}, {"value": 0.764}, {"value": 0.32}, {"value": 4.67}],
                # Out-of-range cell (> 1.0) must be rejected cleanly
                [{"value": "Dirty Jan1"}, {"value": 0.99}, {"value": 4.5}, {"value": 4.9}, {"value": -0.2}, {"value": float("nan")}, {"value": 0.5}, {"value": 0.5}, {"value": 0.5}, {"value": 0.1}, {"value": 4.9}],
            ],
        }
    ]
    return scenarios, schema, summary


def test_medhelm_config_parsing_non_pct_exclusion_and_hygiene() -> None:
    rel, base = parse_medhelm_config_js(
        'window.RELEASE = "v5.1.0";\nwindow.BENCHMARK_OUTPUT_BASE_URL = "https://example.test/medhelm";'
    )
    assert rel == "v5.1.0"
    assert base == "https://example.test/medhelm/"
    assert validate_medhelm_date("2025-01-01", max_date="2026-12-26") == (None, "placeholder_jan1")
    assert validate_medhelm_date("2027-01-02", max_date="2026-12-26") == (None, "future_date")

    scenarios, schema, summary = _sample_medhelm_fixtures()
    parsed = parse_medhelm_payloads(
        scenarios_tables=scenarios,
        schema_obj=schema,
        summary_obj=summary,
        snapshot_date="2026-12-26",
    )
    assert parsed["status"] == "ok"
    assert parsed["license"] == "Apache 2.0"
    assert parsed["release_version"] == "v4.0.0"
    assert parsed["latest_eval_date"] == "2025-08-07"
    assert_payload_external_clean(parsed, context="medhelm_test")

    hyg = parsed["hygiene_stats"]
    # Mean win rate + MTSamples Jury Score + DischargeMe Jury Score = 3 excluded non-pct columns
    assert hyg["excluded_non_pct_columns_count"] == 3
    assert hyg["rejected_placeholder_jan1_count"] == 1
    assert hyg["rejected_future_date_count"] == 1
    assert hyg["rejected_out_of_range_score_count"] == 2
    assert hyg["rejected_non_finite_score_count"] == 1

    by_id = {b["id"]: b for b in parsed["benchmarks"]}
    assert set(by_id.keys()) == {
        "medhelm_medcalc_bench",
        "medhelm_ehrsql",
        "medhelm_medec",
        "medhelm_ehrshot",
        "medhelm_pubmedqa",
        "medhelm_medqa",
        "medhelm_medmcqa",
    }
    assert by_id["medhelm_medcalc_bench"]["peak_sota"] == pytest.approx(34.8)
    assert by_id["medhelm_medcalc_bench"]["quadrant"] == "low_saturation"
    assert by_id["medhelm_ehrsql"]["peak_sota"] == pytest.approx(32.0)
    assert by_id["medhelm_medec"]["peak_sota"] == pytest.approx(68.7)
    assert by_id["medhelm_medec"]["quadrant"] == "warning"
    assert by_id["medhelm_ehrshot"]["cross_70_date"] == "2025-02-24"
    assert by_id["medhelm_medqa"]["cross_70_date"] == "2024-04-09"
    assert by_id["medhelm_medqa"]["earliest_date"] == "2024-04-09"


@pytest.mark.asyncio
async def test_medhelm_scraper_fetch_and_cache_fallback(tmp_path: Path) -> None:
    scenarios, schema, summary = _sample_medhelm_fixtures()
    cache_path = tmp_path / "medhelm_last_ok.json"

    mock_http = MagicMock()
    mock_http.get_text = AsyncMock(
        return_value='window.RELEASE = "v4.0.0"; window.BENCHMARK_OUTPUT_BASE_URL = "https://storage.googleapis.com/crfm-helm-public/medhelm/benchmark_output/";'
    )
    mock_http.get_json = AsyncMock(side_effect=[summary, schema, scenarios])
    scraper = MedHELMScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-20")
    assert ok_res["status"] == "ok"
    assert ok_res["last_success_date"] == "2026-12-20"
    saved_disk = cache_path.read_text(encoding="utf-8")

    mock_http.get_json = AsyncMock(return_value=None)
    fb = await scraper.fetch(snapshot_date="2026-12-26")
    assert fb["status"] == "degraded_fallback"
    assert fb["is_stale_fallback"] is True
    assert fb["last_success_date"] == "2026-12-20"
    assert fb["fallback_attempt_date"] == "2026-12-26"
    assert cache_path.read_text(encoding="utf-8") == saved_disk


# ---------------------------------------------------------------------------
# 3. METR Time Horizons tests
# ---------------------------------------------------------------------------


def _sample_metr_yaml_obj() -> dict:
    return {
        "benchmark_name": "METR-Horizon-v1.1",
        "doubling_time_in_days": {
            "all_time_stitched": {"point_estimate": 187.778},
            "from_2023_on": {"point_estimate": 128.744, "ci_low": 104.428, "ci_high": 158.012},
        },
        "results": {
            "gpt_2": {
                "release_date": "2019-02-14",
                "metrics": {
                    "p50_horizon_length": {"estimate": 0.04, "ci_low": 0.01, "ci_high": 0.1},
                    "p80_horizon_length": {"estimate": 0.01, "ci_low": 0.002, "ci_high": 0.03},
                },
            },
            "claude_3_5_sonnet_20241022_inspect": {
                "release_date": "2024-10-22",
                "metrics": {
                    "p50_horizon_length": {"estimate": 20.52, "ci_low": 10.14, "ci_high": 40.82},
                    "p80_horizon_length": {"estimate": 2.60, "ci_low": 0.89, "ci_high": 7.36},
                },
            },
            "gpt_5_2": {
                "release_date": "2025-12-11",
                "metrics": {
                    "p50_horizon_length": {"estimate": 352.25, "ci_low": 198.07, "ci_high": 815.18},
                    "p80_horizon_length": {"estimate": 66.00, "ci_low": 25.0, "ci_high": 150.0},
                },
            },
            "claude_mythos_preview_early_inspect": {
                "release_date": "2026-04-07",
                "metrics": {
                    "p50_horizon_length": {"estimate": 1044.78, "ci_low": 508.88, "ci_high": 3304.26},
                    "p80_horizon_length": {"estimate": 185.91, "ci_low": 70.0, "ci_high": 420.0},
                },
            },
            # Dirty entries (must be caught by hygiene gates)
            "openai_inverted_ci": {
                "release_date": "2025-05-05",
                "metrics": {
                    "p50_horizon_length": {"estimate": 50.0, "ci_low": 80.0, "ci_high": 30.0},
                },
            },
            "bad_jan1_model": {
                "release_date": "2025-01-01",
                "metrics": {"p50_horizon_length": {"estimate": 9999.0}},
            },
            "bad_future_model": {
                "release_date": "2027-06-01",
                "metrics": {"p50_horizon_length": {"estimate": 9999.0}},
            },
            "bad_negative_horizon": {
                "release_date": "2025-06-15",
                "metrics": {"p50_horizon_length": {"estimate": -10.0}},
            },
        },
    }


def test_metr_horizons_discovery_hygiene_anonymization_and_isolation() -> None:
    html = (
        '<a href="/assets/benchmark_results_1_0.yaml">v1.0</a>'
        '<a href="/assets/benchmark_results_1_2.yaml">v1.2</a>'
        '<a href="/assets/benchmark_results_1_1.yaml">v1.1</a>'
    )
    assert discover_metr_latest_yaml_url(html) == "https://metr.org/assets/benchmark_results_1_2.yaml"
    assert validate_metr_date("2025-01-01", max_date="2026-12-26") == (None, "placeholder_jan1")
    assert validate_metr_date("2028-01-02", max_date="2026-12-26") == (None, "future_date")

    parsed = parse_metr_horizons_yaml(_sample_metr_yaml_obj(), snapshot_date="2026-12-26")
    assert parsed["status"] == "ok"
    assert parsed["license"] == "CC BY 4.0"
    assert parsed["metric_unit"] == "minutes"
    assert parsed["mix_into_pct_saturation"] is False
    assert parsed["mix_into_km"] is False
    assert parsed["peak_p50_horizon"]["minutes"] == pytest.approx(1044.8)
    assert parsed["peak_p50_horizon"]["hours"] == pytest.approx(17.41)
    assert parsed["peak_p80_horizon"]["minutes"] == pytest.approx(185.9)
    assert parsed["doubling_time"]["from_2023_days"] == pytest.approx(128.7)
    assert len(parsed["era_horizons"]) == 3

    hyg = parsed["hygiene_stats"]
    assert hyg["rejected_placeholder_jan1_count"] == 1
    assert hyg["rejected_future_date_count"] == 1
    assert hyg["rejected_out_of_range_horizon_count"] == 1
    assert hyg["dropped_inverted_ci_count"] == 1

    # Zero raw model keys or vendor tokens anywhere in output
    serialized = json.dumps(parsed, ensure_ascii=False).lower()
    for leaked in ("claude", "gpt", "openai", "mythos", "sonnet"):
        assert leaked not in serialized
    assert_payload_external_clean(parsed, context="metr_horizons_test")


@pytest.mark.asyncio
async def test_metr_horizons_scraper_fetch_and_cache_fallback(tmp_path: Path) -> None:
    cache_path = tmp_path / "metr_time_horizons_last_ok.json"
    mock_http = MagicMock()
    mock_http.get_text = AsyncMock(
        side_effect=[
            '<a href="/assets/benchmark_results_1_1.yaml">Download</a>',
            yaml.safe_dump(_sample_metr_yaml_obj()),
        ]
    )
    scraper = METRHorizonsScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-20")
    assert ok_res["status"] == "ok"
    assert ok_res["last_success_date"] == "2026-12-20"
    saved_disk = cache_path.read_text(encoding="utf-8")

    mock_http.get_text = AsyncMock(return_value=None)
    fb = await scraper.fetch(snapshot_date="2026-12-26")
    assert fb["status"] == "degraded_fallback"
    assert fb["is_stale_fallback"] is True
    assert fb["last_success_date"] == "2026-12-20"
    assert fb["fallback_attempt_date"] == "2026-12-26"
    assert cache_path.read_text(encoding="utf-8") == saved_disk


# ---------------------------------------------------------------------------
# 4. End-to-end Snapshot, Multi-Source KM Left-Truncation Guard & 4-Gate tests
# ---------------------------------------------------------------------------


def test_p2_snapshot_integration_left_truncation_guard_and_metr_isolation() -> None:
    openvlm, mmlb, mathlb = _sample_opencompass_fixtures()
    oc_data = parse_opencompass_vlm_payloads(
        openvlm_obj=openvlm, mmlb_obj=mmlb, mathlb_obj=mathlb, snapshot_date="2026-12-26"
    )
    scenarios, schema, summary = _sample_medhelm_fixtures()
    mh_data = parse_medhelm_payloads(
        scenarios_tables=scenarios, schema_obj=schema, summary_obj=summary, snapshot_date="2026-12-26"
    )
    metr_data = parse_metr_horizons_yaml(_sample_metr_yaml_obj(), snapshot_date="2026-12-26")

    # EEE fixture including MMMU-Pro, OCRBench v2 (ZH), and blocked C-Eval
    models_rows = [
        {"model_key": f"m{i}", "model_id": f"m{i}", "display_name": f"M{i}", "release_date": d}
        for i, d in enumerate(
            ["2024-09-17", "2025-01-21", "2025-04-01", "2025-09-22", "2025-11-18", "2026-07-09"],
            start=1,
        )
    ]
    eval_results_rows = [
        # MMMU-Pro (Apache 2.0)
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m1", "score_canonical": 0.46, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m2", "score_canonical": 0.51, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m3", "score_canonical": 0.63, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m4", "score_canonical": 0.69, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m5", "score_canonical": 0.81, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "paperswithcode%2Fmmmu-pro", "model_key": "m6", "score_canonical": 0.85, "is_slice": False, "is_headline": True, "lower_is_better": False},
        # OCRBench v2 (ZH) (MIT)
        {"evaluation_id": "llm-stats%2Focrbench-v2-zh", "model_key": "m2", "score_canonical": 0.48, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "llm-stats%2Focrbench-v2-zh", "model_key": "m3", "score_canonical": 0.54, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "llm-stats%2Focrbench-v2-zh", "model_key": "m4", "score_canonical": 0.61, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "llm-stats%2Focrbench-v2-zh", "model_key": "m5", "score_canonical": 0.625, "is_slice": False, "is_headline": True, "lower_is_better": False},
        {"evaluation_id": "llm-stats%2Focrbench-v2-zh", "model_key": "m6", "score_canonical": 0.635, "is_slice": False, "is_headline": True, "lower_is_better": False},
        # C-Eval MUST remain excluded even if present in EEE parquet
        {"evaluation_id": "paperswithcode%2Fc-eval", "model_key": "m6", "score_canonical": 0.93, "is_slice": False, "is_headline": True, "lower_is_better": False},
    ]
    eee_data, _ = parse_eee_rows(
        models_rows=models_rows,
        evals_view_rows=[],
        eval_results_rows=eval_results_rows,
        snapshot_date="2026-12-26",
    )
    eee_ids = {b["id"] for b in eee_data["benchmarks"]}
    assert {"eee_mmmu_pro", "eee_ocrbench_v2_zh"}.issubset(eee_ids)
    assert all("c_eval" not in bid for bid in eee_ids)

    # Minimal healthy 15-source snapshot with P2 wired
    epoch_stub = {
        "status": "ok",
        "snapshot_date": "2026-12-26",
        "last_success_date": "2026-12-26",
        "latest_eval_date": "2026-12-21",
        "cohorts": [
            {"era": "2019-2022", "km_rel_to_70": {"n": 2, "events": 2, "censored": 0, "median_months": 26.0, "ci_95": [20.0, 30.0]}},
            {"era": "2023-2024", "km_rel_to_70": {"n": 2, "events": 1, "censored": 1, "median_months": 14.0, "ci_95": [10.0, None]}},
            {"era": "2025-2026", "km_rel_to_70": {"n": 2, "events": 1, "censored": 1, "median_months": 10.5, "ci_95": [8.0, None]}},
        ],
        "headline_metrics": {"latest_km_rel_to_70_months": 10.5},
        "km_benchmark_records": [
            {"benchmark": "Base2019", "source_id": "epoch_ai", "in_eci": True, "era": "2019-2022", "release_date": "2019-07-01", "release_year": 2019, "km_domain": "NLP_Knowledge", "is_event": True, "duration_months": 26.0, "cross_70_date": "2021-09-01", "latest_eval_date": "2024-01-01", "peak_sota": 90.0},
            {"benchmark": "Base2025", "source_id": "epoch_ai", "in_eci": True, "era": "2025-2026", "release_date": "2025-02-01", "release_year": 2025, "km_domain": "Coding_SWE", "is_event": True, "duration_months": 10.5, "cross_70_date": "2025-12-15", "latest_eval_date": "2026-12-21", "peak_sota": 85.0},
        ],
    }

    def _ok_stub(sid: str) -> dict:
        return {"status": "ok", "snapshot_date": "2026-12-26", "last_success_date": "2026-12-26", "as_of": "2026-12-26"}

    ga_stub = {
        **_ok_stub("generational_anchors"),
        "anchors": {
            "swe_rebench_v2": {"status": "ok", "name": "SWE-rebench V2", "peak_sota": 82.7, "latest_date": "2026-12-11"},
            "androidworld": {"status": "ok", "name": "AndroidWorld", "peak_sota": 100.0, "latest_date": "2026-11"},
            "mcpmark_verified": {"status": "ok", "name": "MCPMark Verified", "peak_sota": 96.1, "latest_date": "2026-12-18"},
        },
    }

    snap = build_halflife_snapshot(
        epoch_data=epoch_stub,
        swebench_data={**_ok_stub("swebench"), "peak_sota": 79.2, "last_submission_date": "2026-02-26"},
        ats_data={**_ok_stub("ats"), "tracked_boards_count": 20, "data_eval_roles_total": 112, "by_domain": []},
        marketplace_data={**_ok_stub("expert_marketplace"), "active_projects_total": 364, "hourly_rate_usd": {}, "by_domain": []},
        eee_data=eee_data,
        arc_prize_data={**_ok_stub("arc_prize"), "generations": []},
        livebench_data={**_ok_stub("livebench_v2"), "suites": [], "releases": []},
        tau_bench_data={**_ok_stub("tau_bench"), "tracks": []},
        lmarena_data={**_ok_stub("lmarena"), "tracks": []},
        terminal_bench_data={**_ok_stub("terminal_bench"), "peak_sota": 70.3, "latest_eval_date": "2026-12-21"},
        osworld_v2_data={**_ok_stub("osworld_v2"), "peak_sota": 47.2, "latest_eval_date": "2026-12-23"},
        kernelbench_data={**_ok_stub("kernelbench"), "peak_sota": 23.4, "latest_eval_date": "2026-12-23"},
        cybergym_data={**_ok_stub("cybergym"), "tracks": []},
        generational_anchors_data=ga_stub,
        opencompass_vlm_data=oc_data,
        medhelm_data=mh_data,
        metr_horizons_data=metr_data,
        snapshot_date="2026-12-26",
    )

    # 1. Zero sanitization / Gate 1 errors
    assert audit_payload_sanitization(snap) == []
    assert validate_gate1_schema_and_sanitization(snap) == []

    # 2. Unified 15 collectors / 17 benchmark leaf sources / 19 total leaf sources & per-source licenses
    sh = snap["source_health"]
    assert sh["benchmark_sources_total"] == 15
    assert sh["benchmark_leaf_sources_total"] == 17
    assert sh["leaf_sources_total"] == 19
    assert len(snap["benchmark_saturation"]["source_urls"]) == 17
    assert {"opencompass_vlm", "medhelm", "metr_time_horizons"}.issubset(sh["source_licenses"].keys())
    assert sh["source_licenses"]["metr_time_horizons"]["license"] == "CC BY 4.0"
    assert sh["source_licenses"]["medhelm"]["license"] == "Apache 2.0"
    assert sh["source_licenses"]["opencompass_vlm"]["license_status"] == "partial_unverified"

    # 3. P2 block & dedicated non-percentage METR panel
    assert snap["p2_benchmarks"]["active_sources_count"] == 3
    th = snap["time_horizon_panel"]
    assert th["status"] == "ok"
    assert th["metric_unit"] == "minutes"
    assert th["mix_into_pct_saturation"] is False
    assert th["mix_into_km"] is False
    assert th["peak_p50_horizon"]["hours"] == pytest.approx(17.41)

    # 4. Saturation quadrants contain OpenCompass Chinese/VLM + MedHELM clinical + EEE MMMU-Pro/OCRBench v2 ZH, and ZERO METR
    quads = snap["saturation_quadrants"]
    all_q = quads["low_saturation"] + quads["climbing"] + quads["warning"] + quads["near_saturated"]
    q_names = {x["name"] for x in all_q}
    assert {
        "MMBench-CN v1.1",
        "CCBench",
        "OCRBench",
        "OCRBench v2 (ZH)",
        "MMMU-Pro",
        "HallusionBench",
        "MMVet",
        "BLINK",
        "MathVision",
        "MedCalc-Bench",
        "EHRSQL",
        "MEDEC",
        "EHRSHOT",
        "PubMedQA",
        "MedQA",
        "MedMCQA",
    }.issubset(q_names)
    assert all(x["source_id"] != "metr_time_horizons" for x in all_q)
    assert all(x["metric_unit"] == "pct" for x in all_q)

    # 5. Multi-source KM includes clean P2 records, excludes left-truncated MedQA, and NEVER includes METR
    ms = snap["multi_source_km"]
    assert ms["source_breakdown"].get("opencompass_vlm", 0) >= 5
    assert ms["source_breakdown"].get("medhelm", 0) >= 4  # MedCalc, EHRSQL, MEDEC, EHRSHOT (plus MedMCQA/PubMedQA)
    assert "metr_time_horizons" not in ms["source_breakdown"]
    assert "MedQA" in ms["left_truncated_excluded"]

    # 6. Gate 1 hard-blocks synthetic METR leakage into percentage quadrants or multi_source_km
    bad_snap = json.loads(json.dumps(snap))
    bad_snap["saturation_quadrants"]["low_saturation"].append(
        {"id": "metr_leak", "name": "METR Horizon", "source_id": "metr_time_horizons", "metric_unit": "minutes", "peak_sota": 17.4}
    )
    bad_snap["multi_source_km"]["source_breakdown"]["metr_time_horizons"] = 1
    g1_errs = validate_gate1_schema_and_sanitization(bad_snap)
    assert any("non_pct_time_horizon_leaked_into_quadrant" in e for e in g1_errs)
    assert "non_pct_time_horizon_leaked_into_multi_source_km" in g1_errs

    # 7. Gate 2 evaluates 15 sources with default threshold 12/15
    g2_errs, cov = validate_gate2_source_coverage(snap)
    assert g2_errs == []
    assert cov["benchmark_sources_total"] == 15
    assert cov["benchmark_sources_ok_count"] == 15
    assert cov["min_benchmark_ok_required"] == 12

    # Degrade 3 non-core sources (12/15 ok) -> still passes
    snap_12 = json.loads(json.dumps(snap))
    for k in ("lmarena", "cybergym", "opencompass_vlm"):
        snap_12["source_health"]["sources"][k]["status"] = "degraded_fallback"
        snap_12["source_health"]["sources"][k]["is_stale_fallback"] = True
    g2_12, cov_12 = validate_gate2_source_coverage(snap_12)
    assert g2_12 == []
    assert cov_12["benchmark_sources_ok_count"] == 12

    # Degrade 4 non-core sources (11/15 ok) -> hard blocks
    snap_12["source_health"]["sources"]["medhelm"]["status"] = "degraded_fallback"
    snap_12["source_health"]["sources"]["medhelm"]["is_stale_fallback"] = True
    g2_11, _ = validate_gate2_source_coverage(snap_12)
    assert any("benchmark_coverage_below_threshold: 11/15 ok" in e for e in g2_11)

    # 8. Prompt section includes METR time-horizon summary & stays 100% clean
    prompt_md = format_halflife_prompt_section(snap)
    assert "METR 时间视界独立副面板" in prompt_md
    assert "17.41 小时" in prompt_md
    assert_payload_external_clean(prompt_md, context="p2_prompt_section")


def test_config_yaml_wires_all_p2_wave1_sources() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bs = cfg["benchmark_saturation"]
    for key in ("opencompass_vlm", "medhelm", "metr_time_horizons"):
        assert key in bs, f"Missing {key} in config.yaml benchmark_saturation"
        assert bs[key]["enabled"] is True
