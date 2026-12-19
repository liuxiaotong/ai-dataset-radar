"""Unit tests for P0 Half-Life collectors: Epoch AI, SWE-bench, ATS 20-board, and Expert Marketplace."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from db import RadarDatabase
from halflife_sanitizer import assert_payload_sanitized, audit_payload_sanitization
from halflife_snapshot import build_halflife_snapshot, format_halflife_prompt_section
from scrapers.epoch_benchmarks import EpochBenchmarksScraper, parse_epoch_benchmark_zip
from scrapers.swebench import SWEBenchScraper, parse_swebench_leaderboards
from trackers.ats_jobs_tracker import ATSJobsTracker, classify_ats_role_domain, is_data_eval_role
from trackers.expert_marketplace_tracker import (
    ExpertMarketplaceTracker,
    parse_jobposting_jsonld,
    parse_sitemap_listings,
)

ROOT = Path(__file__).resolve().parent.parent


def _build_synthetic_epoch_zip() -> bytes:
    """Create a deterministic Epoch AI benchmark_data.zip covering <2019, 2019-2022, 2023-2024, 2025-2026,
    EDI scores, stderr noise spikes (EBR-bench/MirrorCode), and built-in cost columns."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        meta_csv = "\n".join(
            [
                "benchmark,source_file,score_column,release_date,superseded_by",
                "OldPre2019,old_pre2019.csv,mean_score,2018-03-14,",
                "ClassicA,wino_grande_external.csv,mean_score,2019-07-24,",
                "ClassicB,classic_b.csv,mean_score,2021-03-05,",
                "Mid2023,gpqa_diamond.csv,mean_score,2023-11-20,",
                "Mid2024,mid2024.csv,mean_score,2024-08-15,",
                "Fast2025,arc_agi_2_external.csv,mean_score,2025-03-24,",
                "Fast2026,frontiermath_tier_4_v2.csv,mean_score,2026-06-12,",
                "NoisySpike,ebr_bench.csv,mean_score,2026-07-01,",
                "MirrorNoisy,mirrorcode.csv,mean_score,2026-06-26,",
                "OSWorld 2.0,osworld_2_external.csv,Binary accuracy,2026-06-26,",
                "CL-bench,cl_bench_external.csv,Overall,2026-02-03,",
                "UnsatFrontier,rli_external.csv,mean_score,2025-10-29,",
            ]
        )
        zf.writestr("benchmark_metadata.csv", meta_csv)

        edi_csv = "\n".join(
            [
                "benchmark_name,is_anchor,benchmark_release_date,edi,estimated_slope_scaled",
                "Mid2023,False,2023-11-20,134.0,0.1174",
                "Fast2025,False,2025-03-24,154.4,0.2178",
                "Fast2026,False,2026-06-12,158.6,0.2565",
                "OSWorld 2.0,False,2026-06-26,169.5,0.1561",
                "CL-bench,False,2026-02-03,179.6,0.0518",
                "UnsatFrontier,False,2025-10-29,177.5,0.1425",
            ]
        )
        zf.writestr("epoch_capabilities_index/edi_scores.csv", edi_csv)
        zf.writestr(
            "epoch_capabilities_index/eci_scores.csv",
            "Model version,ECI Score,Release date,Organization\nM-top,170.5,2026-12-11,OpenAI\n",
        )

        def _csv(rows: list[tuple[str, float, str, str]]) -> str:
            lines = ["Model version,mean_score,Release date,Organization"]
            for m, s, d, org in rows:
                lines.append(f"{m},{s},{d},{org}")
            return "\n".join(lines)

        def _csv_se(rows: list[tuple[str, float, float, str, str]]) -> str:
            lines = ["Model version,mean_score,stderr,Release date,Organization"]
            for m, s, se, d, org in rows:
                lines.append(f"{m},{s},{se},{d},{org}")
            return "\n".join(lines)

        # <2019 benchmark (must NOT be mixed into 2019-2022!) — short 50->70 of ~0.6 months
        zf.writestr(
            "old_pre2019.csv",
            _csv(
                [
                    ("Model-1", 0.40, "2021-10-01", "OpenAI"),
                    ("Model-2", 0.55, "2022-01-27", "Anthropic"),
                    ("Model-3", 0.72, "2022-02-15", "DeepMind"),
                    ("Model-4", 0.86, "2022-03-15", "OpenAI"),
                    ("Model-5", 0.92, "2023-01-10", "Mistral"),
                ]
            ),
        )
        # 2019 benchmark: 50% on 2020-01-01 -> 70% on 2021-01-01 (~12.0 months)
        zf.writestr(
            "wino_grande_external.csv",
            _csv(
                [
                    ("Model-A", 0.35, "2019-08-01", "OpenAI"),
                    ("Model-B", 0.52, "2020-01-01", "DeepMind"),
                    ("Model-C", 0.72, "2021-01-01", "Anthropic"),
                    ("Model-D", 0.86, "2022-05-01", "OpenAI"),
                    ("Model-E", 0.90, "2023-06-01", "xAI"),
                ]
            ),
        )
        # 2021 benchmark: 50% on 2022-01-01 -> 70% on 2022-09-01 (~8.0 months)
        zf.writestr(
            "classic_b.csv",
            _csv(
                [
                    ("M1", 0.25, "2021-04-01", "OpenAI"),
                    ("M2", 0.51, "2022-01-01", "OpenAI"),
                    ("M3", 0.71, "2022-09-01", "Anthropic"),
                    ("M4", 0.87, "2023-05-01", "DeepMind"),
                    ("M5", 0.94, "2024-01-01", "OpenAI"),
                ]
            ),
        )
        # 2023 benchmark: 50% on 2024-01-01 -> 70% on 2024-07-01 (~6.0 months)
        zf.writestr(
            "gpqa_diamond.csv",
            _csv(
                [
                    ("M1", 0.32, "2023-11-25", "Anthropic"),
                    ("M2", 0.52, "2024-01-01", "OpenAI"),
                    ("M3", 0.70, "2024-07-01", "DeepMind"),
                    ("M4", 0.86, "2025-01-01", "xAI"),
                    ("M5", 0.95, "2026-12-10", "OpenAI"),
                ]
            ),
        )
        # 2024 benchmark: 50% on 2024-10-01 -> 70% on 2025-02-01 (~4.0 months)
        zf.writestr(
            "mid2024.csv",
            _csv(
                [
                    ("M1", 0.30, "2024-08-20", "OpenAI"),
                    ("M2", 0.55, "2024-10-01", "Anthropic"),
                    ("M3", 0.74, "2025-02-01", "DeepMind"),
                    ("M4", 0.88, "2025-06-01", "Mistral"),
                    ("M5", 0.93, "2025-10-01", "OpenAI"),
                ]
            ),
        )
        # 2025 benchmark: 50% on 2025-06-01 -> 70% on 2025-08-01 (~2.0 months)
        zf.writestr(
            "arc_agi_2_external.csv",
            _csv(
                [
                    ("M1", 0.25, "2025-04-01", "OpenAI"),
                    ("M2", 0.54, "2025-06-01", "Anthropic"),
                    ("M3", 0.72, "2025-08-01", "DeepMind"),
                    ("M4", 0.87, "2025-10-01", "OpenAI"),
                    ("M5", 0.95, "2026-12-11", "xAI"),
                ]
            ),
        )
        # 2026 benchmark: 50% on 2026-07-01 -> 70% on 2026-08-15 (~1.5 months)
        zf.writestr(
            "frontiermath_tier_4_v2.csv",
            _csv(
                [
                    ("M1", 0.20, "2026-06-15", "OpenAI"),
                    ("M2", 0.52, "2026-07-01", "Anthropic"),
                    ("M3", 0.75, "2026-08-15", "DeepMind"),
                    ("M4", 0.89, "2026-10-01", "OpenAI"),
                    ("M5", 0.96, "2026-12-15", "OpenAI"),
                ]
            ),
        )
        # High-stderr noise spikes (must be filtered out of cohorts & newly_saturated!)
        zf.writestr(
            "ebr_bench.csv",
            _csv_se(
                [
                    ("M1", 0.25, 0.03, "2026-05-01", "OpenAI"),
                    ("M2", 0.45, 0.04, "2026-07-01", "Anthropic"),
                    ("M3", 0.57, 0.0602, "2026-09-01", "DeepMind"),
                    ("M4", 0.76, 0.0838, "2026-09-03", "OpenAI"),
                    ("M5", 0.98, 0.0117, "2026-11-18", "OpenAI"),
                ]
            ),
        )
        zf.writestr(
            "mirrorcode.csv",
            _csv_se(
                [
                    ("M1", 0.32, 0.099, "2025-12-11", "OpenAI"),
                    ("M2", 0.43, 0.096, "2026-04-16", "Anthropic"),
                    ("M3", 0.656, 0.1085, "2026-05-28", "DeepMind"),
                    ("M4", 0.70, 0.1044, "2026-06-09", "OpenAI"),
                    ("M5", 0.989, 0.011, "2026-11-09", "OpenAI"),
                ]
            ),
        )
        # <40% OSWorld 2.0 with built-in Estimated cost (USD) column
        zf.writestr(
            "osworld_2_external.csv",
            "\n".join(
                [
                    "Model version,Binary accuracy,Release date,Organization,Estimated cost (USD)",
                    "M1,0.083,2026-02-17,OpenAI,258.78",
                    "M2,0.139,2026-04-16,Anthropic,1550.0",
                    "M3,0.185,2026-05-28,DeepMind,2410.0",
                    "M4,0.289,2026-07-09,OpenAI,3870.0",
                    "M5,0.314,2026-07-24,Anthropic,",
                ]
            ),
        )
        # <40% CL-bench with Overall score column (low slope durable)
        zf.writestr(
            "cl_bench_external.csv",
            "\n".join(
                [
                    "Model version,Overall,Overall std dev,Release date,Organization",
                    "M1,0.178,0.005,2025-04-16,OpenAI",
                    "M2,0.200,0.004,2025-08-01,Anthropic",
                    "M3,0.211,0.003,2025-11-13,DeepMind",
                    "M4,0.237,0.002,2025-12-10,xAI",
                    "M5,0.279,0.000,2026-03-05,OpenAI",
                ]
            ),
        )
        # Unsaturated fast-climbing benchmark (peak 42%, +32pp in 6m)
        zf.writestr(
            "rli_external.csv",
            _csv(
                [
                    ("M1", 0.05, "2025-11-01", "OpenAI"),
                    ("M2", 0.10, "2026-04-01", "Anthropic"),
                    ("M3", 0.22, "2026-07-01", "DeepMind"),
                    ("M4", 0.34, "2026-10-01", "xAI"),
                    ("M5", 0.42, "2026-11-18", "OpenAI"),
                ]
            ),
        )
    return buf.getvalue()


def test_epoch_parser_strict_release_year_excludes_pre_2019_and_strips_companies() -> None:
    parsed = parse_epoch_benchmark_zip(_build_synthetic_epoch_zip(), snapshot_date="2026-12-19")
    assert parsed["status"] == "ok"
    assert parsed["cohort_definition"] == "strict_release_year"

    # Pre-2019 benchmark MUST be listed separately and NOT mixed into 2019-2022
    assert len(parsed["pre_2019_excluded"]) == 1
    assert parsed["pre_2019_excluded"][0]["benchmark"] == "OldPre2019"
    assert parsed["pre_2019_excluded"][0]["release_year"] == 2018

    # 3 merged cohorts: 2019-2022, 2023-2024 (no n=1 orphan), 2025-2026
    assert [c["era"] for c in parsed["cohorts"]] == ["2019-2022", "2023-2024", "2025-2026"]
    by_era = {c["era"]: c for c in parsed["cohorts"]}
    assert parsed["saturation_threshold_pct"] == 70.0
    assert by_era["2019-2022"]["total_benchmarks"] == 2
    assert by_era["2019-2022"]["n_50_to_70"] == 2
    assert 9.5 <= by_era["2019-2022"]["median_months_50_to_70"] <= 10.5
    assert by_era["2023-2024"]["n_50_to_70"] == 2
    assert 4.8 <= by_era["2023-2024"]["median_months_50_to_70"] <= 5.2

    # High-stderr spikes (NoisySpike 0.1m, MirrorNoisy 0.4m) MUST be filtered out!
    assert by_era["2025-2026"]["n_50_to_70"] == 2
    assert 1.6 <= by_era["2025-2026"]["median_months_50_to_70"] <= 1.9
    filtered_names = {x["benchmark"] for x in parsed["noise_filtered_crossings"]}
    assert {"NoisySpike", "MirrorNoisy"} == filtered_names
    newly_names = {x["name"] for x in parsed["newly_saturated"]}
    assert "NoisySpike" not in newly_names and "MirrorNoisy" not in newly_names

    # WinoGrande replaced by <40% OSWorld 2.0 in representative_curves
    rep_by_id = {c["id"]: c for c in parsed["representative_curves"]}
    assert "wino_grande" not in rep_by_id
    assert rep_by_id["osworld_2"]["points"][-1][1] == 31.4
    assert rep_by_id["arc_agi_2"]["points"][-1][1] == 95.0

    # EDI slopes & cost columns parsed cleanly
    edi_by_name = {x["name"]: x for x in parsed["edi_benchmarks"]}
    assert edi_by_name["CL-bench"]["edi_slope"] == pytest.approx(0.0518, abs=1e-4)
    assert edi_by_name["CL-bench"]["durability_band"] == "durable"
    assert edi_by_name["OSWorld 2.0"]["cost_summary"]["median_usd"] == pytest.approx(1980.0, abs=1.0)
    assert parsed["frontier_eci_latest"]["max_eci"] == pytest.approx(170.5, abs=0.1)

    # Company/organization names from CSV rows must NEVER leak into parsed output
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_epoch_scraper_falls_back_to_cache_on_network_failure(tmp_path: Path) -> None:
    cache_path = tmp_path / "epoch_cache.json"
    mock_http = MagicMock()
    mock_http.get = AsyncMock(return_value=_build_synthetic_epoch_zip())

    scraper = EpochBenchmarksScraper(http_client=mock_http, cache_path=cache_path)
    ok_res = await scraper.fetch(snapshot_date="2026-12-12")
    assert ok_res["status"] == "ok"
    assert cache_path.is_file()

    # Now simulate outage -> returns degraded_fallback from cache
    mock_http.get = AsyncMock(return_value=None)
    fb_res = await scraper.fetch(snapshot_date="2026-12-19")
    assert fb_res["status"] == "degraded_fallback"
    assert fb_res["is_stale_fallback"] is True
    assert len(fb_res["cohorts"]) == 3


def test_swebench_parser_strips_agent_vendor_names_and_detects_stall() -> None:
    raw = {
        "leaderboards": [
            {
                "name": "Verified",
                "results": [
                    {"date": "2023-10-10", "resolved": 4.4, "name": "OpenAI GPT-4"},
                    {"date": "2024-10-28", "resolved": 50.0, "name": "Anthropic Claude Agent"},
                    {"date": "2025-07-01", "resolved": 75.4, "name": "DeepMind SWE"},
                    {"date": "2025-12-05", "resolved": 79.2, "name": "Scale AI Agent"},
                    {"date": "2026-02-26", "resolved": 78.8, "name": "Mistral Dev"},
                ],
            }
        ]
    }
    parsed = parse_swebench_leaderboards(raw, snapshot_date="2026-12-19")
    assert parsed["status"] == "ok"
    assert parsed["peak_sota"] == 79.2
    assert parsed["cross_70_date"] == "2025-07-01"
    assert parsed["months_50_to_70"] is not None
    assert parsed["last_submission_date"] == "2026-02-26"
    assert parsed["is_stalled"] is True
    assert parsed["stalled_days"] > 200
    assert audit_payload_sanitization(parsed) == []


@pytest.mark.asyncio
async def test_ats_tracker_aggregates_20_boards_anonymously_and_tracks_weekly_churn(tmp_path: Path) -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert len(cfg["ats_jobs_tracker"]["boards"]) == 20

    db = RadarDatabase(str(tmp_path / "radar.db"))
    test_cfg = {
        "ats_jobs_tracker": {
            "enabled": True,
            "rate_limit_rps": 100.0,
            "boards": [
                {"provider": "ashby", "slug": "openai", "org_group": "frontier_labs"},
                {"provider": "greenhouse", "slug": "anthropic", "org_group": "frontier_labs"},
                {"provider": "greenhouse", "slug": "scaleai", "org_group": "data_organizations"},
            ],
        }
    }

    week1_responses = {
        "openai": {
            "jobs": [
                {"id": "j1", "title": "Post Training, Memory", "department": "Research", "publishedAt": "2026-12-01"},
                {"id": "j2", "title": "Office Receptionist", "department": "Ops", "publishedAt": "2026-12-01"},
            ]
        },
        "anthropic": {
            "jobs": [
                {"id": "a1", "title": "Cyber Evaluations Engineer", "departments": [{"name": "Safeguards"}], "updated_at": "2026-12-02"},
            ]
        },
        "scaleai": None,  # Simulate partial board failure
    }

    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(
        side_effect=lambda url, **kw: (
            week1_responses["openai"]
            if "openai" in url
            else week1_responses["anthropic"]
            if "anthropic" in url
            else None
        )
    )

    tracker = ATSJobsTracker(
        test_cfg, http_client=mock_http, db=db, cache_path=tmp_path / "ats_cache.json"
    )
    w1 = await tracker.fetch_all(snapshot_date="2026-12-12", persist_db=True)
    assert w1["status"] == "partial"
    assert w1["boards_succeeded"] == 2
    assert w1["boards_failed"] == 1
    assert w1["data_eval_roles_total"] == 2
    assert w1["is_baseline_snapshot"] is True
    assert audit_payload_sanitization(w1) == []

    # Week 2: j1 closed, new role j3 opened on openai; scaleai recovers
    mock_http.get_json = AsyncMock(
        side_effect=lambda url, **kw: (
            {
                "jobs": [
                    {"id": "j3", "title": "Agent Post-Training, Computer Use Research", "department": "Research", "publishedAt": "2026-12-15"}
                ]
            }
            if "openai" in url
            else week1_responses["anthropic"]
            if "anthropic" in url
            else {
                "jobs": [
                    {"id": "s1", "title": "Frontier Data Strategist", "departments": [{"name": "Data"}], "updated_at": "2026-12-16"}
                ]
            }
        )
    )
    w2 = await tracker.fetch_all(snapshot_date="2026-12-19", persist_db=True)
    assert w2["status"] == "ok"
    assert w2["is_baseline_snapshot"] is False
    assert w2["data_eval_roles_total"] == 3
    assert w2["new_roles_this_week"] == 2
    assert w2["closed_roles_this_week"] == 1
    assert w2["net_change_this_week"] == 1
    assert audit_payload_sanitization(w2) == []
    db.close()


@pytest.mark.asyncio
async def test_expert_marketplace_graceful_degradation_on_403_and_timeout(tmp_path: Path) -> None:
    """Hard Constraint #4: HTTP 403 and timeouts must preserve last OK snapshot without crashing."""
    db = RadarDatabase(str(tmp_path / "radar.db"))
    cfg = {
        "expert_marketplace_tracker": {
            "enabled": True,
            "sitemap_url": "https://work.mercor.com/sitemap.xml",
            "job_url_prefix": "/jobs/list_",
            "user_agent": "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/; research-snapshot)",
            "timeout_seconds": 5,
            "rate_limit_rps": 100.0,
            "max_new_detail_fetches": 5,
        }
    }
    cache_path = tmp_path / "mkt_cache.json"

    sitemap_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset>
      <url><loc>https://work.mercor.com/jobs/list_environment-engineer-ai-agent-eval</loc></url>
      <url><loc>https://work.mercor.com/jobs/list_medical-clinical-specialist</loc></url>
      <url><loc>https://work.mercor.com/jobs/list_multimodal-audio-linguist</loc></url>
    </urlset>"""

    sample_html = """<html><head><script type="application/ld+json">
    {"@type": "JobPosting", "title": "Environment Engineer: AI Agent Evaluation",
     "datePosted": "2026-12-01", "validThrough": "2027-01-31",
     "baseSalary": {"currency": "USD", "value": {"minValue": 120, "maxValue": 200, "unitText": "HOUR"}}}
    </script></head></html>"""

    # 1. Cold start HTTP 403 -> returns unavailable cleanly, does NOT raise
    mock_http_403 = MagicMock()
    mock_http_403.get = AsyncMock(return_value=None)
    tracker = ExpertMarketplaceTracker(cfg, http_client=mock_http_403, db=db, cache_path=cache_path)
    cold_403 = await tracker.fetch(snapshot_date="2026-12-05", persist_db=True)
    assert cold_403["status"] == "unavailable"
    assert cold_403["active_projects_total"] == 0
    assert audit_payload_sanitization(cold_403) == []

    # 2. Successful snapshot on 2026-12-12
    seen_headers: list[dict] = []

    async def fake_get_ok(url: str, headers=None, **kw):
        seen_headers.append(dict(headers or {}))
        if "sitemap.xml" in url:
            return sitemap_xml.encode("utf-8")
        return sample_html.encode("utf-8")

    mock_http_ok = MagicMock()
    mock_http_ok.get = AsyncMock(side_effect=fake_get_ok)
    tracker._http = mock_http_ok
    ok_res = await tracker.fetch(snapshot_date="2026-12-12", persist_db=True)
    assert ok_res["status"] == "ok"
    assert ok_res["active_projects_total"] == 3
    assert ok_res["hourly_rate_usd"]["min"] == 120
    assert ok_res["hourly_rate_usd"]["max"] == 200
    assert seen_headers and "AI-Dataset-Radar" in seen_headers[0].get("User-Agent", "")
    assert audit_payload_sanitization(ok_res) == []

    # 3. Simulated HTTP 403 on 2026-12-19 -> preserves 2026-12-12 snapshot & does NOT mark projects disappeared!
    mock_http_fail = MagicMock()
    mock_http_fail.get = AsyncMock(return_value=None)
    tracker._http = mock_http_fail
    fb_403 = await tracker.fetch(snapshot_date="2026-12-19", persist_db=True)
    assert fb_403["status"] == "degraded_fallback"
    assert fb_403["is_stale_fallback"] is True
    assert fb_403["active_projects_total"] == 3
    assert fb_403["last_success_date"] == "2026-12-12"
    assert fb_403["closed_projects_this_week"] == 0
    assert audit_payload_sanitization(fb_403) == []
    # DB active projects must still be active (not falsely closed!)
    proj_map = db.get_marketplace_projects_map()
    assert all(p["is_active"] == 1 for p in proj_map.values())

    # 4. Simulated TimeoutError on 2026-12-26 -> preserves snapshot cleanly
    async def fake_timeout(*args, **kwargs):
        raise asyncio.TimeoutError()

    mock_http_to = MagicMock()
    mock_http_to.get = AsyncMock(side_effect=fake_timeout)
    tracker._http = mock_http_to
    fb_to = await tracker.fetch(snapshot_date="2026-12-26", persist_db=True)
    assert fb_to["status"] == "degraded_fallback"
    assert "timeout" in fb_to["degrade_reason"].lower()
    assert fb_to["active_projects_total"] == 3
    assert audit_payload_sanitization(fb_to) == []
    db.close()


def test_dead_sources_disabled_by_default_in_config_and_code_preserved() -> None:
    """Hard Constraint #5: 4 dead sources disabled by default in config.yaml, code kept intact."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["x_tracker"]["enabled"] is False
    assert cfg["reddit_tracker"]["enabled"] is False
    assert cfg["github_trending"]["enabled"] is False
    assert cfg["sources"]["semantic_scholar"]["enabled"] is False

    # Code modules still exist
    assert (ROOT / "src/trackers/x_tracker.py").is_file()
    assert (ROOT / "src/trackers/reddit_tracker.py").is_file()
    assert (ROOT / "src/trackers/github_trending_tracker.py").is_file()
    assert (ROOT / "src/scrapers/semantic_scholar.py").is_file()


def test_helpers_and_full_snapshot_assembly() -> None:
    assert is_data_eval_role("Post Training, Memory") is True
    assert is_data_eval_role("Senior Facilities Coordinator") is False
    assert classify_ats_role_domain("Red Team Engineer, Safeguards") == "safety_red_team"

    parsed_epoch = parse_epoch_benchmark_zip(_build_synthetic_epoch_zip(), snapshot_date="2026-12-19")
    parsed_swe = parse_swebench_leaderboards(
        {"leaderboards": [{"name": "Verified", "results": [{"date": "2024-10-28", "resolved": 50.0}, {"date": "2025-12-05", "resolved": 79.2}]}]},
        snapshot_date="2026-12-19",
    )
    snap = build_halflife_snapshot(
        epoch_data=parsed_epoch,
        swebench_data=parsed_swe,
        snapshot_date="2026-12-19",
    )
    assert_payload_sanitized(snap)
    assert snap["schema_version"] == "2.0"
    assert snap["slope_sota_quadrant"]["points_count"] >= 4
    assert snap["environment_rotation"]["pairs"]
    prompt_md = format_halflife_prompt_section(snap)
    assert "stderr ≤ 5%" in prompt_md
    assert "污染退役" in prompt_md
    assert audit_payload_sanitization(prompt_md) == []
