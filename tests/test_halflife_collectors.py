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
    """Create a deterministic Epoch AI benchmark_data.zip covering <2019, 2019-2022, 2023, 2024, 2025-2026."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        meta_csv = "\n".join(
            [
                "benchmark,source_file,release_date,superseded_by",
                "OldPre2019,old_pre2019.csv,2018-03-14,",
                "ClassicA,wino_grande_external.csv,2019-07-24,",
                "ClassicB,classic_b.csv,2021-03-05,",
                "Mid2023,gpqa_diamond.csv,2023-11-20,",
                "Mid2024,mid2024.csv,2024-08-15,",
                "Fast2025,arc_agi_2_external.csv,2025-03-24,",
                "Fast2026,frontiermath_tier_4_v2.csv,2026-06-12,",
                "UnsatFrontier,rli_external.csv,2025-10-29,",
            ]
        )
        zf.writestr("benchmark_metadata.csv", meta_csv)

        def _csv(rows: list[tuple[str, float, str, str]]) -> str:
            lines = ["Model version,mean_score,Release date,Organization"]
            for m, s, d, org in rows:
                lines.append(f"{m},{s},{d},{org}")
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

    by_era = {c["era"]: c for c in parsed["cohorts"]}
    assert parsed["saturation_threshold_pct"] == 70.0
    assert by_era["2019-2022"]["total_benchmarks"] == 2
    assert by_era["2019-2022"]["n_50_to_70"] == 2
    # Median of ~12.0m and ~8.0m is ~10.0m (NOT dragged down by 2018's 0.6m!)
    assert 9.5 <= by_era["2019-2022"]["median_months_50_to_70"] <= 10.5
    assert by_era["2025-2026"]["n_50_to_70"] == 2
    assert 1.6 <= by_era["2025-2026"]["median_months_50_to_70"] <= 1.9
    assert parsed["headline_metrics"]["compression_pct"] > 80.0
    # Complete representative curve points preserved (including points above 70%)
    rep_by_id = {c["id"]: c for c in parsed["representative_curves"]}
    assert rep_by_id["wino_grande"]["points"][-1][1] == 90.0
    assert rep_by_id["arc_agi_2"]["points"][-1][1] == 95.0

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
    assert len(fb_res["cohorts"]) == 4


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
    prompt_md = format_halflife_prompt_section(snap)
    assert "严格按基准真实发布年份分组" in prompt_md
    assert audit_payload_sanitization(prompt_md) == []
