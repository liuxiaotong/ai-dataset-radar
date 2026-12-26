"""Unit tests for Half-Life Observatory 100x P0 upstream upgrades (P0-1, P0-2, P0-4).

Covers:
  - P0-2.1: Epoch preferred_score_by_file propagation (METR & GeoBench parsed non-empty,
    EXPLICIT_SCORE_COLUMN_OVERRIDES for WeirdML v3 with dynamic Max performance note,
    zero undeclared column mismatches).
  - P0-2.2: Expert marketplace backfill deadlock fix (rate_min is None & detail_fetched_at is None,
    detail_fetched_at recorded on 200 even without salary, body-text domain classification).
  - P0-2.3: Generational swimlane dynamic baton-pass guard (SOTA >= 70% moves to legacy,
    right-side active successors strictly < 70%, honest empty state when none remain).
  - P0-2.4: GenerationalAnchorsScraper marks is_stale_fallback=True & stale_sub_anchors on partial fallback.
  - P0-2.5: tau_bench banking_knowledge consistency_decay filters out sub_type == 'custom'.
  - P0-1.1: AsyncHTTPClient ETag / Last-Modified conditional request cache (304 reuse).
  - P0-1.2: AsyncHTTPClient 503/429/502/timeout exponential backoff (1/2/4/8s + jitter, Retry-After, 503x2->200).
  - P0-1.3: Rolling 7-day window in record_ats_snapshot & record_marketplace_snapshot.
  - P0-1.4: Daily 01:00 UTC schedule in refresh-observatory.yml & Gate 4 unchanged skip.
  - P0-4: Pure-stdlib Kaplan-Meier survival estimator (Greenwood 95% CI), Log-Rank test,
    DTBench retrospective exclusion, 0-day breakthrough inclusion (GSO-Bench, CritPt v2),
    and honest stderr disclosure in methodology_audit.
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import zipfile

from aioresponses import aioresponses
import pytest
import yaml

from db import RadarDatabase
from halflife_sanitizer import assert_payload_external_clean
from halflife_snapshot import build_halflife_snapshot
from refresh_observatory import (
    validate_gate2_source_coverage,
    validate_gate4_substantive_diff,
)
from scrapers.benchmarks.generational_anchors import GenerationalAnchorsScraper
from scrapers.benchmarks.tau_bench import parse_tau_submissions
from scrapers.epoch_benchmarks import (
    EXPLICIT_SCORE_COLUMN_OVERRIDES,
    compute_kaplan_meier,
    compute_log_rank_test,
    parse_epoch_benchmark_zip,
)
from trackers.expert_marketplace_tracker import (
    ExpertMarketplaceTracker,
    parse_jobposting_jsonld,
)
from utils.async_http import AsyncHTTPClient

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# P0-2.1: Epoch score column metadata propagation + WeirdML v3 dynamic note
# ---------------------------------------------------------------------------


def _build_p0_epoch_fixture_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "benchmark_metadata.csv",
            "\n".join(
                [
                    "benchmark,source_file,score_column,release_date,superseded_by",
                    "METR Time Horizons,metr_time_horizons_external.csv,average_score,2025-03-19,",
                    "GeoBench,geobench_external.csv,ACW Country %,2025-03-01,",
                    "WeirdML v3,weirdml_v3_external.csv,Max performance,2026-09-18,",
                    "DTBench,dtbench_external.csv,mean_score,2026-08-12,",
                    "GSO-Bench,gso_external.csv,mean_score,2025-05-29,",
                    "CritPt v2,critpt_v2_external.csv,mean_score,2026-10-22,",
                    "Classic2019,classic2019.csv,mean_score,2019-07-24,",
                    "Classic2020,classic2020.csv,mean_score,2020-09-07,",
                    "Classic2021,classic2021.csv,mean_score,2021-10-27,",
                    "Mid2023,mid2023.csv,mean_score,2023-11-20,",
                    "Active2026,active2026.csv,mean_score,2026-03-11,",
                    "Steady2025,steady2025.csv,mean_score,2025-01-16,",
                ]
            ),
        )
        zf.writestr(
            "epoch_capabilities_index/edi_scores.csv",
            "\n".join(
                [
                    "benchmark_name,edi,estimated_slope_scaled",
                    "WeirdML v3,167.6,0.167",
                    "Active2026,189.9,0.110",
                ]
            ),
        )

        # METR: first candidate 'Time horizon' is non-pct minutes; metadata 'average_score' is pct!
        zf.writestr(
            "metr_time_horizons_external.csv",
            "\n".join(
                [
                    "Model version,Time horizon,average_score,Release date",
                    "M1,30.0,0.22,2024-06-01",
                    "M2,90.0,0.45,2024-10-01",
                    "M3,180.0,0.52,2024-12-17",
                    "M4,420.0,0.64,2025-06-01",
                    "M5,1044.8,0.852,2025-11-18",
                ]
            ),
        )
        # GeoBench: 'ACW Avg Score' is 0..5000 points; metadata 'ACW Country %' is pct!
        zf.writestr(
            "geobench_external.csv",
            "\n".join(
                [
                    "Model version,ACW Avg Score,ACW Country %,Release date",
                    "M1,1800,0.38,2024-03-01",
                    "M2,2400,0.55,2024-07-18",
                    "M3,3200,0.72,2024-09-24",
                    "M4,4100,0.84,2025-05-01",
                    "M5,4404,0.89,2026-01-10",
                ]
            ),
        )
        # WeirdML v3: EXPLICIT_SCORE_COLUMN_OVERRIDES keeps efficiency-weighted 'Score' (45.5%)
        # while dynamically capturing full-budget 'Max performance' (68.9%) — distinct from old hardcoded 43.1/65.3!
        zf.writestr(
            "weirdml_v3_external.csv",
            "\n".join(
                [
                    "Model version,Score,Max performance,Release date",
                    "M1,0.15,0.25,2026-09-20",
                    "M2,0.22,0.38,2026-10-01",
                    "M3,0.31,0.50,2026-10-15",
                    "M4,0.39,0.61,2026-11-01",
                    "M5,0.455,0.689,2026-11-15",
                ]
            ),
        )
        # DTBench: pure retrospective sample released 2026-08-12 but crossed 50% in 2023 & 70% in 2024!
        zf.writestr(
            "dtbench_external.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.627,2023-06-13",
                    "M2,0.680,2024-03-01",
                    "M3,0.740,2024-12-17",
                    "M4,0.890,2025-10-01",
                    "M5,0.992,2026-11-01",
                ]
            ),
        )
        # GSO-Bench: 0-day jump from <50% directly to 78.4% after release (must NOT be dropped from 50->70!)
        zf.writestr(
            "gso_external.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.046,2025-06-10",
                    "M2,0.180,2025-09-01",
                    "M3,0.350,2026-01-15",
                    "M4,0.480,2026-04-01",
                    "M5,0.784,2026-06-09",
                ]
            ),
        )
        # CritPt v2: 0-day breakthrough in 2026 (same era), released 2026-10-22 after 2026-07-09 scoring
        zf.writestr(
            "critpt_v2_external.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.10,2025-11-01",
                    "M2,0.22,2026-02-01",
                    "M3,0.38,2026-04-01",
                    "M4,0.45,2026-06-01",
                    "M5,0.863,2026-07-09",
                ]
            ),
        )
        # 2019-2022 cohort (long effective shelf-life: 26.6m, 18.2m, 13.0m)
        zf.writestr(
            "classic2019.csv",
            "\n".join(
                [
                    "Model version,mean_score,stderr,Release date",
                    "M1,0.35,0.02,2019-08-01",
                    "M2,0.58,0.02,2019-11-05",
                    "M3,0.65,0.02,2020-08-01",
                    "M4,0.72,0.02,2021-10-11",
                    "M5,0.89,0.01,2022-09-01",
                ]
            ),
        )
        zf.writestr(
            "classic2020.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.30,2020-10-01",
                    "M2,0.45,2021-06-01",
                    "M3,0.55,2021-12-08",
                    "M4,0.74,2022-03-15",
                    "M5,0.88,2023-06-01",
                ]
            ),
        )
        zf.writestr(
            "classic2021.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.20,2021-11-01",
                    "M2,0.52,2022-03-15",
                    "M3,0.63,2022-08-01",
                    "M4,0.75,2022-11-28",
                    "M5,0.94,2024-01-01",
                ]
            ),
        )
        # 2023-2024 cohort (12.9m)
        zf.writestr(
            "mid2023.csv",
            "\n".join(
                [
                    "Model version,mean_score,stderr,Release date",
                    "M1,0.30,0.02,2023-12-01",
                    "M2,0.44,0.02,2024-03-01",
                    "M3,0.53,0.02,2024-06-20",
                    "M4,0.72,0.02,2024-12-17",
                    "M5,0.90,0.01,2025-10-01",
                ]
            ),
        )
        # 2025-2026 cohort: 1 saturated non-retro (~10.8m) + 1 right-censored (<70%)
        zf.writestr(
            "steady2025.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.18,2025-02-01",
                    "M2,0.52,2025-04-16",
                    "M3,0.61,2025-08-01",
                    "M4,0.74,2025-12-11",
                    "M5,0.91,2026-06-01",
                ]
            ),
        )
        zf.writestr(
            "active2026.csv",
            "\n".join(
                [
                    "Model version,mean_score,Release date",
                    "M1,0.12,2026-03-20",
                    "M2,0.21,2026-05-01",
                    "M3,0.30,2026-07-01",
                    "M4,0.38,2026-09-01",
                    "M5,0.446,2026-11-23",
                ]
            ),
        )
    return buf.getvalue()


def test_p0_2_1_epoch_metadata_columns_metr_geobench_and_dynamic_weirdml() -> None:
    parsed = parse_epoch_benchmark_zip(_build_p0_epoch_fixture_zip(), snapshot_date="2026-12-26")
    assert parsed["status"] == "ok"
    assert_payload_external_clean(parsed, context="p0_epoch_fixture")

    audit = parsed["methodology_audit"]
    assert audit["score_column_audit"]["undeclared_mismatches"] == []
    assert audit["score_column_audit"]["explicit_overrides"] == {
        "weirdml_v3_external.csv": EXPLICIT_SCORE_COLUMN_OVERRIDES["weirdml_v3_external.csv"]
    }

    # METR Time Horizons & GeoBench must be parsed cleanly as pct benchmarks (no longer dropped/non-pct)
    newly_names = {x["name"] for x in parsed["newly_saturated"]}
    assert "METR Time Horizons" in newly_names
    retro_names = set(audit["retrospective_saturated_before_release"]["benchmarks"])
    assert "GeoBench" in retro_names

    # WeirdML v3 keeps efficiency-weighted Score (45.5%) and dynamically surfaces Max performance (68.9%)
    weird_edi = next(x for x in parsed["edi_benchmarks"] if x["file"] == "weirdml_v3_external.csv")
    assert weird_edi["peak_sota"] == pytest.approx(45.5, abs=0.05)
    assert weird_edi["companion_peak_sota"] == pytest.approx(68.9, abs=0.05)

    snap = build_halflife_snapshot(epoch_data=parsed, snapshot_date="2026-12-26")
    climbing = {x["name"]: x for x in snap["saturation_quadrants"]["climbing"]}
    assert "WeirdML v3" in climbing
    assert "45.5%" in climbing["WeirdML v3"]["note_zh"]
    assert "68.9%" in climbing["WeirdML v3"]["note_zh"]
    assert "45.5%" in climbing["WeirdML v3"]["note_en"]
    assert "68.9%" in climbing["WeirdML v3"]["note_en"]
    assert "43.1%" not in climbing["WeirdML v3"]["note_zh"]
    assert "65.3%" not in climbing["WeirdML v3"]["note_zh"]


# ---------------------------------------------------------------------------
# P0-4: KM survival estimator, DTBench exclusion, 0-day jumps, stderr audit
# ---------------------------------------------------------------------------


def test_p0_4_kaplan_meier_estimator_on_known_small_sample() -> None:
    # Classic small sample:
    # t=2 (event), t=4 (censored), t=6 (event), t=8 (event), t=10 (censored)
    # n=5:
    #   at t=2: d=1, at_risk=5 -> S(2) = 4/5 = 0.80
    #   at t=4: c=1 -> at_risk becomes 3
    #   at t=6: d=1, at_risk=3 -> S(6) = 0.80 * 2/3 = 0.5333
    #   at t=8: d=1, at_risk=2 -> S(8) = 0.5333 * 1/2 = 0.2667 (< 0.5 -> median = 8.0)
    res = compute_kaplan_meier([(2.0, True), (4.0, False), (6.0, True), (8.0, True), (10.0, False)])
    assert res["n"] == 5
    assert res["events"] == 3
    assert res["censored"] == 2
    assert res["median_months"] == pytest.approx(8.0, abs=0.01)
    assert res["ci_95"][0] is not None and res["ci_95"][0] <= 8.0

    # Uncensored even sample with exact 0.5 plateau: S(2)=0.75, S(4)=0.50, S(6)=0.25 -> midpoint (4+6)/2 = 5.0
    res_even = compute_kaplan_meier([(2.0, True), (4.0, True), (6.0, True), (8.0, True)])
    assert res_even["median_months"] == pytest.approx(5.0, abs=0.01)

    # Log-rank test detects faster saturation in group_b
    lr = compute_log_rank_test(
        [(20.0, True), (25.0, True), (30.0, True), (35.0, False)],
        [(2.0, True), (4.0, True), (6.0, True), (8.0, False)],
    )
    assert lr["z"] is not None and lr["z"] < -2.0
    assert lr["p_two_sided"] is not None and lr["p_two_sided"] < 0.05


def test_p0_4_dtbench_excluded_zero_day_included_and_stderr_honestly_disclosed() -> None:
    parsed = parse_epoch_benchmark_zip(_build_p0_epoch_fixture_zip(), snapshot_date="2026-12-26")
    audit = parsed["methodology_audit"]
    cohorts = {c["era"]: c for c in parsed["cohorts"]}

    # DTBench (2023->2024 retrospective, 18.2m) MUST NOT pollute 2025-2026 cohorts
    assert "DTBench" in audit["retrospective_saturated_before_release"]["benchmarks"]
    assert "DTBench" in audit["retrospective_saturated_before_release"]["cross_era_excluded_from_50_to_70"]
    assert 18.2 not in cohorts["2025-2026"]["values_50_to_70"]

    # 0-day breakthroughs (GSO-Bench, CritPt v2) MUST be included in 50->70 KM & audit
    zdays = set(audit["zero_day_breakthroughs"]["benchmarks"])
    assert {"GSO-Bench", "CritPt v2"}.issubset(zdays)
    assert 0.0 in cohorts["2025-2026"]["values_50_to_70"]
    assert cohorts["2025-2026"]["km_50_to_70"]["zero_day_breakthrough_count"] >= 2

    # Primary KM release->70 shows clear compression from 2019-2022 to 2025-2026
    km_19 = cohorts["2019-2022"]["km_rel_to_70"]
    km_25 = cohorts["2025-2026"]["km_rel_to_70"]
    assert km_19["median_months"] > km_25["median_months"]
    assert km_25["censored"] >= 1
    assert parsed["headline_metrics"]["primary_metric"] == "km_rel_to_70"
    assert parsed["headline_metrics"]["latest_km_rel_to_70_months"] == km_25["median_months"]

    # Honest stderr reporting audit: explicitly counts benchmarks lacking stderr
    se_audit = audit["stderr_reporting"]
    assert se_audit["with_stderr_count"] == 2
    assert se_audit["without_stderr_count"] == se_audit["total_eligible"] - 2
    assert "GSO-Bench" in se_audit["without_stderr_benchmarks"]


# ---------------------------------------------------------------------------
# P0-2.2: Expert marketplace backfill deadlock fix & body classification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_2_marketplace_backfills_unfetched_projects_and_classifies_body(tmp_path: Path) -> None:
    db = RadarDatabase(str(tmp_path / "radar.db"))
    cfg = {
        "expert_marketplace_tracker": {
            "enabled": True,
            "sitemap_url": "https://work.mercor.com/sitemap.xml",
            "job_url_prefix": "/jobs/list_",
            "timeout_seconds": 5,
            "rate_limit_rps": 200.0,
            "max_new_detail_fetches": 3,
            "detail_concurrency": 5,
        }
    }
    # 6 projects: vague slugs so only detail body reveals legal/finance domain
    sitemap_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><urlset>'
        + "".join(
            f"<url><loc>https://work.mercor.com/jobs/list_role-{i}</loc></url>"
            for i in range(1, 7)
        )
        + "</urlset>"
    )

    fetched_urls: list[str] = []

    async def fake_get(url: str, headers=None, **kw):
        fetched_urls.append(url)
        if "sitemap.xml" in url:
            return sitemap_xml.encode("utf-8")
        # role-1 has NO hourly rate (must get detail_fetched_at stamped so it isn't retried!)
        if url.endswith("list_role-1"):
            return (
                '<html><head><script type="application/ld+json">'
                '{"@type":"JobPosting","title":"Senior Specialist",'
                '"description":"Review corporate litigation contracts, patent compliance, and legal counsel briefs."}'
                "</script></head></html>"
            ).encode("utf-8")
        return (
            '<html><head><script type="application/ld+json">'
            '{"@type":"JobPosting","title":"Domain Expert",'
            '"description":"Evaluate legal compliance and attorney contract review workflows.",'
            '"datePosted":"2026-12-01","baseSalary":{"currency":"USD","value":{"minValue":140,"maxValue":180,"unitText":"HOUR"}}}'
            "</script></head></html>"
        ).encode("utf-8")

    mock_http = MagicMock()
    mock_http.get = AsyncMock(side_effect=fake_get)
    tracker = ExpertMarketplaceTracker(cfg, http_client=mock_http, db=db, cache_path=tmp_path / "mkt.json")

    # Run 1: fetches 3 of 6 details (capped at max_new_detail_fetches=3); all 6 stored in DB
    r1 = await tracker.fetch(snapshot_date="2026-12-20", persist_db=True)
    assert r1["active_projects_total"] == 6
    proj_map_1 = db.get_marketplace_projects_map()
    assert len(proj_map_1) == 6
    fetched_r1 = [p for p in proj_map_1.values() if p.get("detail_fetched_at")]
    assert len(fetched_r1) == 3

    # Run 2: MUST backfill the remaining 3 unfetched projects instead of deadlocking!
    fetched_urls.clear()
    r2 = await tracker.fetch(snapshot_date="2026-12-21", persist_db=True)
    proj_map_2 = db.get_marketplace_projects_map()
    fetched_r2 = [p for p in proj_map_2.values() if p.get("detail_fetched_at")]
    assert len(fetched_r2) == 6
    # All 6 vague slugs reclassified into legal_compliance via detail body!
    by_dom = {d["domain_id"]: d for d in r2["by_domain"]}
    assert by_dom["legal_compliance"]["active_count"] == 6
    assert by_dom["legal_compliance"]["rate_median_usd"] == pytest.approx(160.0)
    assert "other_specialist" not in by_dom

    # Run 3: ALL 6 have detail_fetched_at set (including rate-less role-1) -> 0 detail refetches!
    fetched_urls.clear()
    await tracker.fetch(snapshot_date="2026-12-22", persist_db=True)
    detail_calls_r3 = [u for u in fetched_urls if "list_role-" in u]
    assert detail_calls_r3 == []
    db.close()


def test_parse_jobposting_jsonld_classifies_from_description_when_title_vague() -> None:
    html = (
        '<script type="application/ld+json">'
        '{"@type":"JobPosting","title":"Project Contributor",'
        '"description":"We need licensed physicians and clinical medical doctors to grade clinical diagnostics.",'
        '"baseSalary":{"currency":"USD","value":{"minValue":150,"maxValue":220,"unitText":"HOUR"}}}'
        "</script>"
    )
    parsed = parse_jobposting_jsonld(html)
    assert parsed is not None
    assert parsed["domain_id"] == "medical_science"
    assert parsed["rate_min_usd"] == 150.0


# ---------------------------------------------------------------------------
# P0-2.3: Swimlane dynamic baton-pass guard (right side strictly < 70%)
# ---------------------------------------------------------------------------


def test_p0_2_3_swimlane_01_moves_saturated_terminal_bench_to_legacy_and_guards_right_side() -> None:
    snap = build_halflife_snapshot(
        epoch_data={"status": "ok", "cohorts": [], "headline_metrics": {}},
        swebench_data={"status": "ok", "peak_sota": 79.2, "last_submission_date": "2026-02-26"},
        terminal_bench_data={
            "status": "ok",
            "display_name": "Terminal-Bench 4.1",
            "peak_sota": 70.3,
            "single_model_peak_sota": 70.3,
            "single_model_ci95_half_width": 2.3,
            "router_peak_sota": 71.21,
            "router_ci95_half_width": 2.88,
            "latest_eval_date": "2026-12-22",
        },
        osworld_v2_data={
            "status": "ok",
            "display_name": "OSWorld-V2 v2.1",
            "peak_sota": 47.2,
            "latest_eval_date": "2026-12-23",
        },
        generational_anchors_data={
            "status": "ok",
            "anchors": {
                "swe_rebench_v2": {"name": "SWE-rebench V2", "peak_sota": 82.7, "latest_date": "2026-12-11"},
                "androidworld": {"name": "AndroidWorld", "peak_sota": 100.0, "latest_date": "2026-11"},
            },
        },
        snapshot_date="2026-12-26",
    )
    lanes = {ln["id"]: ln for ln in snap["generational_swimlanes"]["lanes"]}
    assert "coding_terminal" in lanes
    lane01 = lanes["coding_terminal"]

    # Terminal-Bench 4.1 (70.3% >= 70%) MUST be promoted into legacy, NEVER on right-side next_gen!
    assert any(it["name"] == "Terminal-Bench 4.1" for it in lane01["legacy"])
    assert lane01["next_gen"] == []
    assert lane01["has_active_successor"] is False
    assert lane01["empty_next_zh"] == "暂无未饱和接棒"
    assert lane01["empty_next_en"] == "No unsaturated successor yet"

    # Global invariant: EVERY right-side active successor across ALL lanes has sota_pct < 70.0
    for ln in lanes.values():
        for succ in ln["next_gen"]:
            assert float(succ["sota_pct"]) < 70.0, (ln["id"], succ)


# ---------------------------------------------------------------------------
# P0-2.4: GenerationalAnchorsScraper partial fallback propagates to Gate 2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_4_generational_anchors_partial_fallback_sets_stale_flag(tmp_path: Path) -> None:
    cache_path = tmp_path / "ga_last_ok.json"
    # Seed prior healthy cache with all 3 sub-anchors
    cache_path.write_text(
        json.dumps(
            {
                "status": "ok",
                "is_stale_fallback": False,
                "snapshot_date": "2026-12-20",
                "last_success_date": "2026-12-20",
                "as_of": "2026-12-20",
                "anchors": {
                    "swe_rebench_v2": {"name": "SWE-rebench V2", "peak_sota": 82.7, "latest_date": "2026-12-11", "last_success_date": "2026-12-20"},
                    "androidworld": {"name": "AndroidWorld", "peak_sota": 100.0, "latest_date": "2026-11", "last_success_date": "2026-12-20"},
                    "mcpmark_verified": {"name": "MCPMark Verified", "peak_sota": 96.1, "latest_date": "2026-12-18", "last_success_date": "2026-12-20"},
                },
            }
        ),
        encoding="utf-8",
    )

    mcp_json = json.dumps({"generated_at": "2026-12-26T00:00:00", "overall": {"m1": {"total_tasks": 127, "pass@1": {"avg": 0.961}}}})
    mcp_html = f'<script>self.__next_f.push([1,{json.dumps(mcp_json)}])</script><!-- 2026-12-26 -->'

    # 2 of 3 sub-anchors fail (swe_rebench_v2 & androidworld return None); only mcpmark succeeds
    mock_http = MagicMock()
    mock_http.get = AsyncMock(
        side_effect=lambda url, **kw: mcp_html.encode("utf-8") if "mcpmark" in url else None
    )
    scraper = GenerationalAnchorsScraper(http_client=mock_http, cache_path=cache_path)
    res = await scraper.fetch(snapshot_date="2026-12-26")

    assert res["is_stale_fallback"] is True
    assert res["status"] == "degraded_fallback"
    assert res["stale_sub_anchors"] == ["androidworld", "swe_rebench_v2"]
    assert res["anchors"]["mcpmark_verified"]["is_stale_fallback"] is False
    assert res["anchors"]["swe_rebench_v2"]["is_stale_fallback"] is True

    # Confirm Gate 2 sees generational_anchors as degraded (NOT ok)
    snap = {"p3_benchmarks": {"sources": {"generational_anchors": res}}}
    _, cov = validate_gate2_source_coverage(snap, min_benchmark_ok=0)
    assert "generational_anchors" in cov["degraded_sources"]
    assert "generational_anchors" not in cov["ok_sources"]


# ---------------------------------------------------------------------------
# P0-2.5: tau-bench banking_knowledge consistency_decay excludes custom
# ---------------------------------------------------------------------------


def test_p0_2_5_tau_bench_banking_consistency_decay_excludes_custom_submissions() -> None:
    parsed = parse_tau_submissions(
        {
            "submissions": [
                (
                    "std_sub",
                    {
                        "submission_date": "2026-08-04",
                        "submission_type": "standard",
                        "results": {"banking_knowledge": {"pass_1": 55.15, "pass_4": 35.05}},
                    },
                ),
                (
                    "custom_sub",
                    {
                        "submission_date": "2026-10-20",
                        "submission_type": "custom",
                        "results": {"banking_knowledge": {"pass_1": 82.00, "pass_4": 71.00}},
                    },
                ),
            ]
        },
        snapshot_date="2026-12-26",
    )
    bk_decay = parsed["consistency_decay"]["tau3_banking_knowledge"]
    assert bk_decay is not None
    assert bk_decay["paired_submissions_count"] == 1
    assert bk_decay["best_pass_1"] == pytest.approx(55.15, abs=0.01)
    assert bk_decay["best_pass_4"] == pytest.approx(35.05, abs=0.01)


# ---------------------------------------------------------------------------
# P0-1.1 & P0-1.2: AsyncHTTPClient ETag/304 cache & 503 retry hardening
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_1_async_http_etag_and_last_modified_304_reuse(tmp_path: Path) -> None:
    url = "https://example.test/benchmark_data.zip"
    payload = b"PK\x03\x04demo-epoch-bytes"
    cache_dir = tmp_path / "http_cache"

    async with AsyncHTTPClient(cache_dir=cache_dir) as client:
        with aioresponses() as m:
            m.get(
                url,
                body=payload,
                status=200,
                headers={"ETag": '"abc123"', "Last-Modified": "Fri, 25 Dec 2026 01:00:00 GMT"},
            )
            m.get(url, status=304)

            body1 = await client.get(url)
            assert body1 == payload

            body2 = await client.get(url)
            assert body2 == payload

            # Verify conditional headers were sent on the 2nd request
            calls = list(m.requests.values())[0]
            assert len(calls) == 2
            second_headers = calls[1].kwargs.get("headers") or {}
            assert second_headers.get("If-None-Match") == '"abc123"'
            assert second_headers.get("If-Modified-Since") == "Fri, 25 Dec 2026 01:00:00 GMT"


@pytest.mark.asyncio
async def test_p0_1_2_async_http_503_twice_then_200_and_exponential_backoff() -> None:
    url = "https://raw.githubusercontent.com/SWE-bench/experiments/main/leaderboards.json"
    sleep_calls: list[float] = []

    async def record_sleep(dur: float) -> None:
        sleep_calls.append(dur)

    async with AsyncHTTPClient() as client:
        with aioresponses() as m:
            m.get(url, status=503)
            m.get(url, status=503)
            m.get(url, body=b'{"ok":true}', status=200)
            with patch("asyncio.sleep", side_effect=record_sleep):
                body = await client.get(url)
            assert body == b'{"ok":true}'
            assert len(sleep_calls) == 2
            # 1s + [0, 0.2s], then 2s + [0, 0.4s]
            assert 1.0 <= sleep_calls[0] <= 1.25
            assert 2.0 <= sleep_calls[1] <= 2.5

    # Full 4 retries (5 attempts): 1s / 2s / 4s / 8s + jitter; also honors Retry-After on 503
    sleep_calls.clear()
    async with AsyncHTTPClient() as client:
        with aioresponses() as m:
            m.get(url, status=503, headers={"Retry-After": "3"})
            m.get(url, status=502)
            m.get(url, exception=asyncio.TimeoutError())
            m.get(url, status=503)
            m.get(url, body=b"recovered-on-5th", status=200)
            with patch("asyncio.sleep", side_effect=record_sleep):
                body = await client.get(url)
            assert body == b"recovered-on-5th"
            assert len(sleep_calls) == 4
            assert sleep_calls[0] == pytest.approx(3.0)
            assert 2.0 <= sleep_calls[1] <= 2.5
            assert 4.0 <= sleep_calls[2] <= 5.0
            assert 8.0 <= sleep_calls[3] <= 10.0


# ---------------------------------------------------------------------------
# P0-1.3: Rolling 7-day window for ATS & marketplace weekly churn
# ---------------------------------------------------------------------------


def test_p0_1_3_rolling_7_day_churn_across_daily_snapshots(tmp_path: Path) -> None:
    db = RadarDatabase(str(tmp_path / "radar.db"))
    start = date(2026, 12, 10)

    # Day 0: jobs {j1, j2}, projects {p1, p2}
    # Days 1..6: gradually add j3..j8 and close j1 on Day 2; add p3..p8 and close p1 on Day 3
    # Day 7: jobs {j2, j3, j4, j5, j6, j7, j8, j9}, projects {p2, p3, p4, p5, p6, p7, p8, p9}
    for day_idx in range(8):
        dt = (start + timedelta(days=day_idx)).isoformat()
        ats_ids = ["j2"] + ([] if day_idx >= 2 else ["j1"]) + [f"j{k}" for k in range(3, 3 + day_idx)]
        ats_jobs = [
            {"board_key": "gh:lab", "job_id": jid, "org_group": "frontier_labs", "domain_id": "eval_benchmark"}
            for jid in ats_ids
        ]
        ats_res = db.record_ats_snapshot(
            snapshot_date=dt, matched_jobs=ats_jobs, succeeded_board_keys=["gh:lab"]
        )

        mkt_ids = ["p2"] + ([] if day_idx >= 3 else ["p1"]) + [f"p{k}" for k in range(3, 3 + day_idx)]
        mkt_projs = [{"project_id": pid, "domain_id": "legal_compliance"} for pid in mkt_ids]
        mkt_res = db.record_marketplace_snapshot(snapshot_date=dt, projects=mkt_projs)

    # On Day 7 (T = 2026-12-17), rolling 7-day diff MUST compare T against Day 0 (T-7d = 2026-12-10):
    #   Day 0 had {1, 2}; Day 7 has {2, 3, 4, 5, 6, 7, 8, 9} -> +7 new, -1 closed!
    assert ats_res["baseline_date"] == "2026-12-10"
    assert ats_res["new_count"] == 7
    assert ats_res["closed_count"] == 1

    assert mkt_res["baseline_date"] == "2026-12-10"
    assert mkt_res["new_count"] == 7
    assert mkt_res["closed_count"] == 1
    db.close()


# ---------------------------------------------------------------------------
# P0-1.4: Daily 01:00 UTC schedule & Gate 4 no-op suppression
# ---------------------------------------------------------------------------


def test_p0_1_4_refresh_workflow_is_daily_0100_utc_and_gate4_skips_unchanged() -> None:
    wf_path = ROOT / ".github" / "workflows" / "refresh-observatory.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    crons = [item["cron"] for item in on_block["schedule"]]
    assert crons == ["0 1 * * *"]

    snap_day1 = {"snapshot_date": "2026-12-25", "benchmark_saturation": {"total_parsed_curves": 79}}
    snap_day2 = {"snapshot_date": "2026-12-26", "benchmark_saturation": {"total_parsed_curves": 79}}
    diff = validate_gate4_substantive_diff(snap_day2, snap_day1)
    assert diff["should_open_pr"] is False
    assert diff["has_substantive_changes"] is False
