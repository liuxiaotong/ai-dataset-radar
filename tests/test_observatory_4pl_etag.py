"""Tests for Observatory ETag/Last-Modified cross-day cache persistence, 4PL prediction_radar, and recent_changes."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pytest
import yaml

from aioresponses import aioresponses

from halflife_forecast import (
    SATURATION_THRESHOLD_PCT,
    build_prediction_radar,
    build_recent_changes,
    fit_4pl_saturation_curve,
)
from halflife_sanitizer import assert_payload_external_clean
from halflife_snapshot import build_halflife_snapshot
from refresh_observatory import (
    evaluate_observatory_gates,
    validate_gate1_schema_and_sanitization,
    validate_gate4_substantive_diff,
)
from scrapers.epoch_benchmarks import parse_epoch_benchmark_zip
from utils.async_http import AsyncHTTPClient, ConditionalHTTPCache
from weekly_state import (
    ALLOWED_CACHE_FILENAMES,
    ALLOWED_CACHE_SUBDIRS,
    HTTP_CONDITIONAL_CACHE_DIR,
    OBSERVATORY_STATE_ARTIFACT_NAME,
    main as weekly_state_main,
    restore_state,
    stage_state,
)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# A.1 — HTTP conditional cache (ETag / Last-Modified) cross-day persistence
# ---------------------------------------------------------------------------


def test_refresh_observatory_workflow_persists_http_conditional_cache() -> None:
    wf_path = ROOT / ".github" / "workflows" / "refresh-observatory.yml"
    raw = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)

    assert HTTP_CONDITIONAL_CACHE_DIR in ALLOWED_CACHE_SUBDIRS
    for p2_cache in (
        "opencompass_vlm_last_ok.json",
        "medhelm_last_ok.json",
        "metr_time_horizons_last_ok.json",
    ):
        assert p2_cache in ALLOWED_CACHE_FILENAMES

    steps = wf["jobs"]["refresh"]["steps"]
    by_name = {s["name"]: s for s in steps}

    restore_step = by_name["Restore previous observatory state"]
    assert "src/weekly_state.py restore" in restore_step["run"]
    assert "--include-http-cache" in restore_step["run"]

    stage_step = by_name["Stage observatory state (radar.db + *_last_ok.json + cache/http_conditional)"]
    assert "src/weekly_state.py stage" in stage_step["run"]
    assert "--no-reports" in stage_step["run"]
    assert "--include-http-cache" in stage_step["run"]

    upload_step = by_name["Upload observatory state"]
    assert upload_step["with"]["name"] == OBSERVATORY_STATE_ARTIFACT_NAME


@pytest.mark.asyncio
async def test_http_conditional_cache_survives_stage_and_restore_for_next_day_304(
    tmp_path: Path,
) -> None:
    url = "https://example.test/epoch/benchmark_data.zip"
    payload = b"PK\x03\x04cross-day-observatory-payload"
    day1_data = tmp_path / "day1" / "data"
    day1_http = day1_data / "cache" / "http_conditional"

    # Day 1: 200 OK with ETag + Last-Modified populates data/cache/http_conditional
    async with AsyncHTTPClient(cache_dir=day1_http) as client1:
        with aioresponses() as m:
            m.get(
                url,
                body=payload,
                status=200,
                headers={
                    "ETag": '"etag-day1-v1"',
                    "Last-Modified": "Sat, 26 Dec 2026 01:00:00 GMT",
                },
            )
            res1 = await client1.get(url)
            assert res1 == payload

    assert (day1_http / "index.json").is_file()
    staged_dir = tmp_path / "artifact-out"
    stage_res = stage_state(day1_data, staged_dir, include_reports=False)
    assert "cache/http_conditional/index.json" in stage_res["staged"]
    assert any(p.startswith("cache/http_conditional/bodies/") and p.endswith(".gz") for p in stage_res["staged"])

    # Simulate nested download-artifact extraction layout on Day 2
    dl_root = tmp_path / "artifact-in"
    nested = dl_root / OBSERVATORY_STATE_ARTIFACT_NAME
    nested.parent.mkdir(parents=True, exist_ok=True)
    staged_dir.rename(nested)

    day2_data = tmp_path / "day2" / "data"
    restore_res = restore_state(dl_root, day2_data, remove_existing_watermarks=True)
    assert "cache/http_conditional/index.json" in restore_res["restored"]
    assert any(p.startswith("cache/http_conditional/bodies/") for p in restore_res["restored"])

    # Day 2: AsyncHTTPClient sends conditional validators and reuses cached body on 304
    day2_http = day2_data / "cache" / "http_conditional"
    async with AsyncHTTPClient(cache_dir=day2_http) as client2:
        with aioresponses() as m:
            m.get(url, status=304)
            res2 = await client2.get(url)
            assert res2 == payload
            calls = list(m.requests.values())[0]
            assert len(calls) == 1
            sent_headers = calls[0].kwargs.get("headers") or {}
            assert sent_headers.get("If-None-Match") == '"etag-day1-v1"'
            assert sent_headers.get("If-Modified-Since") == "Sat, 26 Dec 2026 01:00:00 GMT"


def test_http_conditional_cache_filtering_blocks_tmp_orphans_corrupt_and_symlinks(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "src_data"
    http_dir = data_dir / "cache" / "http_conditional"
    bodies_dir = http_dir / "bodies"
    bodies_dir.mkdir(parents=True)

    valid_key = hashlib.sha256(b"https://example.test/valid").hexdigest()
    missing_body_key = hashlib.sha256(b"https://example.test/missing").hexdigest()
    corrupt_body_key = hashlib.sha256(b"https://example.test/corrupt").hexdigest()
    no_val_key = hashlib.sha256(b"https://example.test/noval").hexdigest()
    orphan_key = hashlib.sha256(b"https://example.test/orphan").hexdigest()
    symlink_key = hashlib.sha256(b"https://example.test/symlink").hexdigest()

    (bodies_dir / f"{valid_key}.gz").write_bytes(gzip.compress(b"valid-body"))
    (bodies_dir / f"{corrupt_body_key}.gz").write_bytes(b"NOT_A_GZIP_FILE")
    (bodies_dir / f"{no_val_key}.gz").write_bytes(gzip.compress(b"no-val-body"))
    (bodies_dir / f"{orphan_key}.gz").write_bytes(gzip.compress(b"orphan-body"))
    (bodies_dir / f"{valid_key}.gz.tmp").write_bytes(gzip.compress(b"temp"))
    outside_secret = tmp_path / "outside.gz"
    outside_secret.write_bytes(gzip.compress(b"outside-secret"))
    (bodies_dir / f"{symlink_key}.gz").symlink_to(outside_secret)

    (http_dir / "index.json.tmp").write_text("{}", encoding="utf-8")
    (http_dir / "watermarks.json").write_text('{"x":1}', encoding="utf-8")
    (http_dir / "index.json").write_text(
        json.dumps(
            {
                valid_key: {"url": "https://example.test/valid", "etag": '"v1"', "last_modified": ""},
                missing_body_key: {"url": "https://example.test/missing", "etag": '"m1"', "last_modified": ""},
                corrupt_body_key: {"url": "https://example.test/corrupt", "etag": '"c1"', "last_modified": ""},
                no_val_key: {"url": "https://example.test/noval", "etag": "", "last_modified": ""},
                symlink_key: {"url": "https://example.test/symlink", "etag": '"s1"', "last_modified": ""},
                "../traversal": {"url": "https://example.test/evil", "etag": '"e1"', "last_modified": ""},
            }
        ),
        encoding="utf-8",
    )

    staged = tmp_path / "staged"
    s_res = stage_state(data_dir, staged, include_reports=False)
    assert s_res["staged"] == [
        "cache/http_conditional/index.json",
        f"cache/http_conditional/bodies/{valid_key}.gz",
    ]
    assert not (staged / "cache/http_conditional/index.json.tmp").exists()
    assert not (staged / "cache/http_conditional/watermarks.json").exists()
    assert not (staged / f"cache/http_conditional/bodies/{orphan_key}.gz").exists()
    assert not (staged / f"cache/http_conditional/bodies/{corrupt_body_key}.gz").exists()
    assert not (staged / f"cache/http_conditional/bodies/{symlink_key}.gz").exists()

    # Reconciled index.json only retains the single valid key
    reconciled = json.loads((staged / "cache/http_conditional/index.json").read_text(encoding="utf-8"))
    assert list(reconciled.keys()) == [valid_key]

    # Opt-out flag (--no-include-http-cache) skips cache/http_conditional cleanly
    staged_no_http = tmp_path / "staged_no_http"
    rc = weekly_state_main(
        ["stage", "--data-dir", str(data_dir), "--dest", str(staged_no_http), "--no-reports", "--no-include-http-cache"]
    )
    assert rc == 0
    assert not (staged_no_http / "cache/http_conditional").exists()


@pytest.mark.asyncio
async def test_corrupt_gzip_cached_body_degrades_to_fresh_200(tmp_path: Path) -> None:
    url = "https://example.test/corrupt-cache.json"
    cache_dir = tmp_path / "http_conditional"
    cache = ConditionalHTTPCache(cache_dir)
    cache.store(url, b'{"ok": 1}', etag='"e1"')
    # Corrupt gzip payload (valid header but truncated stream triggers EOFError / zlib.error)
    key = cache._cache_key(url)
    (cache_dir / "bodies" / f"{key}.gz").write_bytes(b"\x1f\x8b\x08\x00truncated")

    assert cache.read_body(url) is None

    async with AsyncHTTPClient(cache_dir=cache_dir) as client:
        with aioresponses() as m:
            # First call sends If-None-Match -> 304 -> corrupt body returns None -> retries without validators -> 200
            m.get(url, status=304)
            m.get(url, body=b'{"ok": 2}', status=200, headers={"ETag": '"e2"'})
            body = await client.get(url)
            assert body == b'{"ok": 2}'


# ---------------------------------------------------------------------------
# A.2 — 4PL prediction_radar & recent_changes
# ---------------------------------------------------------------------------


def test_fit_4pl_saturation_curve_fits_clean_trajectory_and_is_deterministic() -> None:
    # Realistic rising S-curve approaching 70% (current 62.0% on 2026-12-18)
    pts = [
        ["2025-10-15", 10.6],
        ["2025-12-17", 18.3],
        ["2026-02-15", 26.8],
        ["2026-04-20", 36.2],
        ["2026-06-25", 45.9],
        ["2026-08-30", 53.5],
        ["2026-10-28", 58.9],
        ["2026-12-18", 62.0],
    ]
    res1 = fit_4pl_saturation_curve(
        pts,
        threshold_pct=70.0,
        reference_date="2026-12-26",
        latest_eval_date="2026-12-21",
        current_sota_pct=62.0,
        seed_key="legal_bench_demo",
    )
    res2 = fit_4pl_saturation_curve(
        pts,
        threshold_pct=70.0,
        reference_date="2026-12-26",
        latest_eval_date="2026-12-21",
        current_sota_pct=62.0,
        seed_key="legal_bench_demo",
    )

    assert res1 == res2  # 100% deterministic
    assert res1["fit_status"] == "fitted"
    assert res1["predicted_saturation_date"] is not None
    assert res1["predicted_saturation_date"] >= "2026-12-26"
    assert res1["months_to_70"] is not None and 0.0 <= res1["months_to_70"] <= 18.0
    lo_m, hi_m = res1["ci_95_months"]
    assert lo_m is not None and 0.0 <= lo_m <= res1["months_to_70"]
    if hi_m is not None:
        assert hi_m >= res1["months_to_70"]
    assert res1["ci_95_dates"][0] is not None
    assert res1["r_squared"] is not None and res1["r_squared"] >= 0.90
    assert res1["params"] is not None and res1["params"]["upper_asymptote"] > 70.5


def test_fit_4pl_saturation_curve_refuses_to_fabricate_on_edge_cases() -> None:
    # 1. Insufficient points (< 5), even when latest_eval_date is later
    r_insuff = fit_4pl_saturation_curve(
        [["2026-03-01", 20.0], ["2026-06-01", 35.0], ["2026-09-01", 50.0], ["2026-11-01", 58.0]],
        reference_date="2026-12-26",
        latest_eval_date="2026-12-20",
        current_sota_pct=58.0,
    )
    assert r_insuff["fit_status"] == "insufficient_data"
    assert r_insuff["predicted_saturation_date"] is None
    assert r_insuff["months_to_70"] is None
    assert r_insuff["ci_95_months"] == [None, None]

    # 2. Short span (< 60 days)
    r_span = fit_4pl_saturation_curve(
        [
            ["2026-11-01", 20.0],
            ["2026-11-10", 28.0],
            ["2026-11-20", 35.0],
            ["2026-12-01", 42.0],
            ["2026-12-10", 48.0],
        ],
        reference_date="2026-12-26",
        current_sota_pct=48.0,
    )
    assert r_span["fit_status"] == "insufficient_span"
    assert r_span["predicted_saturation_date"] is None

    # 3. Flat trajectory (< 5pp gain)
    r_flat = fit_4pl_saturation_curve(
        [
            ["2026-01-01", 40.0],
            ["2026-03-01", 40.5],
            ["2026-06-01", 41.2],
            ["2026-09-01", 42.0],
            ["2026-12-01", 42.8],
        ],
        reference_date="2026-12-26",
        current_sota_pct=42.8,
    )
    assert r_flat["fit_status"] == "flat_trajectory"
    assert r_flat["predicted_saturation_date"] is None

    # 4. Stale series (> 365 days old)
    r_stale = fit_4pl_saturation_curve(
        [
            ["2024-01-01", 15.0],
            ["2024-04-01", 28.0],
            ["2024-07-01", 40.0],
            ["2024-10-01", 50.0],
            ["2025-02-01", 56.0],
        ],
        reference_date="2026-12-26",
        latest_eval_date="2025-02-01",
        current_sota_pct=56.0,
    )
    assert r_stale["fit_status"] == "stale_series"
    assert r_stale["predicted_saturation_date"] is None

    # 5. Plateaued clearly below 70% -> asymptote_below_threshold
    r_plat = fit_4pl_saturation_curve(
        [
            ["2024-06-01", 15.0],
            ["2024-08-01", 32.0],
            ["2024-11-01", 51.0],
            ["2025-03-01", 58.2],
            ["2025-08-01", 59.1],
            ["2026-02-01", 59.5],
            ["2026-08-01", 59.8],
            ["2026-12-01", 59.9],
        ],
        reference_date="2026-12-26",
        latest_eval_date="2026-12-01",
        current_sota_pct=59.9,
    )
    assert r_plat["fit_status"] == "asymptote_below_threshold"
    assert r_plat["predicted_saturation_date"] is None

    # 6. Already >= 70%
    r_sat = fit_4pl_saturation_curve(
        [["2026-01-01", 50.0], ["2026-06-01", 72.0]],
        reference_date="2026-12-26",
        current_sota_pct=72.0,
    )
    assert r_sat["fit_status"] == "already_saturated"
    assert r_sat["predicted_saturation_date"] is None


def test_epoch_parser_exposes_frontier_points_for_prediction_radar() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "benchmark_metadata.csv",
            "benchmark,in_eci,source_file,score_column,release_date,superseded_by\n"
            "FrontierSWE,True,frontierswe_external.csv,Score,2025-10-01,\n",
        )
        zf.writestr(
            "epoch_capabilities_index/edi_scores.csv",
            "benchmark_name,edi,estimated_slope_scaled\nFrontierSWE,165.0,0.1503\n",
        )
        zf.writestr(
            "frontierswe_external.csv",
            "Model version,Score,Release date\n"
            "M1,0.18,2025-10-15\n"
            "M2,0.31,2026-01-15\n"
            "M3,0.44,2026-04-15\n"
            "M4,0.55,2026-07-15\n"
            "M5,0.62,2026-10-15\n"
            "M6,0.66,2026-12-15\n",
        )
    parsed = parse_epoch_benchmark_zip(buf.getvalue(), snapshot_date="2026-12-26")
    assert parsed["status"] == "ok"
    assert len(parsed["edi_benchmarks"]) == 1
    assert len(parsed["edi_benchmarks"][0]["frontier_points"]) == 6


def test_snapshot_prediction_radar_and_recent_changes_end_to_end() -> None:
    # Build previous snapshot (2026-12-20)
    eee_prev = {
        "status": "ok",
        "snapshot_date": "2026-12-20",
        "last_success_date": "2026-12-20",
        "as_of": "2026-12-20",
        "latest_eval_date": "2026-12-18",
        "benchmarks": [
            {
                "id": "eee_legal_research_bench",
                "name": "Legal Research Bench",
                "track_zh": "法律检索与研究",
                "track_en": "Legal Research",
                "peak_sota": 59.5,
                "latest_date": "2026-12-10",
                "frontier_points": [
                    ["2025-10-15", 10.6],
                    ["2025-12-17", 18.3],
                    ["2026-03-10", 30.1],
                    ["2026-06-15", 44.2],
                    ["2026-09-20", 54.8],
                    ["2026-12-10", 59.5],
                ],
            },
            {
                "id": "eee_medcode",
                "name": "MedCode",
                "track_zh": "医疗临床编码",
                "track_en": "Clinical Coding",
                "peak_sota": 63.0,
                "latest_date": "2026-11-20",
                "frontier_points": [
                    ["2026-06-01", 55.0],
                    ["2026-09-01", 60.0],
                    ["2026-11-20", 63.0],
                ],
            },
        ],
    }
    tb_prev = {
        "status": "ok",
        "display_name": "Terminal-Bench 4.1",
        "peak_sota": 66.2,
        "single_model_peak_sota": 66.2,
        "latest_eval_date": "2026-12-15",
        "frontier_points": [
            ["2026-07-01", 32.0],
            ["2026-09-01", 48.0],
            ["2026-11-01", 60.0],
            ["2026-12-15", 66.2],
        ],
    }
    epoch_stub = {
        "status": "ok",
        "snapshot_date": "2026-12-20",
        "last_success_date": "2026-12-20",
        "as_of": "2026-12-20",
        "latest_eval_date": "2026-12-18",
        "cohorts": [],
        "headline_metrics": {},
        "edi_benchmarks": [],
        "frontier_extra_benchmarks": [],
    }
    prev_snap = build_halflife_snapshot(
        epoch_data=epoch_stub,
        eee_data=eee_prev,
        terminal_bench_data=tb_prev,
        livebench_data={
            "status": "ok",
            "latest_release_id": "2026-12",
            "latest_eval_date": "2026-12-18",
            "overall_weighted_sota": 74.0,
            "suites": [],
        },
        metr_horizons_data={
            "status": "ok",
            "latest_eval_date": "2026-12-18",
            "peak_p50_horizon": {"hours": 17.4, "minutes": 1044.0},
            "p50_frontier_points": [["2025-01-01", 60.0], ["2026-12-18", 1044.0]],
        },
        snapshot_date="2026-12-20",
    )

    # Current snapshot (2026-12-26):
    # - Legal Research Bench jumps 59.5 -> 62.5 (+3.0pp, 4PL fitted)
    # - MedCode stays 63.0 (only 3 points -> insufficient_data in watchlist)
    # - Terminal-Bench 4.1 jumps 66.2 -> 71.0 (+4.8pp -> newly_saturated!)
    # - HLAB Legal newly added (27.9%)
    eee_curr = copy.deepcopy(eee_prev)
    eee_curr["snapshot_date"] = "2026-12-26"
    eee_curr["latest_eval_date"] = "2026-12-24"
    eee_curr["benchmarks"][0]["peak_sota"] = 62.5
    eee_curr["benchmarks"][0]["latest_date"] = "2026-12-24"
    eee_curr["benchmarks"][0]["frontier_points"].append(["2026-12-24", 62.5])
    eee_curr["benchmarks"].append(
        {
            "id": "eee_hlab_legal",
            "name": "HLAB Legal",
            "track_zh": "执业法律推理",
            "track_en": "Legal Reasoning & Practice",
            "peak_sota": 27.9,
            "latest_date": "2026-12-21",
            "frontier_points": [["2026-12-21", 27.9]],
        }
    )
    tb_curr = copy.deepcopy(tb_prev)
    tb_curr["peak_sota"] = 71.0
    tb_curr["single_model_peak_sota"] = 71.0
    tb_curr["latest_eval_date"] = "2026-12-24"
    tb_curr["frontier_points"].append(["2026-12-24", 71.0])

    epoch_curr = copy.deepcopy(epoch_stub)
    epoch_curr["snapshot_date"] = "2026-12-26"
    epoch_curr["latest_eval_date"] = "2026-12-24"

    curr_snap = build_halflife_snapshot(
        epoch_data=epoch_curr,
        eee_data=eee_curr,
        terminal_bench_data=tb_curr,
        livebench_data={
            "status": "ok",
            "latest_release_id": "2026-12",
            "latest_eval_date": "2026-12-24",
            "overall_weighted_sota": 74.0,
            "suites": [],
        },
        metr_horizons_data={
            "status": "ok",
            "latest_eval_date": "2026-12-24",
            "peak_p50_horizon": {"hours": 17.4, "minutes": 1044.0},
            "p50_frontier_points": [["2025-01-01", 60.0], ["2026-12-24", 1044.0]],
        },
        snapshot_date="2026-12-26",
        previous_snapshot=prev_snap,
    )

    # External sanitization & Gate 1 pass
    assert_payload_external_clean(curr_snap, context="test_curr_snap")
    assert validate_gate1_schema_and_sanitization(curr_snap) == []

    # prediction_radar checks
    pr = curr_snap["prediction_radar"]
    assert pr["model"] == "4pl_logistic"
    assert pr["threshold_pct"] == SATURATION_THRESHOLD_PCT
    assert pr["reference_date"] == "2026-12-24"  # anchored at latest_eval_date (not wall clock!)
    by_id = {x["id"]: x for x in pr["forecasts"]}
    assert "terminal_bench_rolling" not in by_id  # already >= 70%
    assert "livebench_v2_overall" not in by_id  # rolling live excluded
    assert all(x["source_id"] != "metr_time_horizons" for x in pr["forecasts"])

    legal = by_id["eee_legal_research_bench"]
    assert legal["fit_status"] == "fitted"
    assert legal["predicted_saturation_date"] is not None
    assert legal["months_to_70"] is not None and legal["months_to_70"] >= 0.0
    assert legal["in_watchlist"] is True

    med = by_id["eee_medcode"]
    assert med["fit_status"] == "insufficient_data"
    assert med["predicted_saturation_date"] is None
    assert med["months_to_70"] is None
    assert med["in_watchlist"] is True  # 63% >= 55% watchlist floor, honestly marked insufficient_data

    watch_ids = {x["id"] for x in pr["near_threshold_watchlist"]}
    assert {"eee_legal_research_bench", "eee_medcode"}.issubset(watch_ids)
    assert pr["summary"]["fitted_count"] >= 1
    assert pr["summary"]["nearest_saturation"]["id"] == "eee_legal_research_bench"

    # recent_changes checks
    rc = curr_snap["recent_changes"]
    assert rc["has_changes"] is True
    assert rc["baseline_snapshot_date"] == "2026-12-20"
    assert rc["comparison_mode"] == "snapshot_diff_and_curve_window"

    jump_map = {x["id"]: x for x in rc["sota_jumps"]}
    assert "eee_legal_research_bench" in jump_map
    assert jump_map["eee_legal_research_bench"]["delta_pp"] == pytest.approx(3.0)
    assert jump_map["eee_legal_research_bench"]["detection_source"] == "snapshot_diff"
    assert "terminal_bench_rolling" in jump_map
    assert jump_map["terminal_bench_rolling"]["crossed_70"] is True

    sat_ids = {x["id"] for x in rc["newly_saturated"]}
    assert "terminal_bench_rolling" in sat_ids

    added_ids = {x["id"] for x in rc["added_benchmarks"]}
    assert "eee_hlab_legal" in added_ids
    assert "terminal_bench_rolling" not in added_ids

    # Next day with NO upstream data changes: Gate 4 MUST NOT trigger false diff even though recent_changes differs!
    same_next_day = build_halflife_snapshot(
        epoch_data=epoch_curr,
        eee_data=eee_curr,
        terminal_bench_data=tb_curr,
        livebench_data={
            "status": "ok",
            "latest_release_id": "2026-12",
            "latest_eval_date": "2026-12-24",
            "overall_weighted_sota": 74.0,
            "suites": [],
        },
        metr_horizons_data={
            "status": "ok",
            "latest_eval_date": "2026-12-24",
            "peak_p50_horizon": {"hours": 17.4, "minutes": 1044.0},
            "p50_frontier_points": [["2025-01-01", 60.0], ["2026-12-24", 1044.0]],
        },
        snapshot_date="2026-12-27",
        previous_snapshot=curr_snap,
    )
    g4 = validate_gate4_substantive_diff(same_next_day, curr_snap)
    assert g4["has_substantive_changes"] is False
    assert g4["should_open_pr"] is False
    # Fresh snapshot-diff added benchmark is still carried forward within 30 days
    assert any(x["id"] == "eee_hlab_legal" for x in same_next_day["recent_changes"]["added_benchmarks"])

    # Gate 1 blocks fabricated date on unfitted forecast or METR leakage into prediction_radar
    bad = copy.deepcopy(curr_snap)
    bad["prediction_radar"]["forecasts"].append(
        {
            "id": "fake_unfitted",
            "name": "Fake",
            "source_id": "metr_time_horizons",
            "fit_status": "insufficient_data",
            "predicted_saturation_date": "2027-05-01",
            "months_to_70": 4.2,
        }
    )
    g1_errs = validate_gate1_schema_and_sanitization(bad)
    assert any("non_pct_time_horizon_leaked_into_prediction_radar" in e for e in g1_errs)
    assert any("prediction_radar_unfitted_fabricated_value" in e for e in g1_errs)


def test_recent_changes_curve_only_version_bump_and_30d_expiry() -> None:
    # 1. Curve-only mode (previous_snapshot=None): detects 30d curve jumps & 70% crossing; added_benchmarks=[]
    quads = {
        "low_saturation": [
            {
                "id": "epoch_frontiermath_erdos",
                "name": "FrontierMath Erdős",
                "source_id": "epoch_ai",
                "source_label": "Epoch AI",
                "track_zh": "前沿开放数学研究",
                "track_en": "Frontier Open Math",
                "metric_unit": "pct",
                "peak_sota": 36.8,
                "latest_date": "2026-12-21",
            }
        ],
        "climbing": [],
        "warning": [],
        "near_saturated": [
            {
                "id": "terminal_bench_rolling",
                "name": "Terminal-Bench 4.1",
                "source_id": "terminal_bench",
                "source_label": "Terminal-Bench / Harbor",
                "track_zh": "终端运维 Agent",
                "track_en": "Terminal Agent",
                "metric_unit": "pct",
                "peak_sota": 70.3,
                "latest_date": "2026-12-21",
            }
        ],
        "rolling_live": [],
    }
    rc_curve = build_recent_changes(
        saturation_quadrants=quads,
        snapshot_date="2026-12-26",
        latest_eval_date="2026-12-26",
        previous_snapshot=None,
        epoch_data={
            "frontier_extra_benchmarks": [
                {
                    "id": "epoch_frontiermath_erdos",
                    "name": "FrontierMath Erdős",
                    "frontier_points": [["2026-11-10", 11.8], ["2026-12-21", 36.8]],
                }
            ]
        },
        terminal_bench_data={
            "display_name": "Terminal-Bench 4.1",
            "frontier_points": [["2026-11-15", 65.8], ["2026-12-21", 70.3]],
        },
    )
    assert rc_curve["comparison_mode"] == "curve_window_only"
    assert rc_curve["baseline_snapshot_date"] is None
    assert rc_curve["added_benchmarks"] == []
    assert any(x["id"] == "epoch_frontiermath_erdos" and x["delta_pp"] == pytest.approx(25.0) for x in rc_curve["sota_jumps"])
    assert any(x["id"] == "terminal_bench_rolling" for x in rc_curve["newly_saturated"])

    # 2. Version bump (same id, new name) is NOT flagged as added_benchmarks, AND >30d carried entries expire
    prev_snap = {
        "snapshot_date": "2026-11-20",
        "saturation_quadrants": {
            "low_saturation": [],
            "climbing": [
                {
                    "id": "osworld_v2_rolling",
                    "name": "OSWorld-V2 v2.0",
                    "source_id": "osworld_v2",
                    "source_label": "OSWorld-V2 Official",
                    "metric_unit": "pct",
                    "peak_sota": 42.0,
                    "latest_date": "2026-11-18",
                }
            ],
            "warning": [],
            "near_saturated": [],
            "rolling_live": [],
        },
        "recent_changes": {
            "added_benchmarks": [
                {
                    "id": "osworld_v2_rolling",
                    "name": "OSWorld-V2 v2.0",
                    "detected_date": "2026-11-01",
                    "detection_source": "snapshot_diff",
                }
            ],
            "sota_jumps": [],
            "newly_saturated": [],
        },
    }
    curr_quads = copy.deepcopy(prev_snap["saturation_quadrants"])
    curr_quads["climbing"][0]["name"] = "OSWorld-V2 v2.1"
    curr_quads["climbing"][0]["peak_sota"] = 47.2
    curr_quads["climbing"][0]["latest_date"] = "2026-12-23"

    rc_bump = build_recent_changes(
        saturation_quadrants=curr_quads,
        snapshot_date="2026-12-26",
        latest_eval_date="2026-12-23",
        previous_snapshot=prev_snap,
    )
    assert rc_bump["added_benchmarks"] == []  # matched by id AND old 2026-11-01 entry expired (>30d)
    assert len(rc_bump["sota_jumps"]) == 1
    assert rc_bump["sota_jumps"][0]["name"] == "OSWorld-V2 v2.1"
    assert rc_bump["sota_jumps"][0]["delta_pp"] == pytest.approx(5.2)


def test_prediction_radar_empty_or_all_unfitted_never_fabricates() -> None:
    empty_pr = build_prediction_radar(
        saturation_quadrants={"low_saturation": [], "climbing": [], "warning": []},
        reference_date="2026-12-26",
    )
    assert empty_pr["status"] == "insufficient_data"
    assert empty_pr["summary"]["evaluated_count"] == 0
    assert empty_pr["summary"]["fitted_count"] == 0
    assert empty_pr["summary"]["nearest_saturation"] is None
    assert empty_pr["forecasts"] == []
    assert empty_pr["near_threshold_watchlist"] == []

    sparse_pr = build_prediction_radar(
        saturation_quadrants={
            "low_saturation": [],
            "climbing": [],
            "warning": [
                {
                    "id": "sparse_bench",
                    "name": "SparseBench",
                    "source_id": "every_eval_ever",
                    "source_label": "Every Eval Ever",
                    "metric_unit": "pct",
                    "peak_sota": 64.0,
                    "latest_date": "2026-12-20",
                }
            ],
        },
        reference_date="2026-12-26",
    )
    assert sparse_pr["status"] == "ok"
    assert sparse_pr["summary"]["fitted_count"] == 0
    assert sparse_pr["summary"]["nearest_saturation"] is None
    assert len(sparse_pr["near_threshold_watchlist"]) == 1
    item = sparse_pr["near_threshold_watchlist"][0]
    assert item["fit_status"] == "insufficient_data"
    assert item["predicted_saturation_date"] is None
    assert item["months_to_70"] is None
    assert item["ci_95_months"] == [None, None]
