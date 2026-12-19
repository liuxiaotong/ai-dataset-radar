"""Regression tests for radar.db persistence/read chain and Download Movers recovery."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from analyzers.change_tracker import find_previous_report, generate_change_summary
from analyzers.trend import TrendAnalyzer
from db import RadarDatabase
from weekly_state import restore_resume_evidence, restore_state, stage_state


def _write_report(base_dir: Path, date_str: str, datasets: list[dict], *, backfill: bool = False) -> Path:
    d = base_dir / date_str
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "period": {"start": "2026-12-05", "end": date_str, **({"backfill": True} if backfill else {})},
        "summary": {"total_datasets": len(datasets)},
        "datasets": datasets,
        "github_activity": [],
        "papers": [],
        "blog_posts": [],
        "x_activity": {},
    }
    p = d / f"intel_report_{date_str}.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_find_previous_report_never_picks_future_date(tmp_path: Path) -> None:
    _write_report(tmp_path, "2026-12-05", [{"id": "org/a", "downloads": 100}])
    _write_report(tmp_path, "2026-12-12", [{"id": "org/a", "downloads": 200}])
    _write_report(tmp_path, "2026-12-19", [{"id": "org/a", "downloads": 400}])

    prev = find_previous_report(tmp_path, "2026-12-12")
    assert prev is not None
    assert prev.parent.name == "2026-12-05"


def test_db_growth_rate_handles_10_day_weekly_gap_and_anchored_dates(tmp_path: Path) -> None:
    with RadarDatabase(str(tmp_path / "radar.db")) as db:
        ta = TrendAnalyzer(db)
        ta.record_daily_stats(
            [{"id": "org/rising-ds", "source": "huggingface", "downloads": 1000, "likes": 10}],
            date="2026-12-09",
        )
        ta.record_daily_stats(
            [{"id": "org/rising-ds", "source": "huggingface", "downloads": 2500, "likes": 30}],
            date="2026-12-19",
        )
        summary = ta.calculate_trends(as_of_date="2026-12-19")
        assert summary["trends_calculated"] == 1

        trend = ta.get_dataset_trend("org/rising-ds", as_of_date="2026-12-19")
        assert trend is not None
        assert trend["growth_7d"] == 1.5  # 10-day gap still recovered via widened lookback!

        top = ta.get_top_growing_datasets(days=7, limit=5, as_of_date="2026-12-19")
        assert len(top) == 1
        assert top[0]["dataset_id"] == "org/rising-ds"


def test_change_tracker_recovers_download_movers_from_radar_db_without_overlap_in_prev_json(tmp_path: Path) -> None:
    """Even when week T-1 JSON has zero overlapping IDs with week T JSON, radar.db restores Download Movers."""
    data_dir = tmp_path / "data"
    reports_dir = data_dir / "reports"
    db_path = data_dir / "radar.db"

    # Week T-3 (2026-11-28) wrote org/evergreen into radar.db with 1,000 downloads
    with RadarDatabase(str(db_path)) as db:
        db.bulk_upsert_datasets_with_stats(
            [{"id": "org/evergreen", "source": "huggingface", "downloads": 1000, "likes": 5}],
            date="2026-11-28",
        )
        # Current week T (2026-12-19) updates org/evergreen to 6,500 downloads
        db.bulk_upsert_datasets_with_stats(
            [{"id": "org/evergreen", "source": "huggingface", "downloads": 6500, "likes": 25}],
            date="2026-12-19",
        )

    # Week T-1 JSON only contained a completely different dataset (non-overlapping!)
    _write_report(reports_dir, "2026-12-12", [{"id": "org/other-only", "downloads": 300}])
    _write_report(reports_dir, "2026-12-19", [{"id": "org/evergreen", "downloads": 6500}])

    changes_path = generate_change_summary(reports_dir, "2026-12-19", db_path=db_path)
    assert changes_path is not None
    md = Path(changes_path).read_text(encoding="utf-8")
    assert "## Download Movers" in md
    assert "org/evergreen" in md
    assert "+5,500" in md
    assert "+550.0%" in md


def test_change_tracker_generates_movers_from_radar_db_even_without_prev_json(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    reports_dir = data_dir / "reports"
    db_path = data_dir / "radar.db"

    with RadarDatabase(str(db_path)) as db:
        db.bulk_upsert_datasets_with_stats(
            [{"id": "org/db-only-prior", "source": "huggingface", "downloads": 400}],
            date="2026-12-12",
        )
        db.bulk_upsert_datasets_with_stats(
            [{"id": "org/db-only-prior", "source": "huggingface", "downloads": 1600}],
            date="2026-12-19",
        )

    # No previous JSON report exists — only current report + radar.db
    _write_report(reports_dir, "2026-12-19", [{"id": "org/db-only-prior", "downloads": 1600}])

    changes_path = generate_change_summary(reports_dir, "2026-12-19", db_path=db_path)
    assert changes_path is not None
    md = Path(changes_path).read_text(encoding="utf-8")
    assert "## Download Movers (Top 1)" in md
    assert "org/db-only-prior" in md
    assert "+1,200" in md


def test_weekly_state_restores_radar_db_on_resume_and_stages_cache_files(tmp_path: Path) -> None:
    # 1. Stage & restore preserves cache fallback snapshots alongside radar.db
    src_data = tmp_path / "live_data"
    src_data.mkdir()
    with RadarDatabase(str(src_data / "radar.db")) as db:
        db.upsert_dataset("huggingface", "org/ds1", "ds1")
    cache_dir = src_data / "cache"
    cache_dir.mkdir()
    (cache_dir / "expert_marketplace_last_ok.json").write_text('{"active_projects_total": 380}', encoding="utf-8")
    _write_report(src_data / "reports", "2026-12-19", [{"id": "org/ds1", "downloads": 50}])

    staged = tmp_path / "staged"
    s_res = stage_state(src_data, staged)
    assert "radar.db" in s_res["staged"]
    assert "cache/expert_marketplace_last_ok.json" in s_res["staged"]

    restored_data = tmp_path / "next_data"
    r_res = restore_state(staged, restored_data)
    assert "radar.db" in r_res["restored"]
    assert "cache/expert_marketplace_last_ok.json" in r_res["restored"]

    # 2. Resume evidence artifact carrying data/radar.db restores it cleanly and detects live vs backfill
    ev_dir = tmp_path / "evidence"
    (ev_dir / "data").mkdir(parents=True)
    with RadarDatabase(str(ev_dir / "data" / "radar.db")) as db:
        db.upsert_dataset("huggingface", "org/resumed", "resumed")
    rep_dir = ev_dir / "data" / "reports" / "2026-12-19"
    _write_report(ev_dir / "data" / "reports", "2026-12-19", [{"id": "org/resumed", "downloads": 90}], backfill=False)
    (rep_dir / "intel_report_2026-12-19_insights_prompt.md").write_text("# prompt\n", encoding="utf-8")
    (rep_dir / "halflife_snapshot.json").write_text('{"schema_version": "1.0"}', encoding="utf-8")

    out_resume = tmp_path / "resumed_run" / "data"
    res = restore_resume_evidence(ev_dir, out_resume)
    assert res["date"] == "2026-12-19"
    assert res["is_backfill"] is False
    assert "radar.db" in res["restored"]
    assert (out_resume / "radar.db").is_file()
    assert (out_resume / "reports/2026-12-19/halflife_snapshot.json").is_file()

    # Verify restored DB actually contains the dataset
    conn = sqlite3.connect(out_resume / "radar.db")
    row = conn.execute("SELECT dataset_id FROM datasets WHERE dataset_id='org/resumed'").fetchone()
    conn.close()
    assert row == ("org/resumed",)
