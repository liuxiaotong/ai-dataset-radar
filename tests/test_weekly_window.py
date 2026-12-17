"""Tests for weekly publication window deduplication."""

import json
import subprocess
import sys
from argparse import Namespace
from datetime import date
from pathlib import Path

import pytest

from main_intel import _resolve_scan_window
from output_formatter import DualOutputFormatter
from scan_window import ScanWindow
from weekly_window import WeeklyWindow, find_overlaps, resolve_live_window, window_from_report


def test_exact_window_is_rejected() -> None:
    candidate = WeeklyWindow(date(2026, 8, 29), date(2026, 9, 5))
    issues = [{"week": "W26", "date_start": "2026-08-29", "date_end": "2026-09-05"}]

    matches = find_overlaps(candidate, issues)

    assert matches[0]["week"] == "W26"
    assert matches[0]["overlap_days"] == 7
    assert matches[0]["overlap_ratio"] == 1.0


def test_large_overlap_is_rejected() -> None:
    candidate = WeeklyWindow(date(2026, 8, 30), date(2026, 9, 6))
    issues = [{"week": "W26", "date_start": "2026-08-29", "date_end": "2026-09-05"}]

    matches = find_overlaps(candidate, issues)

    assert matches[0]["overlap_days"] == 6
    assert matches[0]["overlap_ratio"] == 0.8571


def test_adjacent_windows_are_allowed() -> None:
    candidate = WeeklyWindow(date(2026, 9, 5), date(2026, 9, 12))
    issues = [{"week": "W26", "date_start": "2026-08-29", "date_end": "2026-09-05"}]

    assert find_overlaps(candidate, issues) == []


def test_report_period_accepts_iso_timestamps() -> None:
    report = {
        "period": {
            "start": "2026-08-30T10:00:00+08:00",
            "end": "2026-09-06T10:00:00+08:00",
        }
    }

    assert window_from_report(report).as_dict() == {"start": "2026-08-30", "end": "2026-09-06"}


def test_malformed_legacy_issue_is_ignored() -> None:
    candidate = WeeklyWindow(date(2026, 9, 5), date(2026, 9, 12))

    assert find_overlaps(candidate, [{"week": "legacy"}, {"week": "W26", "date_start": "2026-08-29", "date_end": "2026-09-05"}]) == []


def test_resolve_live_window_anchors_to_latest_date_end_unsorted() -> None:
    issues = [
        {"week": "W40", "date_start": "2026-11-28", "date_end": "2026-12-05"},
        {"week": "legacy"},
        {"week": "W41", "date_start": "2026-12-05", "date_end": "2026-12-12"},
    ]

    exact = resolve_live_window(issues, "2026-12-19")
    assert exact.start == date(2026, 12, 12)
    assert exact.end == date(2026, 12, 19)
    assert exact.days == 7
    assert exact.anchored is True
    assert exact.previous_week == "W41"
    assert exact.extended is False

    # Delayed rerun covers all days > 7 without skipping
    delayed = resolve_live_window(issues, date(2026, 12, 22))
    assert delayed.start == date(2026, 12, 12)
    assert delayed.end == date(2026, 12, 22)
    assert delayed.days == 10
    assert delayed.extended is True

    # Subsequent regular Saturday after a Sunday rerun is shorter (< 7) and does not overlap
    after_sunday = resolve_live_window(
        [{"week": "W42", "date_start": "2026-12-12", "date_end": "2026-12-20"}],
        date(2026, 12, 26),
    )
    assert after_sunday.start == date(2026, 12, 20)
    assert after_sunday.end == date(2026, 12, 26)
    assert after_sunday.days == 6
    assert after_sunday.extended is False
    assert find_overlaps(
        WeeklyWindow(after_sunday.start, after_sunday.end),
        [{"week": "W42", "date_start": "2026-12-12", "date_end": "2026-12-20"}],
    ) == []


def test_resolve_live_window_fallback_and_same_day_rejection() -> None:
    fallback = resolve_live_window([], "2026-12-19")
    assert fallback.anchored is False
    assert fallback.start == date(2026, 12, 12)
    assert fallback.end == date(2026, 12, 19)
    assert fallback.days == 7

    with pytest.raises(ValueError, match="2026-12-12"):
        resolve_live_window([{"week": "W41", "date_end": "2026-12-12"}], "2026-12-12")

    with pytest.raises(ValueError, match="2026-12-15"):
        resolve_live_window([{"week": "W41", "date_end": "2026-12-15"}], "2026-12-12")


def test_resolve_live_window_cli_and_live_period_not_backfill(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    issues_file = tmp_path / ".issues.json"
    issues_file.write_text(
        json.dumps([{"week": "W41", "date_start": "2026-12-05", "date_end": "2026-12-12"}]),
        encoding="utf-8",
    )

    ok = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "resolve-live", "--issues", str(issues_file), "--today", "2026-12-20"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    data = json.loads(ok.stdout)
    assert data == {
        "start": "2026-12-12",
        "end": "2026-12-20",
        "days": 8,
        "anchored": True,
        "previous_week": "W41",
        "extended": True,
    }

    dup = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "resolve-live", "--issues", str(issues_file), "--today", "2026-12-12"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dup.returncode == 2

    # Missing file falls back cleanly with anchored=False
    missing = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "resolve-live", "--issues", str(tmp_path / "missing.json"), "--today", "2026-12-19"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 0, missing.stderr
    assert json.loads(missing.stdout)["anchored"] is False

    # --live-window keeps live semantics (is_backfill=False), explicit window without flag stays backfill
    win, is_backfill = _resolve_scan_window(Namespace(window_start="2026-12-12", window_end="2026-12-20", live_window=True))
    assert win is not None and win.days == 8 and is_backfill is False
    live_period = win.as_period(backfill=False)
    assert "backfill" not in live_period
    assert live_period == {"days": 8, "start": "2026-12-12", "end": "2026-12-20"}

    win_bf, is_bf = _resolve_scan_window(Namespace(window_start="2026-10-10", window_end="2026-10-17", live_window=False))
    assert win_bf is not None and is_bf is True
    assert win_bf.as_period()["backfill"] is True

    with pytest.raises(SystemExit):
        _resolve_scan_window(Namespace(window_start=None, window_end=None, live_window=True))

    # DualOutputFormatter preserves anchored live window and warnings without marking backfill
    formatter = DualOutputFormatter(output_dir=str(tmp_path / "out"))
    md_path, json_path = formatter.save_reports(
        "# live",
        {
            "period": ScanWindow(date(2026, 12, 12), date(2026, 12, 20)).as_period(backfill=False),
            "data_quality_warnings": ["X/Twitter: 0 active accounts"],
            "datasets": [],
            "papers": [],
            "blog_posts": [],
            "github_activity": [],
            "x_activity": {},
            "reddit_activity": {"posts": [{"id": "r1"}]},
            "hn_activity": {"stories": [{"id": "h1"}, {"id": "h2"}]},
        },
    )
    assert md_path.endswith("intel_report_2026-12-20.md")
    saved = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert "backfill" not in saved["period"]
    assert saved["period"]["start"].startswith("2026-12-12")
    assert saved["period"]["end"].startswith("2026-12-20")
    assert saved["period"]["days"] == 8
    assert saved["data_quality_warnings"] == ["X/Twitter: 0 active accounts"]
    assert saved["summary"]["reddit_count"] == 1
    assert saved["summary"]["hn_count"] == 2


def test_resolve_live_window_and_overlap_account_for_open_publish_prs(tmp_path: Path) -> None:
    issues = [{"week": "W41", "date_start": "2026-12-05", "date_end": "2026-12-12"}]
    open_w42 = [
        {
            "number": 240,
            "state": "OPEN",
            "title": "前沿洞察 W42：测试标题",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/240",
            "body": (
                "## Summary\n"
                "- publish Frontier Insights W42 through 2026-12-19 in zh/en\n"
                "- Live window: 2026-12-12 至 2026-12-19（左闭右开，共 7 天，锚定上一期 W41 的 `date_end`）\n"
            ),
        },
        {
            "number": 241,
            "state": "OPEN",
            "title": "fix(site): unrelated PR",
            "body": "- Live window: 2026-12-19 至 2026-12-25",
        },
        {
            "number": 239,
            "state": "CLOSED",
            "title": "前沿洞察 W49：已关闭",
            "body": "- Live window: 2026-12-20 至 2026-12-25",
        },
    ]

    # W42 still open on 12-26 -> W43 runs 12-19..12-26 instead of 12-12..12-26.
    resolved = resolve_live_window(issues, "2026-12-26", open_prs=open_w42)
    assert resolved.start == date(2026, 12, 19)
    assert resolved.end == date(2026, 12, 26)
    assert resolved.days == 7
    assert resolved.anchored is True
    assert resolved.previous_week == "W42"
    assert resolved.anchor_source == "open_pr"
    assert resolved.as_dict()["anchor_source"] == "open_pr"
    assert resolved.as_dict()["previous_pr_number"] == 240

    # Legacy PR without `Live window:` falls back to `through DATE`.
    legacy_open = [
        {
            "number": 238,
            "title": "前沿洞察 W42：旧格式",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/238",
            "body": "- publish Frontier Insights W42 through 2026-12-19 in zh/en",
        }
    ]
    resolved_legacy = resolve_live_window(issues, "2026-12-26", open_prs=legacy_open)
    assert resolved_legacy.start == date(2026, 12, 19)
    assert resolved_legacy.end == date(2026, 12, 26)
    assert resolved_legacy.anchor_source == "open_pr"

    # Older open backfill PR or same-end open PR does not override published W41.
    older_open = [
        {
            "number": 200,
            "title": "前沿洞察 W33：补扫",
            "body": "- Window: 2026-10-10 inclusive through 2026-10-17 exclusive.",
        },
        {
            "number": 201,
            "title": "前沿洞察 W41：同终点",
            "body": "- Live window: 2026-12-05 至 2026-12-12",
        },
    ]
    resolved_pub = resolve_live_window(issues, "2026-12-19", open_prs=older_open)
    assert resolved_pub.start == date(2026, 12, 12)
    assert resolved_pub.anchor_source == "published"
    assert "anchor_source" not in resolved_pub.as_dict()

    # Running on or before an open PR's end date stops before scanning.
    with pytest.raises(ValueError, match="未合并发布 PR"):
        resolve_live_window(issues, "2026-12-19", open_prs=open_w42)

    # Overlap check catches overlap with open PR (both Live window and legacy through DATE).
    overlapping = WeeklyWindow(date(2026, 12, 12), date(2026, 12, 26))
    conflicts = find_overlaps(overlapping, issues, open_prs=open_w42)
    assert len(conflicts) == 1
    assert conflicts[0]["source"] == "open_pr"
    assert conflicts[0]["week"] == "W42"
    assert conflicts[0]["overlap_days"] == 7

    legacy_conflicts = find_overlaps(overlapping, issues, open_prs=legacy_open)
    assert len(legacy_conflicts) == 1
    assert legacy_conflicts[0]["source"] == "open_pr"
    assert legacy_conflicts[0]["window_inferred"] is True

    adjacent = WeeklyWindow(date(2026, 12, 19), date(2026, 12, 26))
    assert find_overlaps(adjacent, issues, open_prs=open_w42) == []

    # CLI resolve-live --open-prs and check-overlap --open-prs read gh JSON from stdin.
    root = Path(__file__).resolve().parent.parent
    issues_file = tmp_path / ".issues.json"
    issues_file.write_text(json.dumps(issues), encoding="utf-8")
    cli_res = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "resolve-live", "--issues", str(issues_file), "--today", "2026-12-26", "--open-prs"],
        input=json.dumps(open_w42),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert json.loads(cli_res.stdout)["start"] == "2026-12-19"

    bad_report = tmp_path / "bad.json"
    bad_report.write_text(json.dumps({"period": {"start": "2026-12-12", "end": "2026-12-26"}}), encoding="utf-8")
    chk_bad = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "check-overlap", "--report", str(bad_report), "--issues", str(issues_file), "--open-prs"],
        input=json.dumps(open_w42),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_bad.returncode == 2
    assert json.loads(chk_bad.stdout)["conflicts"][0]["source"] == "open_pr"

    ok_report = tmp_path / "ok.json"
    ok_report.write_text(json.dumps({"period": {"start": "2026-12-19", "end": "2026-12-26"}}), encoding="utf-8")
    chk_ok = subprocess.run(
        [sys.executable, str(root / "src" / "weekly_window.py"), "check-overlap", "--report", str(ok_report), "--issues", str(issues_file), "--open-prs"],
        input=json.dumps(open_w42),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_ok.returncode == 0, chk_ok.stderr
