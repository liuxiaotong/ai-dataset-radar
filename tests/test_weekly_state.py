"""Tests for live scan state persistence and weekly-insights.yml artifact wiring."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import yaml

from analyzers.change_tracker import find_previous_report, generate_change_summary
from weekly_state import (
    DEFAULT_WORKFLOW_PATH,
    STATE_ARTIFACT_NAME,
    find_latest_state_run_id,
    restore_resume_evidence,
    restore_state,
    select_latest_state_run_id,
    stage_state,
)

ROOT = Path(__file__).resolve().parent.parent


def _make_sqlite_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE meta (k TEXT, v TEXT)")
    conn.execute("INSERT INTO meta VALUES ('issue', 'W41')")
    conn.commit()
    conn.close()


def _make_report(path: Path, downloads: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "summary": {"total_datasets": 1},
                "datasets": [{"id": "nvidia/sample", "category": "code", "downloads": downloads, "likes": 5}],
                "github_activity": [],
                "papers": [],
                "blog_posts": [],
                "x_activity": {},
            }
        ),
        encoding="utf-8",
    )


def test_stage_and_restore_excludes_watermarks_and_enables_change_tracker(tmp_path: Path) -> None:
    data_dir = tmp_path / "run1" / "data"
    data_dir.mkdir(parents=True)
    _make_sqlite_db(data_dir / "radar.db")
    (data_dir / "watermarks.json").write_text('{"labs": "2026-12-12T00:00:00Z"}', encoding="utf-8")

    _make_report(data_dir / "reports" / "2026-11-28" / "intel_report_2026-11-28.json", 100)
    _make_report(data_dir / "reports" / "2026-12-05" / "intel_report_2026-12-05.json", 200)
    _make_report(data_dir / "reports" / "2026-12-12" / "intel_report_2026-12-12.json", 500)
    (data_dir / "reports" / "2026-12-12" / "intel_report_2026-12-12_changes.md").write_text("old", encoding="utf-8")
    (data_dir / "reports" / "2026-12-12" / "radar_scan.log").write_text("log", encoding="utf-8")

    staged_dir = tmp_path / "staged"
    stage_res = stage_state(data_dir, staged_dir, keep_reports=2)
    assert set(stage_res["staged"]) == {
        "radar.db",
        "reports/2026-12-12/intel_report_2026-12-12.json",
        "reports/2026-12-05/intel_report_2026-12-05.json",
    }
    assert not (staged_dir / "watermarks.json").exists()
    assert not (staged_dir / "reports" / "2026-11-28").exists()
    assert not (staged_dir / "reports" / "2026-12-12" / "radar_scan.log").exists()

    # Even if an artifact somehow contained watermarks.json, restore must skip it
    # and remove any pre-existing watermarks.json when requested.
    (staged_dir / "watermarks.json").write_text('{"labs": "poison"}', encoding="utf-8")
    (staged_dir / "unexpected.txt").write_text("ignore", encoding="utf-8")

    run2_data = tmp_path / "run2" / "data"
    run2_data.mkdir(parents=True)
    (run2_data / "watermarks.json").write_text('{"labs": "stale"}', encoding="utf-8")

    restore_res = restore_state(staged_dir, run2_data, remove_existing_watermarks=True)
    assert "radar.db" in restore_res["restored"]
    assert not (run2_data / "watermarks.json").exists()
    assert not (run2_data / "unexpected.txt").exists()
    assert any("watermarks.json" in s for s in restore_res["skipped"])

    # Verify restored SQLite DB is readable
    conn = sqlite3.connect(run2_data / "radar.db")
    assert conn.execute("SELECT v FROM meta WHERE k='issue'").fetchone() == ("W41",)
    conn.close()

    # Verify find_previous_report & generate_change_summary pick up the prior report and produce movers
    prev = find_previous_report(run2_data / "reports", "2026-12-19")
    assert prev is not None and prev.name == "intel_report_2026-12-12.json"

    _make_report(run2_data / "reports" / "2026-12-19" / "intel_report_2026-12-19.json", 900)
    changes_path = generate_change_summary(run2_data / "reports", "2026-12-19")
    assert changes_path is not None
    changes_text = Path(changes_path).read_text(encoding="utf-8")
    assert "Compared against: 2026-12-12" in changes_text
    assert "## Download Movers" in changes_text
    assert "nvidia/sample" in changes_text


def test_restore_handles_missing_empty_nested_and_invalid_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    res_missing = restore_state(tmp_path / "does-not-exist", data_dir)
    assert res_missing == {"restored": [], "skipped": []}
    assert data_dir.is_dir()

    # Nested extraction layout (<source>/weekly-insights-state/...)
    nested = tmp_path / "downloaded" / STATE_ARTIFACT_NAME
    nested.mkdir(parents=True)
    (nested / "radar.db").write_text("not a sqlite file", encoding="utf-8")
    _make_report(nested / "reports" / "2026-12-12" / "intel_report_2026-12-12.json", 123)
    res_nested = restore_state(tmp_path / "downloaded", data_dir)
    assert res_nested["restored"] == ["reports/2026-12-12/intel_report_2026-12-12.json"]
    assert not (data_dir / "radar.db").exists()
    assert any("radar.db" in s for s in res_nested["skipped"])


def test_select_latest_state_run_id_filters_expired_failed_and_other_branches() -> None:
    artifacts = [
        {"id": 1, "name": STATE_ARTIFACT_NAME, "expired": True, "created_at": "2026-12-19T02:00:00Z", "workflow_run": {"id": 100, "head_branch": "main"}},
        {"id": 2, "name": STATE_ARTIFACT_NAME, "expired": False, "created_at": "2026-12-18T02:00:00Z", "workflow_run": {"id": 101, "head_branch": "feature"}},
        {"id": 3, "name": STATE_ARTIFACT_NAME, "expired": False, "created_at": "2026-12-17T02:00:00Z", "workflow_run": {"id": 102, "head_branch": "main"}},
        {"id": 4, "name": STATE_ARTIFACT_NAME, "expired": False, "created_at": "2026-12-16T02:00:00Z", "workflow_run": {"id": 103, "head_branch": "main"}},
        {"id": 5, "name": STATE_ARTIFACT_NAME, "expired": False, "created_at": "2026-12-12T02:00:00Z", "workflow_run": {"id": 104, "head_branch": "main"}},
        {"id": 6, "name": STATE_ARTIFACT_NAME, "expired": False, "created_at": "2026-12-05T02:00:00Z", "workflow_run": {"id": 105, "head_branch": "main"}},
    ]
    runs = {
        102: {"id": 102, "status": "completed", "conclusion": "failure", "head_branch": "main", "path": DEFAULT_WORKFLOW_PATH},
        103: {"id": 103, "status": "completed", "conclusion": "success", "head_branch": "main", "path": ".github/workflows/other.yml"},
        104: {"id": 104, "status": "completed", "conclusion": "success", "head_branch": "main", "path": DEFAULT_WORKFLOW_PATH},
        105: {"id": 105, "status": "completed", "conclusion": "success", "head_branch": "main", "path": DEFAULT_WORKFLOW_PATH},
    }

    assert select_latest_state_run_id(artifacts, fetch_run=runs.get, exclude_run_id=999) == 104
    assert select_latest_state_run_id(artifacts, fetch_run=runs.get, exclude_run_id=104) == 105
    assert select_latest_state_run_id([], fetch_run=runs.get) is None

    # find_latest_state_run_id queries API cleanly when no artifacts exist yet
    seen_endpoints: list[str] = []

    def fake_api(endpoint: str):
        seen_endpoints.append(endpoint)
        return {"total_count": 0, "artifacts": []}

    assert find_latest_state_run_id("liuxiaotong/ai-dataset-radar", api_get=fake_api) is None
    assert len(seen_endpoints) == 1


def test_weekly_insights_workflow_state_persistence_contract() -> None:
    raw = (ROOT / ".github" / "workflows" / "weekly-insights.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)

    assert wf["permissions"] == {"contents": "read", "actions": "read"}
    assert "actions/cache" not in raw
    assert "ANTHROPIC" not in raw.upper()
    assert "--no-auto-merge" in raw

    steps = wf["jobs"]["generate"]["steps"]
    by_name = {s["name"]: s for s in steps}

    find_step = by_name["Find previous live scan state"]
    assert find_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert "is_live == 'true'" in find_step["if"]

    dl_step = by_name["Download previous live scan state"]
    assert dl_step["uses"] == "actions/download-artifact@v4"
    assert dl_step["continue-on-error"] is True
    assert dl_step["with"]["name"] == STATE_ARTIFACT_NAME
    assert dl_step["with"]["github-token"] == "${{ github.token }}"

    restore_step = by_name["Restore previous live scan state"]
    assert "watermarks.json" in restore_step["run"]
    assert "--remove-existing-watermarks" in restore_step["run"]

    stage_step = by_name["Stage live scan state for next run"]
    assert "success()" in stage_step["if"]
    assert "is_live == 'true'" in stage_step["if"]

    upload_step = by_name["Upload live scan state"]
    assert "success()" in upload_step["if"]
    assert "is_live == 'true'" in upload_step["if"]
    assert upload_step["uses"] == "actions/upload-artifact@v4"
    assert upload_step["with"]["name"] == STATE_ARTIFACT_NAME
    assert upload_step["with"]["retention-days"] == 90

    # New pipeline contracts: resume_run_id, expanded evidence, pytest install, alerting off, failure log.
    on_block = wf.get("on") or wf.get(True)
    assert "resume_run_id" in on_block["workflow_dispatch"]["inputs"]
    assert wf["jobs"]["generate"]["env"]["ALERTING_CHANNELS"] == ""

    mode_run = by_name["Determine run mode"]["run"]
    assert "is_resume=true" in mode_run
    assert "is_live=false" in mode_run

    dl_resume = by_name["Download resume evidence artifact"]
    assert "is_resume == 'true'" in dl_resume["if"]
    assert dl_resume["uses"] == "actions/download-artifact@v4"
    assert dl_resume["with"]["name"] == "weekly-insights-${{ steps.run_mode.outputs.resume_run_id }}"

    restore_resume = by_name["Restore resume evidence"]
    assert "restore-resume" in restore_resume["run"]
    assert "is_resume == 'true'" in restore_resume["if"]

    gen_run = by_name["Generate and open the website PR"]["run"]
    assert "--skip-scan --no-auto-merge" in gen_run
    assert "weekly-run.log" in gen_run

    install_run = by_name["Install radar and website dependencies"]["run"]
    assert "pytest" in install_run

    evidence_path = by_name["Upload generation evidence"]["with"]["path"]
    for pattern in (
        "intel_report_*.json",
        "intel_report_*_insights_prompt.md",
        "intel_report_*_changes.md",
        "verify_insights.log",
        "translate_en.log",
        "scan_degrade_reasons.txt",
        "alerts.json",
        "website_pytest.log",
    ):
        assert pattern in evidence_path, pattern

    fail_run = by_name["Notify Kai that weekly insights failed"]["run"]
    assert "--log-file" in fail_run
    assert "weekly-run.log" in fail_run


def test_restore_resume_evidence_handles_layouts_and_guards(tmp_path: Path) -> None:
    import pytest

    # 1. Multi-date layout with prior report (from weekly-insights-state) + failed verify draft.
    src_multi = tmp_path / "src_multi"
    _make_report(src_multi / "2026-12-12" / "intel_report_2026-12-12.json", 100)
    d19 = src_multi / "2026-12-19"
    _make_report(d19 / "intel_report_2026-12-19.json", 200)
    (d19 / "intel_report_2026-12-19_insights_prompt.md").write_text("# prompt\n", encoding="utf-8")
    (d19 / "intel_report_2026-12-19_changes.md").write_text("# changes\n", encoding="utf-8")
    (d19 / "scan_degrade_reasons.txt").write_text("--no-x ← down\n", encoding="utf-8")
    (d19 / "alerts.json").write_text("[]", encoding="utf-8")
    (d19 / "intel_report_2026-12-19_insights.md").write_text("bad draft", encoding="utf-8")
    (d19 / "verify_feedback.txt").write_text("1. [UNVERIFIED_IDENTIFIER] bad\n", encoding="utf-8")
    (d19 / "watermarks.json").write_text('{"x": "poison"}', encoding="utf-8")
    (src_multi / "watermarks.json").write_text('{"x": "poison"}', encoding="utf-8")

    out_multi = tmp_path / "out_multi" / "data"
    res = restore_resume_evidence(src_multi, out_multi)
    assert res["date"] == "2026-12-19"
    assert (out_multi / "reports/2026-12-19/intel_report_2026-12-19.json").is_file()
    assert (out_multi / "reports/2026-12-19/intel_report_2026-12-19_insights_prompt.md").is_file()
    assert (out_multi / "reports/2026-12-19/intel_report_2026-12-19_changes.md").is_file()
    assert (out_multi / "reports/2026-12-19/scan_degrade_reasons.txt").is_file()
    assert (out_multi / "reports/2026-12-12/intel_report_2026-12-12.json").is_file()
    # Unverified draft skipped when verify_feedback.txt is present.
    assert not (out_multi / "reports/2026-12-19/intel_report_2026-12-19_insights.md").exists()
    assert not (out_multi / "watermarks.json").exists()
    assert not (out_multi / "reports/2026-12-19/watermarks.json").exists()

    # 2. Flat single-date layout (upload-artifact v4 stripped LCA) with verified draft.
    src_flat = tmp_path / "src_flat" / "weekly-insights-555"
    src_flat.mkdir(parents=True)
    _make_report(src_flat / "intel_report_2026-12-19.json", 300)
    (src_flat / "intel_report_2026-12-19_insights_prompt.md").write_text("# prompt\n", encoding="utf-8")
    (src_flat / "intel_report_2026-12-19_insights.md").write_text("### 1. 关键发现\nok\n", encoding="utf-8")
    out_flat = tmp_path / "out_flat" / "data"
    res_flat = restore_resume_evidence(tmp_path / "src_flat", out_flat)
    assert res_flat["date"] == "2026-12-19"
    assert (out_flat / "reports/2026-12-19/intel_report_2026-12-19_insights.md").is_file()

    # 3. Missing prompt fails cleanly.
    src_incomplete = tmp_path / "src_incomplete"
    _make_report(src_incomplete / "data/reports/2026-12-19/intel_report_2026-12-19.json", 300)
    with pytest.raises(ValueError, match="insights_prompt"):
        restore_resume_evidence(src_incomplete, tmp_path / "out_inc" / "data")
