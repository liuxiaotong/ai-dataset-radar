"""Unit tests for src/insights_pr_watch.py.

Covers the two judgement questions the Feishu card is built from:
  - how long has this PR been open ("挂了多久")
  - why is it stuck ("卡在哪": missing required status / CI failure /
    conflict / change-requested / fallback "其他")

All fixtures are fake PR JSON shaped like `gh pr view --json ...` output;
no network access.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from insights_pr_watch import (
    build_card,
    build_pr_opened_card,
    build_run_failure_card,
    determine_blockers,
    extract_failure_details,
    format_created_beijing,
    has_ci_failure_or_conflict,
    hours_open,
    is_stale,
    parse_week,
    should_notify_pr,
)

NOW = datetime(2026, 9, 26, 2, 0, 0, tzinfo=timezone.utc)


def make_pr(**overrides):
    pr = {
        "number": 135,
        "title": "前沿洞察 W29：NVIDIA数据栈领跑具身智能｜人类判断决定安全落地",
        "url": "https://github.com/liuxiaotong/knowlyr-website/pull/135",
        "createdAt": "2026-09-19T02:17:30Z",
        "updatedAt": "2026-09-19T02:18:18Z",
        "state": "OPEN",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "BEHIND",
        "reviewDecision": "",
        "statusCheckRollup": [
            {
                "name": "check",
                "workflowName": "CI",
                "status": "COMPLETED",
                "conclusion": "SUCCESS",
            },
            {
                "name": "control",
                "workflowName": "Merge Controller",
                "status": "COMPLETED",
                "conclusion": "SUCCESS",
            },
        ],
    }
    pr.update(overrides)
    return pr


# ── parse_week ──

def test_parse_week_extracts_code():
    assert parse_week("前沿洞察 W29：NVIDIA数据栈领跑具身智能") == "W29"


def test_parse_week_handles_ascii_colon():
    assert parse_week("前沿洞察 W31: something") == "W31"


def test_parse_week_returns_none_for_other_titles():
    assert parse_week("chore: bump deps") is None


# ── hours_open / is_stale ──

def test_hours_open_matches_pr_135_real_gap():
    pr = make_pr()
    # Created 2026-09-19T02:17:30Z, "now" is 2026-09-26T02:00:00Z -> ~six days, 23h43m short of 7 full days
    hours = hours_open(pr, now=NOW)
    assert 166 < hours < 168


def test_is_stale_true_when_older_than_threshold():
    pr = make_pr()
    assert is_stale(pr, min_hours=24, now=NOW) is True


def test_is_stale_false_when_fresh():
    pr = make_pr(createdAt="2026-09-26T01:00:00Z")
    assert is_stale(pr, min_hours=24, now=NOW) is False


def test_is_stale_false_for_draft():
    pr = make_pr(isDraft=True)
    assert is_stale(pr, min_hours=24, now=NOW) is False


def test_is_stale_false_when_closed():
    pr = make_pr(state="CLOSED")
    assert is_stale(pr, min_hours=24, now=NOW) is False


# ── determine_blockers ──

def test_missing_required_status_is_reported():
    # Missing linrui-review context should report waiting for Kai, never Linrui.
    pr = make_pr()
    reasons = determine_blockers(pr)
    assert "待刘凯确认合并" in reasons
    assert not any("林锐" in r for r in reasons)


def test_required_status_failed_is_reported():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "COMPLETED", "conclusion": "FAILURE"},
        ]
    )
    reasons = determine_blockers(pr)
    assert any("没通过" in r and "待刘凯确认合并" in r for r in reasons)
    assert not any("林锐" in r for r in reasons)


def test_required_status_pending_is_reported():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "IN_PROGRESS", "conclusion": ""},
        ]
    )
    reasons = determine_blockers(pr)
    assert any("审查中" in r and "待刘凯确认合并" in r for r in reasons)
    assert not any("林锐" in r for r in reasons)


def test_required_status_success_is_not_reported_as_blocker():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "check", "workflowName": "CI", "status": "COMPLETED", "conclusion": "SUCCESS"},
        ]
    )
    reasons = determine_blockers(pr)
    assert not any("林锐" in r for r in reasons)


def test_ci_failure_is_reported():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "check", "workflowName": "CI", "status": "COMPLETED", "conclusion": "FAILURE"},
        ]
    )
    reasons = determine_blockers(pr)
    assert any("CI 检查没过" in r and "CI/check" in r for r in reasons)


def test_conflict_via_mergeable_is_reported():
    pr = make_pr(mergeable="CONFLICTING")
    reasons = determine_blockers(pr)
    assert any("冲突" in r for r in reasons)


def test_conflict_via_merge_state_dirty_is_reported():
    pr = make_pr(mergeStateStatus="DIRTY")
    reasons = determine_blockers(pr)
    assert any("冲突" in r for r in reasons)


def test_change_requested_is_reported():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "check", "workflowName": "CI", "status": "COMPLETED", "conclusion": "SUCCESS"},
        ],
        reviewDecision="CHANGES_REQUESTED",
    )
    reasons = determine_blockers(pr)
    assert any("request changes" in r for r in reasons)


def test_format_created_beijing_converts_utc_to_cst():
    # 2026-09-19T02:17:30Z is 2026-09-19 10:17:30 in Beijing time (UTC+8).
    assert format_created_beijing("2026-09-19T02:17:30Z") == "09-19 10:17 创建"


def test_fallback_reason_when_all_green():
    pr = make_pr(
        statusCheckRollup=[
            {"name": "linrui-review", "status": "COMPLETED", "conclusion": "SUCCESS"},
            {"name": "check", "workflowName": "CI", "status": "COMPLETED", "conclusion": "SUCCESS"},
        ],
        mergeable="MERGEABLE",
        mergeStateStatus="CLEAN",
        reviewDecision="",
    )
    reasons = determine_blockers(pr)
    assert any("其他" in r for r in reasons)


# ── build_card ──

def test_build_card_single_pr_header_and_button():
    pr = make_pr()
    reasons = determine_blockers(pr)
    card = build_card([pr], {pr["number"]: reasons}, now=NOW)
    assert card["header"]["title"]["content"] == "情报周刊 W29 还没发布"
    assert card["header"]["template"] == "red"  # ~167h >= 72h threshold

    action = next(e for e in card["elements"] if e["tag"] == "action")
    assert action["actions"][0]["url"] == pr["url"]


def test_build_card_orange_below_threshold():
    pr = make_pr(createdAt="2026-09-25T00:00:00Z")  # ~26h before NOW
    reasons = determine_blockers(pr)
    card = build_card([pr], {pr["number"]: reasons}, now=NOW)
    assert card["header"]["template"] == "orange"


def test_build_card_multiple_prs_lists_both_weeks():
    pr1 = make_pr()
    pr2 = make_pr(number=140, title="前沿洞察 W30：xyz", url="https://github.com/liuxiaotong/knowlyr-website/pull/140")
    blockers = {
        pr1["number"]: determine_blockers(pr1),
        pr2["number"]: determine_blockers(pr2),
    }
    card = build_card([pr1, pr2], blockers, now=NOW)
    assert "W29" in card["header"]["title"]["content"]
    assert "W30" in card["header"]["title"]["content"]
    actions = [e for e in card["elements"] if e["tag"] == "action"]
    assert len(actions) == 2


def test_build_card_dup_note_included():
    pr = make_pr()
    reasons = determine_blockers(pr)
    card = build_card([pr], {pr["number"]: reasons}, now=NOW, dup_notes={pr["number"]: "本周 2026-09-26 的新内容因此未生成"})
    div = next(e for e in card["elements"] if e["tag"] == "div")
    assert "本周 2026-09-26 的新内容因此未生成" in div["text"]["content"]


def test_build_card_requires_at_least_one_pr():
    with pytest.raises(ValueError):
        build_card([], {})


def test_build_run_failure_card_points_at_the_actions_run():
    run_url = "https://github.com/liuxiaotong/ai-dataset-radar/actions/runs/41158067179"
    card = build_run_failure_card(
        run_url=run_url,
        run_id="41158067179",
        workflow_name="Generate Weekly Insights",
    )
    assert card["header"]["title"]["content"] == "情报周刊生成失败"
    assert card["header"]["template"] == "red"
    div = next(e for e in card["elements"] if e["tag"] == "div")
    content = div["text"]["content"]
    assert "Generate Weekly Insights" in content
    assert "#41158067179" in content
    assert "`" not in content
    assert "\n- " not in content
    action = next(e for e in card["elements"] if e["tag"] == "action")
    assert action["actions"][0]["url"] == run_url
    assert action["actions"][0]["text"]["content"] == "打开失败日志"


def test_build_run_failure_card_omits_button_without_url():
    card = build_run_failure_card(run_url="", run_id="")
    assert all(e["tag"] != "action" for e in card["elements"])
    div = next(e for e in card["elements"] if e["tag"] == "div")
    assert "本次运行" in div["text"]["content"]


def test_build_card_content_has_no_backticks_or_dash_bullets():
    # Feishu's lark_md renderer showed literal "`" and "- " to Kai instead of
    # rendering them, so the card must avoid both: use plain text and a
    # "·" bullet instead.
    pr = make_pr()
    reasons = determine_blockers(pr)
    card = build_card([pr], {pr["number"]: reasons}, now=NOW)
    div = next(e for e in card["elements"] if e["tag"] == "div")
    content = div["text"]["content"]
    assert "`" not in content
    assert "\n- " not in content
    assert "· " in content
    # And the time is human Beijing time, not a raw UTC ISO stamp.
    assert "UTC" not in content
    assert "09-19 10:17" in content


def test_failure_cli_dry_run_prints_card_and_does_not_send():
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/insights_pr_watch_cli.py",
            "--dry-run",
            "failure",
            "--run-url",
            "https://github.com/liuxiaotong/ai-dataset-radar/actions/runs/41158067179",
            "--run-id",
            "41158067179",
            "--workflow-name",
            "Generate Weekly Insights",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "情报周刊生成失败" in proc.stdout
    assert "41158067179" in proc.stdout
    assert "未发送" in proc.stdout
    assert "Authorization" not in proc.stdout
    assert "kly-proxy" not in proc.stdout


def test_build_card_omits_obsolete_blocks_next_pr_sentence():
    pr = make_pr()
    card = build_card([pr], {pr["number"]: determine_blockers(pr)}, now=NOW)
    div = next(e for e in card["elements"] if e["tag"] == "div")
    content = div["text"]["content"]
    assert "上一期不合" not in content
    assert "不会生成新 PR" not in content
    assert "尚未发布" in content


def test_build_pr_opened_card_and_cli_dry_run(tmp_path):
    summary_ok = {
        "window": {"label": "2026-12-12 至 2026-12-19（7 天，实时）"},
        "source_status": "正常（无自动降级）",
        "counts_brief": "数据集 109 / 论文 27 / 博客 303 / 仓库 197",
        "verify": {"short_status": "首次通过"},
        "warnings": [],
        "llm_writing": "Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol",
        "changes": {"summary": "对比上期 2026-12-12；Download Movers 5 条"},
        "needs_attention": False,
    }
    card_ok = build_pr_opened_card(
        week="W42",
        title="测试标题",
        pr_url="https://github.com/liuxiaotong/knowlyr-website/pull/240",
        report_date="2026-12-19",
        summary=summary_ok,
    )
    assert card_ok["header"]["template"] == "blue"
    assert "W42" in card_ok["header"]["title"]["content"]
    content = card_ok["elements"][0]["text"]["content"]
    assert "`" not in content
    assert "\n- " not in content
    assert "· 窗口：" in content
    assert "未自动合并" in content
    assert card_ok["elements"][1]["actions"][0]["url"].endswith("/pull/240")

    summary_warn = dict(summary_ok, needs_attention=True, warnings=["X/Twitter: 0 active accounts"])
    card_warn = build_pr_opened_card(
        week="W42",
        title="含告警",
        pr_url="https://github.com/liuxiaotong/knowlyr-website/pull/241",
        summary=summary_warn,
    )
    assert card_warn["header"]["template"] == "orange"

    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps(summary_ok, ensure_ascii=False), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/insights_pr_watch_cli.py",
            "--dry-run",
            "opened",
            "--week",
            "W42",
            "--title",
            "测试标题",
            "--pr-url",
            "https://github.com/liuxiaotong/knowlyr-website/pull/240",
            "--date",
            "2026-12-19",
            "--summary-json",
            str(summary_file),
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "情报周刊 W42 PR 已开出" in proc.stdout
    assert "未发送" in proc.stdout


def test_should_notify_pr_uses_shorter_threshold_for_ci_failure_and_conflict():
    now = datetime(2026, 12, 20, 2, 0, 0, tzinfo=timezone.utc)
    # Opened 23.5h ago (Saturday 02:30 UTC): just shy of 24h.
    clean_23h = make_pr(createdAt="2026-12-19T02:30:00Z")
    assert has_ci_failure_or_conflict(clean_23h) is False
    assert should_notify_pr(clean_23h, min_hours=24, urgent_min_hours=2, now=now) is False

    # Same PR with failing CI check -> alerted immediately once >= 2h.
    ci_fail_23h = make_pr(
        createdAt="2026-12-19T02:30:00Z",
        statusCheckRollup=[{"name": "check", "workflowName": "CI", "conclusion": "FAILURE"}],
    )
    assert has_ci_failure_or_conflict(ci_fail_23h) is True
    assert should_notify_pr(ci_fail_23h, min_hours=24, urgent_min_hours=2, now=now) is True

    # 1.5h old failing PR waits until 2h; 2.5h old triggers.
    ci_fail_90m = make_pr(
        createdAt="2026-12-20T00:30:00Z",
        statusCheckRollup=[{"name": "check", "conclusion": "FAILURE"}],
    )
    ci_fail_150m = make_pr(
        createdAt="2026-12-19T23:30:00Z",
        statusCheckRollup=[{"context": "ci/test", "state": "FAILURE"}],
    )
    assert should_notify_pr(ci_fail_90m, min_hours=24, urgent_min_hours=2, now=now) is False
    assert should_notify_pr(ci_fail_150m, min_hours=24, urgent_min_hours=2, now=now) is True

    # Merge conflict uses 2h threshold too, while draft/closed stay silent.
    conflict_3h = make_pr(createdAt="2026-12-19T23:00:00Z", mergeable="CONFLICTING")
    assert should_notify_pr(conflict_3h, min_hours=24, urgent_min_hours=2, now=now) is True
    assert should_notify_pr(make_pr(createdAt="2026-12-19T23:00:00Z", mergeStateStatus="DIRTY"), now=now) is True
    assert should_notify_pr(make_pr(createdAt="2026-12-19T23:00:00Z", mergeable="CONFLICTING", isDraft=True), now=now) is False
    assert should_notify_pr(make_pr(createdAt="2026-12-19T23:00:00Z", mergeable="CONFLICTING", state="CLOSED"), now=now) is False


def test_extract_failure_details_and_failure_card_resume_hint(tmp_path):
    log_text = (
        "\x1b[0;32m▶ Step 1: Radar 扫描\x1b[0m\n"
        "✓ 扫描完成\n"
        "\x1b[0;32m▶ Step 2: API 分析洞察\x1b[0m\n"
        "  ⚠ 暂时性错误（空流），30s 后重试 (1/3)...\n"
        "\x1b[0;31m✗ RuntimeError: OpenAI-compatible stream returned no content kly-proxy-LEAKED999\x1b[0m\n"
    )
    step, err = extract_failure_details(log_text)
    assert step == "Step 2: API 分析洞察"
    assert "returned no content" in err
    assert "kly-proxy-LEAKED999" not in err

    card = build_run_failure_card(
        run_url="https://github.com/liuxiaotong/ai-dataset-radar/actions/runs/98765",
        run_id="98765",
        failed_step=step,
        last_error=err,
    )
    content = card["elements"][0]["text"]["content"]
    assert "失败步骤：Step 2: API 分析洞察" in content
    assert "returned no content" in content
    assert "resume_run_id" in content
    assert "98765" in content
    assert "`" not in content
    assert "\n- " not in content

    log_file = tmp_path / "weekly-run.log"
    log_file.write_text(log_text, encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/insights_pr_watch_cli.py",
            "--dry-run",
            "failure",
            "--run-url",
            "https://github.com/liuxiaotong/ai-dataset-radar/actions/runs/98765",
            "--run-id",
            "98765",
            "--log-file",
            str(log_file),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Step 2: API 分析洞察" in proc.stdout
    assert "resume_run_id" in proc.stdout
    assert "kly-proxy-LEAKED999" not in proc.stdout


def test_build_pr_opened_card_shows_website_pytest_drops_and_duplicates():
    card_fail = build_pr_opened_card(
        week="W42",
        title="测试",
        pr_url="https://github.com/liuxiaotong/knowlyr-website/pull/245",
        summary={
            "website_pytest": {
                "status": "failed",
                "failed_tests": ["tests/test_site_quality.py::test_a", "tests/test_build.py::test_b"],
                "exit_code": 1,
            },
            "source_drops": [{"message": "Hacker News：上期 14 → 本期 0（由非零变为零）"}],
            "duplicate_warnings": ["[DUPLICATE_RECENT_IDENTIFIER] 标识 `allenai/x` 已报道"],
            "needs_attention": False,
        },
    )
    assert card_fail["header"]["template"] == "orange"
    content = card_fail["elements"][0]["text"]["content"]
    assert "官网 CI 预检失败" in content
    assert "tests/test_site_quality.py::test_a" in content
    assert "tests/test_build.py::test_b" in content
    assert "Hacker News" in content
    assert "重复标识提醒：1 项" in content
    assert "待刘凯确认合并" in content
    assert "`" not in content

    card_pass = build_pr_opened_card(
        week="W42",
        title="测试",
        pr_url="https://github.com/liuxiaotong/knowlyr-website/pull/246",
        summary={
            "website_pytest": {"status": "passed", "summary_line": "12 passed in 1.2s"},
            "needs_attention": False,
        },
    )
    assert card_pass["header"]["template"] == "blue"
    assert "官网 CI 预检：通过（12 passed in 1.2s）" in card_pass["elements"][0]["text"]["content"]
