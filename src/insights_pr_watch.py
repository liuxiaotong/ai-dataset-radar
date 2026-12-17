"""Detect stale "前沿洞察" (Frontier Insights) PRs on knowlyr-website and
build a Feishu interactive card that reports why each one is stuck.

Also builds the private-DM card used when the weekly insights workflow
itself fails before any website PR exists.

Pure judgement logic (hours-open + blocker detection + card building) lives
here so it can be unit tested with fake PR JSON fixtures, without touching
the network. Network/CLI I/O (gh api, gh pr list, sending to Feishu) lives
in scripts/insights_pr_watch_cli.py and scripts/notify_feishu_card.sh.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

WEEK_TITLE_RE = re.compile(r"^前沿洞察\s*(W\d+)\s*[：:]")

REQUIRED_CONTEXT = "linrui-review"
DEFAULT_URGENT_MIN_HOURS = 2.0

BEIJING_OFFSET = timedelta(hours=8)

# Rollup "conclusion" values that count as a completed, non-success outcome.
FAILING_CONCLUSIONS = {"FAILURE", "CANCELLED", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE"}
FAILING_STATES = {"FAILURE", "ERROR"}
PENDING_STATUSES = {"IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "REQUESTED"}

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SECRET_TOKEN_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|kly-proxy-[A-Za-z0-9_-]{6,}|gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}|Bearer\s+[A-Za-z0-9_.-]{8,})"
)
_STEP_LINE_RE = re.compile(r"(?:▶\s*)?(Step\s+\d+(?:\.\d+)?\s*:.+)")
_ERROR_LINE_RE = re.compile(
    r"(?:✗|::error::|\b(?:error|exception|traceback|fatal|failed|readtimeout|connecterror|"
    r"httpstatuserror|httperror|runtimeerror|valueerror|modulenotfounderror|filenotfounderror)\b|"
    r"returned no (?:content|choices)|empty response|通道失败|失败（|未通过)",
    re.IGNORECASE,
)
_DECORATIVE_LINE_RE = re.compile(r"^[═=\-_*#\s]+$")


def parse_week(title: str) -> Optional[str]:
    """Extract the "Wxx" week code from a PR title like "前沿洞察 W29：...".

    Returns None if the title does not match the expected pattern.
    """
    m = WEEK_TITLE_RE.match(title or "")
    return m.group(1) if m else None


def parse_iso(ts: str) -> datetime:
    """Parse a GitHub ISO-8601 timestamp (e.g. 2026-09-19T02:17:30Z)."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def hours_open(pr: Dict[str, Any], now: Optional[datetime] = None) -> float:
    """Hours since the PR's createdAt, using `now` (default: current UTC time)."""
    now = now or datetime.now(timezone.utc)
    created = parse_iso(pr["createdAt"])
    return (now - created).total_seconds() / 3600.0


def is_stale(pr: Dict[str, Any], min_hours: float = 24.0, now: Optional[datetime] = None) -> bool:
    """True if an open, non-draft PR has been open for at least `min_hours`."""
    if pr.get("state") != "OPEN":
        return False
    if pr.get("isDraft"):
        return False
    return hours_open(pr, now=now) >= min_hours


def has_ci_failure_or_conflict(pr: Dict[str, Any]) -> bool:
    """True if a PR has a merge conflict or any failing status check."""
    mergeable = (pr.get("mergeable") or "").upper()
    merge_state = (pr.get("mergeStateStatus") or "").upper()
    if mergeable == "CONFLICTING" or merge_state == "DIRTY":
        return True
    for check in pr.get("statusCheckRollup") or []:
        if not isinstance(check, Mapping):
            continue
        conclusion = (check.get("conclusion") or "").upper()
        state = (check.get("state") or "").upper()
        if conclusion in FAILING_CONCLUSIONS or state in FAILING_STATES:
            return True
    return False


def should_notify_pr(
    pr: Dict[str, Any],
    *,
    min_hours: float = 24.0,
    urgent_min_hours: float = DEFAULT_URGENT_MIN_HOURS,
    now: Optional[datetime] = None,
) -> bool:
    """True when an open, non-draft PR meets either the normal or urgent watch threshold.

    PRs with CI failures or merge conflicts use the shorter ``urgent_min_hours``
    threshold (default 2 hours) so they do not wait a full 24 hours before alerting.
    """
    if pr.get("state") != "OPEN":
        return False
    if pr.get("isDraft"):
        return False
    age = hours_open(pr, now=now)
    threshold = min(min_hours, urgent_min_hours) if has_ci_failure_or_conflict(pr) else min_hours
    return age >= threshold


def find_check(rollup: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    for check in rollup or []:
        if check.get("name") == name:
            return check
    return None


def determine_blockers(pr: Dict[str, Any], required_context: str = REQUIRED_CONTEXT) -> List[str]:
    """Return a list of human-readable (Chinese) reasons this PR is stuck.

    Looks at:
      - the required status check (missing / failed / pending)
      - other CI checks that failed
      - merge conflicts (mergeable == CONFLICTING, or mergeStateStatus == DIRTY)
      - reviewDecision == CHANGES_REQUESTED
    Falls back to a generic "其他" reason if none of the above apply but the
    PR is still open past the staleness threshold (caller decides that).
    """
    reasons: List[str] = []
    rollup = pr.get("statusCheckRollup") or []

    required = find_check(rollup, required_context)
    if required is None:
        reasons.append("待刘凯确认合并")
    else:
        conclusion = (required.get("conclusion") or "").upper()
        state = (required.get("state") or "").upper()
        status = (required.get("status") or "").upper()
        if conclusion in FAILING_CONCLUSIONS or state in FAILING_STATES:
            reasons.append("审查检查没通过，待刘凯确认合并")
        elif status in PENDING_STATUSES or (status == "COMPLETED" and not conclusion and state != "SUCCESS"):
            reasons.append("审查中，待刘凯确认合并")
        # else: required check present and SUCCESS -> not a blocker

    for check in rollup:
        if not isinstance(check, Mapping):
            continue
        name = check.get("name") or check.get("context") or "check"
        if check.get("name") == required_context:
            continue
        conclusion = (check.get("conclusion") or "").upper()
        state = (check.get("state") or "").upper()
        if conclusion in FAILING_CONCLUSIONS or state in FAILING_STATES:
            workflow = check.get("workflowName") or ""
            label = f"{workflow}/{name}" if workflow else name
            reasons.append(f"CI 检查没过：{label}（{conclusion or state}）")

    mergeable = (pr.get("mergeable") or "").upper()
    merge_state = (pr.get("mergeStateStatus") or "").upper()
    if mergeable == "CONFLICTING" or merge_state == "DIRTY":
        reasons.append("有合并冲突，需要 rebase/解决冲突")

    if (pr.get("reviewDecision") or "").upper() == "CHANGES_REQUESTED":
        reasons.append("有 reviewer 提了修改意见（request changes），还没处理")

    if not reasons:
        reasons.append("其他：没发现失败检查/冲突/修改意见，但一直没合，可能是没指定 reviewer 或人工卡住了")

    return reasons


def format_hours(hours: float) -> str:
    if hours < 48:
        return f"{hours:.0f} 小时"
    days = hours / 24.0
    return f"{hours:.0f} 小时（约 {days:.1f} 天）"


def _severity_template(hours: float) -> str:
    return "red" if hours >= 72 else "orange"


def format_created_beijing(iso_ts: str) -> str:
    """Format createdAt in Beijing time the way people actually read it,
    e.g. "09-19 10:17 创建" instead of a raw UTC ISO timestamp."""
    dt = parse_iso(iso_ts) + BEIJING_OFFSET
    return dt.strftime("%m-%d %H:%M 创建")


def build_pr_block(
    pr: Dict[str, Any],
    reasons: List[str],
    now: Optional[datetime] = None,
    dup_note: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build the div + hr + action card elements for a single stale PR."""
    week = parse_week(pr.get("title", "")) or "?"
    hours = hours_open(pr, now=now)
    created = format_created_beijing(pr["createdAt"])
    reason_lines = "\n".join(f"· {r}" for r in reasons)

    lines = [
        f"**{pr.get('title', '(untitled)')}**",
        f"已挂：{format_hours(hours)}（{created}）",
        "卡在：",
        reason_lines,
        "影响：该期周刊尚未发布；后续周刊仍会顺延周号生成新 PR",
    ]
    if dup_note:
        lines.append(dup_note)

    content = "\n".join(lines)

    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": content}},
        {
            "tag": "action",
            "actions": [
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": f"打开 PR {week}"},
                    "type": "primary",
                    "url": pr.get("url", ""),
                }
            ],
        },
        {"tag": "hr"},
    ]
    return elements


def build_card(
    stale_prs: List[Dict[str, Any]],
    blockers_by_pr: Dict[int, List[str]],
    now: Optional[datetime] = None,
    dup_notes: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Build the full Feishu interactive card for one or more stale PRs.

    `blockers_by_pr` / `dup_notes` are keyed by PR number.
    """
    if not stale_prs:
        raise ValueError("build_card requires at least one stale PR")

    dup_notes = dup_notes or {}
    weeks = [parse_week(pr.get("title", "")) or "?" for pr in stale_prs]
    week_label = "、".join(dict.fromkeys(weeks))  # de-dup, keep order
    max_hours = max(hours_open(pr, now=now) for pr in stale_prs)

    elements: List[Dict[str, Any]] = []
    for pr in stale_prs:
        reasons = blockers_by_pr.get(pr["number"], ["未知"])
        dup_note = dup_notes.get(pr["number"])
        elements.extend(build_pr_block(pr, reasons, now=now, dup_note=dup_note))

    # Drop the trailing hr for a cleaner card end.
    if elements and elements[-1].get("tag") == "hr":
        elements.pop()

    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"情报周刊 {week_label} 还没发布"},
            "template": _severity_template(max_hours),
        },
        "elements": elements,
    }
    return card


def _sanitize_card_line(value: Any, *, max_len: int = 240) -> str:
    cleaned = _ANSI_ESCAPE_RE.sub("", str(value or ""))
    cleaned = _SECRET_TOKEN_RE.sub("***", cleaned)
    cleaned = _plain_lark_text(cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def extract_failure_details(log_text: str) -> tuple[str, str]:
    """Extract ``(last_step, last_error_line)`` from a weekly-insights run log."""
    if not log_text:
        return "", ""
    lines = [_ANSI_ESCAPE_RE.sub("", line).strip() for line in str(log_text).splitlines()]
    lines = [line for line in lines if line and not _DECORATIVE_LINE_RE.fullmatch(line)]
    if not lines:
        return "", ""

    last_step = ""
    last_step_idx = -1
    for idx, line in enumerate(lines):
        m = _STEP_LINE_RE.search(line)
        if m:
            last_step = _sanitize_card_line(m.group(1), max_len=140)
            last_step_idx = idx

    def _find_last_error(subset: List[str]) -> str:
        for line in reversed(subset):
            if _ERROR_LINE_RE.search(line):
                return _sanitize_card_line(line, max_len=240)
        return ""

    tail = lines[last_step_idx + 1 :] if last_step_idx >= 0 else lines
    last_error = _find_last_error(tail) or _find_last_error(lines)
    if not last_error and tail:
        last_error = _sanitize_card_line(tail[-1], max_len=240)
    return last_step, last_error


def build_run_failure_card(
    *,
    run_url: str,
    run_id: str = "",
    workflow_name: str = "Generate Weekly Insights",
    failed_step: str = "",
    last_error: str = "",
) -> Dict[str, Any]:
    """Build the Feishu DM card for a weekly-insights run that failed.

    The stale-PR watch only sees open website PRs, so a generation failure
    never shows up there. This card uses the same private-DM shape as
    `build_card` and is sent through scripts/notify_feishu_card.sh.
    """
    clean_wf = _sanitize_card_line(workflow_name, max_len=100) or "Generate Weekly Insights"
    clean_run_id = _sanitize_card_line(run_id, max_len=64)
    run_label = f"#{clean_run_id}" if clean_run_id else "本次运行"
    clean_step = _sanitize_card_line(failed_step, max_len=140)
    clean_error = _sanitize_card_line(last_error, max_len=240)

    lines = [
        f"**{clean_wf}** 失败了，本周不会有新的官网 PR。",
        f"运行：{run_label}",
    ]
    if clean_step:
        lines.append(f"· 失败步骤：{clean_step}")
    if clean_error:
        lines.append(f"· 最后报错：{clean_error}")
    if clean_run_id:
        lines.append(
            f"· 续跑方式：若扫描产物已保留，在 Actions 手动触发 {clean_wf}，"
            f"将 resume_run_id 设为 {clean_run_id}（跳过扫描、沿用原窗口、不自动合并）"
        )
    else:
        lines.append(
            f"· 续跑方式：若扫描产物已保留，在 Actions 手动触发 {clean_wf} "
            "并填写 resume_run_id（跳过扫描、沿用原窗口、不自动合并）"
        )
    lines.append("· 生成失败时官网仓库上不会出现可巡检的 PR，仅盯未合并 PR 的提醒发现不了")
    content = "\n".join(lines)
    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": content}},
    ]
    if run_url:
        elements.append(
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "打开失败日志"},
                        "type": "primary",
                        "url": run_url,
                    }
                ],
            }
        )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": "情报周刊生成失败"},
            "template": "red",
        },
        "elements": elements,
    }


def _plain_lark_text(value: Any) -> str:
    """Strip backticks and normalize whitespace for Feishu lark_md plain lines."""
    return re.sub(r"\s+", " ", str(value or "").replace("`", "")).strip()


def build_pr_opened_card(
    *,
    week: str,
    title: str,
    pr_url: str,
    report_date: str = "",
    summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the same-day Feishu private-DM card when a weekly insights PR is opened.

    Avoids backticks and ``- `` bullets because Feishu's lark_md renders them
    literally. Does not change the merge gate: reminds Kai to review and merge.
    """
    summary = summary or {}
    window = summary.get("window") if isinstance(summary.get("window"), Mapping) else {}
    window_label = _plain_lark_text(window.get("label")) or (
        f"截至 {report_date}" if report_date else "本期"
    )
    source_status = _plain_lark_text(summary.get("source_status")) or "未提供"
    counts_brief = _plain_lark_text(summary.get("counts_brief"))
    verify = summary.get("verify") if isinstance(summary.get("verify"), Mapping) else {}
    verify_status = _plain_lark_text(verify.get("short_status") or verify.get("status")) or "已通过"
    warnings = summary.get("warnings") if isinstance(summary.get("warnings"), list) else []
    warnings_status = f"{len(warnings)} 项（详见 PR 正文）" if warnings else "无"
    llm_writing = _plain_lark_text(summary.get("llm_writing"))
    changes = summary.get("changes") if isinstance(summary.get("changes"), Mapping) else {}
    changes_status = _plain_lark_text(changes.get("summary"))
    pr_note = _plain_lark_text(summary.get("pr_note"))
    website_pytest = summary.get("website_pytest") if isinstance(summary.get("website_pytest"), Mapping) else {}
    pytest_status = str(website_pytest.get("status") or "").strip().lower()
    pytest_failed_tests = [
        _sanitize_card_line(t, max_len=140)
        for t in (website_pytest.get("failed_tests") or [])
        if str(t).strip()
    ]
    pytest_summary_line = _sanitize_card_line(website_pytest.get("summary_line"), max_len=100)
    pytest_error_excerpt = _sanitize_card_line(website_pytest.get("error_excerpt"), max_len=160)
    source_drops = [
        _sanitize_card_line(d.get("message") if isinstance(d, Mapping) else d, max_len=120)
        for d in (summary.get("source_drops") or [])
        if (d.get("message") if isinstance(d, Mapping) else str(d or "")).strip()
    ]
    duplicate_warnings = [
        _sanitize_card_line(w, max_len=140)
        for w in (summary.get("duplicate_warnings") or [])
        if str(w).strip()
    ]
    needs_attention = bool(summary.get("needs_attention")) or pytest_status == "failed"

    clean_week = _plain_lark_text(week) or "?"
    clean_title = _plain_lark_text(title)
    heading = f"**前沿洞察 {clean_week}：{clean_title}**" if clean_title else f"**前沿洞察 {clean_week}**"

    lines = [
        heading,
        f"· 窗口：{window_label}",
        f"· 来源：{source_status}",
    ]
    if counts_brief:
        lines.append(f"· 条数：{counts_brief}")
    if source_drops:
        shown = "；".join(source_drops[:3])
        if len(source_drops) > 3:
            shown += f" 等共 {len(source_drops)} 项"
        lines.append(f"· 来源骤降：{shown}")
    lines.append(f"· 核对：{verify_status}")
    if pytest_status == "failed":
        if pytest_failed_tests:
            shown = "、".join(pytest_failed_tests[:5])
            if len(pytest_failed_tests) > 5:
                shown += f" 等共 {len(pytest_failed_tests)} 项"
            lines.append(f"· 官网 CI 预检失败：{shown}")
        elif pytest_error_excerpt:
            lines.append(f"· 官网 CI 预检失败：{pytest_error_excerpt}")
        else:
            code = website_pytest.get("exit_code")
            suffix = f"（exit={code}）" if code not in (None, "") else ""
            lines.append(f"· 官网 CI 预检失败{suffix}")
    elif pytest_status == "passed":
        detail = f"通过（{pytest_summary_line}）" if pytest_summary_line else "通过"
        lines.append(f"· 官网 CI 预检：{detail}")
    lines.append(f"· 质量告警：{warnings_status}")
    if duplicate_warnings:
        lines.append(f"· 近 3 期重复标识提醒：{len(duplicate_warnings)} 项（详见 PR 正文，不阻断发刊）")
    if llm_writing:
        lines.append(f"· 通道：{llm_writing}")
    if changes_status:
        lines.append(f"· 对比：{changes_status}")
    if pr_note:
        lines.append(f"· 关联 PR：{pr_note}")
    lines.append("· PR 已开出且未自动合并，待刘凯确认合并")

    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
    ]
    if pr_url:
        elements.append(
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": f"打开 PR {clean_week}"},
                        "type": "primary",
                        "url": pr_url,
                    }
                ],
            }
        )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": f"情报周刊 {clean_week} PR 已开出，待审稿"},
            "template": "orange" if needs_attention else "blue",
        },
        "elements": elements,
    }
