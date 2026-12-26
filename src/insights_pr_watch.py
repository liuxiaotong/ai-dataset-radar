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
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

WEEK_TITLE_RE = re.compile(r"^前沿洞察\s*(W\d+)\s*[：:]")
WEEK_NUM_RE = re.compile(r"(?:^|-)W(\d+)$", re.IGNORECASE)

REQUIRED_CONTEXT = "linrui-review"
DEFAULT_URGENT_MIN_HOURS = 2.0
DEFAULT_SNAPSHOT_WARN_DAYS = 5
DEFAULT_SNAPSHOT_CRITICAL_DAYS = 8
DEFAULT_WEEKLY_WARN_DAYS = 9
DEFAULT_SOURCE_DEGRADED_DAYS = 7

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
    soft_warnings = [
        _sanitize_card_line(w, max_len=160)
        for w in (summary.get("soft_warnings") or [])
        if str(w).strip()
    ]
    is_draft = bool(summary.get("is_draft")) or bool(soft_warnings)
    needs_attention = bool(summary.get("needs_attention")) or pytest_status == "failed" or is_draft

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
    if soft_warnings:
        lines.append(f"· 软告警转 Draft PR（needs-human）：共 {len(soft_warnings)} 项待人工微调")
        for sw in soft_warnings[:4]:
            lines.append(f"  · {sw}")
        if len(soft_warnings) > 4:
            lines.append(f"  · 其余 {len(soft_warnings) - 4} 项详见 PR 正文")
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
    if is_draft:
        lines.append("· 已按软告警策略创建 Draft PR 并加 needs-human 标签，绝不自动合并，请在 PR 微调后转为 Ready 合并")
    else:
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

    header_title = (
        f"情报周刊 {clean_week} 已开 Draft PR，待人工复核"
        if is_draft
        else f"情报周刊 {clean_week} PR 已开出，待审稿"
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": header_title},
            "template": "orange" if needs_attention else "blue",
        },
        "elements": elements,
    }


def _parse_iso_date_only(raw: Any) -> Optional[date]:
    if not raw:
        return None
    text = str(raw).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _parse_week_int(week_str: Any) -> Optional[int]:
    m = WEEK_NUM_RE.search(str(week_str or "").strip())
    return int(m.group(1)) if m else None


def _extract_degraded_sources_from_snapshot(snapshot: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Inspect a ``.halflife_snapshot.json`` for degraded or unavailable sources."""
    out: List[Dict[str, Any]] = []
    sh = snapshot.get("source_health")
    if isinstance(sh, Mapping) and isinstance(sh.get("sources"), Mapping):
        for sid, info in sh["sources"].items():
            if not isinstance(info, Mapping):
                continue
            status = str(info.get("status") or "unavailable")
            is_stale = bool(info.get("is_stale_fallback", False)) or status == "degraded_fallback"
            if is_stale or status == "unavailable":
                out.append(
                    {
                        "source": str(sid),
                        "status": status,
                        "last_success_date": info.get("last_success_date") or info.get("as_of"),
                        "degrade_reason": str(info.get("degrade_reason") or ""),
                    }
                )
        return out

    # Backward-compatible scan of legacy 3.0 snapshots without top-level source_health
    blocks: Dict[str, Any] = {}
    bench = snapshot.get("benchmark_saturation")
    if isinstance(bench, Mapping):
        blocks["epoch_ai"] = bench
        if isinstance(bench.get("swebench_summary"), Mapping):
            blocks["swebench"] = bench["swebench_summary"]
    for key in ("p1_benchmarks", "p2_benchmarks", "p3_benchmarks"):
        blk = snapshot.get(key)
        if isinstance(blk, Mapping) and isinstance(blk.get("sources"), Mapping):
            for sid, info in blk["sources"].items():
                if isinstance(info, Mapping):
                    blocks[str(sid)] = info
    demand = snapshot.get("demand_signals_public")
    if isinstance(demand, Mapping):
        for sid in ("ats", "expert_marketplace"):
            if isinstance(demand.get(sid), Mapping):
                blocks[sid] = demand[sid]

    for sid, info in blocks.items():
        status = str(info.get("status") or "ok")
        is_stale = bool(info.get("is_stale_fallback", False)) or status == "degraded_fallback"
        if is_stale or status == "unavailable":
            out.append(
                {
                    "source": sid,
                    "status": status,
                    "last_success_date": info.get("last_success_date")
                    or info.get("as_of")
                    or info.get("snapshot_date"),
                    "degrade_reason": str(info.get("degrade_reason") or ""),
                }
            )
    return out


def evaluate_production_freshness(
    live_manifest: Optional[Mapping[str, Any]],
    *,
    main_manifest: Optional[Mapping[str, Any]] = None,
    main_snapshot: Optional[Mapping[str, Any]] = None,
    now: Optional[datetime] = None,
    snapshot_warn_days: int = DEFAULT_SNAPSHOT_WARN_DAYS,
    snapshot_critical_days: int = DEFAULT_SNAPSHOT_CRITICAL_DAYS,
    weekly_warn_days: int = DEFAULT_WEEKLY_WARN_DAYS,
    source_degraded_days: int = DEFAULT_SOURCE_DEGRADED_DAYS,
) -> Dict[str, Any]:
    """Evaluate end-to-end freshness of production ``https://knowlyr.com/insights/``.

    Checks:
      1. Live ``llms-manifest.json`` reachability.
      2. Live observatory ``snapshot_date`` (>5d warning, >8d critical).
      3. Live weekly brief ``date_end`` (>9d warning, >14d critical).
      4. Any single observatory source degraded/stale >7 days (gracefully compatible
         when ``llms-manifest.json`` lacks ``degraded_sources`` / ``oldest_source_date``
         / ``sources_ok_count``, falling back to ``main_snapshot`` or recording a note).
      5. Production lagging behind ``knowlyr-website`` ``main`` (deploy failure).
    """
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    today_bj = (now_dt.astimezone(timezone.utc) + BEIJING_OFFSET).date()

    alerts: List[Dict[str, Any]] = []
    notes: List[str] = []
    metrics: Dict[str, Any] = {
        "today_bj": today_bj.isoformat(),
        "live_snapshot_date": None,
        "live_snapshot_age_days": None,
        "live_weekly_week": None,
        "live_weekly_date_end": None,
        "live_weekly_age_days": None,
        "main_snapshot_date": None,
        "main_weekly_week": None,
        "main_weekly_date_end": None,
        "manifest_has_source_health_fields": False,
        "degraded_sources_checked": [],
    }

    if not isinstance(live_manifest, Mapping):
        alerts.append(
            {
                "code": "LIVE_MANIFEST_UNREACHABLE",
                "severity": "critical",
                "message": "无法读取线上 https://knowlyr.com/llms-manifest.json，生产站点可能不可达或返回异常",
            }
        )
        return {
            "ok": False,
            "severity": "critical",
            "today_bj": today_bj.isoformat(),
            "alerts": alerts,
            "notes": notes,
            "metrics": metrics,
        }

    live_obs = live_manifest.get("observatory") if isinstance(live_manifest.get("observatory"), Mapping) else {}
    live_weekly = (
        live_manifest.get("latest_insight") if isinstance(live_manifest.get("latest_insight"), Mapping) else {}
    )

    # 1. Observatory snapshot_date freshness
    live_snap_str = str(live_obs.get("snapshot_date") or "").strip()
    live_snap_d = _parse_iso_date_only(live_snap_str)
    metrics["live_snapshot_date"] = live_snap_d.isoformat() if live_snap_d else None
    if live_snap_d is None:
        alerts.append(
            {
                "code": "SNAPSHOT_DATE_MISSING",
                "severity": "warning",
                "message": "线上 llms-manifest.json 缺少 observatory.snapshot_date 字段",
            }
        )
    else:
        snap_age = (today_bj - live_snap_d).days
        metrics["live_snapshot_age_days"] = snap_age
        if snap_age > snapshot_critical_days:
            alerts.append(
                {
                    "code": "SNAPSHOT_STALE_CRITICAL",
                    "severity": "critical",
                    "message": (
                        f"线上观测台快照已过期 {snap_age} 天"
                        f"（snapshot_date={live_snap_d.isoformat()}，红警阈值 >{snapshot_critical_days} 天）"
                    ),
                }
            )
        elif snap_age > snapshot_warn_days:
            alerts.append(
                {
                    "code": "SNAPSHOT_STALE_WARNING",
                    "severity": "warning",
                    "message": (
                        f"线上观测台快照已落后 {snap_age} 天"
                        f"（snapshot_date={live_snap_d.isoformat()}，预警阈值 >{snapshot_warn_days} 天）"
                    ),
                }
            )

    # 2. Weekly brief date_end freshness
    live_week_str = str(live_weekly.get("week") or "").strip()
    live_end_str = str(live_weekly.get("date_end") or "").strip()
    live_end_d = _parse_iso_date_only(live_end_str)
    metrics["live_weekly_week"] = live_week_str or None
    metrics["live_weekly_date_end"] = live_end_d.isoformat() if live_end_d else None
    if live_end_d is None:
        alerts.append(
            {
                "code": "WEEKLY_DATE_MISSING",
                "severity": "warning",
                "message": "线上 llms-manifest.json 缺少 latest_insight.date_end 字段",
            }
        )
    else:
        weekly_age = (today_bj - live_end_d).days
        metrics["live_weekly_age_days"] = weekly_age
        if weekly_age > weekly_warn_days:
            sev = "critical" if weekly_age > max(weekly_warn_days + 5, 14) else "warning"
            wk_lbl = f" {live_week_str}" if live_week_str else ""
            alerts.append(
                {
                    "code": "WEEKLY_STALE",
                    "severity": sev,
                    "message": (
                        f"线上情报周刊{wk_lbl} 已超过 {weekly_age} 天未更新"
                        f"（date_end={live_end_d.isoformat()}，阈值 >{weekly_warn_days} 天）"
                    ),
                }
            )

    # 3. Single-source continuous degradation > 7 days (manifest-first, fallback to main_snapshot)
    has_manifest_source_fields = any(
        k in live_obs for k in ("sources_ok_count", "degraded_sources", "oldest_source_date")
    )
    metrics["manifest_has_source_health_fields"] = has_manifest_source_fields

    degraded_entries: List[Dict[str, Any]] = []
    if has_manifest_source_fields:
        raw_deg = live_obs.get("degraded_sources")
        if isinstance(raw_deg, list):
            for item in raw_deg:
                if isinstance(item, Mapping):
                    degraded_entries.append(
                        {
                            "source": str(item.get("source") or item.get("source_id") or item.get("id") or "unknown"),
                            "status": str(item.get("status") or "degraded_fallback"),
                            "last_success_date": item.get("last_success_date") or item.get("as_of"),
                            "degrade_reason": str(item.get("degrade_reason") or item.get("reason") or ""),
                        }
                    )
                elif isinstance(item, str) and item.strip():
                    degraded_entries.append(
                        {
                            "source": item.strip(),
                            "status": "degraded_fallback",
                            "last_success_date": live_obs.get("oldest_source_date"),
                            "degrade_reason": "",
                        }
                    )
        oldest_d = _parse_iso_date_only(live_obs.get("oldest_source_date"))
        if oldest_d is not None and not degraded_entries:
            oldest_age = (today_bj - oldest_d).days
            if oldest_age > source_degraded_days:
                alerts.append(
                    {
                        "code": "OLDEST_SOURCE_STALE",
                        "severity": "warning",
                        "message": (
                            f"线上观测台存在源数据滞后 {oldest_age} 天"
                            f"（oldest_source_date={oldest_d.isoformat()}，阈值 >{source_degraded_days} 天）"
                        ),
                    }
                )
    else:
        notes.append(
            "线上 llms-manifest.json 尚未包含 sources_ok_count / degraded_sources / oldest_source_date，已退回检查官网 main 快照元数据"
        )
        if isinstance(main_snapshot, Mapping):
            degraded_entries = _extract_degraded_sources_from_snapshot(main_snapshot)
        else:
            notes.append("未提供 main 快照元数据，已跳过单源连续降级检查")

    metrics["degraded_sources_checked"] = degraded_entries
    for entry in degraded_entries:
        sid = entry["source"]
        last_ok_d = _parse_iso_date_only(entry.get("last_success_date"))
        reason = entry.get("degrade_reason") or ""
        reason_suffix = f"（原因：{reason}）" if reason else ""
        if last_ok_d is not None:
            stale_days = (today_bj - last_ok_d).days
            if stale_days > source_degraded_days:
                alerts.append(
                    {
                        "code": "SOURCE_DEGRADED_TOO_LONG",
                        "severity": "warning",
                        "source": sid,
                        "message": (
                            f"单一数据源 {sid} 已连续降级 {stale_days} 天"
                            f"（上次成功 {last_ok_d.isoformat()}，阈值 >{source_degraded_days} 天）{reason_suffix}"
                        ),
                    }
                )
        elif entry.get("status") == "unavailable":
            alerts.append(
                {
                    "code": "SOURCE_UNAVAILABLE",
                    "severity": "warning",
                    "source": sid,
                    "message": f"单一数据源 {sid} 处于不可用状态且无历史缓存{reason_suffix}",
                }
            )

    # 4. Production lagging behind knowlyr-website main (deploy failure / stuck deploy)
    main_obs = (
        main_manifest.get("observatory")
        if isinstance(main_manifest, Mapping) and isinstance(main_manifest.get("observatory"), Mapping)
        else {}
    )
    main_weekly = (
        main_manifest.get("latest_insight")
        if isinstance(main_manifest, Mapping) and isinstance(main_manifest.get("latest_insight"), Mapping)
        else {}
    )
    main_snap_d = _parse_iso_date_only(main_obs.get("snapshot_date")) or (
        _parse_iso_date_only(main_snapshot.get("snapshot_date"))
        if isinstance(main_snapshot, Mapping)
        else None
    )
    metrics["main_snapshot_date"] = main_snap_d.isoformat() if main_snap_d else None
    if main_snap_d is not None and live_snap_d is not None and main_snap_d > live_snap_d:
        alerts.append(
            {
                "code": "DEPLOY_LAG_SNAPSHOT",
                "severity": "critical",
                "message": (
                    f"线上观测台快照（{live_snap_d.isoformat()}）落后于官网 main（{main_snap_d.isoformat()}），"
                    "请检查 Deploy workflow 是否失败或卡住"
                ),
            }
        )

    main_week_str = str(main_weekly.get("week") or "").strip()
    main_end_d = _parse_iso_date_only(main_weekly.get("date_end"))
    metrics["main_weekly_week"] = main_week_str or None
    metrics["main_weekly_date_end"] = main_end_d.isoformat() if main_end_d else None
    live_w_num = _parse_week_int(live_week_str)
    main_w_num = _parse_week_int(main_week_str)
    weekly_lag = (
        (main_end_d is not None and live_end_d is not None and main_end_d > live_end_d)
        or (main_w_num is not None and live_w_num is not None and main_w_num > live_w_num)
    )
    if weekly_lag:
        alerts.append(
            {
                "code": "DEPLOY_LAG_WEEKLY",
                "severity": "critical",
                "message": (
                    f"线上周刊（{live_week_str or '?'} / {live_end_d.isoformat() if live_end_d else '?'}）"
                    f"落后于官网 main（{main_week_str or '?'} / {main_end_d.isoformat() if main_end_d else '?'}），"
                    "请检查官网 Deploy workflow"
                ),
            }
        )

    severities = {a["severity"] for a in alerts}
    overall_severity = "critical" if "critical" in severities else ("warning" if alerts else "ok")
    return {
        "ok": len(alerts) == 0,
        "severity": overall_severity,
        "today_bj": today_bj.isoformat(),
        "alerts": alerts,
        "notes": notes,
        "metrics": metrics,
    }


def build_freshness_alert_card(
    report: Mapping[str, Any],
    *,
    site_url: str = "https://knowlyr.com/insights/",
) -> Dict[str, Any]:
    """Build Feishu private-DM card for production /insights/ freshness alerts."""
    alerts = report.get("alerts") or []
    if not alerts:
        raise ValueError("build_freshness_alert_card requires at least one alert")
    severity = str(report.get("severity") or "warning")
    metrics = report.get("metrics") if isinstance(report.get("metrics"), Mapping) else {}
    notes = report.get("notes") or []

    lines = [
        f"**knowlyr.com/insights/ 端到端新鲜度巡检告警**（巡检日期：{report.get('today_bj') or ''}）",
    ]
    for a in alerts:
        tag = "红警" if a.get("severity") == "critical" else "预警"
        lines.append(f"· [{tag}] {_sanitize_card_line(a.get('message'), max_len=220)}")

    lines.append(
        f"· 当前线上观测台：{metrics.get('live_snapshot_date') or '未知'}；"
        f"周刊：{metrics.get('live_weekly_week') or '未知'}（{metrics.get('live_weekly_date_end') or '未知'}）"
    )
    if metrics.get("main_snapshot_date") or metrics.get("main_weekly_week"):
        lines.append(
            f"· 官网 main 基线：观测台 {metrics.get('main_snapshot_date') or '未知'}；"
            f"周刊 {metrics.get('main_weekly_week') or '未知'}（{metrics.get('main_weekly_date_end') or '未知'}）"
        )
    for n in notes[:2]:
        lines.append(f"· 备注：{_sanitize_card_line(n, max_len=180)}")

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": (
                    "线上 /insights/ 新鲜度红警"
                    if severity == "critical"
                    else "线上 /insights/ 新鲜度预警"
                ),
            },
            "template": "red" if severity == "critical" else "orange",
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "查看线上 /insights/"},
                        "type": "primary",
                        "url": site_url,
                    }
                ],
            },
        ],
    }


def build_observatory_alert_card(
    *,
    run_url: str,
    run_id: str = "",
    summary: Optional[Mapping[str, Any]] = None,
    last_error: str = "",
) -> Dict[str, Any]:
    """Build Feishu private-DM card when observatory refresh fails or trips Gate 3 needs-human."""
    summary = summary or {}
    gate = summary.get("gate_report") if isinstance(summary.get("gate_report"), Mapping) else {}
    pr_res = summary.get("pr_result") if isinstance(summary.get("pr_result"), Mapping) else {}
    hard_blocks = gate.get("hard_block_reasons") or []
    anomalies = gate.get("anomaly_reasons") or []
    pr_url = str(pr_res.get("pr_url") or "").strip()

    is_hard = bool(hard_blocks) or (not anomalies)
    title = (
        "观测台刷新失败（硬阻断/运行异常）"
        if is_hard
        else "观测台刷新触发跳变熔断（已加 needs-human）"
    )
    template = "red" if is_hard else "orange"

    lines = [
        f"**Refresh Half-Life Observatory**（run #{_sanitize_card_line(run_id, max_len=40) or 'unknown'}）",
    ]
    if hard_blocks:
        lines.append("· 硬门禁阻断，未开官网 PR：")
        for r in hard_blocks[:6]:
            lines.append(f"  · {_sanitize_card_line(r, max_len=200)}")
    if anomalies:
        lines.append("· 异常跳变熔断，已开 PR 并加 needs-human 标签待人工复核：")
        for a in anomalies[:6]:
            lines.append(f"  · {_sanitize_card_line(a, max_len=200)}")
    if last_error and is_hard and not hard_blocks:
        lines.append(f"· 最后报错：{_sanitize_card_line(last_error, max_len=220)}")

    actions: List[Dict[str, Any]] = []
    if pr_url:
        actions.append(
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": "查看 needs-human PR"},
                "type": "primary",
                "url": pr_url,
            }
        )
    if run_url:
        actions.append(
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": "查看运行日志"},
                "type": "default" if pr_url else "primary",
                "url": run_url,
            }
        )

    elements: List[Dict[str, Any]] = [
        {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
    ]
    if actions:
        elements.append({"tag": "action", "actions": actions})

    return {
        "config": {"wide_screen_mode": True},
        "header": {"title": {"tag": "plain_text", "content": title}, "template": template},
        "elements": elements,
    }
