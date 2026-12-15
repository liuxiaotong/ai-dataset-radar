"""Policy helpers for weekly insights PR numbering and duplicate/broken PR handling.

Prevents silent week-skipping when an earlier week's PR is still open or when a
same-week PR is conflicting / failing CI, while strictly avoiding any force-push,
close, or mutation of existing PRs.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any

WEEK_TITLE_RE = re.compile(r"^前沿洞察\s*W(\d+)\s*[：:]")
BODY_DATE_RE = re.compile(
    r"(?:through|Report folder:|run_weekly\.sh)\s+(\d{4}-\d{2}-\d{2})"
)

FAILING_CONCLUSIONS = frozenset(
    {"FAILURE", "CANCELLED", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE"}
)

SAME_WEEK_MAX_DAY_DIFF = 2


def parse_week_num(title: str) -> int | None:
    """Extract integer week number from a PR title like '前沿洞察 W41：...'."""
    m = WEEK_TITLE_RE.match(str(title or "").strip())
    return int(m.group(1)) if m else None


def _parse_iso_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def extract_pr_date(pr: dict[str, Any]) -> date | None:
    """Determine the report date associated with an insights PR."""
    body = str(pr.get("body") or "")
    m = BODY_DATE_RE.search(body)
    if m:
        parsed = _parse_iso_date(m.group(1))
        if parsed is not None:
            return parsed
    created = pr.get("createdAt") or pr.get("created_at")
    if created:
        try:
            dt = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc).date()
        except ValueError:
            return _parse_iso_date(created)
    return None


def is_same_week_date(pr: dict[str, Any], target_date: str | date) -> bool:
    """Return True if the PR covers the same target report week (within +/- 2 days)."""
    target_d = target_date if isinstance(target_date, date) else _parse_iso_date(target_date)
    pr_d = extract_pr_date(pr)
    if target_d is None or pr_d is None:
        return False
    return abs((target_d - pr_d).days) <= SAME_WEEK_MAX_DAY_DIFF


def get_pr_unhealthy_reasons(pr: dict[str, Any]) -> list[str]:
    """Return non-empty reasons if an open PR has merge conflicts or failing CI checks."""
    reasons: list[str] = []
    mergeable = str(pr.get("mergeable") or "").upper()
    merge_state = str(pr.get("mergeStateStatus") or "").upper()
    if mergeable == "CONFLICTING" or merge_state == "DIRTY":
        reasons.append(f"合并冲突（mergeable={mergeable or 'UNKNOWN'}, state={merge_state or 'UNKNOWN'}）")

    for check in pr.get("statusCheckRollup") or []:
        if not isinstance(check, dict):
            continue
        conclusion = str(check.get("conclusion") or "").upper()
        state = str(check.get("state") or "").upper()
        name = check.get("name") or check.get("context") or "check"
        if conclusion in FAILING_CONCLUSIONS or state in {"FAILURE", "ERROR"}:
            reasons.append(f"检查失败：{name}（{conclusion or state}）")

    return reasons


def resolve_auto_week(
    issues_max_week: int,
    open_prs: list[dict[str, Any]],
    target_date: str,
    week_offset: int = 0,
) -> dict[str, Any]:
    """Resolve the automatic week number while accounting for open earlier-week PRs.

    If last week's PR is still open (different date) and has a week number greater
    than `issues_max_week` on main, advance past it so this week gets the next
    sequential week number instead of colliding and silently disappearing.
    """
    target_d = _parse_iso_date(target_date)
    same_week_nums: list[int] = []
    earlier_open_prs: list[dict[str, Any]] = []
    max_earlier_week = issues_max_week

    for pr in open_prs or []:
        if not isinstance(pr, dict):
            continue
        w_num = parse_week_num(pr.get("title", ""))
        if w_num is None:
            continue
        if target_d is not None and is_same_week_date(pr, target_d):
            same_week_nums.append(w_num)
        else:
            pr_d = extract_pr_date(pr)
            if target_d is None or pr_d is None or pr_d < target_d:
                if w_num > max_earlier_week:
                    max_earlier_week = w_num
                if w_num > issues_max_week:
                    earlier_open_prs.append(
                        {
                            "number": pr.get("number"),
                            "week": f"W{w_num}",
                            "url": pr.get("url", ""),
                            "date": pr_d.isoformat() if pr_d else "",
                        }
                    )

    if same_week_nums and week_offset == 0:
        # An open PR for this same report week already exists; keep its week number
        # so publish_via_pr decides whether to open a clean replacement PR or skip.
        chosen = min(same_week_nums)
    else:
        chosen = max(issues_max_week, max_earlier_week) + 1 + int(week_offset or 0)

    return {
        "week_num": chosen,
        "week": f"W{chosen}",
        "earlier_open_prs": earlier_open_prs,
    }


def decide_pr_action(
    week: str,
    target_date: str,
    open_prs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Decide whether to open a new PR when open PR(s) exist for `week`.

    Never instructs the caller to force-push, close, or mutate any existing PR.
    """
    prefix = f"前沿洞察 {week}："
    alt_prefix = f"前沿洞察 {week}:"
    matching = [
        pr
        for pr in (open_prs or [])
        if isinstance(pr, dict)
        and (
            str(pr.get("title") or "").startswith(prefix)
            or str(pr.get("title") or "").startswith(alt_prefix)
        )
    ]

    if not matching:
        return {
            "action": "create",
            "reason": "no_existing_pr",
            "existing_urls": [],
            "note": "",
        }

    same_date_prs = [pr for pr in matching if is_same_week_date(pr, target_date)]
    if not same_date_prs:
        # Existing open PR with same week label belongs to a DIFFERENT report date:
        # do not swallow this week's issue — open a new PR on a new branch.
        urls = [str(pr.get("url") or "") for pr in matching if pr.get("url")]
        return {
            "action": "create",
            "reason": "existing_pr_different_date",
            "existing_urls": urls,
            "note": (
                "Existing open PR(s) share the week label for a different scan date "
                f"({', '.join(urls)}). Opened a new branch/PR without modifying existing PR(s)."
            ),
        }

    healthy_same_date = []
    unhealthy_details = []
    for pr in same_date_prs:
        reasons = get_pr_unhealthy_reasons(pr)
        if reasons:
            unhealthy_details.append(f"{pr.get('url', '')} ({'; '.join(reasons)})")
        else:
            healthy_same_date.append(pr)

    if healthy_same_date:
        urls = [str(pr.get("url") or "") for pr in healthy_same_date if pr.get("url")]
        return {
            "action": "skip_healthy_same_date",
            "reason": "healthy_same_date_pr_exists",
            "existing_urls": urls,
            "note": f"已有同周且状态正常的未合并 PR: {urls[0]}",
        }

    # Same-date PR exists, but ALL existing same-date PRs are conflicting or failing CI:
    # open a fresh PR on a brand-new branch without touching or closing the old PR.
    urls = [str(pr.get("url") or "") for pr in same_date_prs if pr.get("url")]
    return {
        "action": "create",
        "reason": "existing_pr_unhealthy",
        "existing_urls": urls,
        "note": (
            "Existing same-week PR(s) are conflicting or failing CI: "
            f"{'; '.join(unhealthy_details)}. "
            "Opened a fresh PR on a new branch without force-pushing, closing, or editing existing PR(s)."
        ),
    }


def _cli() -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Weekly insights PR policy helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_week = sub.add_parser("resolve-week")
    p_week.add_argument("--issues-max-week", type=int, required=True)
    p_week.add_argument("--date", required=True)
    p_week.add_argument("--week-offset", type=int, default=0)

    p_act = sub.add_parser("decide-action")
    p_act.add_argument("--week", required=True)
    p_act.add_argument("--date", required=True)

    args = parser.parse_args()
    raw = sys.stdin.read().strip()
    open_prs = json.loads(raw) if raw else []

    if args.cmd == "resolve-week":
        out = resolve_auto_week(
            issues_max_week=args.issues_max_week,
            open_prs=open_prs,
            target_date=args.date,
            week_offset=args.week_offset,
        )
    else:
        out = decide_pr_action(
            week=args.week,
            target_date=args.date,
            open_prs=open_prs,
        )
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
