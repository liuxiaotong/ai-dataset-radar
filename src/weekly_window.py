"""Date-window validation for the weekly insights publisher.

The scanner's ``--days 7`` window is a half-open interval: ``start`` is the
earliest timestamp and ``end`` is exactly seven days later.  The website
registry stores those boundaries as date-only values.  We therefore compare
calendar boundaries using ``[start, end)`` semantics so a rerun cannot publish
a second issue covering the same days, while a window starting exactly at the
previous window's end is allowed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class WeeklyWindow:
    """A half-open calendar-date window ``[start, end)``."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"window end {self.end} must be after start {self.start}")

    @property
    def days(self) -> int:
        return (self.end - self.start).days

    def overlaps(self, other: "WeeklyWindow") -> bool:
        return self.start < other.end and other.start < self.end

    def overlap_days(self, other: "WeeklyWindow") -> int:
        if not self.overlaps(other):
            return 0
        start = max(self.start, other.start)
        end = min(self.end, other.end)
        return (end - start).days

    def is_adjacent_to(self, other: "WeeklyWindow") -> bool:
        return self.end == other.start or other.end == self.start

    def as_dict(self) -> dict[str, str]:
        return {"start": self.start.isoformat(), "end": self.end.isoformat()}


def parse_calendar_date(value: Any) -> date:
    """Parse an ISO date or datetime into a calendar date."""

    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text:
        raise ValueError("empty date value")
    # ISO timestamps may end in Z; fromisoformat accepts the equivalent offset.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return date.fromisoformat(text[:10])


def window_from_mapping(mapping: Mapping[str, Any], *, period_key: str | None = None) -> WeeklyWindow:
    """Build a window from a report or issue mapping."""

    source: Mapping[str, Any] = mapping
    if period_key:
        nested = mapping.get(period_key)
        if not isinstance(nested, Mapping):
            raise ValueError(f"missing {period_key} mapping")
        source = nested
    start_value = source.get("date_start", source.get("start"))
    end_value = source.get("date_end", source.get("end"))
    if start_value in (None, "") or end_value in (None, ""):
        raise ValueError("window requires both start and end")
    return WeeklyWindow(parse_calendar_date(start_value), parse_calendar_date(end_value))


def window_from_report(report: Mapping[str, Any]) -> WeeklyWindow:
    """Build a window from the scanner JSON report."""

    return window_from_mapping(report, period_key="period")


def find_overlaps(
    candidate: WeeklyWindow,
    issues: Iterable[Mapping[str, Any]],
    *,
    open_prs: Iterable[Mapping[str, Any]] | None = None,
    default_days: int = 7,
) -> list[dict[str, Any]]:
    """Return existing issue or open publish PR entries whose windows overlap candidate."""

    matches: list[dict[str, Any]] = []
    for issue in issues:
        if not isinstance(issue, Mapping):
            continue
        try:
            existing = window_from_mapping(issue)
        except (TypeError, ValueError):
            # Legacy/non-weekly registry entries do not participate in the gate.
            continue
        overlap_days = candidate.overlap_days(existing)
        if overlap_days:
            matches.append(
                {
                    "week": issue.get("week", "unknown"),
                    "window": existing.as_dict(),
                    "overlap_days": overlap_days,
                    "overlap_ratio": round(overlap_days / min(candidate.days, existing.days), 4),
                }
            )
    for entry in open_pr_window_entries(open_prs or [], default_days=default_days):
        existing = WeeklyWindow(entry["start"], entry["end"])
        overlap_days = candidate.overlap_days(existing)
        if overlap_days:
            conflict: dict[str, Any] = {
                "week": entry["week"],
                "source": "open_pr",
                "pr_number": entry.get("number"),
                "pr_url": entry.get("url", ""),
                "window": existing.as_dict(),
                "overlap_days": overlap_days,
                "overlap_ratio": round(overlap_days / min(candidate.days, existing.days), 4),
            }
            if entry.get("window_inferred"):
                conflict["window_inferred"] = True
            matches.append(conflict)
    return matches


def validate_no_overlap(candidate: WeeklyWindow, issues: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return conflicts; an empty list means the candidate is publishable.

    We reject every calendar-boundary overlap, not only exact duplicates.  This
    is intentionally stricter than a percentage threshold: the only permitted
    repeat-run boundary is an adjacent half-open window (for example Sep 1–8
    followed by Sep 8–15).
    """

    return find_overlaps(candidate, issues)


_WEEK_NUM_RE = re.compile(r"^W(\d+)$", re.IGNORECASE)
_PR_WEEK_TITLE_RE = re.compile(r"^前沿洞察\s*W(\d+)\s*[：:]")
_PR_LIVE_WINDOW_RE = re.compile(r"Live\s+window\s*:\s*(\d{4}-\d{2}-\d{2})\s*至\s*(\d{4}-\d{2}-\d{2})")
_PR_BACKFILL_WINDOW_RE = re.compile(
    r"Window\s*:\s*(\d{4}-\d{2}-\d{2})\s+inclusive\s+through\s+(\d{4}-\d{2}-\d{2})\s+exclusive",
    re.IGNORECASE,
)
_PR_THROUGH_DATE_RE = re.compile(r"\bthrough\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)


def _issue_week_num(issue: Mapping[str, Any]) -> int:
    m = _WEEK_NUM_RE.match(str(issue.get("week") or "").strip())
    return int(m.group(1)) if m else -1


def parse_open_pr_window(pr: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract window bounds from an open Frontier Insights publish PR.

    Prefers ``Live window: YYYY-MM-DD 至 YYYY-MM-DD`` (written by
    ``publish_pr_body.py``), then backfill ``Window: X inclusive through Y
    exclusive``, and falls back to legacy ``through YYYY-MM-DD`` (where only the
    exclusive end date is known). Non-insights PRs and non-open PRs are ignored.
    """
    if not isinstance(pr, Mapping):
        return None
    raw_state = pr.get("state")
    if raw_state and str(raw_state).strip().upper() != "OPEN":
        return None

    m_title = _PR_WEEK_TITLE_RE.match(str(pr.get("title") or "").strip())
    if not m_title:
        return None
    week_num = int(m_title.group(1))
    body = str(pr.get("body") or "")

    start_d: date | None = None
    end_d: date | None = None
    source_format = ""

    m_live = _PR_LIVE_WINDOW_RE.search(body)
    if m_live:
        try:
            s_cand = date.fromisoformat(m_live.group(1))
            e_cand = date.fromisoformat(m_live.group(2))
        except ValueError:
            s_cand = e_cand = None
        if s_cand is not None and e_cand is not None and e_cand > s_cand:
            start_d, end_d, source_format = s_cand, e_cand, "live_window"

    if end_d is None:
        m_bf = _PR_BACKFILL_WINDOW_RE.search(body)
        if m_bf:
            try:
                s_cand = date.fromisoformat(m_bf.group(1))
                e_cand = date.fromisoformat(m_bf.group(2))
            except ValueError:
                s_cand = e_cand = None
            if s_cand is not None and e_cand is not None and e_cand > s_cand:
                start_d, end_d, source_format = s_cand, e_cand, "backfill_window"

    if end_d is None:
        m_through = _PR_THROUGH_DATE_RE.search(body)
        if m_through:
            try:
                end_d = date.fromisoformat(m_through.group(1))
                source_format = "through_date"
            except ValueError:
                end_d = None

    if end_d is None:
        return None

    return {
        "week": f"W{week_num}",
        "week_num": week_num,
        "start": start_d,
        "end": end_d,
        "number": pr.get("number"),
        "url": str(pr.get("url") or ""),
        "source_format": source_format,
    }


def open_pr_window_entries(
    open_prs: Iterable[Mapping[str, Any]],
    *,
    default_days: int = 7,
) -> list[dict[str, Any]]:
    """Return open insights PR entries with concrete ``[start, end)`` bounds for overlap checks."""
    entries: list[dict[str, Any]] = []
    span = max(1, int(default_days or 7))
    for pr in open_prs or []:
        parsed = parse_open_pr_window(pr)
        if parsed is None:
            continue
        start_d = parsed["start"]
        inferred = False
        if start_d is None:
            start_d = parsed["end"] - timedelta(days=span)
            inferred = True
        entries.append(
            {
                **parsed,
                "start": start_d,
                "window_inferred": inferred,
            }
        )
    return entries


@dataclass(frozen=True)
class LiveWindowResolution:
    """Resolved live scan window anchored to the latest published issue or open publish PR."""

    start: date
    end: date
    anchored: bool
    previous_week: str = ""
    default_days: int = 7
    anchor_source: str = ""
    previous_pr_number: int | None = None
    previous_pr_url: str = ""

    @property
    def days(self) -> int:
        return (self.end - self.start).days

    @property
    def extended(self) -> bool:
        return self.days > self.default_days

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "days": self.days,
            "anchored": self.anchored,
            "previous_week": self.previous_week,
            "extended": self.extended,
        }
        if self.anchor_source == "open_pr":
            payload["anchor_source"] = "open_pr"
            if self.previous_pr_number is not None:
                payload["previous_pr_number"] = self.previous_pr_number
            if self.previous_pr_url:
                payload["previous_pr_url"] = self.previous_pr_url
        return payload


def resolve_live_window(
    issues: Iterable[Mapping[str, Any]],
    today: date | str,
    *,
    default_days: int = 7,
    open_prs: Iterable[Mapping[str, Any]] | None = None,
) -> LiveWindowResolution:
    """Anchor a live half-open scan window ``[latest_end, today)``.

    ``latest_end`` is the later of the latest published issue's ``date_end`` and
    the latest window end parsed from open Frontier Insights publish PRs. Falls
    back to ``[today - default_days, today)`` (with ``anchored=False``) when
    neither records a valid end date. Raises ``ValueError`` when ``latest_end``
    is on or after ``today`` so a duplicate/empty live run stops before scanning.
    """
    if default_days <= 0:
        raise ValueError(f"default_days must be positive, got {default_days}")
    today_date = parse_calendar_date(today)

    latest_end: date | None = None
    latest_week_num = -1
    latest_week = ""
    latest_source = ""
    latest_pr_number: int | None = None
    latest_pr_url = ""

    for issue in issues or []:
        if not isinstance(issue, Mapping):
            continue
        raw_end = issue.get("date_end", issue.get("end"))
        if raw_end in (None, ""):
            continue
        try:
            end_d = parse_calendar_date(raw_end)
        except (TypeError, ValueError):
            continue
        week_num = _issue_week_num(issue)
        if latest_end is None or end_d > latest_end or (end_d == latest_end and week_num > latest_week_num):
            latest_end = end_d
            latest_week_num = week_num
            latest_week = str(issue.get("week") or "").strip()
            latest_source = "published"
            latest_pr_number = None
            latest_pr_url = ""

    for pr in open_prs or []:
        parsed = parse_open_pr_window(pr)
        if parsed is None:
            continue
        end_d = parsed["end"]
        week_num = parsed["week_num"]
        if (
            latest_end is None
            or end_d > latest_end
            or (end_d == latest_end and latest_source == "open_pr" and week_num > latest_week_num)
        ):
            latest_end = end_d
            latest_week_num = week_num
            latest_week = parsed["week"]
            latest_source = "open_pr"
            raw_num = parsed.get("number")
            latest_pr_number = int(raw_num) if isinstance(raw_num, int) or str(raw_num or "").isdigit() else None
            latest_pr_url = str(parsed.get("url") or "")

    if latest_end is None:
        return LiveWindowResolution(
            start=today_date - timedelta(days=default_days),
            end=today_date,
            anchored=False,
            previous_week="",
            default_days=default_days,
        )

    if latest_end >= today_date:
        if latest_source == "open_pr":
            pr_ref = f"#{latest_pr_number}" if latest_pr_number is not None else ""
            detail = " ".join(part for part in (latest_week, pr_ref) if part)
            label = f"（{detail}）" if detail else ""
            raise ValueError(
                f"最近一个未合并发布 PR{label} 的窗口终点为 {latest_end.isoformat()}，"
                f"不早于今天 {today_date.isoformat()}，无新增可扫描窗口"
                "（如需历史补扫请显式传入 --window-start / --window-end）"
            )
        label = f"（{latest_week}）" if latest_week else ""
        raise ValueError(
            f"最近一期已发布{label}的 date_end 为 {latest_end.isoformat()}，"
            f"不早于今天 {today_date.isoformat()}，无新增可扫描窗口"
            "（如需历史补扫请显式传入 --window-start / --window-end）"
        )

    return LiveWindowResolution(
        start=latest_end,
        end=today_date,
        anchored=True,
        previous_week=latest_week,
        default_days=default_days,
        anchor_source=latest_source,
        previous_pr_number=latest_pr_number,
        previous_pr_url=latest_pr_url,
    )


def _load_open_prs_arg(spec: str | None) -> list[dict[str, Any]]:
    if not spec:
        return []
    if spec == "-":
        raw = sys.stdin.read().strip()
    else:
        path = Path(spec)
        if not path.is_file():
            return []
        raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    loaded = json.loads(raw)
    if not isinstance(loaded, list):
        raise ValueError("open PRs JSON must be a list")
    return [item for item in loaded if isinstance(item, dict)]


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weekly insights date-window helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("resolve-live", help="Resolve live window anchored to .issues.json and open PRs")
    p_live.add_argument("--issues", required=True, help="Path to website insights/.issues.json")
    p_live.add_argument("--today", required=True, help="Run date YYYY-MM-DD (exclusive window end)")
    p_live.add_argument("--default-days", type=int, default=7)
    p_live.add_argument(
        "--open-prs",
        nargs="?",
        const="-",
        default=None,
        help="Read gh pr list JSON from stdin (omit value or pass '-') or from a file path",
    )

    p_check = sub.add_parser("check-overlap", help="Check report window against .issues.json and open PRs")
    p_check.add_argument("--report", required=True, help="Path to intel_report_DATE.json")
    p_check.add_argument("--issues", default="", help="Path to website insights/.issues.json")
    p_check.add_argument("--default-days", type=int, default=7)
    p_check.add_argument(
        "--open-prs",
        nargs="?",
        const="-",
        default=None,
        help="Read gh pr list JSON from stdin (omit value or pass '-') or from a file path",
    )

    args = parser.parse_args(argv)
    if args.cmd == "resolve-live":
        issues_path = Path(args.issues)
        issues: Any = []
        if issues_path.is_file():
            issues = json.loads(issues_path.read_text(encoding="utf-8"))
        try:
            open_prs = _load_open_prs_arg(args.open_prs)
            resolved = resolve_live_window(
                issues if isinstance(issues, list) else [],
                args.today,
                default_days=args.default_days,
                open_prs=open_prs,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(resolved.as_dict(), ensure_ascii=False))
        return 0
    if args.cmd == "check-overlap":
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        issues: Any = []
        if args.issues:
            issues_path = Path(args.issues)
            if issues_path.is_file():
                issues = json.loads(issues_path.read_text(encoding="utf-8"))
        open_prs = _load_open_prs_arg(args.open_prs)
        candidate = window_from_report(report)
        conflicts = find_overlaps(
            candidate,
            issues if isinstance(issues, list) else [],
            open_prs=open_prs,
            default_days=args.default_days,
        )
        payload = {"candidate": candidate.as_dict(), "conflicts": conflicts}
        print(json.dumps(payload, ensure_ascii=False))
        return 2 if conflicts else 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
