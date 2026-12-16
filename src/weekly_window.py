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


def find_overlaps(candidate: WeeklyWindow, issues: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return existing issue entries whose calendar windows overlap candidate."""

    matches: list[dict[str, Any]] = []
    for issue in issues:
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


def _issue_week_num(issue: Mapping[str, Any]) -> int:
    m = _WEEK_NUM_RE.match(str(issue.get("week") or "").strip())
    return int(m.group(1)) if m else -1


@dataclass(frozen=True)
class LiveWindowResolution:
    """Resolved live scan window anchored to the latest published issue's ``date_end``."""

    start: date
    end: date
    anchored: bool
    previous_week: str = ""
    default_days: int = 7

    @property
    def days(self) -> int:
        return (self.end - self.start).days

    @property
    def extended(self) -> bool:
        return self.days > self.default_days

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "days": self.days,
            "anchored": self.anchored,
            "previous_week": self.previous_week,
            "extended": self.extended,
        }


def resolve_live_window(
    issues: Iterable[Mapping[str, Any]],
    today: date | str,
    *,
    default_days: int = 7,
) -> LiveWindowResolution:
    """Anchor a live half-open scan window ``[latest_date_end, today)``.

    Falls back to ``[today - default_days, today)`` (with ``anchored=False``) when
    no published issue records a valid ``date_end``. Raises ``ValueError`` when the
    latest published ``date_end`` is on or after ``today`` so a duplicate/empty live
    run stops before scanning.
    """
    if default_days <= 0:
        raise ValueError(f"default_days must be positive, got {default_days}")
    today_date = parse_calendar_date(today)

    latest_end: date | None = None
    latest_week_num = -1
    latest_week = ""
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

    if latest_end is None:
        return LiveWindowResolution(
            start=today_date - timedelta(days=default_days),
            end=today_date,
            anchored=False,
            previous_week="",
            default_days=default_days,
        )

    if latest_end >= today_date:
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
    )


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weekly insights date-window helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("resolve-live", help="Resolve live window anchored to .issues.json")
    p_live.add_argument("--issues", required=True, help="Path to website insights/.issues.json")
    p_live.add_argument("--today", required=True, help="Run date YYYY-MM-DD (exclusive window end)")
    p_live.add_argument("--default-days", type=int, default=7)

    args = parser.parse_args(argv)
    if args.cmd == "resolve-live":
        issues_path = Path(args.issues)
        issues: Any = []
        if issues_path.is_file():
            issues = json.loads(issues_path.read_text(encoding="utf-8"))
        try:
            resolved = resolve_live_window(
                issues if isinstance(issues, list) else [],
                args.today,
                default_days=args.default_days,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(json.dumps(resolved.as_dict(), ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
