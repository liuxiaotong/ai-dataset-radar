#!/usr/bin/env python3
"""CLI entry point for deterministic verification of generated weekly insights.

Usage:
    python3 verify_insights.py --date 2026-12-19 --radar-dir .
    python3 verify_insights.py --insights path/to/insights.md --report-json path/to/report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from insights_verifier import (  # noqa: E402
    find_duplicate_identifier_warnings,
    find_series_abbreviation_warnings,
    format_feedback_prompt,
    load_recent_issues,
    split_violations_by_severity,
    verify_insights_text,
)

EXIT_SOFT_WARNINGS_ONLY = 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="确定性核对前沿洞察正文质量")
    parser.add_argument("--date", help="报告日期 YYYY-MM-DD（配合 --radar-dir 自动定位文件）")
    parser.add_argument("--radar-dir", default=str(ROOT), help="ai-dataset-radar 根目录")
    parser.add_argument("--insights", help="insights.md 路径（覆盖 --date）")
    parser.add_argument("--report-json", help="intel_report_DATE.json 路径（覆盖 --date）")
    parser.add_argument(
        "--feedback-out",
        help="核对失败时将报错反馈写入此文件，供 analyze_insights.py 带错重试",
    )
    parser.add_argument(
        "--website-dir",
        default=None,
        help="官网目录（可选）；提供时对比近 3 期已报道标识并输出非阻断重复提醒",
    )
    parser.add_argument(
        "--recent-issues-limit",
        type=int,
        default=3,
        help="重复标识提醒回看的最近已发布期数（默认 3）",
    )
    parser.add_argument(
        "--warnings-out",
        default=None,
        help="将非阻断告警（如近 3 期重复标识提醒）写入此文件，供 PR 正文展示",
    )
    parser.add_argument(
        "--allow-soft-warnings",
        action="store_true",
        help="仅剩软告警（无硬红线）时返回退出码 3 并将软告警写入 --soft-warnings-out，供流程开 Draft PR + needs-human",
    )
    parser.add_argument(
        "--soft-warnings-out",
        default=None,
        help="当仅剩软告警放行 Draft PR 时，将软告警明细写入此文件",
    )
    args = parser.parse_args(argv)

    radar_dir = Path(args.radar_dir)
    if args.insights and args.report_json:
        insights_path = Path(args.insights)
        report_json_path = Path(args.report_json)
    elif args.date:
        reports_dir = radar_dir / "data" / "reports" / args.date
        insights_path = reports_dir / f"intel_report_{args.date}_insights.md"
        report_json_path = reports_dir / f"intel_report_{args.date}.json"
    else:
        parser.error("请提供 --date 或同时提供 --insights 与 --report-json")
        return 2

    if not insights_path.exists():
        print(f"✗ 缺少待核对的洞察文件: {insights_path}", file=sys.stderr)
        return 2
    if not report_json_path.exists():
        print(f"✗ 缺少当期扫描报告 JSON: {report_json_path}", file=sys.stderr)
        return 2

    insights_text = insights_path.read_text(encoding="utf-8")
    report = json.loads(report_json_path.read_text(encoding="utf-8"))
    violations = verify_insights_text(insights_text, report)
    hard_violations, soft_violations = split_violations_by_severity(violations)
    series_warnings = (
        find_series_abbreviation_warnings(insights_text, report)
        if isinstance(report, dict)
        else []
    )

    dup_warnings = []
    if args.website_dir:
        before_date = args.date or ""
        if not before_date and isinstance(report, dict):
            period = report.get("period") or {}
            if isinstance(period, dict) and period.get("end"):
                before_date = str(period["end"])[:10]
        recent = load_recent_issues(
            Path(args.website_dir),
            limit=args.recent_issues_limit,
            before_date=before_date,
            report=report if isinstance(report, dict) else None,
        )
        dup_warnings = find_duplicate_identifier_warnings(
            insights_text,
            recent,
            report=report if isinstance(report, dict) else None,
        )

    if args.warnings_out:
        warn_path = Path(args.warnings_out)
        if dup_warnings:
            warn_path.write_text(
                "\n".join(w.format() for w in dup_warnings) + "\n",
                encoding="utf-8",
            )
        elif warn_path.exists():
            warn_path.unlink()

    if series_warnings:
        print(f"  ⚠ 发现 {len(series_warnings)} 项系列简称提示（不阻断发刊）：")
        for w in series_warnings:
            print(f"    - {w.format()}")

    if dup_warnings:
        print(f"  ⚠ 发现 {len(dup_warnings)} 项近 {args.recent_issues_limit} 期重复标识提醒（不阻断发刊）：")
        for w in dup_warnings:
            print(f"    - {w.format()}")

    if not violations:
        print(f"  ✓ 洞察正文确定性核对通过: {insights_path.name}")
        if args.feedback_out:
            fb_path = Path(args.feedback_out)
            if fb_path.exists():
                fb_path.unlink()
        if args.soft_warnings_out:
            sw_path = Path(args.soft_warnings_out)
            if sw_path.exists():
                sw_path.unlink()
        return 0

    if args.allow_soft_warnings and not hard_violations and soft_violations:
        print(
            f"⚠ 洞察正文无硬红线错误，仅剩 {len(soft_violations)} 项软告警"
            "（将按策略开 Draft PR + needs-human 保留素材与草稿）：",
            file=sys.stderr,
        )
        for v in soft_violations:
            print(f"  - [SOFT] {v.format()}", file=sys.stderr)
        if args.soft_warnings_out:
            Path(args.soft_warnings_out).write_text(
                "\n".join(v.format() for v in soft_violations) + "\n",
                encoding="utf-8",
            )
        if args.feedback_out:
            fb_path = Path(args.feedback_out)
            if fb_path.exists():
                fb_path.unlink()
        return EXIT_SOFT_WARNINGS_ONLY

    if args.soft_warnings_out:
        sw_path = Path(args.soft_warnings_out)
        if sw_path.exists():
            sw_path.unlink()

    feedback = format_feedback_prompt(violations)
    print(
        f"✗ 洞察正文确定性核对发现 {len(violations)} 项问题"
        f"（硬阻断 {len(hard_violations)} 项 / 软告警 {len(soft_violations)} 项）：",
        file=sys.stderr,
    )
    for v in violations:
        tag = "HARD" if v.severity == "hard" else "SOFT"
        print(f"  - [{tag}] {v.format()}", file=sys.stderr)

    if args.feedback_out:
        Path(args.feedback_out).write_text(feedback + "\n", encoding="utf-8")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
