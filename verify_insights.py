#!/usr/bin/env python3
"""CLI entry point for deterministic verification of generated weekly insights.

Usage:
    python3 verify_insights.py --date 2026-12-19 --radar-dir .
    python3 verify_insights.py --insights path/to/insights.md --report-json path/to/report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from insights_verifier import format_feedback_prompt, verify_insights_files  # noqa: E402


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

    violations = verify_insights_files(insights_path, report_json_path)
    if not violations:
        print(f"  ✓ 洞察正文确定性核对通过: {insights_path.name}")
        if args.feedback_out:
            fb_path = Path(args.feedback_out)
            if fb_path.exists():
                fb_path.unlink()
        return 0

    feedback = format_feedback_prompt(violations)
    print(f"✗ 洞察正文确定性核对发现 {len(violations)} 项问题：", file=sys.stderr)
    for v in violations:
        print(f"  - {v.format()}", file=sys.stderr)

    if args.feedback_out:
        Path(args.feedback_out).write_text(feedback + "\n", encoding="utf-8")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
