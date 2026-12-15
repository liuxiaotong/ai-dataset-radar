"""Build review-rich PR bodies and compact summaries for weekly insights PRs.

Also produces a JSON summary consumed by ``scripts/insights_pr_watch_cli.py opened``
so the PR description and the same-day Feishu private DM stay in sync.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_LIVE_WINDOW_DAYS = 7

_RUNTIME_SOURCE_ERR_RE = re.compile(r"✗\s+([a-zA-Z0-9_]+)\s*:\s*(.+)$")
_ANOMALY_BULLET_RE = re.compile(r"^\s*-\s+(?::warning:\s*|⚠\s*)?(.+?)\s*$")
_NO_ANOMALY_RE = re.compile(r"^无告警")
_ANALYZE_DONE_RE = re.compile(r"✓\s*洞察分析完成（([^）]+)）")
_ANALYZE_API_RE = re.compile(r"→\s*API:\s*(.+)$")
_ANALYZE_MODEL_RE = re.compile(r"→\s*Model:\s*(.+)$")
_TRANSLATE_API_RE = re.compile(r"^API:\s*(.+)$")
_SECRET_TOKEN_RE = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|kly-proxy-[A-Za-z0-9_-]{6,}|Bearer\s+[A-Za-z0-9_.-]{8,})")
_VERIFY_ITEM_RE = re.compile(r"^\s*\d+\.\s+\[([A-Z0-9_]+)\]\s*(.+)$")
_COMPARED_AGAINST_RE = re.compile(r"^>\s*Compared against:\s*(\S+)", re.MULTILINE)
_SECTION_COUNT_RE = re.compile(r"^##\s+([A-Za-z0-9 &]+?)\s+\((?:Top\s+)?(\d+)\)\s*$", re.MULTILINE)


def _sanitize_text(text: str, *, max_len: int = 180) -> str:
    cleaned = _SECRET_TOKEN_RE.sub("***", str(text or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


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


def _parse_window_info(
    report: Mapping[str, Any],
    *,
    report_date: str,
    is_backfill: bool,
    window_start: str = "",
    window_end: str = "",
    previous_week: str = "",
) -> dict[str, Any]:
    period = report.get("period") if isinstance(report.get("period"), Mapping) else {}
    start_str = window_start or (str(period.get("start"))[:10] if period.get("start") else "")
    end_str = window_end or (str(period.get("end"))[:10] if period.get("end") else report_date)
    start_d = _parse_iso_date(start_str)
    end_d = _parse_iso_date(end_str)

    days: int | None = None
    if start_d and end_d and end_d > start_d:
        days = (end_d - start_d).days
    elif period.get("days") not in (None, ""):
        try:
            days = int(period["days"])
        except (TypeError, ValueError):
            days = None

    backfill = bool(is_backfill or period.get("backfill"))
    extended = (not backfill) and (days is not None) and (days > DEFAULT_LIVE_WINDOW_DAYS)

    if start_str and end_str:
        days_part = f"（{days} 天" if days is not None else "（"
        if backfill:
            label = f"{start_str} 至 {end_str}{days_part}，历史补扫）" if days is not None else f"{start_str} 至 {end_str}（历史补扫）"
        elif extended:
            label = f"{start_str} 至 {end_str}（{days} 天，实时，超过常规 {DEFAULT_LIVE_WINDOW_DAYS} 天）"
        elif days is not None:
            label = f"{start_str} 至 {end_str}（{days} 天，实时）"
        else:
            label = f"{start_str} 至 {end_str}（实时）"
    else:
        label = f"截至 {report_date}（{'历史补扫' if backfill else '实时'}）"

    return {
        "start": start_str,
        "end": end_str,
        "days": days,
        "backfill": backfill,
        "extended": extended,
        "previous_week": previous_week.strip(),
        "label": label,
    }


def _extract_source_counts(report: Mapping[str, Any]) -> dict[str, int]:
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}

    def _int(key: str, default: int = 0) -> int:
        val = summary.get(key)
        if val is None:
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    hn_fallback = 0
    hn_activity = report.get("hn_activity")
    if isinstance(hn_activity, Mapping) and isinstance(hn_activity.get("stories"), list):
        hn_fallback = len(hn_activity["stories"])

    reddit_fallback = 0
    reddit_activity = report.get("reddit_activity")
    if isinstance(reddit_activity, Mapping) and isinstance(reddit_activity.get("posts"), list):
        reddit_fallback = len(reddit_activity["posts"])

    return {
        "datasets": _int("total_datasets"),
        "papers": _int("total_papers"),
        "blog_posts": _int("total_blog_posts"),
        "github_repos": _int("total_github_repos"),
        "github_orgs": _int("total_github_orgs"),
        "github_high_relevance": _int("total_github_repos_high_relevance"),
        "x_tweets": _int("total_x_tweets"),
        "hn": _int("hn_count", hn_fallback),
        "reddit": _int("reddit_count", reddit_fallback),
        "modelscope": _int("modelscope_count"),
        "kaggle": _int("kaggle_count"),
        "semantic_scholar": _int("semantic_scholar_count"),
        "gh_trending": _int("gh_trending_count"),
        "producthunt": _int("producthunt_count"),
    }


def _extract_runtime_source_errors(reports_dir: Path) -> list[str]:
    log_path = reports_dir / "radar_scan.retry.log"
    if not log_path.is_file():
        log_path = reports_dir / "radar_scan.log"
    if not log_path.is_file():
        return []
    errors: list[str] = []
    seen: set[str] = set()
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        m = _RUNTIME_SOURCE_ERR_RE.search(line)
        if not m:
            continue
        entry = f"{m.group(1)}: {_sanitize_text(m.group(2), max_len=120)}"
        if entry not in seen:
            seen.add(entry)
            errors.append(entry)
    return errors


def _extract_quality_warnings(report: Mapping[str, Any], anomalies_path: Path) -> list[str]:
    if "data_quality_warnings" in report and isinstance(report.get("data_quality_warnings"), list):
        return [_sanitize_text(str(item), max_len=160) for item in report["data_quality_warnings"] if str(item).strip()]

    if not anomalies_path.is_file():
        return []
    try:
        text = anomalies_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    in_section = False
    warnings: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if "数据质量告警" in stripped:
                in_section = True
                continue
            if in_section:
                break
        if not in_section:
            continue
        m = _ANOMALY_BULLET_RE.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        if body and not _NO_ANOMALY_RE.match(body):
            warnings.append(_sanitize_text(body, max_len=160))
    return warnings


def _extract_llm_route(reports_dir: Path, *, default_model: str = "") -> dict[str, str]:
    writing = ""
    for name in ("insights_analysis.retry.log", "insights_analysis.log"):
        path = reports_dir / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        done_matches = _ANALYZE_DONE_RE.findall(text)
        if done_matches:
            writing = _sanitize_text(done_matches[-1], max_len=160)
            break
        api_matches = _ANALYZE_API_RE.findall(text)
        model_matches = _ANALYZE_MODEL_RE.findall(text)
        if api_matches or model_matches:
            api = _sanitize_text(api_matches[-1], max_len=100) if api_matches else "Sentinel Codex"
            model = _sanitize_text(model_matches[-1], max_len=60) if model_matches else (default_model or "unknown")
            writing = f"{api} / {model}"
            break

    if not writing:
        writing = f"未读取到写稿日志（配置模型：{default_model}）" if default_model else "未读取到写稿日志"

    translation = ""
    trans_path = reports_dir / "translate_en.log"
    if trans_path.is_file():
        try:
            for line in trans_path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = _TRANSLATE_API_RE.match(line.strip())
                if m:
                    translation = _sanitize_text(m.group(1), max_len=140)
        except OSError:
            pass

    return {"writing": writing, "translation": translation}


def _extract_verify_info(
    reports_dir: Path,
    *,
    verify_retried: bool | None = None,
    initial_feedback_path: Path | None = None,
) -> dict[str, Any]:
    fb_path = initial_feedback_path or (reports_dir / "verify_initial_feedback.txt")
    if verify_retried is None:
        retried = fb_path.is_file() or (reports_dir / "insights_analysis.retry.log").is_file()
    else:
        retried = bool(verify_retried)

    codes: list[str] = []
    if retried and fb_path.is_file():
        try:
            for line in fb_path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = _VERIFY_ITEM_RE.match(line)
                if m:
                    codes.append(m.group(1))
        except OSError:
            pass

    if not retried:
        status = "首次通过（未重试）"
        short_status = "首次通过"
    elif codes:
        unique_codes = "、".join(dict.fromkeys(codes))
        status = f"首次未通过，带报错重试 1 次后通过（首轮 {len(codes)} 项：{unique_codes}）"
        short_status = f"重试 1 次后通过（首轮 {len(codes)} 项）"
    else:
        status = "首次未通过，带报错重试 1 次后通过"
        short_status = "重试 1 次后通过"

    return {
        "retried": retried,
        "initial_issue_count": len(codes),
        "initial_codes": list(dict.fromkeys(codes)),
        "status": status,
        "short_status": short_status,
    }


def _parse_changes_markdown(changes_path: Path) -> dict[str, Any]:
    if not changes_path.is_file():
        return {"available": False, "summary": "无上期报告可供对比（首次运行或未找到历史报告）"}
    try:
        text = changes_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"available": False, "summary": "无上期报告可供对比"}

    m_prev = _COMPARED_AGAINST_RE.search(text)
    prev_date = m_prev.group(1) if m_prev else ""

    counts: dict[str, int] = {}
    for sec_name, raw_count in _SECTION_COUNT_RE.findall(text):
        try:
            counts[sec_name.strip()] = int(raw_count)
        except ValueError:
            continue

    top_movers: list[str] = []
    dm = re.search(r"##\s+Download Movers[^\n]*\n", text)
    if dm:
        in_rows = False
        for line in text[dm.end() :].splitlines():
            stripped = line.strip()
            if not stripped:
                if in_rows:
                    break
                continue
            if not stripped.startswith("|"):
                if in_rows:
                    break
                continue
            if "---" in stripped:
                in_rows = True
                continue
            if not in_rows:
                continue
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if len(cells) >= 5:
                top_movers.append(f"{cells[0]} ({cells[3]}, {cells[4]})")
            if len(top_movers) >= 3:
                break

    parts: list[str] = []
    if prev_date:
        parts.append(f"对比上期 {prev_date}")
    parts.append(f"Download Movers {counts.get('Download Movers', 0)} 条")
    if "New Datasets" in counts:
        parts.append(f"新增数据集 {counts['New Datasets']}")
    if "New GitHub Repos" in counts:
        parts.append(f"新增仓库 {counts['New GitHub Repos']}")
    if "New Papers" in counts:
        parts.append(f"新增论文 {counts['New Papers']}")

    return {
        "available": True,
        "prev_date": prev_date,
        "download_movers": counts.get("Download Movers", 0),
        "new_datasets": counts.get("New Datasets", 0),
        "new_repos": counts.get("New GitHub Repos", 0),
        "new_papers": counts.get("New Papers", 0),
        "top_movers": top_movers,
        "summary": "；".join(parts),
    }


def build_pr_review_artifacts(
    *,
    week: str,
    report_date: str,
    reports_dir: Path,
    report_json_path: Path | None = None,
    is_backfill: bool = False,
    window_start: str = "",
    window_end: str = "",
    previous_week: str = "",
    degrade_reasons: Sequence[str] = (),
    scan_retried: bool = False,
    skip_scan: bool = False,
    verify_retried: bool | None = None,
    pr_note: str = "",
    default_model: str = "",
) -> tuple[str, dict[str, Any]]:
    """Return ``(pr_body_markdown, compact_summary_dict)``."""
    reports_dir = Path(reports_dir)
    json_path = report_json_path or (reports_dir / f"intel_report_{report_date}.json")
    report: Mapping[str, Any] = {}
    if json_path.is_file():
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                report = loaded
        except (OSError, json.JSONDecodeError):
            report = {}

    window = _parse_window_info(
        report,
        report_date=report_date,
        is_backfill=is_backfill,
        window_start=window_start,
        window_end=window_end,
        previous_week=previous_week,
    )
    counts = _extract_source_counts(report)
    clean_degrade = [_sanitize_text(r, max_len=160) for r in degrade_reasons if str(r).strip()]
    runtime_errors = _extract_runtime_source_errors(reports_dir)
    warnings = _extract_quality_warnings(report, reports_dir / f"intel_report_{report_date}_anomalies.md")
    llm = _extract_llm_route(reports_dir, default_model=default_model)
    verify = _extract_verify_info(reports_dir, verify_retried=verify_retried)
    changes = _parse_changes_markdown(reports_dir / f"intel_report_{report_date}_changes.md")

    has_source_issues = bool(clean_degrade or runtime_errors or scan_retried)
    if skip_scan and not has_source_issues:
        source_status_short = "跳过扫描（沿用已有报告）"
    elif not has_source_issues:
        source_status_short = "正常（无自动降级）"
    else:
        issue_count = len(clean_degrade) + len(runtime_errors)
        retry_tag = "，首轮扫描失败已降级重试" if scan_retried else ""
        source_status_short = f"部分降级/异常（{issue_count} 项{retry_tag}）"

    lines: list[str] = ["## Summary"]
    if window["backfill"]:
        lines.append("- Backfilled retroactively. This PR was not produced by the live Saturday run.")
        lines.append(
            f"- Window: {window['start'] or window_start} inclusive through "
            f"{window['end'] or window_end} exclusive. Report folder: {report_date}."
        )
    else:
        # Keep `through YYYY-MM-DD` for publish_pr_policy.BODY_DATE_RE compatibility.
        lines.append(f"- publish Frontier Insights {week} through {report_date} in zh/en")
        lines.append("- add source contexts, issue registries, bilingual OG/QR assets, and synced llms*.txt / llms-manifest.json")
        if window["start"] and window["end"]:
            anchor_note = f"（锚定上一期 {window['previous_week']} 的 `date_end`）" if window["previous_week"] else ""
            days_note = f"，共 {window['days']} 天" if window["days"] is not None else ""
            lines.append(f"- Live window: {window['start']} 至 {window['end']}（左闭右开{days_note}{anchor_note}）")
        if window["extended"]:
            prev_hint = f"上一期 {window['previous_week']} 的 `date_end` " if window["previous_week"] else ""
            lines.append(
                f"- **窗口超过 7 天提示**：本期实时扫描窗口覆盖 {window['days']} 天"
                f"（{window['start']} 至 {window['end']}，由{prev_hint}照实接到当天）。"
            )

    lines.extend(
        [
            "",
            "## Review Info",
            f"- **来源状态**：{source_status_short}",
        ]
    )
    if clean_degrade:
        for reason in clean_degrade:
            lines.append(f"  - 降级：{reason}")
    if runtime_errors:
        for err in runtime_errors:
            lines.append(f"  - 运行时源错误：{err}")

    lines.append(f"- **数据质量警告**：{len(warnings)} 项" if warnings else "- **数据质量警告**：无")
    for w in warnings:
        lines.append(f"  - {w}")

    lines.append(f"- **成稿核对**：{verify['status']}")
    lines.append(f"- **LLM 写稿通道**：{llm['writing']}")
    if llm["translation"]:
        lines.append(f"- **LLM 翻译通道**：{llm['translation']}")
    lines.append(f"- **上期对比**：{changes['summary']}")
    for mover in changes.get("top_movers") or []:
        lines.append(f"  - Mover: {mover}")

    lines.extend(
        [
            "",
            "### Source Counts",
            "| 来源 | 条数 |",
            "| --- | ---: |",
            f"| Datasets (HF/汇总) | {counts['datasets']} |",
            f"| Papers (arXiv + HF) | {counts['papers']} |",
            f"| Blog posts | {counts['blog_posts']} |",
            f"| GitHub repos ({counts['github_orgs']} orgs, {counts['github_high_relevance']} high) | {counts['github_repos']} |",
            f"| X tweets | {counts['x_tweets']} |",
            f"| Hacker News | {counts['hn']} |",
            f"| Reddit | {counts['reddit']} |",
            f"| ModelScope | {counts['modelscope']} |",
            f"| Kaggle | {counts['kaggle']} |",
            f"| Semantic Scholar | {counts['semantic_scholar']} |",
            f"| GitHub Trending | {counts['gh_trending']} |",
            f"| Product Hunt | {counts['producthunt']} |",
        ]
    )

    if window["backfill"]:
        gaps_path = reports_dir / "window_gaps.md"
        gaps_note = gaps_path.read_text(encoding="utf-8").strip() if gaps_path.is_file() else ""
        lines.extend(
            [
                "",
                "## Incomplete sources",
                gaps_note or "See docs/historical-window.md.",
                "",
                "## Verification",
                f"- bash run_weekly.sh --window-start={window['start'] or window_start} "
                f"--window-end={window['end'] or window_end} {week} --skip-scan --no-auto-merge",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Verification",
                f"- bash run_weekly.sh {report_date} {week} --skip-deploy",
            ]
        )

    if pr_note.strip():
        lines.extend(["", "## Related Open PR", f"- {pr_note.strip()}"])

    counts_brief = (
        f"数据集 {counts['datasets']} / 论文 {counts['papers']} / "
        f"博客 {counts['blog_posts']} / 仓库 {counts['github_repos']}"
    )
    summary = {
        "week": week,
        "date": report_date,
        "window": window,
        "source_status": source_status_short,
        "degraded": has_source_issues,
        "degrade_reasons": clean_degrade,
        "runtime_errors": runtime_errors,
        "warnings": warnings,
        "verify": verify,
        "llm_writing": llm["writing"],
        "llm_translation": llm["translation"],
        "counts": counts,
        "counts_brief": counts_brief,
        "changes": changes,
        "needs_attention": bool(has_source_issues or warnings or verify["retried"] or window["extended"]),
        "pr_note": pr_note.strip(),
    }
    return "\n".join(lines) + "\n", summary


def _parse_bool(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    low = value.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    if low in {"0", "false", "no"}:
        return False
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--report-json", default="")
    parser.add_argument("--is-backfill", default="false")
    parser.add_argument("--window-start", default="")
    parser.add_argument("--window-end", default="")
    parser.add_argument("--previous-week", default="")
    parser.add_argument("--degrade-file", default="")
    parser.add_argument("--degrade-reason", action="append", default=[])
    parser.add_argument("--scan-retried", default="false")
    parser.add_argument("--skip-scan", default="false")
    parser.add_argument("--verify-retried", default="")
    parser.add_argument("--pr-note", default="")
    parser.add_argument("--default-model", default=os.environ.get("INSIGHTS_OPENAI_MODEL") or os.environ.get("OPENAI_MODEL", ""))
    parser.add_argument("--summary-out", default="")

    args = parser.parse_args(argv)
    reasons = list(args.degrade_reason or [])
    if args.degrade_file:
        df = Path(args.degrade_file)
        if df.is_file():
            reasons.extend(line.strip() for line in df.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())

    body, summary = build_pr_review_artifacts(
        week=args.week,
        report_date=args.date,
        reports_dir=Path(args.reports_dir),
        report_json_path=Path(args.report_json) if args.report_json else None,
        is_backfill=bool(_parse_bool(args.is_backfill)),
        window_start=args.window_start,
        window_end=args.window_end,
        previous_week=args.previous_week,
        degrade_reasons=reasons,
        scan_retried=bool(_parse_bool(args.scan_retried)),
        skip_scan=bool(_parse_bool(args.skip_scan)),
        verify_retried=_parse_bool(args.verify_retried),
        pr_note=args.pr_note,
        default_model=args.default_model,
    )

    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
