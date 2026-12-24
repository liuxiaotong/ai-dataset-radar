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
from typing import Any, Iterable, Mapping, Sequence

try:
    import yaml
except ImportError:  # pragma: no cover - pyyaml is in requirements.txt
    yaml = None  # type: ignore[assignment]

DEFAULT_LIVE_WINDOW_DAYS = 7
DEFAULT_KNOWN_DEGRADED_SOURCES: frozenset[str] = frozenset(
    {"gh_trending", "semantic_scholar", "x", "reddit"}
)

_SOURCE_ALIASES: dict[str, str] = {
    "gh_trending": "gh_trending",
    "gh-trending": "gh_trending",
    "github_trending": "gh_trending",
    "github-trending": "gh_trending",
    "github trending": "gh_trending",
    "semantic_scholar": "semantic_scholar",
    "semantic-scholar": "semantic_scholar",
    "semantic scholar": "semantic_scholar",
    "x": "x",
    "twitter": "x",
    "x/twitter": "x",
    "x_twitter": "x",
    "x_tweets": "x",
    "x tweets": "x",
    "x_tracker": "x",
    "reddit": "reddit",
    "reddit_tracker": "reddit",
    "kaggle": "kaggle",
    "github": "github",
    "github_repos": "github",
    "github repos": "github",
    "blogs": "blogs",
    "blog": "blogs",
    "blog_posts": "blogs",
    "blog posts": "blogs",
    "papers": "papers",
    "arxiv": "papers",
    "hf_papers": "papers",
    "datasets": "datasets",
    "labs": "datasets",
    "vendors": "datasets",
    "hf_general": "datasets",
    "hn": "hn",
    "hacker news": "hn",
    "hacker_news": "hn",
    "modelscope": "modelscope",
    "producthunt": "producthunt",
    "product hunt": "producthunt",
    "product_hunt": "producthunt",
}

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
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NO_FLAG_RE = re.compile(r"^--no-([a-z0-9-]+)\b", re.IGNORECASE)
_ZERO_DATA_RULE_RE = re.compile(r"^zero_data_([a-z0-9_]+)$", re.IGNORECASE)
_PYTEST_FAIL_RE = re.compile(r"^(?:FAILED|ERROR)\s+(collecting\s+\S+|\S+)")
_PYTEST_SUMMARY_RE = re.compile(
    r"^(?:=+\s*)?(?:\d+\s+(?:failed|passed|skipped|error|errors|xfailed|xpassed|warnings?|deselected)(?:,\s*)?)+(?:\s+in\s+[\d.]+s(?:\s*\([^)]*\))?)?(?:\s*=+)?$",
    re.IGNORECASE,
)


def _normalize_source_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip().lower())
    return _SOURCE_ALIASES.get(cleaned, cleaned.replace("-", "_").replace(" ", "_"))


def _match_source_key(text: str) -> str | None:
    stripped = str(text or "").strip()
    if not stripped:
        return None
    m_flag = _NO_FLAG_RE.match(stripped)
    if m_flag:
        return _normalize_source_name(m_flag.group(1))
    m_rule = _ZERO_DATA_RULE_RE.match(stripped)
    if m_rule:
        return _normalize_source_name(m_rule.group(1))
    head = re.split(r"[:：←]", stripped, maxsplit=1)[0].strip().lower()
    head = re.sub(r"\s+", " ", head)
    if head in _SOURCE_ALIASES:
        return _SOURCE_ALIASES[head]
    return None


def load_known_degraded_sources(config_path: Path | None) -> frozenset[str]:
    """Load ``publish_review.known_degraded_sources`` from ``config.yaml``."""
    if config_path is None or yaml is None or not Path(config_path).is_file():
        return DEFAULT_KNOWN_DEGRADED_SOURCES
    try:
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    except Exception:
        return DEFAULT_KNOWN_DEGRADED_SOURCES
    if not isinstance(cfg, Mapping):
        return DEFAULT_KNOWN_DEGRADED_SOURCES
    review_cfg = cfg.get("publish_review")
    if not isinstance(review_cfg, Mapping) or "known_degraded_sources" not in review_cfg:
        return DEFAULT_KNOWN_DEGRADED_SOURCES
    raw = review_cfg.get("known_degraded_sources")
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(_normalize_source_name(item) for item in raw if str(item or "").strip())


def _find_previous_report_json(reports_dir: Path, report_date: str) -> tuple[str, Path | None]:
    """Find the most recent sibling ``intel_report_<date>.json`` strictly before ``report_date``."""
    parent = reports_dir.parent
    if not parent.is_dir():
        return "", None
    candidates = sorted(
        (
            entry
            for entry in parent.iterdir()
            if entry.is_dir()
            and not entry.is_symlink()
            and _DATE_DIR_RE.fullmatch(entry.name)
            and (not report_date or entry.name < report_date)
        ),
        key=lambda p: p.name,
        reverse=True,
    )
    for entry in candidates:
        jp = entry / f"intel_report_{entry.name}.json"
        if jp.is_file():
            return entry.name, jp
    return "", None


def _source_count_rows(counts: Mapping[str, int]) -> list[tuple[str, str, str]]:
    return [
        ("datasets", "Datasets (HF/汇总)", "datasets"),
        ("papers", "Papers (arXiv + HF)", "papers"),
        ("blog_posts", "Blog posts", "blogs"),
        (
            "github_repos",
            f"GitHub repos ({counts['github_orgs']} orgs, {counts['github_high_relevance']} high)",
            "github",
        ),
        ("x_tweets", "X tweets", "x"),
        ("hn", "Hacker News", "hn"),
        ("reddit", "Reddit", "reddit"),
        ("modelscope", "ModelScope", "modelscope"),
        ("kaggle", "Kaggle", "kaggle"),
        ("semantic_scholar", "Semantic Scholar", "semantic_scholar"),
        ("gh_trending", "GitHub Trending", "gh_trending"),
        ("producthunt", "Product Hunt", "producthunt"),
    ]


def _compute_source_drops(
    counts: Mapping[str, int],
    prev_counts: Mapping[str, int] | None,
    known_degraded: frozenset[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Detect non-known-degraded sources that dropped >50% or from non-zero to zero."""
    if not prev_counts:
        return [], {}
    drops: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for key, label, canonical in _source_count_rows(counts):
        if canonical in known_degraded:
            continue
        prev_val = int(prev_counts.get(key, 0) or 0)
        curr_val = int(counts.get(key, 0) or 0)
        if prev_val <= 0:
            continue
        short_label = label.split(" (", 1)[0]
        if curr_val == 0:
            entry = {
                "source": canonical,
                "key": key,
                "label": short_label,
                "prev": prev_val,
                "curr": curr_val,
                "kind": "dropped_to_zero",
                "message": f"{short_label}：上期 {prev_val} → 本期 0（由非零变为零）",
            }
            drops.append(entry)
            by_key[key] = entry
        elif (prev_val - curr_val) * 2 > prev_val:
            drop_pct = round((prev_val - curr_val) * 100 / prev_val)
            entry = {
                "source": canonical,
                "key": key,
                "label": short_label,
                "prev": prev_val,
                "curr": curr_val,
                "kind": "dropped_over_half",
                "drop_pct": drop_pct,
                "message": f"{short_label}：上期 {prev_val} → 本期 {curr_val}（下降 {drop_pct}%）",
            }
            drops.append(entry)
            by_key[key] = entry
    return drops, by_key


def _extract_alerts(alerts_path: Path, known_degraded: frozenset[str]) -> dict[str, Any]:
    """Load persisted ``AlertManager`` output for inclusion in the PR body."""
    empty = {"total": 0, "items": [], "new_critical": [], "known_degraded": []}
    if not alerts_path.is_file():
        return empty
    try:
        loaded = json.loads(alerts_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(loaded, list):
        return empty

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    items: list[dict[str, str]] = []
    new_critical: list[dict[str, str]] = []
    known_items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in loaded:
        if not isinstance(raw, Mapping):
            continue
        rule = str(raw.get("rule") or "").strip()
        severity = str(raw.get("severity") or "info").strip().lower()
        title = _sanitize_text(str(raw.get("title") or ""), max_len=160)
        if not title:
            continue
        dedup_key = (rule, title)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        entry = {"rule": rule, "severity": severity, "title": title}
        src_key = _match_source_key(rule)
        if rule.lower().startswith("zero_data_") and src_key in known_degraded:
            known_items.append(entry)
            continue
        items.append(entry)
        if severity == "critical":
            new_critical.append(entry)

    items.sort(key=lambda item: severity_rank.get(item["severity"], 3))
    return {
        "total": len(items) + len(known_items),
        "items": items,
        "new_critical": new_critical,
        "known_degraded": known_items,
    }


def _extract_website_pytest_info(
    status: str = "",
    log_path: Path | None = None,
    exit_code: str | int | None = "",
) -> dict[str, Any]:
    """Parse ``python -m pytest -q tests`` precheck output from the website worktree."""
    norm = str(status or "").strip().lower()
    if norm not in {"passed", "failed", "skipped"}:
        norm = "not_run"

    code_int: int | None = None
    if exit_code not in (None, ""):
        try:
            code_int = int(exit_code)
        except (TypeError, ValueError):
            code_int = None

    failed_tests: list[str] = []
    seen_tests: set[str] = set()
    summary_line = ""
    error_excerpt = ""
    if log_path is not None and log_path.is_file():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        non_empty: list[str] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            non_empty.append(stripped)
            m_fail = _PYTEST_FAIL_RE.match(stripped)
            if m_fail:
                node = _sanitize_text(m_fail.group(1), max_len=160)
                if node and node not in seen_tests:
                    seen_tests.add(node)
                    failed_tests.append(node)
            if _PYTEST_SUMMARY_RE.match(stripped):
                summary_line = _sanitize_text(stripped.strip("= "), max_len=120)
        if norm == "failed" and not failed_tests and non_empty:
            error_excerpt = _sanitize_text(non_empty[-1], max_len=200)

    if norm == "passed":
        label = f"通过（{summary_line}）" if summary_line else "通过"
    elif norm == "failed":
        if failed_tests:
            label = f"官网 CI 预检失败（{len(failed_tests)} 项失败）"
        elif code_int is not None:
            label = f"官网 CI 预检失败（exit={code_int}）"
        else:
            label = "官网 CI 预检失败"
    elif norm == "skipped":
        label = "已跳过（未找到 tests/ 目录）"
    else:
        label = "未运行"

    return {
        "status": norm,
        "exit_code": code_int,
        "summary_line": summary_line,
        "failed_tests": failed_tests,
        "error_excerpt": error_excerpt,
        "label": label,
    }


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
    prev_report_json_path: Path | None = None,
    is_backfill: bool = False,
    window_start: str = "",
    window_end: str = "",
    previous_week: str = "",
    previous_week_source: str = "",
    degrade_reasons: Sequence[str] = (),
    scan_retried: bool = False,
    skip_scan: bool = False,
    verify_retried: bool | None = None,
    pr_note: str = "",
    default_model: str = "",
    config_path: Path | None = None,
    known_degraded_sources: Iterable[str] | None = None,
    website_pytest_status: str = "",
    website_pytest_log: Path | None = None,
    website_pytest_exit: str | int | None = "",
    duplicate_warnings: Sequence[str] = (),
    soft_warnings: Sequence[str] = (),
    is_draft: bool = False,
    alerts_json_path: Path | None = None,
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

    if known_degraded_sources is not None:
        known_degraded = frozenset(
            _normalize_source_name(s) for s in known_degraded_sources if str(s or "").strip()
        )
    else:
        known_degraded = load_known_degraded_sources(config_path)

    prev_report_date = ""
    prev_counts: dict[str, int] | None = None
    prev_path = prev_report_json_path
    if prev_path is None:
        prev_report_date, prev_path = _find_previous_report_json(reports_dir, report_date)
    elif Path(prev_path).is_file():
        prev_report_date = Path(prev_path).parent.name
    if prev_path is not None and Path(prev_path).is_file():
        try:
            prev_loaded = json.loads(Path(prev_path).read_text(encoding="utf-8"))
            if isinstance(prev_loaded, Mapping):
                prev_counts = _extract_source_counts(prev_loaded)
        except (OSError, json.JSONDecodeError):
            prev_counts = None

    window = _parse_window_info(
        report,
        report_date=report_date,
        is_backfill=is_backfill,
        window_start=window_start,
        window_end=window_end,
        previous_week=previous_week,
    )
    counts = _extract_source_counts(report)
    all_degrade = [_sanitize_text(r, max_len=160) for r in degrade_reasons if str(r).strip()]
    all_runtime_errors = _extract_runtime_source_errors(reports_dir)
    all_warnings = _extract_quality_warnings(report, reports_dir / f"intel_report_{report_date}_anomalies.md")

    new_degrade: list[str] = []
    new_runtime_errors: list[str] = []
    new_warnings: list[str] = []
    known_degraded_items: list[str] = []

    for reason in all_degrade:
        if _match_source_key(reason) in known_degraded:
            known_degraded_items.append(f"降级：{reason}")
        else:
            new_degrade.append(reason)
    for err in all_runtime_errors:
        if _match_source_key(err) in known_degraded:
            known_degraded_items.append(f"运行时源错误：{err}")
        else:
            new_runtime_errors.append(err)
    for w in all_warnings:
        if _match_source_key(w) in known_degraded:
            known_degraded_items.append(f"质量告警：{w}")
        else:
            new_warnings.append(w)

    source_drops, drops_by_key = _compute_source_drops(counts, prev_counts, known_degraded)
    alerts_info = _extract_alerts(alerts_json_path or (reports_dir / "alerts.json"), known_degraded)
    for known_alert in alerts_info["known_degraded"]:
        known_degraded_items.append(f"告警：{known_alert['title']}")

    website_pytest = _extract_website_pytest_info(
        website_pytest_status,
        website_pytest_log,
        website_pytest_exit,
    )
    clean_dup_warnings = [
        _sanitize_text(w, max_len=200) for w in duplicate_warnings if str(w or "").strip()
    ]
    clean_soft_warnings = [
        _sanitize_text(w, max_len=220) for w in soft_warnings if str(w or "").strip()
    ]
    effective_draft = bool(is_draft) or bool(clean_soft_warnings)
    llm = _extract_llm_route(reports_dir, default_model=default_model)
    verify = _extract_verify_info(reports_dir, verify_retried=verify_retried)
    if clean_soft_warnings:
        verify = {
            **verify,
            "status": f"重试后无硬红线，仅剩 {len(clean_soft_warnings)} 项软告警（已转 Draft PR + needs-human）",
            "short_status": f"软告警 {len(clean_soft_warnings)} 项（Draft PR）",
        }
    changes = _parse_changes_markdown(reports_dir / f"intel_report_{report_date}_changes.md")

    has_new_source_issues = bool(new_degrade or new_runtime_errors or scan_retried or source_drops)
    if new_degrade or new_runtime_errors or scan_retried:
        issue_count = len(new_degrade) + len(new_runtime_errors)
        retry_tag = "，首轮扫描失败已降级重试" if scan_retried else ""
        source_status_short = f"部分降级/异常（{issue_count} 项新问题{retry_tag}）"
    elif source_drops:
        source_status_short = f"较上期骤降（{len(source_drops)} 项）"
    elif skip_scan:
        source_status_short = (
            "跳过扫描（沿用已有报告；仅含已知长期降级）"
            if known_degraded_items
            else "跳过扫描（沿用已有报告）"
        )
    elif known_degraded_items:
        source_status_short = "正常（无新增降级；已知长期降级已单列）"
    else:
        source_status_short = "正常（无自动降级）"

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
            anchor_note = ""
            if window["previous_week"]:
                if previous_week_source == "open_pr":
                    anchor_note = f"（锚定未合并 PR {window['previous_week']} 的窗口终点）"
                else:
                    anchor_note = f"（锚定上一期 {window['previous_week']} 的 `date_end`）"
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
    for reason in new_degrade:
        lines.append(f"  - 降级：{reason}")
    for err in new_runtime_errors:
        lines.append(f"  - 运行时源错误：{err}")

    if source_drops:
        lines.append(f"- **较上期来源骤降**：{len(source_drops)} 项（计入需关注）")
        for drop in source_drops:
            lines.append(f"  - {drop['message']}")

    if known_degraded_items:
        lines.append(f"- **已知长期降级**：{len(known_degraded_items)} 项（不计入需关注）")
        for item in known_degraded_items:
            lines.append(f"  - {item}")

    lines.append(f"- **数据质量警告**：{len(new_warnings)} 项" if new_warnings else "- **数据质量警告**：无")
    for w in new_warnings:
        lines.append(f"  - {w}")

    if alerts_info["items"]:
        lines.append(f"- **告警记录（alerting）**：{len(alerts_info['items'])} 条")
        max_show = 20
        for item in alerts_info["items"][:max_show]:
            lines.append(f"  - [{item['severity'].upper()}] {item['title']}")
        if len(alerts_info["items"]) > max_show:
            lines.append(f"  - …其余 {len(alerts_info['items']) - max_show} 条详见 `alerts.json`")
    else:
        lines.append("- **告警记录（alerting）**：无")

    lines.append(f"- **成稿核对**：{verify['status']}")
    if clean_soft_warnings:
        lines.append(
            f"- **软告警转 Draft PR（`needs-human`）**：共 {len(clean_soft_warnings)} 项（无硬红线；保留素材与草稿供人工微调，绝不自动合并）"
        )
        for sw in clean_soft_warnings:
            lines.append(f"  - {sw}")
    if clean_dup_warnings:
        lines.append(f"- **近 3 期重复标识提醒**：{len(clean_dup_warnings)} 项（不阻断发刊）")
        for w in clean_dup_warnings:
            lines.append(f"  - {w}")
    else:
        lines.append("- **近 3 期重复标识提醒**：无")

    if website_pytest["status"] != "not_run":
        lines.append(f"- **官网 CI 预检**：{website_pytest['label']}")
        if website_pytest["status"] == "failed":
            max_tests = 20
            for test_name in website_pytest["failed_tests"][:max_tests]:
                lines.append(f"  - 失败测试：`{test_name}`")
            if len(website_pytest["failed_tests"]) > max_tests:
                lines.append(f"  - …其余 {len(website_pytest['failed_tests']) - max_tests} 项详见 `website_pytest.log`")
            if website_pytest["error_excerpt"]:
                lines.append(f"  - 摘要：{website_pytest['error_excerpt']}")

    lines.append(f"- **LLM 写稿通道**：{llm['writing']}")
    if llm["translation"]:
        lines.append(f"- **LLM 翻译通道**：{llm['translation']}")
    lines.append(f"- **上期对比**：{changes['summary']}")
    for mover in changes.get("top_movers") or []:
        lines.append(f"  - Mover: {mover}")

    lines.extend(["", "### Source Counts"])
    if prev_counts is not None:
        header_prev = f"上期（{prev_report_date}）" if prev_report_date else "上期"
        lines.append(f"| 来源 | 条数 | {header_prev} | 变化 |")
        lines.append("| --- | ---: | ---: | --- |")
        for key, label, canonical in _source_count_rows(counts):
            curr_val = counts[key]
            prev_val = prev_counts.get(key, 0)
            drop = drops_by_key.get(key)
            if drop and drop["kind"] == "dropped_to_zero":
                note = "⚠ 归零（新问题）"
            elif drop:
                note = f"⚠ 下降 {drop['drop_pct']}%（新问题）"
            elif canonical in known_degraded:
                note = "已知长期降级"
            elif curr_val == prev_val:
                note = "0"
            elif curr_val > prev_val:
                note = f"+{curr_val - prev_val}"
            else:
                note = f"{curr_val - prev_val}"
            lines.append(f"| {label} | {curr_val} | {prev_val} | {note} |")
    else:
        lines.append("| 来源 | 条数 |")
        lines.append("| --- | ---: |")
        for key, label, _ in _source_count_rows(counts):
            lines.append(f"| {label} | {counts[key]} |")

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
        "degraded": has_new_source_issues,
        "degrade_reasons": new_degrade,
        "runtime_errors": new_runtime_errors,
        "warnings": new_warnings,
        "known_degraded_sources": sorted(known_degraded),
        "known_degraded_items": known_degraded_items,
        "source_drops": source_drops,
        "alerts": alerts_info,
        "verify": verify,
        "is_draft": effective_draft,
        "soft_warnings": clean_soft_warnings,
        "duplicate_warnings": clean_dup_warnings,
        "website_pytest": website_pytest,
        "llm_writing": llm["writing"],
        "llm_translation": llm["translation"],
        "counts": counts,
        "prev_counts": prev_counts,
        "prev_report_date": prev_report_date,
        "counts_brief": counts_brief,
        "changes": changes,
        "needs_attention": bool(
            has_new_source_issues
            or new_warnings
            or alerts_info["new_critical"]
            or verify["retried"]
            or window["extended"]
            or website_pytest["status"] == "failed"
            or effective_draft
        ),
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
    parser.add_argument("--prev-report-json", default="")
    parser.add_argument("--is-backfill", default="false")
    parser.add_argument("--window-start", default="")
    parser.add_argument("--window-end", default="")
    parser.add_argument("--previous-week", default="")
    parser.add_argument("--previous-week-source", default="")
    parser.add_argument("--degrade-file", default="")
    parser.add_argument("--degrade-reason", action="append", default=[])
    parser.add_argument("--scan-retried", default="false")
    parser.add_argument("--skip-scan", default="false")
    parser.add_argument("--verify-retried", default="")
    parser.add_argument("--pr-note", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--website-pytest-status", default="")
    parser.add_argument("--website-pytest-log", default="")
    parser.add_argument("--website-pytest-exit", default="")
    parser.add_argument("--duplicate-warnings-file", default="")
    parser.add_argument("--soft-warnings-file", default="")
    parser.add_argument("--is-draft", default="false")
    parser.add_argument("--alerts-json", default="")
    parser.add_argument("--default-model", default=os.environ.get("INSIGHTS_OPENAI_MODEL") or os.environ.get("OPENAI_MODEL", ""))
    parser.add_argument("--summary-out", default="")

    args = parser.parse_args(argv)
    reasons = list(args.degrade_reason or [])
    if args.degrade_file:
        df = Path(args.degrade_file)
        if df.is_file():
            reasons.extend(line.strip() for line in df.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())

    dup_warnings: list[str] = []
    if args.duplicate_warnings_file:
        dwf = Path(args.duplicate_warnings_file)
        if dwf.is_file():
            dup_warnings.extend(
                line.strip() for line in dwf.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
            )

    soft_warnings: list[str] = []
    if args.soft_warnings_file:
        swf = Path(args.soft_warnings_file)
        if swf.is_file():
            soft_warnings.extend(
                line.strip() for line in swf.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
            )

    body, summary = build_pr_review_artifacts(
        week=args.week,
        report_date=args.date,
        reports_dir=Path(args.reports_dir),
        report_json_path=Path(args.report_json) if args.report_json else None,
        prev_report_json_path=Path(args.prev_report_json) if args.prev_report_json else None,
        is_backfill=bool(_parse_bool(args.is_backfill)),
        window_start=args.window_start,
        window_end=args.window_end,
        previous_week=args.previous_week,
        previous_week_source=args.previous_week_source,
        degrade_reasons=reasons,
        scan_retried=bool(_parse_bool(args.scan_retried)),
        skip_scan=bool(_parse_bool(args.skip_scan)),
        verify_retried=_parse_bool(args.verify_retried),
        pr_note=args.pr_note,
        default_model=args.default_model,
        config_path=Path(args.config) if args.config else None,
        website_pytest_status=args.website_pytest_status,
        website_pytest_log=Path(args.website_pytest_log) if args.website_pytest_log else None,
        website_pytest_exit=args.website_pytest_exit,
        duplicate_warnings=dup_warnings,
        soft_warnings=soft_warnings,
        is_draft=bool(_parse_bool(args.is_draft)),
        alerts_json_path=Path(args.alerts_json) if args.alerts_json else None,
    )

    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
