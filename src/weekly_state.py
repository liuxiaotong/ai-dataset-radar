"""Persist and restore live weekly scan state across GitHub Actions runs.

Only ``radar.db`` and the most recent ``reports/<YYYY-MM-DD>/intel_report_<YYYY-MM-DD>.json``
file(s) are staged and restored so ``change_tracker.find_previous_report`` and
``TrendAnalyzer`` can compare against the prior live issue.

``watermarks.json`` is intentionally never staged or restored: restoring it would
turn subsequent live scans into incremental scans and drift the scan window away
from the fixed/anchored window expected by the overlap gate.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

STATE_ARTIFACT_NAME = "weekly-insights-state"
DEFAULT_WORKFLOW_PATH = ".github/workflows/weekly-insights.yml"
DEFAULT_KEEP_REPORTS = 2
SQLITE_MAGIC = b"SQLite format 3\x00"
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_REPORT_JSON_RE = re.compile(r"^intel_report_(\d{4}-\d{2}-\d{2})\.json$")
_PROMPT_MD_RE = re.compile(r"^intel_report_(\d{4}-\d{2}-\d{2})_insights_prompt\.md$")
EXCLUDED_FILENAMES = frozenset({"watermarks.json"})
ALLOWED_CACHE_FILENAMES = (
    "epoch_benchmarks_last_ok.json",
    "swebench_last_ok.json",
    "every_eval_ever_last_ok.json",
    "eee_model_release_dates_last_ok.json",
    "arc_prize_last_ok.json",
    "livebench_v2_last_ok.json",
    "tau_bench_last_ok.json",
    "lmarena_last_ok.json",
    "terminal_bench_last_ok.json",
    "osworld_v2_last_ok.json",
    "kernelbench_last_ok.json",
    "cybergym_last_ok.json",
    "generational_anchors_last_ok.json",
    "ats_jobs_last_ok.json",
    "expert_marketplace_last_ok.json",
)


def _is_valid_sqlite(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
    except OSError:
        return False


def _is_valid_report_json(path: Path, expected_date: str) -> bool:
    if path.name != f"intel_report_{expected_date}.json":
        return False
    if not path.is_file() or path.is_symlink():
        return False
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _find_report_jsons(reports_dir: Path, *, max_count: int | None = None) -> list[tuple[str, Path]]:
    """Return ``(date_str, report_json_path)`` pairs sorted newest-first."""
    if not reports_dir.is_dir() or reports_dir.is_symlink():
        return []
    found: list[tuple[str, Path]] = []
    date_dirs = sorted(
        (
            entry
            for entry in reports_dir.iterdir()
            if entry.is_dir() and not entry.is_symlink() and _DATE_DIR_RE.fullmatch(entry.name)
        ),
        key=lambda p: p.name,
        reverse=True,
    )
    for date_dir in date_dirs:
        candidate = date_dir / f"intel_report_{date_dir.name}.json"
        if _is_valid_report_json(candidate, date_dir.name):
            found.append((date_dir.name, candidate))
            if max_count is not None and len(found) >= max_count:
                break
    return found


def stage_state(
    data_dir: Path,
    dest_dir: Path,
    *,
    keep_reports: int = DEFAULT_KEEP_REPORTS,
) -> dict[str, Any]:
    """Copy minimal live scan state from ``data_dir`` into ``dest_dir`` for artifact upload.

    Keeps ``radar.db`` (if valid SQLite) and up to ``keep_reports`` newest
    ``reports/<date>/intel_report_<date>.json`` files (keeping 2 preserves the
    previous week if the current day's live run is repeated). Never copies
    ``watermarks.json``.
    """
    data_dir = Path(data_dir)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    staged: list[str] = []
    skipped: list[str] = []

    db_src = data_dir / "radar.db"
    if db_src.exists():
        if _is_valid_sqlite(db_src):
            shutil.copy2(db_src, dest_dir / "radar.db")
            staged.append("radar.db")
        else:
            skipped.append("radar.db (invalid sqlite or symlink)")

    for date_str, report_src in _find_report_jsons(data_dir / "reports", max_count=max(1, keep_reports)):
        rel = Path("reports") / date_str / report_src.name
        report_dest = dest_dir / rel
        report_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_src, report_dest)
        staged.append(rel.as_posix())

    cache_src_dir = data_dir / "cache"
    if cache_src_dir.is_dir() and not cache_src_dir.is_symlink():
        for fname in ALLOWED_CACHE_FILENAMES:
            src_f = cache_src_dir / fname
            if src_f.is_file() and not src_f.is_symlink() and src_f.stat().st_size > 0:
                rel = Path("cache") / fname
                dst_f = dest_dir / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
                staged.append(rel.as_posix())

    return {"staged": staged, "skipped": skipped}


def _resolve_artifact_root(source_dir: Path) -> Path:
    """Handle both direct extraction and nested ``<artifact-name>/`` extraction."""
    if (source_dir / "radar.db").exists() or (source_dir / "reports").is_dir():
        return source_dir
    nested = source_dir / STATE_ARTIFACT_NAME
    if nested.is_dir() and not nested.is_symlink():
        return nested
    return source_dir


def restore_state(
    source_dir: Path,
    data_dir: Path,
    *,
    remove_existing_watermarks: bool = False,
) -> dict[str, Any]:
    """Restore allowlisted live scan state from an extracted artifact into ``data_dir``.

    Missing or empty ``source_dir`` is treated as a no-op so the first run continues
    cleanly. ``watermarks.json`` is never copied even if present in ``source_dir``.
    """
    source_dir = Path(source_dir)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    restored: list[str] = []
    skipped: list[str] = []

    if remove_existing_watermarks:
        for name in EXCLUDED_FILENAMES:
            existing = data_dir / name
            if existing.exists() or existing.is_symlink():
                existing.unlink()
                skipped.append(f"{name} (removed existing)")

    if not source_dir.is_dir():
        return {"restored": restored, "skipped": skipped}

    root = _resolve_artifact_root(source_dir)
    root_resolved = root.resolve()

    for name in sorted(EXCLUDED_FILENAMES):
        if (root / name).exists() or (root / name).is_symlink():
            skipped.append(f"{name} (excluded)")

    db_src = root / "radar.db"
    if db_src.exists() or db_src.is_symlink():
        if _is_valid_sqlite(db_src) and db_src.resolve().parent == root_resolved:
            shutil.copy2(db_src, data_dir / "radar.db")
            restored.append("radar.db")
        else:
            skipped.append("radar.db (invalid sqlite or unsafe path)")

    for date_str, report_src in _find_report_jsons(root / "reports"):
        try:
            report_src.resolve().relative_to(root_resolved)
        except ValueError:
            skipped.append(f"reports/{date_str}/{report_src.name} (unsafe path)")
            continue
        rel = Path("reports") / date_str / report_src.name
        report_dest = data_dir / rel
        report_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_src, report_dest)
        restored.append(rel.as_posix())

    cache_root = root / "cache"
    if cache_root.is_dir() and not cache_root.is_symlink():
        for fname in ALLOWED_CACHE_FILENAMES:
            src_f = cache_root / fname
            if not src_f.exists() and not src_f.is_symlink():
                continue
            if _is_safe_regular_file(src_f, root_resolved) and src_f.stat().st_size > 0:
                rel = Path("cache") / fname
                dst_f = data_dir / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
                restored.append(rel.as_posix())
            else:
                skipped.append(f"cache/{fname} (unsafe path)")

    return {"restored": restored, "skipped": skipped}


def _is_safe_regular_file(path: Path, root_resolved: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        path.resolve().relative_to(root_resolved)
    except (OSError, ValueError):
        return False
    return True


def _discover_resume_date_dirs(source_dir: Path) -> dict[str, Path]:
    """Map ``YYYY-MM-DD`` to extracted directory paths across upload-artifact v4 layouts.

    Handles:
      - ``<source>/data/reports/<date>/...`` or ``<source>/reports/<date>/...``
      - ``<source>/<date>/...`` (multi-date LCA stripped by upload-artifact)
      - ``<source>/intel_report_<date>.json`` (single-date LCA stripped)
      - an extra ``<source>/weekly-insights-<run_id>/...`` wrapper directory
    """
    candidates: dict[str, Path] = {}
    root = source_dir
    for _ in range(3):
        if (root / "data" / "reports").is_dir():
            root = root / "data" / "reports"
            continue
        if (root / "reports").is_dir():
            root = root / "reports"
            continue
        # Descend through a single wrapper directory like weekly-insights-12345/
        entries = [p for p in root.iterdir() if not p.is_symlink()]
        if len(entries) == 1 and entries[0].is_dir() and not _DATE_DIR_RE.fullmatch(entries[0].name):
            root = entries[0]
            continue
        break

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.is_symlink() and _DATE_DIR_RE.fullmatch(entry.name):
            candidates[entry.name] = entry

    if not candidates:
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.is_symlink():
                continue
            m = _REPORT_JSON_RE.match(entry.name) or _PROMPT_MD_RE.match(entry.name)
            if m:
                candidates.setdefault(m.group(1), root)

    return candidates


def _resume_allowed_files(date_str: str) -> tuple[str, ...]:
    return (
        f"intel_report_{date_str}.json",
        f"intel_report_{date_str}_insights_prompt.md",
        f"intel_report_{date_str}_changes.md",
        f"intel_report_{date_str}_anomalies.md",
        "halflife_snapshot.json",
        "scan_degrade_reasons.txt",
        "alerts.json",
        "window_gaps.md",
        "radar_scan.log",
        "radar_scan.retry.log",
    )


def restore_resume_evidence(
    source_dir: Path,
    data_dir: Path,
) -> dict[str, Any]:
    """Restore allowlisted evidence from a failed run artifact into ``data_dir/reports/``.

    Returns ``{"date": "<YYYY-MM-DD>", "restored": [...], "skipped": [...]}``.
    Picks the newest date directory containing both ``intel_report_<date>.json``
    and ``intel_report_<date>_insights_prompt.md`` as the resume target, while
    also restoring any older ``intel_report_<prev>.json`` so PR review counts
    can still compare against the previous issue. Never copies ``watermarks.json``.
    """
    source_dir = Path(source_dir)
    data_dir = Path(data_dir)
    if not source_dir.is_dir():
        raise ValueError(f"续跑证据目录不存在: {source_dir}")

    root_resolved = source_dir.resolve()
    date_dirs = _discover_resume_date_dirs(source_dir)
    if not date_dirs:
        raise ValueError(f"续跑证据中未找到任何日期报告目录或 intel_report_*.json: {source_dir}")

    target_date = ""
    target_src: Path | None = None
    for date_str in sorted(date_dirs.keys(), reverse=True):
        dpath = date_dirs[date_str]
        report_p = dpath / f"intel_report_{date_str}.json"
        prompt_p = dpath / f"intel_report_{date_str}_insights_prompt.md"
        if (
            _is_safe_regular_file(report_p, root_resolved)
            and report_p.stat().st_size > 0
            and _is_safe_regular_file(prompt_p, root_resolved)
            and prompt_p.stat().st_size > 0
        ):
            target_date = date_str
            target_src = dpath
            break

    if not target_date or target_src is None:
        raise ValueError(
            "续跑证据缺少必需文件（同时需要非空的 intel_report_<date>.json "
            "和 intel_report_<date>_insights_prompt.md），无法跳过扫描续跑"
        )

    restored: list[str] = []
    skipped: list[str] = []
    reports_root = data_dir / "reports"
    target_dest = reports_root / target_date
    target_dest.mkdir(parents=True, exist_ok=True)

    for fname in _resume_allowed_files(target_date):
        src = target_src / fname
        if not src.exists() and not src.is_symlink():
            continue
        if _is_safe_regular_file(src, root_resolved):
            shutil.copy2(src, target_dest / fname)
            restored.append(f"reports/{target_date}/{fname}")
        else:
            skipped.append(f"reports/{target_date}/{fname} (unsafe path)")

    # Restore an existing non-empty draft only if the prior run had no pending
    # verify failure feedback (e.g. failed later during translation/publish).
    insights_src = target_src / f"intel_report_{target_date}_insights.md"
    verify_fb_src = target_src / "verify_feedback.txt"
    if insights_src.exists() or insights_src.is_symlink():
        has_verify_failure = _is_safe_regular_file(verify_fb_src, root_resolved) and verify_fb_src.stat().st_size > 0
        if (
            not has_verify_failure
            and _is_safe_regular_file(insights_src, root_resolved)
            and insights_src.stat().st_size > 0
        ):
            shutil.copy2(insights_src, target_dest / insights_src.name)
            restored.append(f"reports/{target_date}/{insights_src.name}")
        else:
            skipped.append(f"reports/{target_date}/{insights_src.name} (skipped unverified/empty draft)")

    recipe_src = target_src / "recipe" / "aggregate_summary.json"
    if recipe_src.exists() or recipe_src.is_symlink():
        if _is_safe_regular_file(recipe_src, root_resolved):
            recipe_dest = target_dest / "recipe"
            recipe_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(recipe_src, recipe_dest / "aggregate_summary.json")
            restored.append(f"reports/{target_date}/recipe/aggregate_summary.json")
        else:
            skipped.append(f"reports/{target_date}/recipe/aggregate_summary.json (unsafe path)")

    # Also restore older prior report JSON(s) if present in the evidence artifact.
    for date_str in sorted(date_dirs.keys(), reverse=True):
        if date_str >= target_date:
            continue
        prev_src = date_dirs[date_str] / f"intel_report_{date_str}.json"
        if _is_safe_regular_file(prev_src, root_resolved) and prev_src.stat().st_size > 0:
            prev_dest = reports_root / date_str
            prev_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prev_src, prev_dest / prev_src.name)
            restored.append(f"reports/{date_str}/{prev_src.name}")

    # Restore radar.db if the evidence artifact captured it alongside reports/
    db_candidates = [
        source_dir / "radar.db",
        source_dir / "data" / "radar.db",
    ]
    for entry in source_dir.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            db_candidates.append(entry / "radar.db")
            db_candidates.append(entry / "data" / "radar.db")
    for db_src in db_candidates:
        if db_src.exists() or db_src.is_symlink():
            if _is_valid_sqlite(db_src) and _is_safe_regular_file(db_src, root_resolved):
                data_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(db_src, data_dir / "radar.db")
                restored.append("radar.db")
                break
            skipped.append("radar.db (invalid sqlite or unsafe path)")
            break

    is_backfill = False
    try:
        loaded_target = json.loads((target_dest / f"intel_report_{target_date}.json").read_text(encoding="utf-8"))
        if isinstance(loaded_target, Mapping):
            period = loaded_target.get("period")
            if isinstance(period, Mapping):
                is_backfill = bool(period.get("backfill"))
    except (OSError, json.JSONDecodeError):
        is_backfill = False

    return {"date": target_date, "is_backfill": is_backfill, "restored": restored, "skipped": skipped}


def select_latest_state_run_id(
    artifacts: Sequence[Mapping[str, Any]],
    *,
    fetch_run: Callable[[int], Mapping[str, Any] | None],
    artifact_name: str = STATE_ARTIFACT_NAME,
    branch: str = "main",
    workflow_path: str = DEFAULT_WORKFLOW_PATH,
    exclude_run_id: int | None = None,
) -> int | None:
    """Pick the newest non-expired state artifact produced by a successful workflow run."""
    candidates = [
        art
        for art in artifacts or []
        if isinstance(art, Mapping)
        and art.get("name") == artifact_name
        and not art.get("expired", False)
    ]
    candidates.sort(
        key=lambda art: (str(art.get("created_at") or ""), int(art.get("id") or 0)),
        reverse=True,
    )

    run_cache: dict[int, Mapping[str, Any] | None] = {}
    for art in candidates:
        wf_run = art.get("workflow_run")
        if not isinstance(wf_run, Mapping):
            continue
        raw_run_id = wf_run.get("id")
        try:
            run_id = int(raw_run_id)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if exclude_run_id is not None and run_id == exclude_run_id:
            continue
        art_branch = wf_run.get("head_branch")
        if branch and art_branch and str(art_branch) != branch:
            continue

        if run_id not in run_cache:
            run_cache[run_id] = fetch_run(run_id)
        run = run_cache[run_id]
        if not isinstance(run, Mapping):
            continue
        if str(run.get("status") or "").lower() != "completed":
            continue
        if str(run.get("conclusion") or "").lower() != "success":
            continue
        if branch and str(run.get("head_branch") or "") != branch:
            continue
        if workflow_path and str(run.get("path") or "") != workflow_path:
            continue
        return run_id

    return None


def _gh_api_json(endpoint: str) -> Any:
    proc = subprocess.run(
        ["gh", "api", endpoint],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def find_latest_state_run_id(
    repo: str,
    *,
    artifact_name: str = STATE_ARTIFACT_NAME,
    branch: str = "main",
    workflow_path: str = DEFAULT_WORKFLOW_PATH,
    exclude_run_id: int | None = None,
    api_get: Callable[[str], Any] = _gh_api_json,
) -> int | None:
    """Query GitHub Actions API for the latest successful live run carrying the state artifact."""
    payload = api_get(f"repos/{repo}/actions/artifacts?name={artifact_name}&per_page=100")
    artifacts = payload.get("artifacts") if isinstance(payload, Mapping) else []

    def _fetch_run(run_id: int) -> Mapping[str, Any] | None:
        try:
            run = api_get(f"repos/{repo}/actions/runs/{run_id}")
        except (subprocess.CalledProcessError, OSError, json.JSONDecodeError):
            return None
        return run if isinstance(run, Mapping) else None

    return select_latest_state_run_id(
        artifacts if isinstance(artifacts, Sequence) else [],
        fetch_run=_fetch_run,
        artifact_name=artifact_name,
        branch=branch,
        workflow_path=workflow_path,
        exclude_run_id=exclude_run_id,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_find = sub.add_parser("find-run", help="Print the latest successful live run_id with a state artifact")
    p_find.add_argument("--repo", required=True)
    p_find.add_argument("--artifact-name", default=STATE_ARTIFACT_NAME)
    p_find.add_argument("--branch", default="main")
    p_find.add_argument("--workflow-path", default=DEFAULT_WORKFLOW_PATH)
    p_find.add_argument("--exclude-run-id", type=int, default=None)

    p_stage = sub.add_parser("stage", help="Stage live state files into a directory for upload")
    p_stage.add_argument("--data-dir", required=True)
    p_stage.add_argument("--dest", required=True)
    p_stage.add_argument("--keep-reports", type=int, default=DEFAULT_KEEP_REPORTS)

    p_restore = sub.add_parser("restore", help="Restore allowlisted state files into data/")
    p_restore.add_argument("--source", required=True)
    p_restore.add_argument("--data-dir", required=True)
    p_restore.add_argument("--remove-existing-watermarks", action="store_true")

    p_resume = sub.add_parser("restore-resume", help="Restore failed-run evidence artifact and print report date")
    p_resume.add_argument("--source", required=True)
    p_resume.add_argument("--data-dir", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "find-run":
        run_id = find_latest_state_run_id(
            args.repo,
            artifact_name=args.artifact_name,
            branch=args.branch,
            workflow_path=args.workflow_path,
            exclude_run_id=args.exclude_run_id,
        )
        if run_id is not None:
            print(run_id)
        return 0

    if args.cmd == "stage":
        result = stage_state(Path(args.data_dir), Path(args.dest), keep_reports=args.keep_reports)
        print(f"Staged live state: {', '.join(result['staged']) or 'none'}")
        if result["skipped"]:
            print(f"Skipped: {', '.join(result['skipped'])}", file=sys.stderr)
        return 0

    if args.cmd == "restore-resume":
        try:
            result = restore_resume_evidence(Path(args.source), Path(args.data_dir))
        except ValueError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 2
        print(
            f"Restored resume evidence ({result['date']}): {', '.join(result['restored']) or 'none'}",
            file=sys.stderr,
        )
        if result["skipped"]:
            print(f"Skipped: {', '.join(result['skipped'])}", file=sys.stderr)
        print(result["date"])
        return 0

    result = restore_state(
        Path(args.source),
        Path(args.data_dir),
        remove_existing_watermarks=args.remove_existing_watermarks,
    )
    print(f"Restored live state: {', '.join(result['restored']) or 'none'}")
    if result["skipped"]:
        print(f"Skipped: {', '.join(result['skipped'])}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
