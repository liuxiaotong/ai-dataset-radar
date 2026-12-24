"""Tests for enriched weekly insights PR body generation and shell contracts."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import publish_pr_policy
from publish_pr_body import build_pr_review_artifacts

ROOT = Path(__file__).resolve().parent.parent


def _write_sample_report(reports_dir: Path, report_date: str, *, period: dict, warnings=None) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "period": period,
        "summary": {
            "total_datasets": 109,
            "total_papers": 27,
            "total_blog_posts": 303,
            "total_github_orgs": 40,
            "total_github_repos": 197,
            "total_github_repos_high_relevance": 12,
            "total_x_tweets": 0,
            "hn_count": 14,
            "reddit_count": 0,
            "modelscope_count": 5,
            "kaggle_count": 0,
            "semantic_scholar_count": 8,
            "gh_trending_count": 0,
            "producthunt_count": 2,
        },
    }
    if warnings is not None:
        payload["data_quality_warnings"] = warnings
    path = reports_dir / f"intel_report_{report_date}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_live_pr_body_includes_review_info_and_preserves_date_parsing(tmp_path: Path) -> None:
    reports_dir = tmp_path / "2026-12-19"
    _write_sample_report(
        reports_dir,
        "2026-12-19",
        period={"days": 7, "start": "2026-12-12T00:00:00", "end": "2026-12-19T00:00:00"},
        warnings=[],
    )
    (reports_dir / "insights_analysis.log").write_text(
        "  → API: Codex route (https://sentinel.knowlyr.com/v1)\n"
        "  → Model: gpt-6.1-sol\n"
        "  ✓ 洞察分析完成（Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol）→ out.md\n",
        encoding="utf-8",
    )
    (reports_dir / "translate_en.log").write_text(
        "API: Codex route (https://sentinel.knowlyr.com/v1)\n",
        encoding="utf-8",
    )
    (reports_dir / "intel_report_2026-12-19_changes.md").write_text(
        "# Daily Changes: 2026-12-19\n\n"
        "> Compared against: 2026-12-12\n\n"
        "## New Datasets (4)\n\n"
        "## Download Movers (Top 2)\n\n"
        "| Dataset | Previous | Current | Change | Growth |\n"
        "|---------|----------|---------|--------|--------|\n"
        "| nvidia/sample | 100 | 350 | +250 | +250.0% |\n",
        encoding="utf-8",
    )

    body, summary = build_pr_review_artifacts(
        week="W42",
        report_date="2026-12-19",
        reports_dir=reports_dir,
        is_backfill=False,
        previous_week="W41",
        verify_retried=False,
    )

    assert "Backfilled retroactively" not in body
    assert "## Incomplete sources" not in body
    assert "正常（无自动降级）" in body
    assert "| Datasets (HF/汇总) | 109 |" in body
    assert "| Papers (arXiv + HF) | 27 |" in body
    assert "| Hacker News | 14 |" in body
    assert "**数据质量警告**：无" in body
    assert "首次通过（未重试）" in body
    assert "Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol" in body
    assert "LLM 翻译通道" in body
    assert "对比上期 2026-12-12" in body
    assert "Download Movers 2 条" in body
    assert "nvidia/sample (+250, +250.0%)" in body
    assert "超过 7 天" not in body
    assert summary["needs_attention"] is False

    # Ensure publish_pr_policy can still extract the report date from the PR body.
    parsed = publish_pr_policy.extract_pr_date({"body": body})
    assert parsed is not None and parsed.isoformat() == "2026-12-19"


def test_extended_live_pr_body_flags_over_7d_degradation_retries_and_redacts_secrets(tmp_path: Path) -> None:
    reports_dir = tmp_path / "2026-12-22"
    _write_sample_report(
        reports_dir,
        "2026-12-22",
        period={"days": 10, "start": "2026-12-12T00:00:00", "end": "2026-12-22T00:00:00"},
        warnings=None,  # test fallback to anomalies markdown
    )
    (reports_dir / "intel_report_2026-12-22_anomalies.md").write_text(
        "# 异常\n\n## 1. 数据质量告警\n\n- :warning: X/Twitter: 0 active accounts\n\n## 2. 覆盖\n- ignored\n",
        encoding="utf-8",
    )
    (reports_dir / "radar_scan.retry.log").write_text(
        "WARNING ✗ github: HTTP 403 Bearer supersecretvalue12345 kly-proxy-LEAK999\n",
        encoding="utf-8",
    )
    (reports_dir / "verify_initial_feedback.txt").write_text(
        "1. [OLDER_30D_UNQUALIFIED_DOWNLOAD] `nvidia/old` 请改写\n"
        "2. [UNVERIFIED_IDENTIFIER] `fake/x`\n",
        encoding="utf-8",
    )
    (reports_dir / "insights_analysis.retry.log").write_text(
        "  ✓ 洞察分析完成（Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol）→ out.md\n",
        encoding="utf-8",
    )

    body, summary = build_pr_review_artifacts(
        week="W42",
        report_date="2026-12-22",
        reports_dir=reports_dir,
        is_backfill=False,
        window_start="2026-12-12",
        window_end="2026-12-22",
        previous_week="W41",
        degrade_reasons=["--no-gh-trending ← GitHub Trending 源不可用（HTTP 404）"],
        scan_retried=True,
        verify_retried=True,
        pr_note="Existing open PR #200",
    )

    assert "Backfilled retroactively" not in body
    assert "窗口超过 7 天提示" in body
    assert "10 天" in body
    assert "部分降级/异常" in body
    assert "--no-gh-trending" in body
    assert "X/Twitter: 0 active accounts" in body
    assert "重试 1 次后通过" in body
    assert "OLDER_30D_UNQUALIFIED_DOWNLOAD" in body
    assert "UNVERIFIED_IDENTIFIER" in body
    assert "supersecretvalue12345" not in body
    assert "kly-proxy-LEAK999" not in body
    assert "***" in body
    assert "## Related Open PR" in body
    assert summary["needs_attention"] is True
    assert summary["window"]["extended"] is True
    assert summary["window"]["backfill"] is False


def test_backfill_pr_body_keeps_retroactive_marker_and_incomplete_sources(tmp_path: Path) -> None:
    reports_dir = tmp_path / "2026-10-17"
    _write_sample_report(
        reports_dir,
        "2026-10-17",
        period={"days": 7, "start": "2026-10-10T00:00:00", "end": "2026-10-17T00:00:00", "backfill": True},
        warnings=[],
    )
    (reports_dir / "window_gaps.md").write_text("Backfilled gap details.", encoding="utf-8")

    body, summary = build_pr_review_artifacts(
        week="W33",
        report_date="2026-10-17",
        reports_dir=reports_dir,
        is_backfill=True,
        window_start="2026-10-10",
        window_end="2026-10-17",
        verify_retried=False,
    )

    assert "Backfilled retroactively" in body
    assert "## Incomplete sources" in body
    assert "Backfilled gap details." in body
    assert "--window-start=2026-10-10 --window-end=2026-10-17" in body
    assert summary["window"]["backfill"] is True


def test_run_weekly_sh_syntax_and_no_auto_merge_feishu_hook() -> None:
    proc = subprocess.run(
        ["bash", "-n", str(ROOT / "run_weekly.sh")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    script = (ROOT / "run_weekly.sh").read_text(encoding="utf-8")
    assert "weekly_window.py" in script
    assert "resolve-live" in script
    assert "--live-window" in script
    assert "publish_pr_body.py" in script
    assert "notify_feishu_card.sh" in script
    assert "opened \\" in script
    # Same-day notify only triggers when AUTO_MERGE != true; merge gate stays untouched.
    assert 'if [ "$AUTO_MERGE" != true ]; then' in script


def _make_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _setup_stubbed_weekly_env(tmp_path: Path, *, prev_date_start: str, prev_date_end: str) -> dict[str, Path]:
    radar_dir = tmp_path / "radar"
    (radar_dir / "src").mkdir(parents=True)
    (radar_dir / "scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "run_weekly.sh", radar_dir / "run_weekly.sh")
    for name in (
        "weekly_window.py",
        "publish_pr_policy.py",
        "publish_pr_body.py",
        "insight_titles.py",
        "insights_pr_watch.py",
    ):
        shutil.copy2(ROOT / "src" / name, radar_dir / "src" / name)
    shutil.copy2(ROOT / "scripts" / "insights_pr_watch_cli.py", radar_dir / "scripts" / "insights_pr_watch_cli.py")
    (radar_dir / "config.yaml").write_text("x_tracker:\n  enabled: false\n", encoding="utf-8")

    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()

    # Stub notify_feishu_card.sh so no real Feishu call is ever attempted.
    _make_executable(
        radar_dir / "scripts" / "notify_feishu_card.sh",
        f"""#!/bin/bash
set -euo pipefail
cat > "{capture_dir}/feishu_card.json"
echo "stub feishu card captured"
""",
    )

    # Stub main_intel.py: record CLI args and write minimal report JSON + prompt.
    (radar_dir / "src" / "main_intel.py").write_text(
        f"""import json, sys
from pathlib import Path

args = sys.argv[1:]
Path({str(capture_dir / 'scan_args.json')!r}).write_text(json.dumps(args), encoding='utf-8')
ws = args[args.index('--window-start') + 1] if '--window-start' in args else '2026-10-10'
we = args[args.index('--window-end') + 1] if '--window-end' in args else '2026-10-17'
is_live = '--live-window' in args
from datetime import date
days = (date.fromisoformat(we) - date.fromisoformat(ws)).days
period = {{'days': days, 'start': f'{{ws}}T00:00:00', 'end': f'{{we}}T00:00:00'}}
if not is_live:
    period['backfill'] = True
out_dir = Path('data/reports') / we
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f'intel_report_{{we}}.json').write_text(
    json.dumps({{
        'period': period,
        'data_quality_warnings': ['X/Twitter: 0 active accounts'],
        'summary': {{'total_datasets': 42, 'total_papers': 9, 'total_blog_posts': 15, 'total_github_orgs': 5, 'total_github_repos': 11, 'total_github_repos_high_relevance': 2}},
    }}),
    encoding='utf-8',
)
(out_dir / f'intel_report_{{we}}_insights_prompt.md').write_text('# prompt\\n', encoding='utf-8')
if not is_live:
    (out_dir / 'window_gaps.md').write_text('Stub backfill gaps.\\n', encoding='utf-8')
""",
        encoding="utf-8",
    )

    # Stub analyze_insights.py and verify_insights.py (fail first verify, pass second).
    (radar_dir / "analyze_insights.py").write_text(
        f"""import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--date', default=None)
p.add_argument('--radar-dir', default=None)
p.add_argument('--website-dir', default=None)
p.add_argument('--feedback-file', default=None)
p.add_argument('--probe', action='store_true')
p.add_argument('--probe-timeout', type=float, default=5.0)
a = p.parse_args()
if a.probe:
    Path({str(capture_dir / 'probe_called.txt')!r}).write_text('ok', encoding='utf-8')
    print('  ✓ Sentinel Codex 轻探针通过（stub）')
    raise SystemExit(0)
Path({str(capture_dir / 'analyze_args.json')!r}).write_text(json.dumps(vars(a)), encoding='utf-8')
out = Path(a.radar_dir) / 'data/reports' / a.date / f'intel_report_{{a.date}}_insights.md'
out.write_text('### 1. 关键发现\\n\\n#### 1.1 测试发现 [P0]\\n\\n- **详情**：测试。\\n', encoding='utf-8')
print('  ✓ 洞察分析完成（Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol）→ out')
""",
        encoding="utf-8",
    )
    (radar_dir / "verify_insights.py").write_text(
        """import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--date', required=True)
p.add_argument('--radar-dir', required=True)
p.add_argument('--website-dir', default=None)
p.add_argument('--feedback-out', required=True)
p.add_argument('--warnings-out', default=None)
p.add_argument('--allow-soft-warnings', action='store_true')
p.add_argument('--soft-warnings-out', default=None)
a = p.parse_args()
marker = Path(a.radar_dir) / 'data/reports' / a.date / '.verify_once'
fb = Path(a.feedback_out)
if not marker.exists():
    marker.write_text('1', encoding='utf-8')
    fb.write_text('1. [OLDER_30D_UNQUALIFIED_DOWNLOAD] `nvidia/old` 请改写\\n', encoding='utf-8')
    raise SystemExit(1)
if fb.exists():
    fb.unlink()
dup_seed = Path(a.radar_dir) / '.seed_dup_warning'
if a.warnings_out and dup_seed.exists():
    Path(a.warnings_out).write_text(dup_seed.read_text(encoding='utf-8'), encoding='utf-8')
soft_seed = Path(a.radar_dir) / '.seed_soft_warning'
if a.allow_soft_warnings and a.soft_warnings_out and soft_seed.exists():
    Path(a.soft_warnings_out).write_text(soft_seed.read_text(encoding='utf-8'), encoding='utf-8')
    raise SystemExit(3)
raise SystemExit(0)
""",
        encoding="utf-8",
    )

    # Stub bare website remote + clone with scripts that touch all required publish files.
    remote_dir = tmp_path / "website-remote.git"
    website_dir = tmp_path / "website"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(remote_dir)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote_dir), str(website_dir)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(website_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(website_dir), "config", "user.email", "test@example.com"], check=True)

    (website_dir / "insights").mkdir(parents=True)
    (website_dir / "insights" / ".issues.json").write_text(
        json.dumps([{"week": "W41", "date_start": prev_date_start, "date_end": prev_date_end}]),
        encoding="utf-8",
    )
    (website_dir / "insights" / ".halflife_snapshot.json").write_text(
        json.dumps({"schema_version": "3.0", "snapshot_date": "2026-12-20", "sentinel": "keep-me"}),
        encoding="utf-8",
    )
    (website_dir / "scripts").mkdir()
    (website_dir / "scripts" / "generate_brief.py").write_text(
        """import argparse, json
from pathlib import Path
def generate_og_image(ctx, lang='en'):
    f = Path(f"assets/imgs/og/{ctx['year']}-{ctx['week']}-{lang}.png")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b'png')
    return str(f)
def generate_qr_image(ctx, lang='en'):
    f = Path(f"assets/imgs/qr/{ctx['year']}-{ctx['week']}-{lang}.png")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b'png')
    return str(f)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--date', required=True)
    p.add_argument('--week', required=True)
    p.add_argument('--title', required=True)
    p.add_argument('--radar-data', required=True)
    a = p.parse_args()
    y = a.date[:4]
    ctx_p = Path(f'insights/.contexts/{y}-{a.week}.json')
    ctx_p.parent.mkdir(parents=True, exist_ok=True)
    ctx_p.write_text(json.dumps({'year': y, 'week': a.week, 'title': a.title, 'date_end': a.date}), encoding='utf-8')
    issues_p = Path('insights/.issues.json')
    issues = json.loads(issues_p.read_text(encoding='utf-8'))
    issues.insert(0, {'week': a.week, 'date_start': '2026-12-06', 'date_end': a.date})
    issues_p.write_text(json.dumps(issues), encoding='utf-8')
    for rel in (f'assets/imgs/og/{y}-{a.week}.png', f'assets/imgs/qr/{y}-{a.week}.png'):
        f = Path(rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b'png')
""",
        encoding="utf-8",
    )
    (website_dir / "scripts" / "translate.py").write_text(
        """import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--file', required=True)
a = p.parse_args()
print('API: Codex route (https://sentinel.knowlyr.com/v1)')
if a.file == '.issues.json':
    out = Path('data/i18n/en/issues.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('[]', encoding='utf-8')
else:
    out = Path('data/i18n/en/contexts') / a.file
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'title': 'Test EN'}), encoding='utf-8')
h = Path('data/i18n/en/.hashes.json')
h.parent.mkdir(parents=True, exist_ok=True)
h.write_text('{}', encoding='utf-8')
""",
        encoding="utf-8",
    )
    (website_dir / "scripts" / "build.py").write_text(
        f"""import json, sys
from pathlib import Path
log_p = Path({str(capture_dir / 'build_calls.jsonl')!r})
with log_p.open('a', encoding='utf-8') as fh:
    fh.write(json.dumps(sys.argv[1:]) + '\\n')
if 'llms' in sys.argv:
    for rel in ('llms.txt', '.well-known/llms.txt', 'llms-full.txt', 'llms-manifest.json'):
        f = Path(rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('ok', encoding='utf-8')
""",
        encoding="utf-8",
    )
    (website_dir / "tests").mkdir()
    (website_dir / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(website_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(website_dir), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(website_dir), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Stub bin: curl (no network), gh (record pr create, reject merge), python wrapper.
    bin_dir = tmp_path / "bin"
    _make_executable(
        bin_dir / "curl",
        """#!/bin/bash
printf '200'
""",
    )
    _make_executable(
        bin_dir / "gh",
        f"""#!/bin/bash
set -euo pipefail
if [[ "$1 $2" == "pr list" ]]; then
  echo '[]'
  exit 0
fi
if [[ "$1 $2" == "pr create" ]]; then
  shift 2
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --body) printf '%s' "$2" > "{capture_dir}/pr_body.md"; shift 2 ;;
      --title) printf '%s' "$2" > "{capture_dir}/pr_title.txt"; shift 2 ;;
      --head) printf '%s' "$2" > "{capture_dir}/pr_head.txt"; shift 2 ;;
      *) shift 2 ;;
    esac
  done
  git log -1 --pretty=%B > "{capture_dir}/commit_msg.txt"
  git diff-tree --no-commit-id --name-only -r HEAD > "{capture_dir}/committed_files.txt"
  echo "https://github.com/liuxiaotong/knowlyr-website/pull/999"
  exit 0
fi
echo "UNEXPECTED gh call: $*" >&2
exit 99
""",
    )
    venv_dir = tmp_path / "venv"
    venv_dir.mkdir()
    (venv_dir / "python").symlink_to(sys.executable)

    return {
        "radar_dir": radar_dir,
        "website_dir": website_dir,
        "capture_dir": capture_dir,
        "bin_dir": bin_dir,
        "venv_dir": venv_dir,
    }


def test_run_weekly_sh_end_to_end_live_anchored_and_backfill_stubbed(tmp_path: Path) -> None:
    today = date.today()
    prev_start = (today - timedelta(days=16)).isoformat()
    prev_end = (today - timedelta(days=9)).isoformat()
    env_paths = _setup_stubbed_weekly_env(tmp_path / "live", prev_date_start=prev_start, prev_date_end=prev_end)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{env_paths['bin_dir']}:{env.get('PATH', '')}",
            "RADAR_DIR": str(env_paths["radar_dir"]),
            "WEBSITE_DIR": str(env_paths["website_dir"]),
            "VENV": str(env_paths["venv_dir"]),
            "PYTHON_BRIEF": sys.executable,
            "GH_TOKEN": "stub-token",
            "GITHUB_TOKEN": "stub-token",
        }
    )

    proc = subprocess.run(
        ["bash", str(env_paths["radar_dir"] / "run_weekly.sh"), "--no-auto-merge"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    cap = env_paths["capture_dir"]
    scan_args = json.loads((cap / "scan_args.json").read_text(encoding="utf-8"))
    assert "--window-start" in scan_args and scan_args[scan_args.index("--window-start") + 1] == prev_end
    assert "--window-end" in scan_args and scan_args[scan_args.index("--window-end") + 1] == today.isoformat()
    assert "--live-window" in scan_args

    commit_msg = (cap / "commit_msg.txt").read_text(encoding="utf-8")
    assert "Backfilled retroactively" not in commit_msg

    pr_body = (cap / "pr_body.md").read_text(encoding="utf-8")
    assert "Backfilled retroactively" not in pr_body
    assert "窗口超过 7 天提示" in pr_body
    assert "9 天" in pr_body
    assert "重试 1 次后通过" in pr_body
    assert "OLDER_30D_UNQUALIFIED_DOWNLOAD" in pr_body
    assert "X/Twitter: 0 active accounts" in pr_body
    assert "Codex route (https://sentinel.knowlyr.com/v1) / gpt-6.1-sol" in pr_body

    feishu_card = json.loads((cap / "feishu_card.json").read_text(encoding="utf-8"))
    assert "W42" in feishu_card["header"]["title"]["content"]
    assert feishu_card["header"]["template"] == "orange"
    assert feishu_card["elements"][1]["actions"][0]["url"].endswith("/pull/999")

    # Explicit window flags retain backfill semantics (no --live-window, Backfilled retroactively present).
    bf_paths = _setup_stubbed_weekly_env(tmp_path / "bf", prev_date_start=prev_start, prev_date_end=prev_end)
    bf_env = env.copy()
    bf_env.update(
        {
            "PATH": f"{bf_paths['bin_dir']}:{os.environ.get('PATH', '')}",
            "RADAR_DIR": str(bf_paths["radar_dir"]),
            "WEBSITE_DIR": str(bf_paths["website_dir"]),
            "VENV": str(bf_paths["venv_dir"]),
        }
    )
    bf_proc = subprocess.run(
        [
            "bash",
            str(bf_paths["radar_dir"] / "run_weekly.sh"),
            "--window-start=2026-10-10",
            "--window-end=2026-10-17",
            "--no-auto-merge",
        ],
        env=bf_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bf_proc.returncode == 0, bf_proc.stdout + "\n" + bf_proc.stderr
    bf_cap = bf_paths["capture_dir"]
    bf_scan_args = json.loads((bf_cap / "scan_args.json").read_text(encoding="utf-8"))
    assert "--live-window" not in bf_scan_args
    assert "Backfilled retroactively" in (bf_cap / "commit_msg.txt").read_text(encoding="utf-8")
    assert "Backfilled retroactively" in (bf_cap / "pr_body.md").read_text(encoding="utf-8")


def test_known_degraded_sources_prev_counts_drops_alerts_pytest_and_duplicates(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "publish_review:\n"
        "  known_degraded_sources:\n"
        "    - gh_trending\n"
        "    - semantic_scholar\n"
        "    - x\n"
        "    - reddit\n",
        encoding="utf-8",
    )

    # First run (no previous report): only known degraded sources -> NOT needs_attention.
    r1 = tmp_path / "run1" / "2026-12-19"
    _write_sample_report(
        r1,
        "2026-12-19",
        period={"days": 7, "start": "2026-12-12", "end": "2026-12-19"},
        warnings=[
            "X/Twitter: 0 active accounts (check RSSHub/API connectivity)",
            "Reddit: 0 relevant posts (check subreddit config or Reddit API)",
        ],
    )
    (r1 / "alerts.json").write_text(
        json.dumps(
            [
                {"rule": "zero_data_reddit", "severity": "critical", "title": "Reddit: 0 posts"},
                {"rule": "change_dataset_removed", "severity": "warning", "title": "Dataset removed: org/old"},
            ]
        ),
        encoding="utf-8",
    )
    pytest_ok_log = r1 / "website_pytest.log"
    pytest_ok_log.write_text("....\n4 passed in 0.25s\n", encoding="utf-8")

    body1, sum1 = build_pr_review_artifacts(
        week="W42",
        report_date="2026-12-19",
        reports_dir=r1,
        degrade_reasons=[
            "--no-gh-trending ← HTTP 404",
            "--no-semantic-scholar ← HTTP 429",
            "--no-x ← RSSHub 不可用",
        ],
        verify_retried=False,
        config_path=cfg_path,
        website_pytest_status="passed",
        website_pytest_log=pytest_ok_log,
        website_pytest_exit=0,
        duplicate_warnings=["[DUPLICATE_RECENT_IDENTIFIER] 标识 `allenai/x` 已在 W41 报道过"],
    )
    assert sum1["needs_attention"] is False
    assert sum1["prev_counts"] is None
    assert sum1["source_drops"] == []
    assert "已知长期降级" in body1
    assert "**数据质量警告**：无" in body1
    assert "Dataset removed: org/old" in body1
    assert "官网 CI 预检**：通过（4 passed in 0.25s）" in body1
    assert "近 3 期重复标识提醒**：1 项（不阻断发刊）" in body1
    assert "| 来源 | 条数 |" in body1

    # Second run WITH previous report:
    # - github_repos drops 100 -> 50 (exactly 50%, NOT over half) -> no drop
    # - semantic_scholar drops 8 -> 0 (known degraded) -> no drop
    # - kaggle 0 -> 0 -> no drop
    # - papers drops 20 -> 9 (55% > 50%) -> drop!
    # - hn drops 14 -> 0 (non-zero to zero) -> drop!
    base2 = tmp_path / "run2"
    prev_dir = base2 / "2026-12-12"
    curr_dir = base2 / "2026-12-19"
    prev_dir.mkdir(parents=True)
    curr_dir.mkdir(parents=True)
    (prev_dir / "intel_report_2026-12-12.json").write_text(
        json.dumps(
            {
                "period": {"days": 7, "start": "2026-12-05", "end": "2026-12-12"},
                "summary": {
                    "total_datasets": 100,
                    "total_papers": 20,
                    "total_blog_posts": 50,
                    "total_github_repos": 100,
                    "hn_count": 14,
                    "kaggle_count": 0,
                    "semantic_scholar_count": 8,
                },
            }
        ),
        encoding="utf-8",
    )
    (curr_dir / "intel_report_2026-12-19.json").write_text(
        json.dumps(
            {
                "period": {"days": 7, "start": "2026-12-12", "end": "2026-12-19"},
                "summary": {
                    "total_datasets": 100,
                    "total_papers": 9,
                    "total_blog_posts": 50,
                    "total_github_repos": 50,
                    "hn_count": 0,
                    "kaggle_count": 0,
                    "semantic_scholar_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    pytest_fail_log = curr_dir / "website_pytest.log"
    pytest_fail_log.write_text(
        "FF\nFAILED tests/test_site_quality.py::TestDataIntegrity::test_llms - assert False\n"
        "1 failed, 10 passed in 1.10s\n",
        encoding="utf-8",
    )
    body2, sum2 = build_pr_review_artifacts(
        week="W42",
        report_date="2026-12-19",
        reports_dir=curr_dir,
        verify_retried=False,
        config_path=cfg_path,
        website_pytest_status="failed",
        website_pytest_log=pytest_fail_log,
        website_pytest_exit=1,
    )
    assert sum2["needs_attention"] is True
    drop_sources = {d["source"]: d["kind"] for d in sum2["source_drops"]}
    assert drop_sources == {"papers": "dropped_over_half", "hn": "dropped_to_zero"}
    assert "上期（2026-12-12）" in body2
    assert "官网 CI 预检失败" in body2
    assert "tests/test_site_quality.py::TestDataIntegrity::test_llms" in body2

    # Exactly 50% drop with passing pytest stays green (needs_attention=False).
    curr_data = json.loads((curr_dir / "intel_report_2026-12-19.json").read_text(encoding="utf-8"))
    curr_data["summary"]["total_papers"] = 10
    curr_data["summary"]["hn_count"] = 7
    (curr_dir / "intel_report_2026-12-19.json").write_text(json.dumps(curr_data), encoding="utf-8")
    _, sum3 = build_pr_review_artifacts(
        week="W42",
        report_date="2026-12-19",
        reports_dir=curr_dir,
        verify_retried=False,
        config_path=cfg_path,
    )
    assert sum3["source_drops"] == []
    assert sum3["needs_attention"] is False


def test_run_weekly_sh_open_pr_anchor_pytest_failure_and_resume(tmp_path: Path) -> None:
    today = date.today()
    w41_start = (today - timedelta(days=21)).isoformat()
    w41_end = (today - timedelta(days=14)).isoformat()
    w42_end = (today - timedelta(days=7)).isoformat()

    # 1. Open PR W42 anchors W43 to [w42_end, today); failing website pytest still opens PR.
    env_paths = _setup_stubbed_weekly_env(tmp_path / "openpr", prev_date_start=w41_start, prev_date_end=w41_end)
    w_dir = env_paths["website_dir"]
    (w_dir / "tests" / "test_smoke.py").write_text("def test_boom():\n    assert 1 == 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(w_dir), "add", "tests/test_smoke.py"], check=True)
    subprocess.run(["git", "-C", str(w_dir), "commit", "-m", "break test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(w_dir), "push", "origin", "main"], check=True, capture_output=True)

    open_prs = [
        {
            "number": 240,
            "state": "OPEN",
            "title": "前沿洞察 W42：尚未合并",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/240",
            "body": f"- publish Frontier Insights W42 through {w42_end} in zh/en\n- Live window: {w41_end} 至 {w42_end}",
            "createdAt": f"{w42_end}T02:20:00Z",
        }
    ]
    open_prs_file = tmp_path / "open_prs.json"
    open_prs_file.write_text(json.dumps(open_prs, ensure_ascii=False), encoding="utf-8")
    cap = env_paths["capture_dir"]
    _make_executable(
        env_paths["bin_dir"] / "gh",
        f"""#!/bin/bash
set -euo pipefail
if [[ "$1 $2" == "pr list" ]]; then
  cat "{open_prs_file}"
  exit 0
fi
if [[ "$1 $2" == "pr create" ]]; then
  shift 2
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --body) printf '%s' "$2" > "{cap}/pr_body.md"; shift 2 ;;
      --title) printf '%s' "$2" > "{cap}/pr_title.txt"; shift 2 ;;
      *) shift 2 ;;
    esac
  done
  echo "https://github.com/liuxiaotong/knowlyr-website/pull/1001"
  exit 0
fi
exit 99
""",
    )
    (env_paths["radar_dir"] / ".seed_dup_warning").write_text(
        "[DUPLICATE_RECENT_IDENTIFIER] 标识 `allenai/x` 已在 W41 报道过\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{env_paths['bin_dir']}:{env.get('PATH', '')}",
            "RADAR_DIR": str(env_paths["radar_dir"]),
            "WEBSITE_DIR": str(w_dir),
            "VENV": str(env_paths["venv_dir"]),
            "PYTHON_BRIEF": sys.executable,
            "GH_TOKEN": "stub-token",
            "GITHUB_TOKEN": "stub-token",
        }
    )
    proc = subprocess.run(
        ["bash", str(env_paths["radar_dir"] / "run_weekly.sh"), "--no-auto-merge"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    scan_args = json.loads((cap / "scan_args.json").read_text(encoding="utf-8"))
    assert scan_args[scan_args.index("--window-start") + 1] == w42_end
    assert scan_args[scan_args.index("--window-end") + 1] == today.isoformat()
    assert "W43" in (cap / "pr_title.txt").read_text(encoding="utf-8")
    analyze_args = json.loads((cap / "analyze_args.json").read_text(encoding="utf-8"))
    assert analyze_args["website_dir"] == str(w_dir)

    pr_body = (cap / "pr_body.md").read_text(encoding="utf-8")
    assert f"Live window: {w42_end} 至 {today.isoformat()}" in pr_body
    assert "锚定未合并 PR W42" in pr_body
    assert "官网 CI 预检失败" in pr_body
    assert "tests/test_smoke.py::test_boom" in pr_body
    assert "allenai/x" in pr_body

    feishu_card = json.loads((cap / "feishu_card.json").read_text(encoding="utf-8"))
    assert feishu_card["header"]["template"] == "orange"
    card_text = feishu_card["elements"][0]["text"]["content"]
    assert "官网 CI 预检失败" in card_text
    assert "tests/test_smoke.py::test_boom" in card_text

    # 2. Resume (--skip-scan) with a past report date keeps original date/window and blocks overlap with open PR.
    res_paths = _setup_stubbed_weekly_env(tmp_path / "resume", prev_date_start=w41_start, prev_date_end=w41_end)
    res_report_dir = res_paths["radar_dir"] / "data" / "reports" / w42_end
    res_report_dir.mkdir(parents=True)
    (res_report_dir / f"intel_report_{w42_end}.json").write_text(
        json.dumps({"period": {"days": 7, "start": f"{w41_end}T00:00:00", "end": f"{w42_end}T00:00:00"}, "summary": {"total_datasets": 12}}),
        encoding="utf-8",
    )
    (res_report_dir / f"intel_report_{w42_end}_insights_prompt.md").write_text("# saved prompt\n", encoding="utf-8")
    res_env = env.copy()
    res_env.update(
        {
            "PATH": f"{res_paths['bin_dir']}:{os.environ.get('PATH', '')}",
            "RADAR_DIR": str(res_paths["radar_dir"]),
            "WEBSITE_DIR": str(res_paths["website_dir"]),
            "VENV": str(res_paths["venv_dir"]),
        }
    )
    res_proc = subprocess.run(
        ["bash", str(res_paths["radar_dir"] / "run_weekly.sh"), w42_end, "--skip-scan", "--no-auto-merge"],
        env=res_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_proc.returncode == 0, res_proc.stdout + "\n" + res_proc.stderr
    assert not (res_paths["capture_dir"] / "scan_args.json").exists()
    res_body = (res_paths["capture_dir"] / "pr_body.md").read_text(encoding="utf-8")
    assert f"through {w42_end}" in res_body
    assert f"Live window: {w41_end} 至 {w42_end}" in res_body
    assert "官网 CI 预检**：通过" in res_body

    # Overlapping open PR blocks Step 1.5 even during --skip-scan.
    _make_executable(
        res_paths["bin_dir"] / "gh",
        f"""#!/bin/bash
if [[ "$1 $2" == "pr list" ]]; then
  cat "{open_prs_file}"
  exit 0
fi
exit 99
""",
    )
    overlap_proc = subprocess.run(
        ["bash", str(res_paths["radar_dir"] / "run_weekly.sh"), w42_end, "--skip-scan", "--no-auto-merge"],
        env=res_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert overlap_proc.returncode != 0
    assert "重叠" in (overlap_proc.stdout + overlap_proc.stderr)


def test_run_weekly_sh_decouples_snapshot_runs_build_before_pytest_and_opens_soft_warning_draft_pr(
    tmp_path: Path,
) -> None:
    today = date.today()
    prev_start = (today - timedelta(days=14)).isoformat()
    prev_end = (today - timedelta(days=7)).isoformat()
    env_paths = _setup_stubbed_weekly_env(tmp_path / "softdraft", prev_date_start=prev_start, prev_date_end=prev_end)
    w_dir = env_paths["website_dir"]
    cap = env_paths["capture_dir"]

    # Seed a stub generate_brief.py that tries to clobber insights/.halflife_snapshot.json
    gb_path = w_dir / "scripts" / "generate_brief.py"
    gb_path.write_text(
        gb_path.read_text(encoding="utf-8")
        + "\n    Path('insights/.halflife_snapshot.json').write_text('{\"clobbered\":true}', encoding='utf-8')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(w_dir), "add", "scripts/generate_brief.py"], check=True)
    subprocess.run(["git", "-C", str(w_dir), "commit", "-m", "clobber test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(w_dir), "push", "origin", "main"], check=True, capture_output=True)

    # Seed soft-only warning so Pass 2 returns exit code 3 -> Draft PR + needs-human
    (env_paths["radar_dir"] / ".seed_soft_warning").write_text(
        "[UPDATED_AS_NEW_RELEASE] `nvidia/old` 日期归属存疑\n",
        encoding="utf-8",
    )
    _make_executable(
        env_paths["bin_dir"] / "gh",
        f"""#!/bin/bash
set -euo pipefail
if [[ "$1 $2" == "pr list" ]]; then
  echo '[]'
  exit 0
fi
if [[ "$1 $2" == "label create" ]]; then
  exit 0
fi
if [[ "$1 $2" == "pr create" ]]; then
  printf '%s\\n' "$@" > "{cap}/pr_create_args.txt"
  shift 2
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --body) printf '%s' "$2" > "{cap}/pr_body.md"; shift 2 ;;
      --title) printf '%s' "$2" > "{cap}/pr_title.txt"; shift 2 ;;
      --draft) shift 1 ;;
      *) shift 2 ;;
    esac
  done
  git diff-tree --no-commit-id --name-only -r HEAD > "{cap}/committed_files.txt"
  echo "https://github.com/liuxiaotong/knowlyr-website/pull/1002"
  exit 0
fi
exit 99
""",
    )

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{env_paths['bin_dir']}:{env.get('PATH', '')}",
            "RADAR_DIR": str(env_paths["radar_dir"]),
            "WEBSITE_DIR": str(w_dir),
            "VENV": str(env_paths["venv_dir"]),
            "PYTHON_BRIEF": sys.executable,
            "GH_TOKEN": "stub-token",
            "GITHUB_TOKEN": "stub-token",
        }
    )
    proc = subprocess.run(
        ["bash", str(env_paths["radar_dir"] / "run_weekly.sh"), "--no-auto-merge"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    # 1. Step 0 Sentinel probe ran before scanning
    assert (cap / "probe_called.txt").is_file()

    # 2. main_intel.py received read-only --halflife-snapshot-file
    scan_args = json.loads((cap / "scan_args.json").read_text(encoding="utf-8"))
    assert "--halflife-snapshot-file" in scan_args

    # 3. Website snapshot was NOT overwritten AND NOT committed in the weekly PR
    snap_after = json.loads((w_dir / "insights" / ".halflife_snapshot.json").read_text(encoding="utf-8"))
    assert snap_after.get("sentinel") == "keep-me"
    committed = (cap / "committed_files.txt").read_text(encoding="utf-8").splitlines()
    assert "insights/.halflife_snapshot.json" not in committed

    # 4. Website precheck ran scripts/build.py --no-fetch --full before pytest
    build_calls = [
        json.loads(line)
        for line in (cap / "build_calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert ["--no-fetch", "--full"] in build_calls

    # 5. Soft warning on retry opened a Draft PR with needs-human label and orange Feishu card
    pr_args = (cap / "pr_create_args.txt").read_text(encoding="utf-8").splitlines()
    assert "--draft" in pr_args
    assert "needs-human" in pr_args
    pr_body = (cap / "pr_body.md").read_text(encoding="utf-8")
    assert "软告警转 Draft PR" in pr_body
    feishu_card = json.loads((cap / "feishu_card.json").read_text(encoding="utf-8"))
    assert feishu_card["header"]["template"] == "orange"
    assert "Draft PR" in feishu_card["header"]["title"]["content"]

