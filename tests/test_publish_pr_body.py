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
        """import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--date', required=True)
p.add_argument('--radar-dir', required=True)
p.add_argument('--feedback-file', default=None)
a = p.parse_args()
out = Path(a.radar_dir) / 'data/reports' / a.date / f'intel_report_{a.date}_insights.md'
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
p.add_argument('--feedback-out', required=True)
a = p.parse_args()
marker = Path(a.radar_dir) / 'data/reports' / a.date / '.verify_once'
fb = Path(a.feedback_out)
if not marker.exists():
    marker.write_text('1', encoding='utf-8')
    fb.write_text('1. [OLDER_30D_UNQUALIFIED_DOWNLOAD] `nvidia/old` 请改写\\n', encoding='utf-8')
    raise SystemExit(1)
if fb.exists():
    fb.unlink()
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
        """import sys
from pathlib import Path
if 'llms' in sys.argv:
    for rel in ('llms.txt', '.well-known/llms.txt', 'llms-full.txt', 'llms-manifest.json'):
        f = Path(rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('ok', encoding='utf-8')
""",
        encoding="utf-8",
    )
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
