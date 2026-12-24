#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# 前沿洞察周刊 - 一键生成流水线
#
# 用法:
#   bash run_weekly.sh                     # 全自动（日期=今天，周号自增，标题自动）
#   bash run_weekly.sh 2026-03-04          # 指定日期
#   bash run_weekly.sh 2026-03-04 W15      # 指定日期+周号
#   bash run_weekly.sh 2026-03-04 W15 "本期最重要的独有发现"  # 全手动
#   bash run_weekly.sh --with-recipe       # 额外跑 DataRecipe（更慢，非默认）
#   bash run_weekly.sh --skip-scan         # 跳过扫描（已有数据时）
#   bash run_weekly.sh --skip-deploy       # 跳过部署（仅生成）
#   bash run_weekly.sh --no-auto-merge     # 创建官网 PR，但不自动合并/部署
#   bash run_weekly.sh --window-start=2026-10-10 --window-end=2026-10-17 --week-offset=0 --no-auto-merge
#
# 洞察模型默认 gpt-6.1-sol。INSIGHTS_OPENAI_MODEL / OPENAI_MODEL 若已设置则沿用。
# --window-start / --window-end 是左闭右开的日历窗口（显式传入时按历史补扫处理）。报告写入 data/reports/<end>/。
# 不带窗口时，位置参数日期必须是今天；live 扫描自动从官网 .issues.json 最近一期 date_end 接到今天（不标为 backfill）。
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

# ── 颜色 ──
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
step() { echo -e "\n${GREEN}▶ Step $1: $2${NC}"; }
warn() { echo -e "${YELLOW}⚠ $1${NC}"; }
fail() { echo -e "${RED}✗ $1${NC}"; exit 1; }
PUBLISH_CHANGED=false
LIVE_CHECK_OK=false
DEPLOY_RUN_ID=""
IS_BACKFILL=false
LIVE_WINDOW_START=""
LIVE_WINDOW_END=""
LIVE_PREVIOUS_WEEK=""
LIVE_PREVIOUS_WEEK_SOURCE=""
OPEN_PRS_CACHE=""
SCAN_RETRIED=false
VERIFY_RETRIED=false
DRAFT_PR=false
PR_NEEDS_HUMAN=false

# ── 解析参数 ──
SKIP_SCAN=false
SKIP_DEPLOY=false
SKIP_PROBE=false
WITH_RECIPE=false
AUTO_MERGE=true
WINDOW_START=""
WINDOW_END=""
WEEK_OFFSET=0
POSITIONAL=()

for arg in "$@"; do
  case $arg in
    --skip-scan)   SKIP_SCAN=true ;;
    --skip-deploy) SKIP_DEPLOY=true ;;
    --skip-probe)  SKIP_PROBE=true ;;
    --with-recipe) WITH_RECIPE=true ;;
    --no-auto-merge) AUTO_MERGE=false ;;
    --window-start=*) WINDOW_START="${arg#*=}" ;;
    --window-end=*) WINDOW_END="${arg#*=}" ;;
    --week-offset=*) WEEK_OFFSET="${arg#*=}" ;;
    *)             POSITIONAL+=("$arg") ;;
  esac
done

DATE="${POSITIONAL[0]:-$(date +%Y-%m-%d)}"
WEEK="${POSITIONAL[1]:-auto}"
TITLE="${POSITIONAL[2]:-}"
if [ -n "$WINDOW_START" ] || [ -n "$WINDOW_END" ]; then
  if [ -z "$WINDOW_START" ] || [ -z "$WINDOW_END" ]; then
    fail "--window-start 和 --window-end 必须同时给出，格式 YYYY-MM-DD"
  fi
  IS_BACKFILL=true
  DATE="$WINDOW_END"
fi
YEAR="$(echo "$DATE" | cut -d- -f1)"

# ── 路径（本地 macOS 默认，SG 通过环境变量覆盖）──
RADAR_DIR="${RADAR_DIR:-$(cd "$(dirname "$0")" && pwd)}"
WEBSITE_DIR="${WEBSITE_DIR:-$HOME/knowlyr-website}"
WEBSITE_REPO="${WEBSITE_REPO:-liuxiaotong/knowlyr-website}"
VENV="${VENV:-$RADAR_DIR/.venv/bin}"
PYTHON_BRIEF="${PYTHON_BRIEF:-/opt/homebrew/bin/python3}"
CLAUDE_BIN="${CLAUDE_BIN:-claude}"

REPORTS="$RADAR_DIR/data/reports/$DATE"
TODAY="$(date +%Y-%m-%d)"
REPORT_JSON="$REPORTS/intel_report_${DATE}.json"
SCAN_DEGRADE_FILE="$REPORTS/scan_degrade_reasons.txt"
VERIFY_INITIAL_FEEDBACK="$REPORTS/verify_initial_feedback.txt"
VERIFY_WARNINGS="$REPORTS/verify_duplicate_warnings.txt"
VERIFY_SOFT_WARNINGS="$REPORTS/verify_soft_warnings.txt"
PR_REVIEW_SUMMARY="$REPORTS/pr_review_summary.json"

# ── 加载 .env ──
if [ -f "$RADAR_DIR/.env" ]; then
  set -a; source "$RADAR_DIR/.env"; set +a
fi

# Sentinel Codex（ChatGPT 账号）拒绝 gpt-5.5。显式环境变量优先于这个默认值。
: "${INSIGHTS_OPENAI_MODEL:=gpt-6.1-sol}"
: "${OPENAI_MODEL:=gpt-6.1-sol}"
export INSIGHTS_OPENAI_MODEL OPENAI_MODEL

mkdir -p "$REPORTS"

curl_status() {
  local url="$1"
  local timeout="${2:-10}"
  curl -sS -L -o /dev/null --max-time "$timeout" -w "%{http_code}" "$url" 2>/dev/null || echo "000"
}

is_http_ok() {
  [ "$1" = "200" ]
}

wait_for_http_200() {
  local url="$1"
  local attempts="${2:-12}"
  local delay="${3:-5}"
  local status="000"
  local i
  for i in $(seq 1 "$attempts"); do
    status="$(curl_status "$url" 20)"
    if [ "$status" = "200" ]; then
      printf '%s' "$status"
      return 0
    fi
    if [ "$i" -lt "$attempts" ]; then
      sleep "$delay"
    fi
  done
  printf '%s' "$status"
  return 1
}

AUTO_DEGRADE_ARGS=()
AUTO_DEGRADE_REASONS=()

add_auto_degrade_flag() {
  local flag="$1"
  local reason="$2"
  local existing
  if [ ${#AUTO_DEGRADE_ARGS[@]} -gt 0 ]; then
    for existing in "${AUTO_DEGRADE_ARGS[@]}"; do
      if [ "$existing" = "$flag" ]; then
        return 0
      fi
    done
  fi
  AUTO_DEGRADE_ARGS+=("$flag")
  AUTO_DEGRADE_REASONS+=("$flag ← $reason")
}

persist_degrade_reasons() {
  : > "$SCAN_DEGRADE_FILE"
  if [ ${#AUTO_DEGRADE_REASONS[@]} -gt 0 ]; then
    local reason
    for reason in "${AUTO_DEGRADE_REASONS[@]}"; do
      printf '%s\n' "$reason" >> "$SCAN_DEGRADE_FILE"
    done
  fi
}

prepare_scan_health_overrides() {
  local github_status semantic_status gh_trending_status

  if [ -n "${GITHUB_TOKEN:-}" ]; then
    github_status="$(
      curl -sS -o /dev/null --max-time 10 \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: token ${GITHUB_TOKEN}" \
        -w "%{http_code}" \
        "https://api.github.com/rate_limit" 2>/dev/null || echo "000"
    )"
    if [ "$github_status" != "200" ]; then
      add_auto_degrade_flag "--no-github" "GITHUB_TOKEN 校验失败（HTTP ${github_status}）"
    fi
  else
    add_auto_degrade_flag "--no-github" "未配置 GITHUB_TOKEN"
  fi

  local gh_trending_enabled=false ss_enabled=false
  while IFS=$'\t' read -r kind value; do
    case "$kind" in
      gh_trending_enabled) gh_trending_enabled="$value" ;;
      ss_enabled) ss_enabled="$value" ;;
      x_enabled) X_ENABLED="$value" ;;
      x_has_bearer) X_HAS_BEARER="$value" ;;
      x_sample_account) X_SAMPLE_ACCOUNT="$value" ;;
      x_rsshub_url) X_RSSHUB_URLS+=("$value") ;;
    esac
  done < <("$PYTHON_BRIEF" - "$RADAR_DIR/config.yaml" <<'PY'
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1])
cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
gh_t = cfg.get("github_trending", {}) or {}
print("gh_trending_enabled\t%s" % ("true" if gh_t.get("enabled", False) else "false"))
ss = (cfg.get("sources", {}) or {}).get("semantic_scholar", {}) or {}
print("ss_enabled\t%s" % ("true" if ss.get("enabled", False) else "false"))
x = cfg.get("x_tracker", {}) or {}
print("x_enabled\t%s" % ("true" if x.get("enabled", False) else "false"))
print("x_has_bearer\t%s" % ("true" if str(x.get("bearer_token", "")).strip() else "false"))
accounts = x.get("accounts") or []
print("x_sample_account\t%s" % (accounts[0] if accounts else "OpenAI"))
rsshub_urls = x.get("rsshub_urls") or []
single = x.get("rsshub_url")
if not rsshub_urls and single:
    rsshub_urls = [single]
for url in rsshub_urls:
    print("x_rsshub_url\t%s" % str(url).rstrip("/"))
PY
)

  if [ "$gh_trending_enabled" = "true" ]; then
    gh_trending_status="$(curl_status "https://ghapi.huchen.dev/repositories?language=python&since=weekly" 10)"
    if ! is_http_ok "$gh_trending_status"; then
      add_auto_degrade_flag "--no-gh-trending" "GitHub Trending 源不可用（HTTP ${gh_trending_status}）"
    fi
  fi

  if [ "$ss_enabled" = "true" ]; then
    semantic_status="$(
      if [ -n "${SEMANTIC_SCHOLAR_API_KEY:-}" ]; then
        curl -sS -o /dev/null --max-time 10 \
          -H "x-api-key: ${SEMANTIC_SCHOLAR_API_KEY}" \
          -w "%{http_code}" \
          "https://api.semanticscholar.org/graph/v1/paper/search?query=dataset&limit=1&fields=paperId" 2>/dev/null || echo "000"
      else
        curl -sS -o /dev/null --max-time 10 \
          -w "%{http_code}" \
          "https://api.semanticscholar.org/graph/v1/paper/search?query=dataset&limit=1&fields=paperId" 2>/dev/null || echo "000"
      fi
    )"
    case "$semantic_status" in
      200) ;;
      *) add_auto_degrade_flag "--no-semantic-scholar" "Semantic Scholar 探活失败（HTTP ${semantic_status}）" ;;
    esac
  fi

  if [ "${X_ENABLED:-false}" = "true" ] && [ "${X_HAS_BEARER:-false}" != "true" ] && [ ${#X_RSSHUB_URLS[@]} -gt 0 ]; then
    local x_status x_ok=false base
    for base in "${X_RSSHUB_URLS[@]}"; do
      x_status="$(curl_status "${base}/twitter/user/${X_SAMPLE_ACCOUNT:-OpenAI}" 8)"
      if is_http_ok "$x_status"; then
        x_ok=true
        break
      fi
    done
    if [ "$x_ok" != true ]; then
      add_auto_degrade_flag "--no-x" "RSSHub 路由不可用，且未配置 X bearer token"
    fi
  fi

  if [ ${#AUTO_DEGRADE_REASONS[@]} -gt 0 ]; then
    warn "扫描前健康检查发现不稳定数据源，自动降级："
    local reason
    for reason in "${AUTO_DEGRADE_REASONS[@]}"; do
      echo "  - $reason"
    done
  fi
}

if [ "$SKIP_SCAN" = false ] && [ "$DATE" != "$TODAY" ] && [ -z "$WINDOW_END" ]; then
  fail "当前扫描仅支持生成今天（$TODAY）的报告；历史区间请使用 --window-start=YYYY-MM-DD --window-end=YYYY-MM-DD"
fi
if [ -n "$WINDOW_START" ]; then
  PY_CHECK="$PYTHON_BRIEF"
  if [ ! -x "$PY_CHECK" ]; then
    PY_CHECK="python3"
  fi
  WINDOW_START="$WINDOW_START" WINDOW_END="$WINDOW_END" "$PY_CHECK" - <<'PY'
import os
import sys
from datetime import date
try:
    start = date.fromisoformat(os.environ["WINDOW_START"])
    end = date.fromisoformat(os.environ["WINDOW_END"])
except ValueError as exc:
    print(f"窗口日期无效: {exc}", file=sys.stderr)
    raise SystemExit(1)
if end <= start:
    print("窗口结束日必须晚于开始日", file=sys.stderr)
    raise SystemExit(1)
PY
fi

fetch_open_website_prs() {
  local raw="[]"
  if [ -n "${GH_TOKEN:-}" ]; then
    raw="$(gh pr list \
      --repo "$WEBSITE_REPO" \
      --state open \
      --limit 100 \
      --json number,title,url,body,createdAt,state,mergeable,mergeStateStatus,statusCheckRollup 2>/dev/null || echo "[]")"
  fi
  if [ -z "$raw" ]; then
    raw="[]"
  fi
  printf '%s' "$raw"
}

publish_via_pr() {
  local year="$1"
  local week="$2"
  local title="$3"
  local year_slug week_slug
  year_slug="$(printf '%s' "$year" | tr '[:upper:]' '[:lower:]')"
  week_slug="$(printf '%s' "$week" | tr '[:upper:]' '[:lower:]')"
  local publish_branch="publish-${year_slug}-${week_slug}-$(date +%Y%m%d%H%M%S)"
  local publish_dir
  publish_dir="$(mktemp -d "${TMPDIR:-/tmp}/knowlyr-weekly.${year}-${week}.XXXXXX")"

  # Inspect open insights PRs without modifying, force-pushing, or closing any existing PR.
  # - If an open PR exists for the SAME report date AND is healthy (mergeable, no failing CI),
  #   skip duplicate creation and alert Kai.
  # - If existing open PR(s) are for a different date or are conflicting / failing CI,
  #   open a fresh PR on a brand-new branch and reference the existing PR(s) in the body.
  local open_prs_json
  open_prs_json="$(fetch_open_website_prs)"

  local pr_decision_json pr_action pr_note existing_pr
  pr_decision_json="$(
    printf '%s' "$open_prs_json" | \
    PYTHONPATH="$RADAR_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BRIEF" \
      "$RADAR_DIR/src/publish_pr_policy.py" \
      decide-action --week "$week" --date "$DATE" 2>/dev/null \
      || echo '{"action":"create","reason":"policy_fallback","existing_urls":[],"note":""}'
  )"
  pr_action="$(printf '%s' "$pr_decision_json" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin).get("action","create"))')"
  pr_note="$(printf '%s' "$pr_decision_json" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin).get("note",""))')"
  existing_pr="$(printf '%s' "$pr_decision_json" | "$PYTHON_BRIEF" -c 'import json,sys; urls=json.load(sys.stdin).get("existing_urls") or []; print(urls[0] if urls else "")')"

  if [ "$pr_action" = "skip_healthy_same_date" ] && [ -n "$existing_pr" ]; then
    echo "  ✓ 已存在同周且状态正常的未合并 PR，跳过重复创建: $existing_pr"
    if [ -f "$RADAR_DIR/scripts/insights_pr_watch_cli.py" ]; then
      "$PYTHON_BRIEF" "$RADAR_DIR/scripts/insights_pr_watch_cli.py" \
        --repo "$WEBSITE_REPO" \
        --sender "$RADAR_DIR/scripts/notify_feishu_card.sh" \
        dup --pr-url "$existing_pr" --date "$DATE" \
        || warn "情报周刊 PR 挂起提醒（飞书私聊）发送失败，不影响主流程"
    else
      warn "scripts/insights_pr_watch_cli.py 不存在，跳过 PR 挂起提醒"
    fi
    return 0
  fi

  if [ -n "$pr_note" ]; then
    warn "$pr_note"
  fi

  local files=(
    "insights/.contexts/${year}-${week}.json"
    "insights/.issues.json"
    "assets/imgs/og/${year}-${week}.png"
    "assets/imgs/og/${year}-${week}-en.png"
    "assets/imgs/qr/${year}-${week}.png"
    "assets/imgs/qr/${year}-${week}-en.png"
    "data/i18n/en/contexts/${year}-${week}.json"
    "data/i18n/en/issues.json"
    "data/i18n/en/.hashes.json"
    "llms.txt"
    ".well-known/llms.txt"
    "llms-full.txt"
    "llms-manifest.json"
  )
  # 周刊流水线绝不覆写官网 insights/.halflife_snapshot.json（观测台独立由 refresh-observatory.yml 维护）

  cleanup_publish_dir() {
    git -C "$WEBSITE_DIR" worktree remove --force "$publish_dir" >/dev/null 2>&1 || rm -rf "$publish_dir"
    git -C "$WEBSITE_DIR" worktree prune >/dev/null 2>&1 || true
  }
  trap cleanup_publish_dir RETURN

  git -C "$WEBSITE_DIR" fetch origin main --quiet || fail "拉取官网远端 main 失败"
  git -C "$WEBSITE_DIR" worktree add -b "$publish_branch" "$publish_dir" origin/main >/dev/null \
    || fail "创建发布 worktree 失败"

  local rel src
  for rel in "${files[@]}"; do
    src="$WEBSITE_DIR/$rel"
    [ -f "$src" ] || fail "缺少待发布文件: $src"
    mkdir -p "$publish_dir/$(dirname "$rel")"
    cp "$src" "$publish_dir/$rel"
  done

  git -C "$publish_dir" add "${files[@]}" || fail "暂存发布文件失败"
  if git -C "$publish_dir" diff --cached --quiet; then
    warn "发布 worktree 中无可提交变更，跳过部署"
    return 0
  fi

  local website_pytest_status="skipped"
  local website_pytest_exit=""
  local website_pytest_log="$REPORTS/website_pytest.log"
  rm -f "$website_pytest_log"
  if [ -d "$publish_dir/tests" ]; then
    echo "  → 运行官网 CI 预检（build.py --no-fetch --full && pytest -q tests）..."
    set +e
    (
      cd "$publish_dir" && \
      if [ -f "scripts/build.py" ]; then
        "$PYTHON_BRIEF" scripts/build.py --no-fetch --full
      fi && \
      "$PYTHON_BRIEF" -m pytest -q tests
    ) > "$website_pytest_log" 2>&1
    website_pytest_exit=$?
    set -e
    if [ "$website_pytest_exit" -eq 0 ]; then
      website_pytest_status="passed"
      echo "  ✓ 官网 CI 测试预检通过"
    elif [ "$website_pytest_exit" -eq 5 ]; then
      website_pytest_status="passed"
      echo "  ✓ 官网 CI 测试预检完成（未收集到用例，exit=5）"
    else
      website_pytest_status="failed"
      warn "官网 CI 预检失败（exit=${website_pytest_exit}），仍将照常开出 PR 等待刘凯确认，并在正文与私聊中标注"
      tail -n 20 "$website_pytest_log" || true
    fi
  else
    warn "发布 worktree 中缺少 tests/ 目录，跳过官网 CI 测试预检"
  fi

  PUBLISH_CHANGED=true
  git -C "$publish_dir" config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
  git -C "$publish_dir" config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"
  if [ "$IS_BACKFILL" = true ]; then
    git -C "$publish_dir" commit \
      -m "前沿洞察 ${week}：${title}" \
      -m "Backfilled retroactively for ${WINDOW_START} through ${WINDOW_END}." >/dev/null \
      || fail "创建发布提交失败"
  else
    git -C "$publish_dir" commit -m "前沿洞察 ${week}：${title}" >/dev/null \
      || fail "创建发布提交失败"
  fi
  git -C "$publish_dir" push -u origin "$publish_branch" >/dev/null \
    || fail "推送发布分支失败"

  local pr_body="" gaps_note="" eff_start="" eff_end=""
  if [ "$IS_BACKFILL" = true ]; then
    eff_start="$WINDOW_START"
    eff_end="$WINDOW_END"
  elif [ -n "$LIVE_WINDOW_START" ] && [ -n "$LIVE_WINDOW_END" ]; then
    eff_start="$LIVE_WINDOW_START"
    eff_end="$LIVE_WINDOW_END"
  fi
  rm -f "$PR_REVIEW_SUMMARY"
  if [ -f "$RADAR_DIR/src/publish_pr_body.py" ]; then
    pr_body="$(
      PYTHONPATH="$RADAR_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BRIEF" \
        "$RADAR_DIR/src/publish_pr_body.py" \
        --week "$week" \
        --date "$DATE" \
        --reports-dir "$REPORTS" \
        --report-json "$REPORT_JSON" \
        --is-backfill "$IS_BACKFILL" \
        --window-start "$eff_start" \
        --window-end "$eff_end" \
        --previous-week "$LIVE_PREVIOUS_WEEK" \
        --previous-week-source "$LIVE_PREVIOUS_WEEK_SOURCE" \
        --degrade-file "$SCAN_DEGRADE_FILE" \
        --scan-retried "$SCAN_RETRIED" \
        --skip-scan "$SKIP_SCAN" \
        --verify-retried "$VERIFY_RETRIED" \
        --pr-note "$pr_note" \
        --config "$RADAR_DIR/config.yaml" \
        --website-pytest-status "$website_pytest_status" \
        --website-pytest-log "$website_pytest_log" \
        --website-pytest-exit "$website_pytest_exit" \
        --duplicate-warnings-file "$VERIFY_WARNINGS" \
        --soft-warnings-file "$VERIFY_SOFT_WARNINGS" \
        --is-draft "$DRAFT_PR" \
        --summary-out "$PR_REVIEW_SUMMARY" 2>/dev/null || true
    )"
  fi
  if [ -z "$pr_body" ]; then
    if [ "$IS_BACKFILL" = true ] && [ -f "$REPORTS/window_gaps.md" ]; then
      gaps_note="$(cat "$REPORTS/window_gaps.md")"
    fi
    if [ "$IS_BACKFILL" = true ]; then
      pr_body=$(cat <<EOF
## Summary
- Backfilled retroactively. This PR was not produced by the live Saturday run.
- Window: ${WINDOW_START} inclusive through ${WINDOW_END} exclusive. Report folder: ${DATE}.

## Incomplete sources
${gaps_note:-See docs/historical-window.md.}

## Verification
- bash run_weekly.sh --window-start=${WINDOW_START} --window-end=${WINDOW_END} ${week} --skip-scan --no-auto-merge
EOF
)
    else
      pr_body=$(cat <<EOF
## Summary
- publish Frontier Insights ${week} through ${DATE} in zh/en
- add source contexts, issue registries, bilingual OG/QR assets, and synced llms*.txt / llms-manifest.json

## Verification
- bash run_weekly.sh ${DATE} ${week} --skip-deploy
EOF
)
    fi
    if [ "$website_pytest_status" = "failed" ]; then
      pr_body="${pr_body}

## Website CI Precheck
- 官网 CI 预检失败（exit=${website_pytest_exit}，详见 website_pytest.log）"
    fi
    if [ -n "$pr_note" ]; then
      pr_body="${pr_body}

## Related Open PR
- ${pr_note}"
    fi
  fi

  local pr_url
  local pr_create_args=(
    --base main
    --head "$publish_branch"
    --title "前沿洞察 ${week}：${title}"
    --body "$pr_body"
  )
  if [ "$DRAFT_PR" = true ]; then
    AUTO_MERGE=false
    pr_create_args+=(--draft)
  fi
  if [ "$PR_NEEDS_HUMAN" = true ]; then
    gh label create needs-human \
      --repo "$WEBSITE_REPO" \
      --color d93f0b \
      --description "Requires manual review before merge" >/dev/null 2>&1 || true
    pr_create_args+=(--label needs-human)
  fi
  pr_url="$(
    cd "$publish_dir" && \
    gh pr create "${pr_create_args[@]}"
  )" || fail "创建 PR 失败"
  echo "  PR: $pr_url"

  if [ "$AUTO_MERGE" != true ]; then
    if [ -f "$RADAR_DIR/scripts/insights_pr_watch_cli.py" ] && [ -f "$RADAR_DIR/scripts/notify_feishu_card.sh" ]; then
      "$PYTHON_BRIEF" "$RADAR_DIR/scripts/insights_pr_watch_cli.py" \
        --sender "$RADAR_DIR/scripts/notify_feishu_card.sh" \
        opened \
        --week "$week" \
        --title "$title" \
        --pr-url "$pr_url" \
        --date "$DATE" \
        --summary-json "$PR_REVIEW_SUMMARY" \
        || warn "PR 已创建，但飞书私聊审稿提醒发送失败，不影响主流程"
    else
      warn "缺少 insights_pr_watch_cli.py 或 notify_feishu_card.sh，跳过 PR 开出提醒"
    fi
    echo "  ✓ PR 已创建，按治理要求等待 review / Merge Controller；跳过自动合并和部署"
    return 0
  fi

  (
    cd "$publish_dir" && \
    gh pr merge "$pr_url" --squash --admin --delete-branch >/dev/null
  ) || fail "PR 已创建但自动合并失败: $pr_url"

  echo "  ✓ PR 已合并，等待 Deploy workflow..."

  local run_id="" deploy_sha=""
  deploy_sha="$(
    cd "$publish_dir" && \
    gh pr view "$pr_url" --json mergeCommit --jq '.mergeCommit.oid'
  )" || true
  if [ -z "$deploy_sha" ] || [ "$deploy_sha" = "null" ]; then
    git -C "$publish_dir" fetch origin main --quiet || fail "刷新合并后 main 失败"
    deploy_sha="$(git -C "$publish_dir" rev-parse origin/main 2>/dev/null || true)"
  fi
  [ -n "$deploy_sha" ] || fail "读取合并后 main HEAD 失败"

  local i runs_json
  for i in $(seq 1 20); do
    runs_json="$(
      cd "$publish_dir" && \
      gh run list \
        --workflow Deploy \
        --branch main \
        --event push \
        --limit 10 \
        --json databaseId,headSha
    )" || true
    run_id="$(
      printf '%s' "$runs_json" | \
      "$PYTHON_BRIEF" -c 'import json, sys; deploy_sha=sys.argv[1]; runs=json.load(sys.stdin); print(next((str(r.get("databaseId", "")) for r in runs if r.get("headSha") == deploy_sha), ""))' "$deploy_sha"
    )" || true
    if [ -n "$run_id" ] && [ "$run_id" != "null" ]; then
      run_id="$(printf '%s\n' "$run_id" | head -n1 | tr -d '[:space:]')"
      break
    fi
    sleep 3
  done
  [ -n "$run_id" ] && [ "$run_id" != "null" ] || fail "未找到 Deploy workflow run"
  DEPLOY_RUN_ID="$run_id"

  (
    cd "$publish_dir" && \
    gh run watch "$run_id" --exit-status
  ) || fail "Deploy workflow 失败: $run_id"
}

echo "═══════════════════════════════════════════════════"
echo "  前沿洞察周刊生成 — $DATE"
echo "═══════════════════════════════════════════════════"

# ══════════════════════════════════════════════════════
# Step 0: Sentinel Codex 发刊前 10-token 轻探针（失败 5 秒快返，避免白跑 10-12 分钟扫描）
# ══════════════════════════════════════════════════════
if [ "$SKIP_SCAN" = false ] && [ "$SKIP_PROBE" = false ]; then
  step 0 "Sentinel Codex 发刊前轻探针（10 tokens / 5s 超时）"
  "$VENV/python" "$RADAR_DIR/analyze_insights.py" --probe --probe-timeout 5 \
    || fail "Sentinel Codex 轻探针失败，已中止本次运行（未执行耗时的 Radar 扫描）"
fi

# ══════════════════════════════════════════════════════
# Step 1: Radar 扫描 + DataRecipe
# ══════════════════════════════════════════════════════
if [ "$SKIP_SCAN" = true ]; then
  warn "跳过扫描（--skip-scan）"
  [ -d "$REPORTS" ] || fail "扫描数据目录不存在: $REPORTS"
  if [ -f "$REPORTS/radar_scan.retry.log" ]; then
    SCAN_RETRIED=true
  fi
else
  if [ "$WITH_RECIPE" = true ]; then
    step 1 "Radar 扫描 + DataRecipe 分析"
  else
    step 1 "Radar 扫描（默认跳过 DataRecipe，优先保证发刊链路）"
  fi
  cd "$RADAR_DIR"
  rm -f "$SCAN_DEGRADE_FILE" "$REPORTS/radar_scan.retry.log"
  SCAN_RETRIED=false
  if [ "$IS_BACKFILL" = true ]; then
    SCAN_ARGS=(--window-start "$WINDOW_START" --window-end "$WINDOW_END" --json)
  else
    ISSUES_FOR_LIVE="$WEBSITE_DIR/insights/.issues.json"
    OPEN_PRS_CACHE="$(fetch_open_website_prs)"
    LIVE_WINDOW_JSON="$(
      printf '%s' "$OPEN_PRS_CACHE" | \
      PYTHONPATH="$RADAR_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BRIEF" \
        "$RADAR_DIR/src/weekly_window.py" \
        resolve-live \
        --issues "$ISSUES_FOR_LIVE" \
        --today "$DATE" \
        --open-prs 2>&1
    )" || fail "解析 live 扫描窗口失败: $LIVE_WINDOW_JSON"
    LIVE_WINDOW_ANCHORED="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print("true" if json.load(sys.stdin).get("anchored") else "false")')"
    if [ "$LIVE_WINDOW_ANCHORED" = true ]; then
      LIVE_WINDOW_START="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin)["start"])')"
      LIVE_WINDOW_END="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin)["end"])')"
      LIVE_WINDOW_DAYS="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin)["days"])')"
      LIVE_PREVIOUS_WEEK="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin).get("previous_week",""))')"
      LIVE_PREVIOUS_WEEK_SOURCE="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin).get("anchor_source",""))')"
      LIVE_PREVIOUS_PR_NUM="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; v=json.load(sys.stdin).get("previous_pr_number"); print("" if v is None else v)')"
      LIVE_WINDOW_EXTENDED="$(printf '%s' "$LIVE_WINDOW_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print("true" if json.load(sys.stdin).get("extended") else "false")')"
      SCAN_ARGS=(--window-start "$LIVE_WINDOW_START" --window-end "$LIVE_WINDOW_END" --live-window --json)
      if [ "$LIVE_PREVIOUS_WEEK_SOURCE" = "open_pr" ]; then
        echo "  实时扫描窗口: ${LIVE_WINDOW_START} 至 ${LIVE_WINDOW_END}（${LIVE_WINDOW_DAYS} 天，锚定未合并 PR ${LIVE_PREVIOUS_WEEK:-无周号}${LIVE_PREVIOUS_PR_NUM:+ #${LIVE_PREVIOUS_PR_NUM}}）"
      else
        echo "  实时扫描窗口: ${LIVE_WINDOW_START} 至 ${LIVE_WINDOW_END}（${LIVE_WINDOW_DAYS} 天，锚定上一期 ${LIVE_PREVIOUS_WEEK:-无周号}）"
      fi
      if [ "$LIVE_WINDOW_EXTENDED" = true ]; then
        warn "本期实时扫描窗口为 ${LIVE_WINDOW_DAYS} 天（超过常规 7 天），将照实覆盖并在 PR 正文注明"
      fi
    else
      SCAN_ARGS=(--days 7 --json)
      warn "未从 ${ISSUES_FOR_LIVE} 读取到上一期 date_end，回退为默认 7 天 live 窗口"
    fi
  fi
  X_ENABLED=false
  X_HAS_BEARER=false
  X_SAMPLE_ACCOUNT="OpenAI"
  X_RSSHUB_URLS=()
  prepare_scan_health_overrides
  persist_degrade_reasons
  if [ ${#AUTO_DEGRADE_ARGS[@]} -gt 0 ]; then
    SCAN_ARGS+=("${AUTO_DEGRADE_ARGS[@]}")
  fi
  # 周刊扫描只读官网 main 最新观测台快照用于写稿提示，不再重复抓 14 源或覆写官网快照
  WEBSITE_SNAPSHOT_FILE="$WEBSITE_DIR/insights/.halflife_snapshot.json"
  if [ -f "$WEBSITE_SNAPSHOT_FILE" ]; then
    SCAN_ARGS+=(--halflife-snapshot-file "$WEBSITE_SNAPSHOT_FILE")
  else
    SCAN_ARGS+=(--no-benchmarks --no-ats --no-marketplace)
  fi
  if [ "$WITH_RECIPE" = true ]; then
    SCAN_ARGS+=(--recipe --recipe-limit 5)
  fi

  set +e
  "$VENV/python" src/main_intel.py "${SCAN_ARGS[@]}" 2>&1 | tee "$REPORTS/radar_scan.log"
  PIPE_STATUS=("${PIPESTATUS[@]}")
  SCAN_STATUS=${PIPE_STATUS[0]}
  TEE_STATUS=${PIPE_STATUS[1]}
  set -e

  if [ "$TEE_STATUS" -ne 0 ]; then
    warn "扫描日志写入异常（tee exit=${TEE_STATUS}），继续检查核心产物"
  fi

  PROMPT_FILE="$REPORTS/intel_report_${DATE}_insights_prompt.md"
  if [ "$SCAN_STATUS" -ne 0 ]; then
    if [ -f "$PROMPT_FILE" ] && [ -f "$REPORT_JSON" ]; then
      warn "扫描命令异常退出（exit=${SCAN_STATUS}），但核心报告已生成，继续后续步骤"
    else
      warn "首轮扫描失败（exit=${SCAN_STATUS}），尝试自动降级重试"
      SCAN_RETRIED=true
      add_auto_degrade_flag "--no-x" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-semantic-scholar" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-github" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-blogs" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-gh-trending" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-reddit" "降级重试默认关闭高故障源"
      add_auto_degrade_flag "--no-kaggle" "降级重试默认关闭高故障源"
      persist_degrade_reasons
      if [ "$IS_BACKFILL" = true ]; then
        RETRY_SCAN_ARGS=(--window-start "$WINDOW_START" --window-end "$WINDOW_END" --json)
      elif [ -n "$LIVE_WINDOW_START" ]; then
        RETRY_SCAN_ARGS=(--window-start "$LIVE_WINDOW_START" --window-end "$LIVE_WINDOW_END" --live-window --json)
      else
        RETRY_SCAN_ARGS=(--days 7 --json)
      fi
      RETRY_SCAN_ARGS+=("${AUTO_DEGRADE_ARGS[@]}")
      if [ -f "$WEBSITE_DIR/insights/.halflife_snapshot.json" ]; then
        RETRY_SCAN_ARGS+=(--halflife-snapshot-file "$WEBSITE_DIR/insights/.halflife_snapshot.json")
      else
        RETRY_SCAN_ARGS+=(--no-benchmarks --no-ats --no-marketplace)
      fi
      if [ "$WITH_RECIPE" = true ]; then
        RETRY_SCAN_ARGS+=(--recipe --recipe-limit 5)
      fi
      set +e
      "$VENV/python" src/main_intel.py "${RETRY_SCAN_ARGS[@]}" 2>&1 | tee "$REPORTS/radar_scan.retry.log"
      PIPE_STATUS=("${PIPESTATUS[@]}")
      SCAN_STATUS=${PIPE_STATUS[0]}
      TEE_STATUS=${PIPE_STATUS[1]}
      set -e
      if [ "$TEE_STATUS" -ne 0 ]; then
        warn "重试日志写入异常（tee exit=${TEE_STATUS}）"
      fi
      if [ "$SCAN_STATUS" -ne 0 ] && { [ ! -f "$PROMPT_FILE" ] || [ ! -f "$REPORT_JSON" ]; }; then
        fail "扫描失败（自动降级重试后仍未生成核心报告，exit=${SCAN_STATUS}）"
      fi
      warn "已通过自动降级重试继续后续步骤"
    fi
  fi

  [ -d "$REPORTS" ] || fail "扫描完成但数据目录不存在: $REPORTS"
  echo -e "${GREEN}✓ 扫描完成${NC}"
fi

# ══════════════════════════════════════════════════════
# Step 1.5: 校验周刊日期窗口，阻止重复/重叠发刊
# ══════════════════════════════════════════════════════
step 1.5 "校验周刊日期窗口"
[ -f "$REPORT_JSON" ] || fail "缺少报告 JSON，无法校验日期窗口: $REPORT_JSON"
if [ "$SKIP_SCAN" = true ] && [ -z "$WINDOW_START" ] && [ -z "$LIVE_WINDOW_START" ]; then
  while IFS=$'\t' read -r kind value; do
    case "$kind" in
      backfill)
        if [ "$value" = "true" ]; then IS_BACKFILL=true; fi ;;
      start)
        if [ "$IS_BACKFILL" = true ]; then WINDOW_START="$value"; else LIVE_WINDOW_START="$value"; fi ;;
      end)
        if [ "$IS_BACKFILL" = true ]; then WINDOW_END="$value"; else LIVE_WINDOW_END="$value"; fi ;;
    esac
  done < <("$PYTHON_BRIEF" - "$REPORT_JSON" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
period = report.get("period") if isinstance(report.get("period"), dict) else {}
print("backfill\t%s" % ("true" if period.get("backfill") else "false"))
start = str(period.get("start") or "")[:10]
end = str(period.get("end") or "")[:10]
if start:
    print("start\t%s" % start)
if end:
    print("end\t%s" % end)
PY
  )
fi
if [ -z "$OPEN_PRS_CACHE" ]; then
  OPEN_PRS_CACHE="$(fetch_open_website_prs)"
fi
ISSUES_REGISTRY="$WEBSITE_DIR/insights/.issues.json"
if [ -f "$ISSUES_REGISTRY" ] || [ "$OPEN_PRS_CACHE" != "[]" ]; then
  WINDOW_CHECK_OUTPUT="$(
    printf '%s' "$OPEN_PRS_CACHE" | \
    PYTHONPATH="$RADAR_DIR/src:$RADAR_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BRIEF" \
      "$RADAR_DIR/src/weekly_window.py" \
      check-overlap \
      --report "$REPORT_JSON" \
      --issues "$ISSUES_REGISTRY" \
      --open-prs 2>&1
  )" || fail "报告日期窗口与已有周刊或未合并发布 PR 重叠，已阻止发布: $WINDOW_CHECK_OUTPUT"
  echo "  窗口: $WINDOW_CHECK_OUTPUT"
else
  warn "官网期刊注册表不存在且无未合并发布 PR，跳过窗口去重: $ISSUES_REGISTRY"
fi

# ══════════════════════════════════════════════════════
# Step 2: Claude Code 分析洞察
# ══════════════════════════════════════════════════════
INSIGHTS_FILE="$REPORTS/intel_report_${DATE}_insights.md"

if [ -f "$INSIGHTS_FILE" ] && [ "$SKIP_SCAN" = true ]; then
  warn "洞察文件已存在，跳过分析"
else
  step 2 "API 分析洞察（不走 Claude Code CLI，避免 OAuth 冲突）"

  PROMPT_FILE="$REPORTS/intel_report_${DATE}_insights_prompt.md"
  [ -f "$PROMPT_FILE" ] || fail "缺少 insights_prompt.md"

  "$VENV/python" "$RADAR_DIR/analyze_insights.py" \
    --date "$DATE" \
    --radar-dir "$RADAR_DIR" \
    --website-dir "$WEBSITE_DIR" \
    2>&1 | tee "$REPORTS/insights_analysis.log"

  [ -f "$INSIGHTS_FILE" ] || fail "分析脚本未生成 insights 文件"
  echo -e "${GREEN}✓ 洞察分析完成（$(wc -c < "$INSIGHTS_FILE") 字节）${NC}"
fi

# ══════════════════════════════════════════════════════
# Step 2.5: 成稿确定性质量核对（硬红线仍阻断；重试后仅剩软告警开 Draft PR + needs-human）
# ══════════════════════════════════════════════════════
step 2.5 "确定性核对洞察正文"
VERIFY_FEEDBACK="$REPORTS/verify_feedback.txt"
VERIFY_RETRIED=false
DRAFT_PR=false
PR_NEEDS_HUMAN=false
rm -f "$VERIFY_FEEDBACK" "$VERIFY_INITIAL_FEEDBACK" "$VERIFY_WARNINGS" "$VERIFY_SOFT_WARNINGS" \
  "$REPORTS/insights_analysis.retry.log" "$REPORTS/verify_insights.log" "$REPORTS/verify_insights.retry.log"
if ! "$VENV/python" "$RADAR_DIR/verify_insights.py" \
  --date "$DATE" \
  --radar-dir "$RADAR_DIR" \
  --website-dir "$WEBSITE_DIR" \
  --feedback-out "$VERIFY_FEEDBACK" \
  --warnings-out "$VERIFY_WARNINGS" \
  2>&1 | tee "$REPORTS/verify_insights.log"; then
  warn "洞察正文确定性核对未通过，带上报错反馈重试生成一次..."
  VERIFY_RETRIED=true
  if [ -f "$VERIFY_FEEDBACK" ]; then
    cp "$VERIFY_FEEDBACK" "$VERIFY_INITIAL_FEEDBACK"
  fi
  PROMPT_FILE="$REPORTS/intel_report_${DATE}_insights_prompt.md"
  [ -f "$PROMPT_FILE" ] || fail "核对失败且缺少 insights_prompt.md，无法重试"

  "$VENV/python" "$RADAR_DIR/analyze_insights.py" \
    --date "$DATE" \
    --radar-dir "$RADAR_DIR" \
    --website-dir "$WEBSITE_DIR" \
    --feedback-file "$VERIFY_FEEDBACK" \
    2>&1 | tee "$REPORTS/insights_analysis.retry.log"

  set +e
  "$VENV/python" "$RADAR_DIR/verify_insights.py" \
    --date "$DATE" \
    --radar-dir "$RADAR_DIR" \
    --website-dir "$WEBSITE_DIR" \
    --feedback-out "$VERIFY_FEEDBACK" \
    --warnings-out "$VERIFY_WARNINGS" \
    --allow-soft-warnings \
    --soft-warnings-out "$VERIFY_SOFT_WARNINGS" \
    2>&1 | tee "$REPORTS/verify_insights.retry.log"
  VERIFY_RETRY_RC=${PIPESTATUS[0]}
  set -e

  if [ "$VERIFY_RETRY_RC" -eq 0 ]; then
    echo -e "${GREEN}✓ 重试后洞察正文核对通过${NC}"
  elif [ "$VERIFY_RETRY_RC" -eq 3 ]; then
    DRAFT_PR=true
    PR_NEEDS_HUMAN=true
    AUTO_MERGE=false
    warn "重试后无硬红线，仅剩软告警；将继续生成页面并创建 Draft PR + needs-human（绝不自动合并）"
  else
    fail "洞察正文确定性核对重试后仍存在硬红线问题（exit=${VERIFY_RETRY_RC}），已阻止生成页面和创建 PR"
  fi
fi

# ══════════════════════════════════════════════════════
# Step 3: 计算周号 + 提取标题
# ══════════════════════════════════════════════════════
step 3 "计算周号 + 提取标题"

if [ "$WEEK" = "auto" ]; then
  ISSUES_MAX_WEEK=$(WEBSITE_DIR="$WEBSITE_DIR" DATE="$DATE" "$PYTHON_BRIEF" -c '
import json, pathlib, os
issues_path = pathlib.Path(os.environ["WEBSITE_DIR"]) / "insights/.issues.json"
if issues_path.exists():
    issues = json.loads(issues_path.read_text(encoding="utf-8"))
    max_w = max(int(i["week"][1:]) for i in issues) if issues else 0
    print(max_w)
else:
    from datetime import date
    d = date.fromisoformat(os.environ["DATE"])
    print(d.isocalendar()[1] - 1)
' 2>/dev/null) || {
    warn "周号基线读取失败，使用 ISO 周号"
    ISSUES_MAX_WEEK=$(( $(date +%V | sed 's/^0//') - 1 ))
  }

  if [ -z "$OPEN_PRS_CACHE" ]; then
    OPEN_PRS_CACHE="$(fetch_open_website_prs)"
  fi
  OPEN_PRS_FOR_WEEK="$OPEN_PRS_CACHE"

  WEEK_INFO_JSON="$(
    printf '%s' "$OPEN_PRS_FOR_WEEK" | \
    PYTHONPATH="$RADAR_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BRIEF" \
      "$RADAR_DIR/src/publish_pr_policy.py" \
      resolve-week \
      --issues-max-week "$ISSUES_MAX_WEEK" \
      --date "$DATE" \
      --week-offset "$WEEK_OFFSET" 2>/dev/null \
      || printf '{"week":"W%s","earlier_open_prs":[]}' "$((ISSUES_MAX_WEEK + 1 + WEEK_OFFSET))"
  )"
  WEEK="$(printf '%s' "$WEEK_INFO_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; print(json.load(sys.stdin)["week"])')"
  EARLIER_OPEN_NOTE="$(printf '%s' "$WEEK_INFO_JSON" | "$PYTHON_BRIEF" -c 'import json,sys; prs=json.load(sys.stdin).get("earlier_open_prs") or []; print(", ".join("{}({})".format(p["week"], p["url"]) for p in prs))')"
  echo "  周号: ${WEEK}（自动计算，main 基线 W${ISSUES_MAX_WEEK}）"
  if [ -n "$EARLIER_OPEN_NOTE" ]; then
    warn "检测到前序周刊 PR 仍未合并，已顺延本周周号避免漏发: ${EARLIER_OPEN_NOTE}"
  fi
else
  echo "  周号: ${WEEK}（手动指定）"
fi

if [ -z "$TITLE" ]; then
  # 取第一条没有落入「事件｜人类判断」槽位的候选；否则用 1.1 发现本身。
  TITLE=$(
    PYTHONPATH="$RADAR_DIR/src${PYTHONPATH:+:$PYTHONPATH}" \
    INSIGHTS_FILE="$INSIGHTS_FILE" \
    "$PYTHON_BRIEF" -c "
import os
from pathlib import Path
from insight_titles import select_issue_title
text = Path(os.environ['INSIGHTS_FILE']).read_text(encoding='utf-8')
print(select_issue_title(text))
"
  )
  echo "  标题: ${TITLE}（自动提取）"
else
  echo "  标题: ${TITLE}（手动指定）"
fi

# ══════════════════════════════════════════════════════
# Step 4: 生成页面
# ══════════════════════════════════════════════════════
step 4 "生成周刊页面"

cd "$WEBSITE_DIR"
if [ -n "$(git status --porcelain --untracked-files=normal 2>/dev/null)" ]; then
  warn "官网仓库存在未提交改动，跳过 git pull，直接使用本地脚本与数据生成"
else
  git pull --rebase --quiet 2>&1 || warn "git pull 失败，使用本地版本继续"
fi

# 统一标题分隔符：全角｜→ 半角 |（generate_brief.py 按半角解析）
TITLE_NORM=$(echo "$TITLE" | sed 's/｜/ | /g')

# 防止历史 resume 产物中的 halflife_snapshot.json 让 generate_brief.py 覆写官网快照
SNAPSHOT_BEFORE_BRIEF=""
if [ -f "$WEBSITE_DIR/insights/.halflife_snapshot.json" ]; then
  SNAPSHOT_BEFORE_BRIEF="$(mktemp "${TMPDIR:-/tmp}/knowlyr-snapshot-keep.XXXXXX")"
  cp "$WEBSITE_DIR/insights/.halflife_snapshot.json" "$SNAPSHOT_BEFORE_BRIEF"
fi

"$PYTHON_BRIEF" scripts/generate_brief.py \
  --date "$DATE" \
  --week "$WEEK" \
  --title "$TITLE_NORM" \
  --radar-data "$RADAR_DIR/data/reports"

if [ -n "$SNAPSHOT_BEFORE_BRIEF" ] && [ -f "$SNAPSHOT_BEFORE_BRIEF" ]; then
  if ! cmp -s "$SNAPSHOT_BEFORE_BRIEF" "$WEBSITE_DIR/insights/.halflife_snapshot.json" 2>/dev/null; then
    cp "$SNAPSHOT_BEFORE_BRIEF" "$WEBSITE_DIR/insights/.halflife_snapshot.json"
    warn "已恢复官网 insights/.halflife_snapshot.json（周刊流程禁止覆写观测台快照）"
  fi
  rm -f "$SNAPSHOT_BEFORE_BRIEF"
fi

echo -e "${GREEN}✓ 页面生成完成${NC}"

# ══════════════════════════════════════════════════════
# Step 4.5: 翻译英文版
# ══════════════════════════════════════════════════════
step 4.5 "翻译英文版"

cd "$WEBSITE_DIR"
rm -f "$REPORTS/translate_en.log"
"$PYTHON_BRIEF" scripts/translate.py --file "${YEAR}-${WEEK}.json" 2>&1 | tee "$REPORTS/translate_en.log" || {
  fail "英文 context 翻译失败，已停止创建不完整 PR"
}
"$PYTHON_BRIEF" scripts/translate.py --file .issues.json 2>&1 | tee -a "$REPORTS/translate_en.log" || {
  fail "英文 issues 翻译失败，已停止创建不完整 PR"
}

[ -f "data/i18n/en/contexts/${YEAR}-${WEEK}.json" ] \
  || fail "英文 context 文件未生成: data/i18n/en/contexts/${YEAR}-${WEEK}.json"
[ -f "data/i18n/en/issues.json" ] \
  || fail "英文 issues 文件未生成: data/i18n/en/issues.json"

# 翻译发生在 generate_brief 之后，需刷新英文详情页、双语分享图、首页入口与 llms 产物
step 4.6 "刷新英文页、英文分享图/二维码与 llms 产物"
cd "$WEBSITE_DIR"
"$PYTHON_BRIEF" scripts/build.py --no-fetch --lang en insights 2>&1 || {
  fail "英文洞察页重建失败"
}
"$PYTHON_BRIEF" - "$YEAR" "$WEEK" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from generate_brief import generate_og_image, generate_qr_image

year, week = sys.argv[1], sys.argv[2]
en_ctx_path = Path(f"data/i18n/en/contexts/{year}-{week}.json")
zh_ctx_path = Path(f"insights/.contexts/{year}-{week}.json")
en_ctx = json.loads(en_ctx_path.read_text(encoding="utf-8"))
zh_ctx = json.loads(zh_ctx_path.read_text(encoding="utf-8"))
og_ctx = {
    "year": year,
    "week": week,
    "title": en_ctx.get("title") or zh_ctx.get("title", ""),
    "date_end": en_ctx.get("date_end") or zh_ctx.get("date_end", ""),
}
og_en = generate_og_image(og_ctx, lang="en")
qr_en = generate_qr_image(og_ctx, lang="en")
if not og_en or not Path(og_en).exists():
    raise SystemExit(f"英文 OG 图生成失败: assets/imgs/og/{year}-{week}-en.png")
if not qr_en or not Path(qr_en).exists():
    raise SystemExit(f"英文二维码生成失败: assets/imgs/qr/{year}-{week}-en.png")
print(f"  ✓ 英文 OG 封面 → assets/imgs/og/{year}-{week}-en.png")
print(f"  ✓ 英文二维码   → assets/imgs/qr/{year}-{week}-en.png")
PY
"$PYTHON_BRIEF" scripts/build.py --no-fetch --lang en pages 2>&1 || {
  fail "英文主站页面重建失败"
}
"$PYTHON_BRIEF" scripts/build.py --no-fetch llms 2>&1 || {
  fail "llms.txt / llms-full.txt / llms-manifest.json 生成失败"
}
"$PYTHON_BRIEF" scripts/build.py --no-fetch --check 2>&1 || {
  fail "官网数据一致性校验失败"
}

for required_asset in \
  "assets/imgs/og/${YEAR}-${WEEK}.png" \
  "assets/imgs/og/${YEAR}-${WEEK}-en.png" \
  "assets/imgs/qr/${YEAR}-${WEEK}.png" \
  "assets/imgs/qr/${YEAR}-${WEEK}-en.png" \
  "llms.txt" \
  ".well-known/llms.txt" \
  "llms-full.txt" \
  "llms-manifest.json"; do
  [ -f "$WEBSITE_DIR/$required_asset" ] || fail "缺少必需发刊产物: $WEBSITE_DIR/$required_asset"
done

# ══════════════════════════════════════════════════════
# Step 5: 部署
# ══════════════════════════════════════════════════════
if [ "$SKIP_DEPLOY" = true ]; then
  warn "跳过部署（--skip-deploy）"
else
  step 5 "PR 发布 + 部署"

  cd "$WEBSITE_DIR"
  PUBLISH_CHANGED=false
  publish_via_pr "$YEAR" "$WEEK" "$TITLE"

  if [ "$AUTO_MERGE" != true ]; then
    warn "PR 已创建，等待官网 review / Merge Controller；本次不做线上校验或飞书群发布通知（私聊待审提醒已在 PR 创建后尝试发送）"
  elif [ "$PUBLISH_CHANGED" = true ]; then
    STATUS="$(wait_for_http_200 "https://knowlyr.com/insights/${YEAR}-${WEEK}.html" 12 5 || true)"
    if [ "$STATUS" = "200" ]; then
      LIVE_CHECK_OK=true
      echo -e "${GREEN}✓ 部署完成！https://knowlyr.com/insights/${YEAR}-${WEEK}.html${NC}"
    else
      fail "Deploy workflow(${DEPLOY_RUN_ID:-unknown}) 已完成，但线上检查在重试后仍返回 ${STATUS}"
    fi
  else
    warn "本次无源数据变更，跳过线上校验与飞书通知"
  fi

  # Step 6: 飞书通知
  if [ "$PUBLISH_CHANGED" = true ] && [ "$LIVE_CHECK_OK" = true ]; then
    step 6 "飞书群通知"
    if [ -f "$RADAR_DIR/notify_feishu.sh" ]; then
      bash "$RADAR_DIR/notify_feishu.sh" "$WEEK" "$TITLE" "$DATE"
    else
      warn "notify_feishu.sh 不存在，跳过通知"
    fi
  fi
fi

echo ""
echo "═══════════════════════════════════════════════════"
if [ "$AUTO_MERGE" = true ] && [ "$SKIP_DEPLOY" = false ]; then
  echo -e "  ${GREEN}✅ 全流程完成！${NC}"
else
  echo -e "  ${GREEN}✅ 内容生成完成，等待官网 PR 治理流程${NC}"
fi
echo "  日期: $DATE  周号: $WEEK"
echo "  标题: $TITLE"
echo "  链接: https://knowlyr.com/insights/${YEAR}-${WEEK}.html"
echo "═══════════════════════════════════════════════════"
