"""Unit tests for P1 radar hardening: Sentinel 10-token probe, hard/soft verifier split,
Draft PR body generation, and upstream HTML contract tests for fragile benchmark sources."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import analyze_insights
import verify_insights
from insights_verifier import (
    HARD_VIOLATION_CODES,
    SOFT_VIOLATION_CODES,
    Violation,
    classify_violation_severity,
    split_violations_by_severity,
)
from publish_pr_body import build_pr_review_artifacts
from scrapers.benchmarks.generational_anchors import (
    GenerationalAnchorsScraper,
    diagnose_mcpmark_verified_html,
    diagnose_swe_rebench_html,
)
from scrapers.benchmarks.terminal_bench import (
    TerminalBenchScraper,
    diagnose_terminal_bench_html_contract,
)


# ---------------------------------------------------------------------------
# 1. Sentinel Codex 10-token light probe (fail fast <= 5s, zero secret leaks)
# ---------------------------------------------------------------------------


def test_sentinel_probe_success_and_fast_failure_without_secret_leak() -> None:
    cfg = [
        {
            "provider": "openai_compatible",
            "base_url": "https://sentinel.knowlyr.com/v1",
            "api_key": "kly-proxy-test-placeholder",
            "model": "gpt-6.1-sol",
            "source": "Codex route (https://sentinel.knowlyr.com/v1)",
        }
    ]

    with patch.object(analyze_insights, "_openai_chat_completion", return_value="OK") as mock_call:
        ok, detail = analyze_insights.probe_sentinel_codex(cfg, timeout=5.0, max_tokens=10)
        assert ok is True
        assert "gpt-6.1-sol" in detail
        _, kwargs = mock_call.call_args
        assert kwargs["max_tokens"] == 10
        assert kwargs["timeout"] == 5.0

    # Failure must sanitize bearer key and return False cleanly
    with patch.object(
        analyze_insights,
        "_openai_chat_completion",
        side_effect=RuntimeError("403 Forbidden for key kly-proxy-test-placeholder"),
    ):
        ok_fail, detail_fail = analyze_insights.probe_sentinel_codex(cfg, timeout=5.0)
        assert ok_fail is False
        assert "kly-proxy-test-placeholder" not in detail_fail
        assert "***" in detail_fail

    # Missing config -> fails immediately
    ok_empty, detail_empty = analyze_insights.probe_sentinel_codex([])
    assert ok_empty is False
    assert "未配置" in detail_empty


# ---------------------------------------------------------------------------
# 2. Verifier hard vs. soft split & verify_insights.py exit code 3 (Draft PR)
# ---------------------------------------------------------------------------


def test_verifier_severity_split_and_cli_allow_soft_warnings(tmp_path: Path) -> None:
    assert classify_violation_severity("EMPTY_INSIGHTS") == "hard"
    assert classify_violation_severity("MISSING_STRUCTURE") == "hard"
    assert classify_violation_severity("FORBIDDEN_COMPANY_IN_DEMAND_SECTION") == "hard"
    assert classify_violation_severity("FORBIDDEN_INTERNAL_TONE") == "hard"
    assert classify_violation_severity("UNVERIFIED_IDENTIFIER") == "hard"
    assert classify_violation_severity("UNVERIFIED_ARXIV_ID") == "hard"
    assert classify_violation_severity("UNKNOWN_FUTURE_CODE") == "hard"  # fail-safe

    assert classify_violation_severity("UPDATED_AS_NEW_RELEASE") == "soft"
    assert classify_violation_severity("OLDER_30D_CUMULATIVE_DOWNLOAD") == "soft"
    assert classify_violation_severity("OLDER_30D_UNQUALIFIED_DOWNLOAD") == "soft"
    assert classify_violation_severity("SERIES_ABBREVIATION_IDENTIFIER") == "soft"
    assert classify_violation_severity("DUPLICATE_RECENT_IDENTIFIER") == "soft"
    assert HARD_VIOLATION_CODES.isdisjoint(SOFT_VIOLATION_CODES)

    hard, soft = split_violations_by_severity(
        [
            Violation("UNVERIFIED_IDENTIFIER", "fake"),
            Violation("UPDATED_AS_NEW_RELEASE", "date ambiguity"),
        ]
    )
    assert len(hard) == 1 and len(soft) == 1

    # End-to-end CLI test: draft with ONLY soft violation (UPDATED_AS_NEW_RELEASE)
    report_path = tmp_path / "intel_report_2026-12-26.json"
    report_path.write_text(
        json.dumps(
            {
                "period": {"start": "2026-12-19", "end": "2026-12-26"},
                "datasets": [
                    {
                        "id": "nvidia/Old-Dataset",
                        "source": "huggingface",
                        "created_at": "2026-08-01",
                        "last_modified": "2026-12-22",
                        "activity_type": "updated",
                        "downloads": 1000,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    soft_only_md = tmp_path / "soft_only.md"
    soft_only_md.write_text(
        """### 1. 关键发现

#### 1.1 `nvidia/Old-Dataset` 本周发布引发关注 [P0]

- **详情**：`nvidia/Old-Dataset` 本周发布，近 30 天下载 1,000 次。

### 3.1 数据需求信号

| 数据类型 | 需求信号 | 需求强度 |
| --- | --- | --- |
| 代码 | `nvidia/Old-Dataset` | 强 |
""",
        encoding="utf-8",
    )
    fb_file = tmp_path / "feedback.txt"
    sw_file = tmp_path / "soft_warnings.txt"

    # Pass 1 (without --allow-soft-warnings) -> exit 1 so LLM gets 1 retry chance
    rc1 = verify_insights.main(
        [
            "--insights",
            str(soft_only_md),
            "--report-json",
            str(report_path),
            "--feedback-out",
            str(fb_file),
        ]
    )
    assert rc1 == 1
    assert fb_file.is_file()

    # Pass 2 (with --allow-soft-warnings) -> exit 3 (Draft PR + needs-human)
    rc2 = verify_insights.main(
        [
            "--insights",
            str(soft_only_md),
            "--report-json",
            str(report_path),
            "--feedback-out",
            str(fb_file),
            "--allow-soft-warnings",
            "--soft-warnings-out",
            str(sw_file),
        ]
    )
    assert rc2 == verify_insights.EXIT_SOFT_WARNINGS_ONLY
    assert sw_file.is_file()
    assert "UPDATED_AS_NEW_RELEASE" in sw_file.read_text(encoding="utf-8")

    # Hard red-line (fabricated ID) MUST still exit 1 even with --allow-soft-warnings
    hard_md = tmp_path / "hard_fail.md"
    hard_md.write_text(
        soft_only_md.read_text(encoding="utf-8") + "\n额外引用 `openai/Completely-Fabricated-Bench`。\n",
        encoding="utf-8",
    )
    rc_hard = verify_insights.main(
        [
            "--insights",
            str(hard_md),
            "--report-json",
            str(report_path),
            "--allow-soft-warnings",
            "--soft-warnings-out",
            str(sw_file),
        ]
    )
    assert rc_hard == 1


def test_publish_pr_body_renders_soft_warning_draft_pr_metadata(tmp_path: Path) -> None:
    report_path = tmp_path / "intel_report_2026-12-26.json"
    report_path.write_text(json.dumps({"period": {"start": "2026-12-19", "end": "2026-12-26"}}), encoding="utf-8")
    body, summary = build_pr_review_artifacts(
        week="W43",
        report_date="2026-12-26",
        reports_dir=tmp_path,
        report_json_path=report_path,
        soft_warnings=["[UPDATED_AS_NEW_RELEASE] `nvidia/Old-Dataset` 日期归属存疑"],
        is_draft=True,
    )
    assert "软告警转 Draft PR" in body
    assert "needs-human" in body
    assert summary["is_draft"] is True
    assert summary["needs_attention"] is True
    assert len(summary["soft_warnings"]) == 1


# ---------------------------------------------------------------------------
# 3. Fragile upstream HTML contract tests (SWE-rebench V2 / MCPMark / Terminal-Bench)
# ---------------------------------------------------------------------------


def test_swe_rebench_v2_html_contract_variants() -> None:
    # Missing Next.js RSC wrapper
    parsed, reason = diagnose_swe_rebench_html("<html><body>Moved to CSR</body></html>")
    assert parsed is None
    assert reason == "contract_mismatch:swe_rebench_missing_rsc_chunks"

    # RSC present, but rangeStats/resolvedRate renamed upstream
    html_renamed = r'<script>self.__next_f.push([1,"{\"leaderboard\":{\"entries\":[]}}"])</script>'
    parsed2, reason2 = diagnose_swe_rebench_html(html_renamed)
    assert parsed2 is None
    assert reason2 == "contract_mismatch:swe_rebench_missing_range_stats_chunks"

    # RSC has rangeStats, but items array renamed
    html_no_items = r'<script>self.__next_f.push([1,"{\"models\":[{\"rangeStats\":{\"all\":{}}}]}"])</script>'
    parsed3, reason3 = diagnose_swe_rebench_html(html_no_items)
    assert parsed3 is None
    assert reason3 == "contract_mismatch:swe_rebench_missing_items_array"


def test_mcpmark_verified_html_contract_variants() -> None:
    parsed, reason = diagnose_mcpmark_verified_html("<html><body>No RSC</body></html>")
    assert parsed is None
    assert reason == "contract_mismatch:mcpmark_missing_rsc_chunks"

    # RSC present, but "overall" / "pass@1" schema changed
    html_changed = r'<script>self.__next_f.push([1,"{\"summary\":{\"pass_at_1\":0.9}}"])</script>'
    parsed2, reason2 = diagnose_mcpmark_verified_html(html_changed)
    assert parsed2 is None
    assert reason2 == "contract_mismatch:mcpmark_missing_overall_pass1"


def test_terminal_bench_html_contract_variants() -> None:
    disc, reason = diagnose_terminal_bench_html_contract("")
    assert disc is None
    assert reason == "contract_mismatch:terminal_bench_empty_html"

    disc2, reason2 = diagnose_terminal_bench_html_contract("<html><body>Redesigned homepage</body></html>")
    assert disc2 is None
    assert reason2 == "contract_mismatch:terminal_bench_missing_rsc_package_payload"

    disc3, reason3 = diagnose_terminal_bench_html_contract(
        '{"package":"other-org/other-bench","name":"1-0-0"}'
    )
    assert disc3 is None
    assert reason3 == "contract_mismatch:terminal_bench_package_not_found"


@pytest.mark.asyncio
async def test_fragile_scrapers_log_precise_contract_mismatch_and_keep_cached_timestamps(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Terminal-Bench: cache from 2026-12-10, then HTML contract breaks on 2026-12-24
    tb_cache = tmp_path / "tb_last_ok.json"
    tb_cache.write_text(
        json.dumps(
            {
                "status": "ok",
                "snapshot_date": "2026-12-10",
                "last_success_date": "2026-12-10",
                "as_of": "2026-12-10",
                "fetched_at": "2026-12-10T01:00:00+00:00",
                "peak_sota": 68.2,
                "display_name": "Terminal-Bench 4.1",
            }
        ),
        encoding="utf-8",
    )
    mock_http_tb = MagicMock()
    mock_http_tb.get_text = AsyncMock(return_value="<html><body>Upstream redesigned page</body></html>")
    tb_scraper = TerminalBenchScraper(http_client=mock_http_tb, cache_path=tb_cache)
    with caplog.at_level(logging.WARNING):
        fb_tb = await tb_scraper.fetch(snapshot_date="2026-12-24")
    assert fb_tb["status"] == "degraded_fallback"
    assert fb_tb["last_success_date"] == "2026-12-10"
    assert fb_tb["snapshot_date"] == "2026-12-10"
    assert fb_tb["degrade_reason"] == "contract_mismatch:terminal_bench_missing_rsc_package_payload"
    assert any("contract_mismatch:terminal_bench_missing_rsc_package_payload" in r.message for r in caplog.records)

    # 2. GenerationalAnchors: SWE-rebench & MCPMark HTML broken, AndroidWorld still OK -> preserves cached anchors' real dates
    ga_cache = tmp_path / "ga_last_ok.json"
    ga_cache.write_text(
        json.dumps(
            {
                "status": "ok",
                "snapshot_date": "2026-12-10",
                "last_success_date": "2026-12-10",
                "as_of": "2026-12-10",
                "anchors": {
                    "swe_rebench_v2": {
                        "id": "swe_rebench_v2",
                        "peak_sota": 82.67,
                        "latest_date": "2026-12-09",
                        "last_success_date": "2026-12-10",
                        "as_of": "2026-12-10",
                        "snapshot_date": "2026-12-10",
                    },
                    "mcpmark_verified": {
                        "id": "mcpmark_verified",
                        "peak_sota": 96.06,
                        "latest_date": "2026-12-09",
                        "last_success_date": "2026-12-10",
                        "as_of": "2026-12-10",
                        "snapshot_date": "2026-12-10",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    aw_csv = (
        "Leaderboard Archived (Nov 2026),,,,,,,,\n"
        "Rank,Release Date,Model,Agent,A,B,C,D,Pass@1\n"
        "1,11/2026,M1,A1,,,,,100.0%\n"
    ).encode("utf-8")

    mock_http_ga = MagicMock()

    async def _fake_get(url: str, **kwargs):
        if "swe-rebench" in url:
            return b"<html>No RSC</html>"
        if "spreadsheets" in url:
            return aw_csv
        if "mcpmark" in url:
            return b"<html>No RSC</html>"
        return None

    mock_http_ga.get = AsyncMock(side_effect=_fake_get)
    ga_scraper = GenerationalAnchorsScraper(http_client=mock_http_ga, cache_path=ga_cache)
    res_ga = await ga_scraper.fetch(snapshot_date="2026-12-24")
    assert res_ga["status"] == "degraded_fallback"
    assert res_ga["is_stale_fallback"] is True
    assert res_ga["stale_sub_anchors"] == ["mcpmark_verified", "swe_rebench_v2"]
    assert res_ga["anchors"]["androidworld"]["last_success_date"] == "2026-12-24"
    assert res_ga["anchors"]["swe_rebench_v2"]["last_success_date"] == "2026-12-10"
    assert res_ga["anchors"]["swe_rebench_v2"]["is_stale_fallback"] is True
    assert "swe_rebench_v2:contract_mismatch:swe_rebench_missing_rsc_chunks" in res_ga["degrade_reason"]
    assert "mcpmark_verified:contract_mismatch:mcpmark_missing_rsc_chunks" in res_ga["degrade_reason"]
