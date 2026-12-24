"""Unit tests for P0-3 end-to-end production /insights/ freshness watch & alert cards."""

from __future__ import annotations

from datetime import datetime, timezone

from insights_pr_watch import (
    build_freshness_alert_card,
    build_observatory_alert_card,
    build_pr_opened_card,
    evaluate_production_freshness,
)


def _sample_manifest(
    *,
    snapshot_date: str = "2026-12-23",
    weekly_week: str = "2026-W42",
    weekly_end: str = "2026-12-19",
    extra_obs: dict | None = None,
) -> dict:
    obs = {
        "snapshot_date": snapshot_date,
        "latest_eval_date": "2026-12-22",
        "sources_count": 12,
    }
    if extra_obs:
        obs.update(extra_obs)
    return {
        "version": 2,
        "updated_at": snapshot_date,
        "observatory": obs,
        "latest_insight": {
            "week": weekly_week,
            "date_end": weekly_end,
        },
    }


def test_freshness_healthy_and_manifest_missing_source_fields_gracefully_compatible() -> None:
    now = datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc)  # 2026-12-24 10:00 BJ
    live = _sample_manifest(snapshot_date="2026-12-20", weekly_end="2026-12-19")
    main = _sample_manifest(snapshot_date="2026-12-20", weekly_end="2026-12-19")

    # Even without sources_ok_count/degraded_sources/oldest_source_date and without main_snapshot -> compatible!
    res = evaluate_production_freshness(live, main_manifest=main, main_snapshot=None, now=now)
    assert res["ok"] is True
    assert res["severity"] == "ok"
    assert res["alerts"] == []
    assert res["metrics"]["manifest_has_source_health_fields"] is False
    assert any("尚未包含" in n for n in res["notes"])


def test_freshness_snapshot_warn_and_critical_and_weekly_stale() -> None:
    now = datetime(2026, 12, 30, 2, 0, tzinfo=timezone.utc)  # 2026-12-30 10:00 BJ

    # 6 days old snapshot (>5 warn, <=8) + 11 days old weekly (>9 warn)
    res_warn = evaluate_production_freshness(
        _sample_manifest(snapshot_date="2026-12-24", weekly_end="2026-12-19"),
        now=now,
    )
    assert res_warn["ok"] is False
    assert res_warn["severity"] == "warning"
    codes = {a["code"] for a in res_warn["alerts"]}
    assert "SNAPSHOT_STALE_WARNING" in codes
    assert "WEEKLY_STALE" in codes

    card_warn = build_freshness_alert_card(res_warn)
    assert card_warn["header"]["template"] == "orange"

    # 10 days old snapshot (>8 critical)
    res_crit = evaluate_production_freshness(
        _sample_manifest(snapshot_date="2026-12-20", weekly_end="2026-12-19"),
        now=now,
    )
    assert res_crit["ok"] is False
    assert res_crit["severity"] == "critical"
    assert any(a["code"] == "SNAPSHOT_STALE_CRITICAL" for a in res_crit["alerts"])
    card_crit = build_freshness_alert_card(res_crit)
    assert card_crit["header"]["template"] == "red"


def test_freshness_detects_single_source_degraded_over_7_days_via_manifest_and_snapshot_fallback() -> None:
    now = datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc)

    # Path A: manifest itself carries degraded_sources
    live_with_health = _sample_manifest(
        snapshot_date="2026-12-24",
        weekly_end="2026-12-19",
        extra_obs={
            "sources_ok_count": 11,
            "oldest_source_date": "2026-12-10",
            "degraded_sources": [
                {
                    "source": "swe_rebench_v2",
                    "last_success_date": "2026-12-10",
                    "degrade_reason": "contract_mismatch:missing_rsc_chunks",
                }
            ],
        },
    )
    res_a = evaluate_production_freshness(live_with_health, now=now)
    assert res_a["ok"] is False
    assert any(
        a["code"] == "SOURCE_DEGRADED_TOO_LONG" and a.get("source") == "swe_rebench_v2"
        for a in res_a["alerts"]
    )

    # Path B: manifest lacks source health fields -> falls back to main_snapshot
    live_legacy = _sample_manifest(snapshot_date="2026-12-24", weekly_end="2026-12-19")
    main_snap = {
        "snapshot_date": "2026-12-24",
        "source_health": {
            "sources": {
                "terminal_bench": {
                    "status": "degraded_fallback",
                    "is_stale_fallback": True,
                    "last_success_date": "2026-12-08",
                    "degrade_reason": "HTTP 503",
                }
            }
        },
    }
    res_b = evaluate_production_freshness(live_legacy, main_snapshot=main_snap, now=now)
    assert res_b["ok"] is False
    assert any(
        a["code"] == "SOURCE_DEGRADED_TOO_LONG" and a.get("source") == "terminal_bench"
        for a in res_b["alerts"]
    )


def test_freshness_detects_production_lagging_behind_website_main() -> None:
    now = datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc)
    live = _sample_manifest(snapshot_date="2026-12-20", weekly_week="2026-W42", weekly_end="2026-12-19")
    main = _sample_manifest(snapshot_date="2026-12-24", weekly_week="2026-W43", weekly_end="2026-12-24")

    res = evaluate_production_freshness(live, main_manifest=main, now=now)
    assert res["ok"] is False
    assert res["severity"] == "critical"
    codes = {a["code"] for a in res["alerts"]}
    assert "DEPLOY_LAG_SNAPSHOT" in codes
    assert "DEPLOY_LAG_WEEKLY" in codes


def test_observatory_and_draft_pr_alert_cards() -> None:
    card_anomaly = build_observatory_alert_card(
        run_url="https://github.com/liuxiaotong/ai-dataset-radar/actions/runs/123",
        run_id="123",
        summary={
            "gate_report": {
                "hard_block_reasons": [],
                "anomaly_reasons": ["ATS 招聘岗位数单次暴跌 -58.3%（120 → 50，阈值 -50%）"],
            },
            "pr_result": {"pr_url": "https://github.com/liuxiaotong/knowlyr-website/pull/999"},
        },
    )
    assert card_anomaly["header"]["template"] == "orange"
    assert "needs-human" in card_anomaly["header"]["title"]["content"]

    card_draft = build_pr_opened_card(
        week="W43",
        title="测试标题",
        pr_url="https://github.com/liuxiaotong/knowlyr-website/pull/1000",
        report_date="2026-12-26",
        summary={
            "is_draft": True,
            "soft_warnings": ["[UPDATED_AS_NEW_RELEASE] 某条目日期归属存疑"],
        },
    )
    assert card_draft["header"]["template"] == "orange"
    assert "Draft PR" in card_draft["header"]["title"]["content"]


def test_freshness_reads_source_id_from_website_manifest_degraded_sources() -> None:
    """Website llms-manifest.json writes degraded_sources entries keyed by source_id."""
    now = datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc)
    live = _sample_manifest(
        snapshot_date="2026-12-24",
        weekly_end="2026-12-19",
        extra_obs={
            "sources_ok_count": 11,
            "oldest_source_date": "2026-12-10",
            "degraded_sources": [
                {
                    "source_id": "swe_rebench_v2",
                    "last_success_date": "2026-12-10",
                    "degrade_reason": "contract_mismatch:missing_rsc_chunks",
                }
            ],
        },
    )
    res = evaluate_production_freshness(live, now=now)
    assert res["ok"] is False
    assert any(
        a["code"] == "SOURCE_DEGRADED_TOO_LONG" and a.get("source") == "swe_rebench_v2"
        for a in res["alerts"]
    )
    assert not any(a.get("source") == "unknown" for a in res["alerts"])
