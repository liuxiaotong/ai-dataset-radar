"""Dedicated external sanitization and wording-discipline unit tests (Hard Constraints #1 & #2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from halflife_sanitizer import (
    assert_payload_sanitized,
    audit_payload_sanitization,
    find_forbidden_company_mentions,
)
from halflife_snapshot import build_halflife_snapshot, format_halflife_prompt_section
from insights_verifier import verify_insights_text
from main_intel import format_insights_prompt

FORBIDDEN_SAMPLES = [
    "Mercor",
    "OpenAI",
    "Anthropic",
    "DeepMind",
    "Mistral",
    "xAI",
    "SpaceX",
    "Outlier",
    "Scale",
    "Scale AI",
    "Surge AI",
    "Turing",
    "Alignerr",
]


@pytest.mark.parametrize("company", FORBIDDEN_SAMPLES)
def test_sanitizer_catches_every_forbidden_company_case_insensitively(company: str) -> None:
    for variant in (company, company.lower(), company.upper()):
        hits = find_forbidden_company_mentions(f"本周期来自 {variant} 的招聘板新增岗位")
        assert hits, f"Expected sanitizer to detect {variant!r}"


def test_sanitizer_catches_technical_ats_and_marketplace_hosts() -> None:
    for url in (
        "https://work.mercor.com/sitemap.xml",
        "https://boards-api.greenhouse.io/v1/boards/anthropic/jobs",
        "https://api.ashbyhq.com/posting-api/job-board/openai",
    ):
        assert find_forbidden_company_mentions(url, include_hosts=True)


def test_assert_payload_sanitized_rejects_nested_leaks() -> None:
    bad_payload = {
        "schema_version": "1.1",
        "demand_signals_public": {
            "ats": {
                "notes": ["New roles at OpenAI and Mercor"],
            }
        },
    }
    with pytest.raises(ValueError, match="Sanitization check failed"):
        assert_payload_sanitized(bad_payload)


@pytest.mark.parametrize("nc_token", ["BenchLM", "benchlm.ai", "BenchGap", "benchgap.net", "CC BY-NC", "cc-by-nc-4.0"])
def test_sanitizer_blocks_noncommercial_sources(nc_token: str) -> None:
    hits = find_forbidden_company_mentions(f"Data imported from {nc_token} benchmark index")
    assert hits, f"Expected sanitizer to block non-commercial source/license {nc_token!r}"
    with pytest.raises(ValueError, match="Sanitization check failed"):
        assert_payload_sanitized({"p1_benchmarks": {"source": nc_token}})


def test_pipeline_claude_prompt_has_no_forbidden_companies_or_commercial_overclaims() -> None:
    prompt_text = (ROOT / "pipeline-CLAUDE.md").read_text(encoding="utf-8")
    hits = find_forbidden_company_mentions(prompt_text, include_hosts=True)
    assert hits == [], f"pipeline-CLAUDE.md leaked forbidden company/platform names: {hits}"
    assert "### 1.5 本周半衰期与先行预警" in prompt_text
    assert "L0 先行" in prompt_text and "L3 饱和退潮" in prompt_text


def test_insights_prompt_new_halflife_section_is_strictly_sanitized() -> None:
    snapshot = build_halflife_snapshot(
        epoch_data={
            "status": "ok",
            "latest_eval_date": "2026-12-17",
            "total_parsed_curves": 76,
            "percentage_curves": 71,
            "cohort_eligible_benchmarks": 47,
            "cohort_definition": "strict_release_year",
            "cohorts": [
                {"era": "2019-2022", "label_zh": "2019–2022", "label_en": "2019–2022", "total_benchmarks": 7, "reached_70_count": 6, "n_50_to_70": 5, "median_months_50_to_70": 5.7},
                {"era": "2025-2026", "label_zh": "2025–2026", "label_en": "2025–2026", "total_benchmarks": 33, "reached_70_count": 20, "n_50_to_70": 17, "median_months_50_to_70": 4.1},
            ],
            "headline_metrics": {
                "saturation_threshold_pct": 70.0,
                "baseline_era": "2019-2022",
                "baseline_median_months_50_to_70": 5.7,
                "latest_era": "2025-2026",
                "latest_median_months_50_to_70": 4.1,
                "compression_pct": 28.1,
            },
            "newly_saturated": [
                {"name": "MirrorCode", "release_date": "2026-06-26", "peak_sota": 98.9, "months_50_to_70": 0.4}
            ],
            "unsaturated_rising": [
                {"name": "Remote Labor Index", "release_date": "2025-10-29", "peak_sota": 41.2, "gain_6m": 35.0, "latest_eval_date": "2026-11-18"}
            ],
        },
        ats_data={
            "status": "ok",
            "source_label_zh": "20 家前沿 AI 实验室与数据机构公开招聘板",
            "source_label_en": "20 public job boards of frontier AI labs & data organizations",
            "tracked_boards_count": 20,
            "boards_succeeded": 20,
            "data_eval_roles_total": 122,
            "net_change_this_week": 0,
            "is_baseline_snapshot": True,
            "by_org_group": [
                {"group_id": "frontier_labs", "label_zh": "前沿基础模型实验室", "label_en": "Frontier Model Labs", "boards_count": 4, "data_eval_roles": 55, "net_change": 0}
            ],
            "by_domain": [
                {"domain_id": "eval_benchmark", "label_zh": "前沿评测与基准研发", "label_en": "Frontier Evals & Benchmarks", "active_count": 38, "new_count": 0, "closed_count": 0, "net_change": 0}
            ],
        },
        marketplace_data={
            "status": "ok",
            "source_label_zh": "海外公开专家标注平台",
            "source_label_en": "Public overseas expert annotation marketplace",
            "active_projects_total": 380,
            "hourly_rate_usd": {"min": 45, "median": 80, "max": 380, "sampled_count": 5},
            "by_domain": [
                {"domain_id": "multimodal_creative", "label_zh": "多模态、音视频与小语种", "label_en": "Multimodal, Audio/Video & Languages", "active_count": 90, "share_pct": 23.7}
            ],
        },
        snapshot_date="2026-12-19",
    )

    assert audit_payload_sanitization(json.loads(json.dumps(snapshot, ensure_ascii=False))) == []
    hl_section = format_halflife_prompt_section(snapshot)
    assert find_forbidden_company_mentions(hl_section, include_hosts=True) == []

    full_prompt = format_insights_prompt(
        all_datasets=[],
        blog_activity=[],
        github_activity=[],
        papers=[],
        datasets_by_type={},
        halflife_snapshot=snapshot,
    )
    # Extract only the newly injected Section 6 & Analysis Prompt block
    marker = "## 六、评测能力饱和半衰期与公开需求侧先行信号"
    assert marker in full_prompt
    new_tail = full_prompt[full_prompt.index(marker) :]
    assert find_forbidden_company_mentions(new_tail, include_hosts=True) == []


def test_insights_verifier_blocks_company_leaks_and_commercial_window_overclaims() -> None:
    report = {
        "period": {"start": "2026-12-12", "end": "2026-12-19"},
        "datasets": [{"id": "nvidia/Sample-DS", "source": "huggingface", "created_at": "2026-12-15", "downloads": 500}],
    }

    clean_draft = """### 1. 关键发现

#### 1.1 公开评测基准加速饱和 [P0]

- **详情**：`nvidia/Sample-DS` 于 2026-12-15 发布，下载 500 次。
- **商业意义**：评测窗口快速压缩，需要持续引入人类判断。

### 1.5 本周半衰期与先行预警

- **[L3 饱和预警] 基准突破 70% 饱和线**：2025–2026 年基准 50%→70% 饱和中位时长为 4.1 个月。
- **[L0 先行预警] 公开需求侧信号**：20 家前沿 AI 实验室与数据机构公开招聘板与海外公开专家标注平台显示真实环境与高壁垒专家需求走强。

### 3.1 数据需求信号

| 数据类型 | 信号阶段 | 需求信号 | 需求强度 | 与上期变化 |
| --- | --- | --- | --- | --- |
| 企业真实知识工作 | L0 先行 | Remote Labor Index 41.2% | 🟠强 | 新增 |
"""
    assert verify_insights_text(clean_draft, report) == []

    # 1. Leak Mercor / OpenAI inside Section 1.5 -> MUST fail deterministically
    leaked_draft = clean_draft.replace(
        "海外公开专家标注平台", "Mercor 专家平台与 OpenAI 招聘板"
    )
    v_leak = verify_insights_text(leaked_draft, report)
    codes = [v.code for v in v_leak]
    assert "FORBIDDEN_COMPANY_IN_DEMAND_SECTION" in codes

    # 2. Overclaim internal 1-month commercial selling window -> MUST fail
    overclaim_draft = clean_draft.replace(
        "2025–2026 年基准 50%→70% 饱和中位时长为 4.1 个月。",
        "公开评测数据直接测出了 1 个月商业售卖窗口。",
    )
    v_over = verify_insights_text(overclaim_draft, report)
    assert any(v.code == "OVERCLAIM_COMMERCIAL_WINDOW" for v in v_over)

    # 3. Invalid signal stage tag in Section 3.1 -> MUST fail
    bad_stage = clean_draft.replace("| L0 先行 |", "| 早期阶段 |")
    v_stage = verify_insights_text(bad_stage, report)
    assert any(v.code == "INVALID_SIGNAL_STAGE" for v in v_stage)
