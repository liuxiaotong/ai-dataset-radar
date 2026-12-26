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
    assert_payload_external_clean,
    assert_payload_sanitized,
    audit_payload_internal_planning,
    audit_payload_sanitization,
    find_forbidden_company_mentions,
    find_forbidden_internal_planning_mentions,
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
    "iMerit",
    "SuperAnnotate",
    "海天瑞声",
    "DataOcean AI",
    "数据堂",
    "Datatang",
    "APEX-Agents",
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
            "source_label_en": "Public expert annotation marketplace",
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


@pytest.mark.parametrize(
    "bad_term",
    [
        "2 个月生产周期 > 1 个月有效窗口",
        "私有 NDA 商业售卖窗口",
        "优先押注蓝海环境",
        "立即立项窗口",
        "具备安全余量，择优切入交付",
        "饱和撤退池",
        "高斜率抢窗口",
        "Go/Retreat Decision Radar",
        "Priority Bets",
        "Saturated Retreat",
        "Actionable Climb",
        "High-Slope Sprint",
        "Durable Window",
        "零付费 API",
        "排除禁商用源",
        "non-commercial sources excluded",
        "比竞争对手更早发现",
    ],
)
def test_sanitizer_blocks_internal_planning_terms_in_snapshot_copy(bad_term: str) -> None:
    hits = find_forbidden_internal_planning_mentions(bad_term)
    assert hits, f"Expected internal planning term check to catch {bad_term!r}"
    with pytest.raises(ValueError, match="External copy check failed"):
        assert_payload_external_clean({"scope_note": {"zh": bad_term}})


def test_build_halflife_snapshot_is_free_of_internal_planning_terms_and_unifies_scores() -> None:
    snap = build_halflife_snapshot(
        epoch_data={
            "status": "ok",
            "latest_eval_date": "2026-12-18",
            "cohorts": [
                {
                    "era": "2025-2026",
                    "label_zh": "2025–2026",
                    "label_en": "2025–2026",
                    "n_50_to_70": 5,
                    "median_months_50_to_70": 4.1,
                    "values_50_to_70": [2.1, 3.2, 4.1, 7.9, 9.1],
                }
            ],
            "edi_benchmarks": [
                {
                    "file": "os_world_external.csv",
                    "name": "OSWorld",
                    "peak_sota": 72.1,
                    "edi_slope": 0.1522,
                    "release_year": 2024,
                    "latest_eval_date": "2026-07-01",
                },
                {
                    "file": "terminalbench_external.csv",
                    "name": "Terminal Bench",
                    "peak_sota": 84.7,
                    "edi_slope": 0.1647,
                    "release_year": 2025,
                    "latest_eval_date": "2026-07-01",
                },
                {
                    "file": "weirdml_v3_external.csv",
                    "name": "WeirdML v3",
                    "peak_sota": 43.1,
                    "companion_peak_sota": 65.3,
                    "edi_slope": 0.167,
                    "release_year": 2026,
                    "latest_eval_date": "2026-11-13",
                },
                {
                    "file": "rli_external.csv",
                    "name": "Remote Labor Index",
                    "peak_sota": 41.2,
                    "edi_slope": 0.1425,
                    "release_year": 2025,
                    "latest_eval_date": "2026-11-18",
                },
            ],
        },
        eee_data={
            "status": "ok",
            "benchmarks": [
                {"id": "eee_cua_bench", "name": "CUA-Bench", "peak_sota": 19.17, "track_zh": "企业桌面 CUA", "track_en": "Desktop CUA"},
                {"id": "eee_osworld_verified", "name": "OSWorld Verified", "peak_sota": 86.1, "latest_date": "2026-11-18", "track_zh": "单机桌面 Agent", "track_en": "Desktop OS Agent"},
                {"id": "eee_scicode", "name": "SciCode", "peak_sota": 67.71, "latest_date": "2026-06-01", "track_zh": "科学计算编程", "track_en": "Scientific Coding"},
                {"id": "eee_hlab_legal", "name": "HLAB Legal", "peak_sota": 27.92, "latest_date": "2026-12-17", "track_zh": "执业法律推理", "track_en": "Legal Reasoning & Practice"},
            ],
        },
        terminal_bench_data={
            "status": "ok",
            "display_name": "Terminal-Bench 4.1",
            "peak_sota": 68.18,
            "single_model_peak_sota": 68.18,
            "single_model_ci95_half_width": 2.1,
            "router_peak_sota": 71.21,
            "router_ci95_half_width": 2.88,
            "latest_eval_date": "2026-12-18",
        },
        snapshot_date="2026-12-20",
    )
    assert audit_payload_sanitization(snap) == []
    assert audit_payload_internal_planning(snap) == []

    # Scatter quadrant unified with OSWorld Verified (86.1%) and Terminal-Bench 4.1 (68.2% ± 2.1%)
    pts = {p["short_label"]: p for p in snap["slope_sota_quadrant"]["points"]}
    assert "Terminal Bench" not in pts
    assert pts["Terminal-Bench 4.1"]["sota_pct"] == 68.2
    assert pts["Terminal-Bench 4.1"]["stderr_pct"] == pytest.approx(2.1, abs=0.05)
    assert pts["OSWorld Verified"]["sota_pct"] == 86.1
    assert pts["WeirdML v3"]["durability_band"] == "moderate"

    # Radar attribution & SciCode legacy demotion & CUA-Bench exclusion
    quads = snap["saturation_quadrants"]
    all_active = quads["low_saturation"] + quads["climbing"] + quads["warning"] + quads["near_saturated"]
    by_name = {x["name"]: x for x in all_active}
    assert "CUA-Bench" not in by_name
    assert "SciCode" not in by_name
    assert any(x["name"] == "SciCode" and "Legacy" in x["status_tag_en"] for x in quads["stale_pending_retest"])
    assert by_name["HLAB Legal"]["source_label"] == "Vals AI"
    assert by_name["Remote Labor Index"]["source_label"] == "CAIS / Epoch AI"
    assert "65.3%" in by_name["WeirdML v3"]["note_zh"] and "65.3%" in by_name["WeirdML v3"]["note_en"]
    assert "68.2% ± 2.1%" in by_name["Terminal-Bench 4.1"]["note_zh"]
    assert "71.2% ± 2.9%" in by_name["Terminal-Bench 4.1"]["note_zh"]
    # Cohort IQR computed
    c0 = snap["benchmark_saturation"]["cohorts"][0]
    assert c0["q1_months_50_to_70"] == pytest.approx(3.2, abs=0.05)
    assert c0["q3_months_50_to_70"] == pytest.approx(7.9, abs=0.05)
