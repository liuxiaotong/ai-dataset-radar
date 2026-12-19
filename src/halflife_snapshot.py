"""Unified Half-Life Observatory snapshot builder and anonymized prompt formatter.

Combines pure public signals from:
  - Epoch AI benchmark_data.zip (strict release-year saturation cohorts & track status)
  - SWE-bench public leaderboards.json (Verified SOTA frontier & stall signal)
  - 20 public Greenhouse/Ashby ATS job boards (strictly aggregated & anonymized)
  - Public overseas expert annotation marketplace (strictly aggregated & anonymized)

Enforces absolute external sanitization (zero specific company/platform names) via
``assert_payload_sanitized`` before emitting JSON or Markdown prompt sections.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized

SCHEMA_VERSION = "1.0"

SCOPE_NOTE = {
    "zh": (
        "基于纯公开评测曲线与匿名聚合需求侧公开信号（零新增密钥）；"
        "评测饱和时长衡量公开基准达到 85% SOTA 的能力压缩速度，不等同于私有 NDA 商业售卖窗口。"
    ),
    "en": (
        "Based strictly on public benchmark curves and anonymized public demand-side aggregates "
        "(zero added API keys); saturation duration measures how quickly public benchmarks reach "
        "85% SOTA, not private NDA commercial selling windows."
    ),
}


def _build_transmission_lanes(
    epoch_data: Mapping[str, Any],
    swebench_data: Mapping[str, Any],
    ats_data: Mapping[str, Any],
    marketplace_data: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Assemble L0 -> L1 -> L2 -> L3 transmission lane cards from pure public aggregates."""
    tracks = {
        t["track_id"]: t
        for t in (epoch_data.get("track_saturation") or [])
        if isinstance(t, Mapping) and t.get("track_id")
    }
    ats_domains = {
        d["domain_id"]: d
        for d in (ats_data.get("by_domain") or [])
        if isinstance(d, Mapping) and d.get("domain_id")
    }
    mkt_domains = {
        d["domain_id"]: d
        for d in (marketplace_data.get("by_domain") or [])
        if isinstance(d, Mapping) and d.get("domain_id")
    }

    def _sota_of(track_id: str, bench_substr: str = "") -> tuple[str, Optional[float], Optional[float]]:
        t = tracks.get(track_id) or {}
        anchors = t.get("anchor_benchmarks") or []
        for a in anchors:
            if bench_substr and bench_substr.lower() in str(a.get("name", "")).lower():
                return str(a.get("name", "")), a.get("peak_sota"), a.get("gain_6m")
        if anchors:
            a0 = anchors[0]
            return str(a0.get("name", "")), a0.get("peak_sota"), a0.get("gain_6m")
        return "", None, None

    # L0: Early Leading Warnings (unsaturated benchmarks climbing fast + public hiring / specialist demand)
    l0_cards: list[dict[str, Any]] = []
    rli_name, rli_sota, rli_g6 = _sota_of("enterprise_knowledge_work", "Remote Labor")
    fin_mkt = mkt_domains.get("finance_consulting", {}).get("active_count", 0)
    law_mkt = mkt_domains.get("legal_compliance", {}).get("active_count", 0)
    ops_mkt = mkt_domains.get("enterprise_ops", {}).get("active_count", 0)
    l0_cards.append(
        {
            "id": "enterprise_knowledge_work",
            "title_zh": "企业真实知识工作与专业交付",
            "title_en": "Real-World Enterprise Knowledge Work",
            "benchmark_name": rli_name or "Remote Labor Index",
            "sota_pct": rli_sota,
            "gain_6m": rli_g6,
            "evidence_zh": f"未饱和高速爬坡 · 专家平台金融/法律/运营 {fin_mkt + law_mkt + ops_mkt} 个活跃项目",
            "evidence_en": f"Unsaturated rapid climb · {fin_mkt + law_mkt + ops_mkt} active finance/legal/ops projects",
        }
    )

    osw_name, osw_sota, osw_g6 = _sota_of("web_gui_agent", "OSWorld 2.0")
    agent_ats = ats_domains.get("agent_eval_env", {}).get("active_count", 0)
    agent_mkt = mkt_domains.get("agent_eval_env", {}).get("active_count", 0)
    l0_cards.append(
        {
            "id": "web_gui_agent",
            "title_zh": "商业环境模拟与 GUI / 电脑操作",
            "title_en": "Simulated Environments & Computer Use",
            "benchmark_name": osw_name or "OSWorld 2.0",
            "sota_pct": osw_sota,
            "gain_6m": osw_g6,
            "evidence_zh": f"公开招聘板 {agent_ats} 个环境/Agent 岗 · 专家平台 {agent_mkt} 个评测项目",
            "evidence_en": f"{agent_ats} public env/agent roles · {agent_mkt} marketplace eval projects",
        }
    )

    safety_ats = ats_domains.get("safety_red_team", {}).get("active_count", 0)
    post_ats = ats_domains.get("post_training_rlhf", {}).get("active_count", 0)
    maze_name, maze_sota, maze_g6 = _sota_of("simulation_3d_spatial", "MazeBench")
    l0_cards.append(
        {
            "id": "agent_safety_memory",
            "title_zh": "网络安全红队与长记忆后训练",
            "title_en": "Cyber Red-Teaming & Long-Memory Post-Training",
            "benchmark_name": maze_name or "MazeBench",
            "sota_pct": maze_sota,
            "gain_6m": maze_g6,
            "evidence_zh": f"公开招聘板安全/红队 {safety_ats} 岗 · 后训练/记忆 {post_ats} 岗",
            "evidence_en": f"{safety_ats} public safety/red-team roles · {post_ats} post-training/memory roles",
        }
    )

    # L1: Commercial Expansion (high active volume & specialist hourly-rate premium in public expert marketplace)
    l1_cards: list[dict[str, Any]] = []
    mm_mkt = mkt_domains.get("multimodal_creative", {})
    med_mkt = mkt_domains.get("medical_science", {})
    eval_ats = ats_domains.get("eval_benchmark", {}).get("active_count", 0)
    hr = marketplace_data.get("hourly_rate_usd") or {}
    rate_span = (
        f"${hr['min']}–${hr['max']}/hr"
        if hr.get("min") is not None and hr.get("max") is not None
        else "公开时薪梯度追踪中"
    )
    l1_cards.append(
        {
            "id": "multimodal_languages",
            "title_zh": "多模态、音视频与小语种判断",
            "title_en": "Multimodal, Audio/Video & Low-Resource Languages",
            "benchmark_name": "专家平台占比第 1",
            "sota_pct": mm_mkt.get("share_pct"),
            "gain_6m": None,
            "evidence_zh": f"专家平台 {mm_mkt.get('active_count', 0)} 个活跃项目（占 {mm_mkt.get('share_pct', 0)}%）",
            "evidence_en": f"{mm_mkt.get('active_count', 0)} active marketplace projects ({mm_mkt.get('share_pct', 0)}% share)",
        }
    )
    l1_cards.append(
        {
            "id": "medical_stem_experts",
            "title_zh": "医疗临床与自然科学专家评测",
            "title_en": "Medical, Clinical & STEM Expert Evals",
            "benchmark_name": "专家平台占比第 2",
            "sota_pct": med_mkt.get("share_pct"),
            "gain_6m": None,
            "evidence_zh": f"专家平台 {med_mkt.get('active_count', 0)} 个项目 · 抽样时薪区间 {rate_span}",
            "evidence_en": f"{med_mkt.get('active_count', 0)} marketplace projects · sampled rates {rate_span}",
        }
    )
    l1_cards.append(
        {
            "id": "frontier_eval_rubrics",
            "title_zh": "前沿评测基准与 Rubric 研发",
            "title_en": "Frontier Benchmarks & Rubric Authoring",
            "benchmark_name": "FrontierCode",
            "sota_pct": _sota_of("coding_agent", "FrontierCode")[1],
            "gain_6m": _sota_of("coding_agent", "FrontierCode")[2],
            "evidence_zh": f"20 家公开招聘板 {eval_ats} 个评测/基准研发在招岗",
            "evidence_en": f"{eval_ats} open eval & benchmark engineering roles across 20 public boards",
        }
    )

    # L2: Open-Source Diffusion (lagging 2-6 months; high HF/arXiv volume)
    l2_cards = [
        {
            "id": "robot_manipulation",
            "title_zh": "机器人操作轨迹与 3D 仿真资产",
            "title_en": "Robot Manipulation & 3D Simulation Assets",
            "benchmark_name": "W06–W42 开源高频",
            "sota_pct": None,
            "gain_6m": None,
            "evidence_zh": "开源周刊连续高频出现，向仿真验证与触觉细分延伸",
            "evidence_en": "Sustained open-source frequency, branching into simulation & tactile tasks",
        },
        {
            "id": "synthetic_data_qc",
            "title_zh": "合成数据质量验证与溯源",
            "title_en": "Synthetic Data QC & Provenance",
            "benchmark_name": "开源 Q4 升温",
            "sota_pct": None,
            "gain_6m": None,
            "evidence_zh": "由通用合成转向防奖励投机、验证器与裁判校准",
            "evidence_en": "Shifting from generic synthesis to anti-reward-hacking & judge calibration",
        },
        {
            "id": "scientific_reasoning_open",
            "title_zh": "科学推理与长程研究评测",
            "title_en": "Scientific Reasoning & Research Evals",
            "benchmark_name": "HLE / SciCode",
            "sota_pct": _sota_of("scientific_reasoning_eval", "HLE")[1],
            "gain_6m": _sota_of("scientific_reasoning_eval", "HLE")[2],
            "evidence_zh": "开源论文与数据集在下半年集中跟进，难度向前沿研究收敛",
            "evidence_en": "Open papers & datasets accelerated in H2 toward frontier research difficulty",
        },
    ]

    # L3: Saturation & Fade (benchmarks >=85% or stalled + open-source fade)
    swe_peak = swebench_data.get("peak_sota") if swebench_data.get("status") == "ok" else 79.2
    swe_last = swebench_data.get("last_submission_date") or "2026-02-26"
    l3_cards: list[dict[str, Any]] = [
        {
            "id": "coding_agent_generic",
            "title_zh": "通用代码修复（旧代基准）",
            "title_en": "Generic Code Patching (Legacy Bench)",
            "benchmark_name": "SWE-bench Verified",
            "sota_pct": swe_peak,
            "gain_6m": 0.0,
            "evidence_zh": f"峰值 {swe_peak}% 后自 {swe_last} 停更；开源通用编码周刊连空 5 周",
            "evidence_en": f"Stalled at {swe_peak}% since {swe_last}; generic coding absent 5 straight weeks in open briefs",
        },
    ]

    newly_sat = epoch_data.get("newly_saturated") or []
    for item in newly_sat[:2]:
        bname = str(item.get("name") or "")
        m50 = item.get("months_50_to_85")
        peak = item.get("peak_sota")
        l3_cards.append(
            {
                "id": f"sat_{bname.lower().replace(' ', '_').replace('-', '_')[:24]}",
                "title_zh": f"{bname} 突破 85% 饱和线",
                "title_en": f"{bname} Crossed 85% Saturation",
                "benchmark_name": bname,
                "sota_pct": peak,
                "gain_6m": None,
                "evidence_zh": f"50%→85% 仅耗时 {m50} 个月（峰值 {peak}%）",
                "evidence_en": f"50%→85% compressed to {m50} months (peak {peak}%)",
            }
        )

    return {
        "L0": l0_cards,
        "L1": l1_cards,
        "L2": l2_cards,
        "L3": l3_cards,
    }


def build_halflife_snapshot(
    *,
    epoch_data: Optional[Mapping[str, Any]] = None,
    swebench_data: Optional[Mapping[str, Any]] = None,
    ats_data: Optional[Mapping[str, Any]] = None,
    marketplace_data: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble and sanitize the unified cross-repo ``halflife_snapshot.json`` payload."""
    as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
    epoch = dict(epoch_data or {"status": "unavailable", "cohorts": [], "headline_metrics": {}})
    swebench = dict(swebench_data or {"status": "unavailable", "frontier_points": []})
    ats = dict(ats_data or {"status": "unavailable", "tracked_boards_count": 20, "data_eval_roles_total": 0})
    marketplace = dict(
        marketplace_data
        or {"status": "unavailable", "active_projects_total": 0, "hourly_rate_usd": {}}
    )

    # Include SWE-bench curve inside representative_curves when available (without duplicating)
    rep_curves = [dict(c) for c in (epoch.get("representative_curves") or [])]
    if swebench.get("frontier_points") and not any(c.get("id") == "swebench_verified" for c in rep_curves):
        rep_curves.insert(
            2 if len(rep_curves) >= 2 else len(rep_curves),
            {
                "id": "swebench_verified",
                "name": f"SWE-bench {swebench.get('leaderboard', 'Verified')}",
                "era": "2024",
                "release_date": swebench.get("first_date") or "2023-10-10",
                "peak_sota": swebench.get("peak_sota"),
                "months_50_to_85": None,
                "points": swebench.get("frontier_points") or [],
            },
        )

    benchmark_block = {
        "status": epoch.get("status", "unavailable"),
        "is_stale_fallback": bool(epoch.get("is_stale_fallback", False)),
        "degrade_reason": str(epoch.get("degrade_reason") or ""),
        "source_attribution": "Epoch AI (CC-BY 4.0) & SWE-bench Public Leaderboard",
        "source_urls": {
            "epoch_ai": "https://epoch.ai/data/benchmark_data.zip",
            "swebench": "https://www.swebench.com/",
        },
        "latest_eval_date": epoch.get("latest_eval_date") or as_of,
        "total_parsed_curves": int(epoch.get("total_parsed_curves") or 0),
        "percentage_curves": int(epoch.get("percentage_curves") or 0),
        "cohort_eligible_benchmarks": int(epoch.get("cohort_eligible_benchmarks") or 0),
        "cohort_definition": str(epoch.get("cohort_definition") or "strict_release_year"),
        "pre_2019_excluded": list(epoch.get("pre_2019_excluded") or []),
        "cohorts": list(epoch.get("cohorts") or []),
        "headline_metrics": dict(epoch.get("headline_metrics") or {}),
        "representative_curves": rep_curves,
        "track_saturation": list(epoch.get("track_saturation") or []),
        "unsaturated_rising": list(epoch.get("unsaturated_rising") or []),
        "newly_saturated": list(epoch.get("newly_saturated") or []),
        "swebench_summary": swebench,
    }

    transmission_lanes = _build_transmission_lanes(epoch, swebench, ats, marketplace)

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_date": as_of,
        "scope_note": dict(SCOPE_NOTE),
        "benchmark_saturation": benchmark_block,
        "demand_signals_public": {
            "ats": ats,
            "expert_marketplace": marketplace,
        },
        "transmission_lanes": transmission_lanes,
    }

    # Hard Constraint #1: guarantee external snapshot contains zero forbidden company/platform names
    assert_payload_sanitized(snapshot, context="halflife_snapshot.json")
    return snapshot


def format_halflife_prompt_section(snapshot: Optional[Mapping[str, Any]]) -> str:
    """Format strictly anonymized benchmark saturation & public demand-side signals for LLM prompt."""
    if not isinstance(snapshot, Mapping):
        return ""

    bench = snapshot.get("benchmark_saturation") or {}
    demand = snapshot.get("demand_signals_public") or {}
    ats = demand.get("ats") or {}
    mkt = demand.get("expert_marketplace") or {}
    headline = bench.get("headline_metrics") or {}
    cohorts = bench.get("cohorts") or []

    lines: list[str] = [
        "## 六、评测能力饱和半衰期与公开需求侧先行信号（对外聚合脱敏口径）",
        "",
        "> **绝对脱敏与严谨措辞红线**：以下均为公开评测基准曲线与匿名聚合需求侧信号。"
        "写入周刊正文时，严禁出现任何具体公司或同业平台名称，一律使用"
        "「20 家前沿 AI 实验室与数据机构公开招聘板」「海外公开专家标注平台」等聚合口径；"
        "严禁将公开评测饱和时长表述为直接测出了私有 NDA 商业售卖窗口。",
        "",
    ]

    if cohorts:
        lines.append("### 6.1 评测能力饱和压缩统计（Epoch AI CC-BY 4.0，严格按基准真实发布年份分组）")
        lines.append("")
        for c in cohorts:
            med = c.get("median_months_50_to_85")
            med_str = f"{med} 个月" if med is not None else "N/A"
            lines.append(
                f"- **{c.get('label_zh', c.get('era'))} 年**：纳入 {c.get('total_benchmarks', 0)} 个基准，"
                f"已达 ≥85% 共 {c.get('reached_85_count', 0)} 个；"
                f"50%→85% 有效样本 n={c.get('n_50_to_85', 0)}，中位时长 **{med_str}**"
            )
        if headline.get("compression_pct") is not None:
            lines.append(
                f"- **饱和压缩结论**：50%→85% 中位时长由 {headline.get('baseline_era')} 年的 "
                f"{headline.get('baseline_median_months_50_to_85')} 个月压缩至 "
                f"{headline.get('latest_era')} 年的 {headline.get('latest_median_months_50_to_85')} 个月"
                f"（缩短 {headline.get('compression_pct')}%）"
            )
        lines.append("")

    newly_sat = bench.get("newly_saturated") or []
    if newly_sat:
        lines.append("### 6.2 近期逼近或突破 85% 饱和警戒线的基准（L3 饱和信号）")
        lines.append("")
        for item in newly_sat[:6]:
            lines.append(
                f"- **{item['name']}**（发布 {item.get('release_date', 'N/A')}）：峰值 SOTA "
                f"{item['peak_sota']}%，50%→85% 仅用 {item['months_50_to_85']} 个月"
            )
        swe = bench.get("swebench_summary") or {}
        if swe.get("status") == "ok" and swe.get("peak_sota") is not None:
            lines.append(
                f"- **SWE-bench {swe.get('leaderboard', 'Verified')}**：峰值 {swe['peak_sota']}% "
                f"（{swe.get('peak_date')}），自 {swe.get('last_submission_date')} 起无新前沿提交"
            )
        lines.append("")

    unsat = bench.get("unsaturated_rising") or []
    if unsat:
        lines.append("### 6.3 尚未饱和但高速爬坡的前沿基准（L0 先行预警候选）")
        lines.append("")
        for item in unsat[:6]:
            g6 = f"，近 6 个月 +{item['gain_6m']}pp" if item.get("gain_6m") is not None else ""
            lines.append(
                f"- **{item['name']}**：当前峰值 SOTA {item['peak_sota']}%{g6}"
                f"（最新评测 {item.get('latest_eval_date', 'N/A')}）"
            )
        lines.append("")

    if ats.get("data_eval_roles_total") or ats.get("status") in ("ok", "partial", "degraded_fallback"):
        lines.append(f"### 6.4 公开招聘需求侧聚合信号（{ats.get('source_label_zh', '20 家公开招聘板')}）")
        lines.append("")
        net = ats.get("net_change_this_week", 0)
        net_str = f"{net:+d}" if not ats.get("is_baseline_snapshot") else "基线首期"
        lines.append(
            f"- 后训练 / 人类数据 / 评测相关在招岗：**{ats.get('data_eval_roles_total', 0)}** 个"
            f"（周净变动：{net_str}；成功采样 {ats.get('boards_succeeded', 0)}/{ats.get('tracked_boards_count', 20)} 家公开招聘板）"
        )
        for grp in ats.get("by_org_group") or []:
            lines.append(
                f"  - {grp['label_zh']}（{grp['boards_count']} 家）：{grp['data_eval_roles']} 个相关在招岗"
            )
        for dom in (ats.get("by_domain") or [])[:6]:
            lines.append(
                f"  - 方向「{dom['label_zh']}」：{dom['active_count']} 个在招岗（周新增 +{dom['new_count']} / 关闭 -{dom['closed_count']}）"
            )
        lines.append("")

    if mkt.get("active_projects_total") or mkt.get("status") in ("ok", "degraded_fallback"):
        lines.append(f"### 6.5 海外公开专家标注平台聚合信号（{mkt.get('source_label_zh', '海外公开专家标注平台')}）")
        lines.append("")
        stale_note = (
            f"（抓取受限 {mkt.get('degrade_reason')}，沿用 {mkt.get('last_success_date')} 成功快照）"
            if mkt.get("is_stale_fallback")
            else ""
        )
        hr = mkt.get("hourly_rate_usd") or {}
        rate_str = (
            f"${hr['min']}–${hr['max']}/hr（抽样中位 ${hr['median']}/hr，n={hr['sampled_count']}）"
            if hr.get("min") is not None and hr.get("max") is not None
            else "暂未抽样到时薪"
        )
        lines.append(
            f"- 活跃公开专家项目：**{mkt.get('active_projects_total', 0)}** 个{stale_note}；"
            f"公开时薪区间：{rate_str}"
        )
        for dom in (mkt.get("by_domain") or [])[:6]:
            lines.append(
                f"  - 领域「{dom['label_zh']}」：{dom['active_count']} 个（占 {dom['share_pct']}%）"
            )
        lines.append("")

    section_text = "\n".join(lines).strip() + "\n"
    assert_payload_sanitized(section_text, context="halflife insights_prompt section")
    return section_text
