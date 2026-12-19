"""Unified Half-Life Observatory snapshot builder and anonymized prompt formatter.

Combines pure public signals from:
  - P0: Epoch AI benchmark_data.zip (strict release-year saturation cohorts & track status)
  - P0: SWE-bench public leaderboards.json (Verified SOTA frontier & stall signal)
  - P1 Batch 1 (5 zero-anti-bot pure-static frontier benchmark sources):
      * Every Eval Ever (MIT License) warehouse Parquet + global model_release_dates meta
      * ARC Prize official JSON (ARC-AGI-1 / 2 / 3 comparable non-adapter generational compression)
      * LiveBench 2.0 direct livebench.ai CSVs (7 contamination-resistant capability suites)
      * Sierra τ-bench S3 submissions (τ² core / τ³ banking / τ-Voice v1 & v2 / Voice Banking)
      * LMArena HF Parquet (Agent climbing slope reference & WebDev Elo human preference corroboration)
  - P0: 20 public Greenhouse/Ashby ATS job boards (strictly aggregated & anonymized)
  - P0: Public overseas expert annotation marketplace (strictly aggregated & anonymized)

Enforces absolute external sanitization (zero specific company/platform names and zero
non-commercial CC BY-NC / BenchLM / BenchGap sources) via ``assert_payload_sanitized``
before emitting JSON or Markdown prompt sections.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized

SCHEMA_VERSION = "1.2"
SATURATION_THRESHOLD_PCT = 70.0

SCOPE_NOTE = {
    "zh": (
        "基于 7 大纯公开评测源（Epoch AI、SWE-bench 与 5 个零反爬前沿静态基准源）及匿名聚合需求侧公开信号"
        "（零新增密钥、排除禁商用源）；全口径统一以 70% SOTA 为饱和警戒线，评测饱和时长衡量公开基准达到 70% SOTA 的能力压缩速度，"
        "不等同于私有 NDA 商业售卖窗口，Elo 人类偏好榜仅作旁证不与百分比饱和度混算。"
    ),
    "en": (
        "Based strictly on 7 public benchmark sources (Epoch AI, SWE-bench, and 5 pure-static frontier feeds) "
        "and anonymized public demand-side aggregates (zero added API keys; non-commercial sources excluded). "
        "All panels use a unified 70% SOTA saturation threshold to measure public benchmark capability compression—"
        "not private NDA selling windows—and Elo human-preference arenas are kept separate from percentage saturation metrics."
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
            "benchmark_name_en": "#1 Marketplace Share",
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
            "benchmark_name_en": "#2 Marketplace Share",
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
            "benchmark_name_en": "W06–W42 Open High-Freq",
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
            "benchmark_name_en": "Open Q4 Acceleration",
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

    # L3: Saturation & Fade (benchmarks >=70% or stalled + open-source fade)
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
        m50 = item.get("months_50_to_70")
        peak = item.get("peak_sota")
        l3_cards.append(
            {
                "id": f"sat_{bname.lower().replace(' ', '_').replace('-', '_')[:24]}",
                "title_zh": f"{bname} 突破 70% 饱和线",
                "title_en": f"{bname} Crossed 70% Saturation",
                "benchmark_name": bname,
                "sota_pct": peak,
                "gain_6m": None,
                "evidence_zh": f"50%→70% 仅耗时 {m50} 个月（峰值 {peak}%）",
                "evidence_en": f"50%→70% compressed to {m50} months (peak {peak}%)",
            }
        )

    return {
        "L0": l0_cards,
        "L1": l1_cards,
        "L2": l2_cards,
        "L3": l3_cards,
    }


def _compact_frontier_points(points: Any, max_points: int = 24) -> list[list[Any]]:
    if not isinstance(points, list):
        return []
    if len(points) <= max_points:
        return [list(p) for p in points if isinstance(p, (list, tuple)) and len(p) == 2]
    step = (len(points) - 1) / float(max_points - 1)
    idxs = sorted({round(i * step) for i in range(max_points - 1)} | {len(points) - 1})
    return [list(points[i]) for i in idxs if isinstance(points[i], (list, tuple)) and len(points[i]) == 2]


def _build_p1_benchmarks_block(
    *,
    eee_data: Optional[Mapping[str, Any]],
    arc_prize_data: Optional[Mapping[str, Any]],
    livebench_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
    lmarena_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble compact, strictly anonymized per-source summaries for the 5 P1 static feeds."""
    sources: dict[str, dict[str, Any]] = {}
    active_count = 0

    def _is_active(d: Optional[Mapping[str, Any]]) -> bool:
        return isinstance(d, Mapping) and d.get("status") in ("ok", "degraded_fallback")

    if isinstance(eee_data, Mapping):
        if _is_active(eee_data):
            active_count += 1
        sources["every_eval_ever"] = {
            "status": eee_data.get("status", "unavailable"),
            "is_stale_fallback": bool(eee_data.get("is_stale_fallback", False)),
            "degrade_reason": str(eee_data.get("degrade_reason") or ""),
            "source_attribution": eee_data.get("source_attribution") or "Every Eval Ever (MIT)",
            "license": "MIT",
            "source_url": eee_data.get("source_url") or "https://huggingface.co/datasets/evaleval/card_backend",
            "latest_eval_date": eee_data.get("latest_eval_date"),
            "catalog_stats": dict(eee_data.get("catalog_stats") or {}),
            "model_release_dates_meta": dict(eee_data.get("model_release_dates_meta") or {}),
            "benchmarks": [
                {
                    **{k: v for k, v in b.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(b.get("frontier_points"), 16),
                }
                for b in (eee_data.get("benchmarks") or [])
                if isinstance(b, Mapping)
            ],
        }

    if isinstance(arc_prize_data, Mapping):
        if _is_active(arc_prize_data):
            active_count += 1
        sources["arc_prize"] = {
            "status": arc_prize_data.get("status", "unavailable"),
            "is_stale_fallback": bool(arc_prize_data.get("is_stale_fallback", False)),
            "degrade_reason": str(arc_prize_data.get("degrade_reason") or ""),
            "source_attribution": arc_prize_data.get("source_attribution") or "ARC Prize Foundation (Public JSON)",
            "source_url": arc_prize_data.get("source_url") or "https://arcprize.org/leaderboard",
            "latest_eval_date": arc_prize_data.get("latest_eval_date"),
            "comparable_filter": arc_prize_data.get("comparable_filter") or "non_adapter_non_human",
            "excluded_provider_adapter_total": int(arc_prize_data.get("excluded_provider_adapter_total") or 0),
            "total_evaluations": int(arc_prize_data.get("total_evaluations") or 0),
            "total_models": int(arc_prize_data.get("total_models") or 0),
            "generational_summary": dict(arc_prize_data.get("generational_summary") or {}),
            "generations": [
                {
                    **{k: v for k, v in g.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(g.get("frontier_points"), 20),
                }
                for g in (arc_prize_data.get("generations") or [])
                if isinstance(g, Mapping)
            ],
        }

    if isinstance(livebench_data, Mapping):
        if _is_active(livebench_data):
            active_count += 1
        sources["livebench_v2"] = {
            "status": livebench_data.get("status", "unavailable"),
            "is_stale_fallback": bool(livebench_data.get("is_stale_fallback", False)),
            "degrade_reason": str(livebench_data.get("degrade_reason") or ""),
            "source_attribution": livebench_data.get("source_attribution") or "LiveBench 2.0 (livebench.ai)",
            "source_url": livebench_data.get("source_url") or "https://livebench.ai/",
            "latest_release_id": livebench_data.get("latest_release_id"),
            "latest_eval_date": livebench_data.get("latest_eval_date"),
            "releases_count": int(livebench_data.get("releases_count") or 0),
            "models_count_latest": int(livebench_data.get("models_count_latest") or 0),
            "overall_weighted_sota": livebench_data.get("overall_weighted_sota"),
            "cross_release_delta_pp": livebench_data.get("cross_release_delta_pp"),
            "dated_models_joined": int(livebench_data.get("dated_models_joined") or 0),
            "quadrant": livebench_data.get("quadrant") or "unknown",
            "suites": [dict(s) for s in (livebench_data.get("suites") or []) if isinstance(s, Mapping)],
            "releases": [dict(r) for r in (livebench_data.get("releases") or []) if isinstance(r, Mapping)],
            "efficiency_meta": dict(livebench_data.get("efficiency_meta") or {}),
        }

    if isinstance(tau_bench_data, Mapping):
        if _is_active(tau_bench_data):
            active_count += 1
        sources["tau_bench"] = {
            "status": tau_bench_data.get("status", "unavailable"),
            "is_stale_fallback": bool(tau_bench_data.get("is_stale_fallback", False)),
            "degrade_reason": str(tau_bench_data.get("degrade_reason") or ""),
            "source_attribution": tau_bench_data.get("source_attribution") or "Sierra τ-bench Public Submissions (S3)",
            "source_url": tau_bench_data.get("source_url") or "https://taubench.com/",
            "latest_eval_date": tau_bench_data.get("latest_eval_date"),
            "parsed_submissions_total": int(tau_bench_data.get("parsed_submissions_total") or 0),
            "contrast_summary": dict(tau_bench_data.get("contrast_summary") or {}),
            "tracks": [
                {
                    **{k: v for k, v in t.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(t.get("frontier_points"), 16),
                }
                for t in (tau_bench_data.get("tracks") or [])
                if isinstance(t, Mapping)
            ],
        }

    if isinstance(lmarena_data, Mapping):
        if _is_active(lmarena_data):
            active_count += 1
        sources["lmarena"] = {
            "status": lmarena_data.get("status", "unavailable"),
            "is_stale_fallback": bool(lmarena_data.get("is_stale_fallback", False)),
            "degrade_reason": str(lmarena_data.get("degrade_reason") or ""),
            "source_attribution": lmarena_data.get("source_attribution")
            or "LMArena Public Leaderboard Dataset (Hugging Face Parquet)",
            "source_url": lmarena_data.get("source_url")
            or "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset",
            "latest_eval_date": lmarena_data.get("latest_eval_date"),
            "mix_into_pct_saturation": False,
            "tracks": [
                {
                    **{k: v for k, v in t.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(t.get("frontier_points"), 16),
                }
                for t in (lmarena_data.get("tracks") or [])
                if isinstance(t, Mapping)
            ],
        }

    dates_meta = (
        dict(eee_data.get("model_release_dates_meta") or {})
        if isinstance(eee_data, Mapping)
        else {}
    )
    return {
        "configured_sources_count": 5,
        "active_sources_count": active_count,
        "model_release_dates_meta": dates_meta,
        "sources": sources,
    }


def _build_generational_compression(
    arc_prize_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build cross-generation saturation compression comparisons (ARC-AGI v1->v2->v3 & τ²->τ³)."""
    out: dict[str, Any] = {}

    if isinstance(arc_prize_data, Mapping) and arc_prize_data.get("generations"):
        gsumm = arc_prize_data.get("generational_summary") or {}
        gens = []
        for g in arc_prize_data.get("generations") or []:
            if not isinstance(g, Mapping):
                continue
            gens.append(
                {
                    "id": g.get("id"),
                    "generation": g.get("generation"),
                    "name": g.get("name"),
                    "label_zh": g.get("label_zh"),
                    "label_en": g.get("label_en"),
                    "release_year": g.get("release_year"),
                    "peak_sota": g.get("peak_sota"),
                    "days_50_to_70": g.get("days_50_to_70"),
                    "months_50_to_70": g.get("months_50_to_70"),
                    "slope_3m_pp": g.get("slope_3m_pp"),
                    "quadrant": g.get("quadrant"),
                    "latest_date": g.get("latest_date"),
                }
            )
        out["arc_agi"] = {
            "family_id": "arc_agi",
            "title_zh": "ARC-AGI 三代 50%→70% 饱和耗时对照（非 Adapter 标准口径）",
            "title_en": "ARC-AGI 50%→70% Saturation Pace (Non-Adapter)",
            "metric_window": "50_to_70",
            "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
            "comparable_filter": arc_prize_data.get("comparable_filter") or "non_adapter_non_human",
            "excluded_provider_adapter_total": int(arc_prize_data.get("excluded_provider_adapter_total") or 0),
            "v1_to_v2_compression_pct": gsumm.get("v1_to_v2_compression_pct"),
            "v1_to_v3_compression_pct": gsumm.get("v1_to_v3_compression_pct"),
            "generations": gens,
        }

    if isinstance(tau_bench_data, Mapping) and tau_bench_data.get("tracks"):
        by_id = {
            str(t.get("id")): t
            for t in (tau_bench_data.get("tracks") or [])
            if isinstance(t, Mapping) and t.get("id")
        }
        pairs: list[dict[str, Any]] = []
        t2 = by_id.get("tau2_core_text")
        t3 = by_id.get("tau3_banking_knowledge")
        if t2 and t3:
            pairs.append(
                {
                    "id": "tau_text_to_knowledge",
                    "modality": "text",
                    "title_zh": "文本客服三域 → 银行合规知识检索",
                    "title_en": "Text Core Domains → Banking Knowledge Retrieval",
                    "legacy_name": t2.get("name"),
                    "legacy_sota": t2.get("peak_sota"),
                    "legacy_quadrant": t2.get("quadrant"),
                    "legacy_months_50_to_70": t2.get("months_50_to_70"),
                    "next_name": t3.get("name"),
                    "next_sota": t3.get("peak_sota"),
                    "next_quadrant": t3.get("quadrant"),
                    "next_months_50_to_70": t3.get("months_50_to_70"),
                    "next_slope_3m_pp": t3.get("slope_3m_pp"),
                }
            )
        tv1 = by_id.get("tau_voice_v1")
        tvbk = by_id.get("tau_voice_banking_knowledge")
        if tv1 and tvbk:
            pairs.append(
                {
                    "id": "tau_voice_to_banking",
                    "modality": "voice",
                    "title_zh": "τ-Voice 常规语音 → 语音银行知识（低饱和新窗口）",
                    "title_en": "τ-Voice Core → Voice Banking Knowledge (Low-Saturation Window)",
                    "legacy_name": tv1.get("name"),
                    "legacy_sota": tv1.get("peak_sota"),
                    "legacy_quadrant": tv1.get("quadrant"),
                    "legacy_months_50_to_70": tv1.get("months_50_to_70"),
                    "next_name": tvbk.get("name"),
                    "next_sota": tvbk.get("peak_sota"),
                    "next_quadrant": tvbk.get("quadrant"),
                    "next_months_50_to_70": tvbk.get("months_50_to_70"),
                    "next_slope_3m_pp": tvbk.get("slope_3m_pp"),
                }
            )
        if pairs:
            out["tau_family"] = {
                "family_id": "tau_family",
                "title_zh": "τ-bench 代际与模态分化：已饱和常规流 vs 低饱和新窗口",
                "title_en": "τ-bench Split: Saturated Core Flows vs. Emerging Windows",
                "pairs": pairs,
            }

    return out


def _build_saturation_quadrants(
    *,
    eee_data: Optional[Mapping[str, Any]],
    arc_prize_data: Optional[Mapping[str, Any]],
    livebench_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
    lmarena_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Group real P1 percentage benchmarks into <40% / 40%-70% / >=70% quadrants.

    LMArena tracks (Agent success rate & WebDev Elo) are NEVER mixed into percentage
    saturation quadrant counts; they are emitted separately under ``arena_corroboration``.
    """
    pct_items: list[dict[str, Any]] = []

    def _add_pct_item(
        *,
        item_id: str,
        name: str,
        source_id: str,
        source_label: str,
        track_zh: str,
        track_en: str,
        peak_sota: Optional[float],
        slope_3m_pp: Optional[float],
        months_50_to_70: Optional[float] = None,
        latest_date: Optional[str] = None,
        quadrant: Optional[str] = None,
        note_zh: str = "",
        note_en: str = "",
    ) -> None:
        if peak_sota is None:
            return
        val = round(float(peak_sota), 2)
        q = (
            "low_saturation"
            if val < 40.0
            else ("climbing" if val < SATURATION_THRESHOLD_PCT else "near_saturated")
        )
        pct_items.append(
            {
                "id": item_id,
                "name": name,
                "source_id": source_id,
                "source_label": source_label,
                "track_zh": track_zh,
                "track_en": track_en,
                "metric_unit": "pct",
                "peak_sota": val,
                "slope_3m_pp": round(float(slope_3m_pp), 2) if slope_3m_pp is not None else None,
                "months_50_to_70": round(float(months_50_to_70), 1) if months_50_to_70 is not None else None,
                "latest_date": latest_date,
                "quadrant": q,
                "note_zh": note_zh,
                "note_en": note_en,
            }
        )

    # 1. Every Eval Ever curated benchmarks
    if isinstance(eee_data, Mapping):
        for b in eee_data.get("benchmarks") or []:
            if not isinstance(b, Mapping):
                continue
            _add_pct_item(
                item_id=str(b.get("id") or ""),
                name=str(b.get("name") or ""),
                source_id="every_eval_ever",
                source_label="Every Eval Ever",
                track_zh=str(b.get("track_zh") or ""),
                track_en=str(b.get("track_en") or ""),
                peak_sota=b.get("peak_sota"),
                slope_3m_pp=b.get("slope_3m_pp"),
                months_50_to_70=b.get("months_50_to_70"),
                latest_date=b.get("latest_date"),
                quadrant=b.get("quadrant"),
            )

    # 2. ARC Prize (v1 / v2 / v3 comparable non-adapter)
    if isinstance(arc_prize_data, Mapping):
        for g in arc_prize_data.get("generations") or []:
            if not isinstance(g, Mapping):
                continue
            gen_code = str(g.get("generation") or "")
            note_zh = "非 Adapter 标准 Harness" if gen_code == "v3" else "半私有集标准口径"
            note_en = "Non-adapter standard harness" if gen_code == "v3" else "Semi-Private standard"
            _add_pct_item(
                item_id=str(g.get("id") or ""),
                name=str(g.get("name") or ""),
                source_id="arc_prize",
                source_label="ARC Prize",
                track_zh="抽象推理与交互探索",
                track_en="Abstract Reasoning",
                peak_sota=g.get("peak_sota"),
                slope_3m_pp=g.get("slope_3m_pp"),
                months_50_to_70=g.get("months_50_to_70"),
                latest_date=g.get("latest_date"),
                quadrant=g.get("quadrant"),
                note_zh=note_zh,
                note_en=note_en,
            )

    # 3. LiveBench 2.0 (weighted overall + lowest-saturation flagship suite Long Agentic)
    if isinstance(livebench_data, Mapping) and livebench_data.get("overall_weighted_sota") is not None:
        _add_pct_item(
            item_id="livebench_v2_overall",
            name="LiveBench 2.0 (Weighted)",
            source_id="livebench_v2",
            source_label="LiveBench 2.0",
            track_zh="防污染动态综合",
            track_en="Contamination-Free Composite",
            peak_sota=livebench_data.get("overall_weighted_sota"),
            slope_3m_pp=livebench_data.get("cross_release_delta_pp"),
            latest_date=livebench_data.get("latest_eval_date"),
            quadrant=livebench_data.get("quadrant"),
            note_zh=f"月度换题（{livebench_data.get('latest_release_id')}）",
            note_en=f"Monthly refresh ({livebench_data.get('latest_release_id')})",
        )
        for s in livebench_data.get("suites") or []:
            if isinstance(s, Mapping) and s.get("suite_key") == "long_agentic":
                _add_pct_item(
                    item_id="livebench_v2_long_agentic",
                    name="LiveBench 2.0 · Long Agentic",
                    source_id="livebench_v2",
                    source_label="LiveBench 2.0",
                    track_zh="长程 Agent 交付",
                    track_en="Long Agentic Delivery",
                    peak_sota=s.get("peak_sota"),
                    slope_3m_pp=s.get("delta_vs_prev_release_pp"),
                    latest_date=livebench_data.get("latest_eval_date"),
                    quadrant=s.get("quadrant"),
                )
                break

    # 4. Sierra τ-bench (core saturated vs banking & voice-banking windows)
    if isinstance(tau_bench_data, Mapping):
        tau_track_labels = {
            "tau2_core_text": ("文本客服工具流", "Text Tool-Use Agent"),
            "tau3_banking_knowledge": ("银行合规知识检索", "Banking Policy Retrieval"),
            "tau_voice_v1": ("语音交互 Agent", "Voice Agent v1"),
            "tau_voice_banking_knowledge": ("语音银行合规检索", "Voice Banking Compliance"),
            "tau_voice_v2_domain": ("语音专域实体", "Voice v2 Entity Domain"),
        }
        for t in tau_bench_data.get("tracks") or []:
            if not isinstance(t, Mapping):
                continue
            tid = str(t.get("id") or "")
            if tid not in tau_track_labels:
                continue
            t_zh, t_en = tau_track_labels[tid]
            _add_pct_item(
                item_id=tid,
                name=str(t.get("name") or ""),
                source_id="tau_bench",
                source_label="Sierra τ-bench",
                track_zh=t_zh,
                track_en=t_en,
                peak_sota=t.get("peak_sota"),
                slope_3m_pp=t.get("slope_3m_pp"),
                months_50_to_70=t.get("months_50_to_70"),
                latest_date=t.get("latest_date"),
                quadrant=t.get("quadrant"),
            )

    low_sat = sorted(
        [x for x in pct_items if x["quadrant"] == "low_saturation"],
        key=lambda x: (x["peak_sota"], -(x["slope_3m_pp"] or 0.0)),
    )
    climbing = sorted(
        [x for x in pct_items if x["quadrant"] == "climbing"],
        key=lambda x: (-(x["slope_3m_pp"] if x["slope_3m_pp"] is not None else -999.0), x["peak_sota"]),
    )
    near_sat = sorted(
        [x for x in pct_items if x["quadrant"] == "near_saturated"],
        key=lambda x: (-x["peak_sota"], x["name"]),
    )

    # 5. LMArena corroboration (explicitly kept separate from percentage saturation quadrants!)
    arena_tracks: list[dict[str, Any]] = []
    if isinstance(lmarena_data, Mapping):
        for t in lmarena_data.get("tracks") or []:
            if not isinstance(t, Mapping):
                continue
            arena_tracks.append(
                {
                    "id": t.get("id"),
                    "arena": t.get("arena"),
                    "name": t.get("name"),
                    "label_zh": t.get("label_zh"),
                    "label_en": t.get("label_en"),
                    "role": t.get("role"),
                    "metric_unit": t.get("metric_unit"),
                    "mix_into_pct_saturation": False,
                    "latest_top_score": t.get("latest_top_score"),
                    "delta_3m": t.get("delta_3m"),
                    "latest_date": t.get("latest_date"),
                    "median_cost_per_task_usd": t.get("median_cost_per_task_usd"),
                }
            )

    return {
        "thresholds": {"low_max_pct": 40.0, "climbing_max_pct": SATURATION_THRESHOLD_PCT},
        "excludes_elo_from_pct_quadrants": True,
        "counts": {
            "low_saturation": len(low_sat),
            "climbing": len(climbing),
            "near_saturated": len(near_sat),
            "total_pct_benchmarks": len(pct_items),
            "arena_corroboration": len(arena_tracks),
        },
        "low_saturation": low_sat,
        "climbing": climbing,
        "near_saturated": near_sat,
        "arena_corroboration": {
            "mix_into_pct_saturation": False,
            "note_zh": "LMArena 前沿赛道仅作人类偏好旁证与真实 Agent 爬坡斜率参考，不与百分比饱和象限混算。",
            "note_en": "LMArena frontier tracks serve strictly as human-preference & real-world Agent slope references and are never mixed into percentage saturation metrics.",
            "tracks": arena_tracks,
        },
    }


def build_halflife_snapshot(
    *,
    epoch_data: Optional[Mapping[str, Any]] = None,
    swebench_data: Optional[Mapping[str, Any]] = None,
    ats_data: Optional[Mapping[str, Any]] = None,
    marketplace_data: Optional[Mapping[str, Any]] = None,
    eee_data: Optional[Mapping[str, Any]] = None,
    arc_prize_data: Optional[Mapping[str, Any]] = None,
    livebench_data: Optional[Mapping[str, Any]] = None,
    tau_bench_data: Optional[Mapping[str, Any]] = None,
    lmarena_data: Optional[Mapping[str, Any]] = None,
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
                "months_50_to_70": swebench.get("months_50_to_70"),
                "points": swebench.get("frontier_points") or [],
            },
        )

    source_urls: dict[str, str] = {
        "epoch_ai": "https://epoch.ai/data/benchmark_data.zip",
        "swebench": "https://www.swebench.com/",
    }
    p1_sources_present = any(
        x is not None
        for x in (eee_data, arc_prize_data, livebench_data, tau_bench_data, lmarena_data)
    )
    if p1_sources_present:
        source_urls.update(
            {
                "every_eval_ever": "https://huggingface.co/datasets/evaleval/card_backend",
                "arc_prize": "https://arcprize.org/leaderboard",
                "livebench_v2": "https://livebench.ai/",
                "tau_bench": "https://taubench.com/",
                "lmarena": "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset",
            }
        )

    latest_eval_candidates = [
        d
        for d in (
            epoch.get("latest_eval_date"),
            (eee_data or {}).get("latest_eval_date"),
            (arc_prize_data or {}).get("latest_eval_date"),
            (livebench_data or {}).get("latest_eval_date"),
            (tau_bench_data or {}).get("latest_eval_date"),
            (lmarena_data or {}).get("latest_eval_date"),
        )
        if d
    ]
    latest_eval_date = max(latest_eval_candidates) if latest_eval_candidates else as_of

    benchmark_block = {
        "status": epoch.get("status", "unavailable"),
        "is_stale_fallback": bool(epoch.get("is_stale_fallback", False)),
        "degrade_reason": str(epoch.get("degrade_reason") or ""),
        "source_attribution": (
            "Epoch AI (CC-BY 4.0), SWE-bench, Every Eval Ever (MIT), ARC Prize, "
            "LiveBench 2.0, Sierra τ-bench & LMArena"
            if p1_sources_present
            else "Epoch AI (CC-BY 4.0) & SWE-bench Public Leaderboard"
        ),
        "source_urls": source_urls,
        "latest_eval_date": latest_eval_date,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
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
    p1_benchmarks = _build_p1_benchmarks_block(
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        livebench_data=livebench_data,
        tau_bench_data=tau_bench_data,
        lmarena_data=lmarena_data,
    )
    generational_compression = _build_generational_compression(arc_prize_data, tau_bench_data)
    saturation_quadrants = _build_saturation_quadrants(
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        livebench_data=livebench_data,
        tau_bench_data=tau_bench_data,
        lmarena_data=lmarena_data,
    )

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_date": as_of,
        "scope_note": dict(SCOPE_NOTE),
        "benchmark_saturation": benchmark_block,
        "p1_benchmarks": p1_benchmarks,
        "generational_compression": generational_compression,
        "saturation_quadrants": saturation_quadrants,
        "demand_signals_public": {
            "ats": ats,
            "expert_marketplace": marketplace,
        },
        "transmission_lanes": transmission_lanes,
    }

    # Hard Constraint #1: guarantee external snapshot contains zero forbidden company/platform/NC names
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
    gen_comp = snapshot.get("generational_compression") or {}
    quads = snapshot.get("saturation_quadrants") or {}

    lines: list[str] = [
        "## 六、评测能力饱和半衰期与公开需求侧先行信号（对外聚合脱敏口径）",
        "",
        "> **绝对脱敏与严谨措辞红线**：以下均为公开评测基准曲线与匿名聚合需求侧信号。"
        "写入周刊正文时，严禁出现任何具体公司或同业平台名称，一律使用"
        "「20 家前沿 AI 实验室与数据机构公开招聘板」「海外公开专家标注平台」等聚合口径；"
        "严禁将公开评测饱和时长表述为直接测出了私有 NDA 商业售卖窗口，亦严禁引用禁商用源。",
        "",
    ]

    if cohorts:
        lines.append("### 6.1 评测能力饱和压缩统计（Epoch AI CC-BY 4.0，严格按基准真实发布年份分组，统一 70% 饱和线）")
        lines.append("")
        for c in cohorts:
            med = c.get("median_months_50_to_70")
            med_str = f"{med} 个月" if med is not None else "N/A"
            lines.append(
                f"- **{c.get('label_zh', c.get('era'))} 年**：纳入 {c.get('total_benchmarks', 0)} 个基准，"
                f"已达 ≥70% 共 {c.get('reached_70_count', 0)} 个；"
                f"50%→70% 有效样本 n={c.get('n_50_to_70', 0)}，中位时长 **{med_str}**"
            )
        if headline.get("compression_pct") is not None:
            lines.append(
                f"- **饱和压缩结论**：50%→70% 中位时长由 {headline.get('baseline_era')} 年的 "
                f"{headline.get('baseline_median_months_50_to_70')} 个月压缩至 "
                f"{headline.get('latest_era')} 年的 {headline.get('latest_median_months_50_to_70')} 个月"
                f"（缩短 {headline.get('compression_pct')}%）"
            )
        lines.append("")

    newly_sat = bench.get("newly_saturated") or []
    if newly_sat:
        lines.append("### 6.2 近期逼近或突破 70% 饱和警戒线的基准（L3 饱和信号）")
        lines.append("")
        for item in newly_sat[:6]:
            lines.append(
                f"- **{item['name']}**（发布 {item.get('release_date', 'N/A')}）：峰值 SOTA "
                f"{item['peak_sota']}%，50%→70% 仅用 {item['months_50_to_70']} 个月"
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

    arc_comp = gen_comp.get("arc_agi") or {}
    tau_comp = gen_comp.get("tau_family") or {}
    q_counts = quads.get("counts") or {}
    if arc_comp.get("generations") or tau_comp.get("pairs") or q_counts.get("total_pct_benchmarks"):
        lines.append("### 6.6 P1 前沿基准代际饱和对照与多赛道饱和象限（5 大零反爬纯静态源，统一 70% 饱和线）")
        lines.append("")
        if arc_comp.get("generations"):
            gen_parts = []
            for g in arc_comp["generations"]:
                d50 = g.get("days_50_to_70")
                m50 = g.get("months_50_to_70")
                s3 = g.get("slope_3m_pp")
                s3_str = f"，近3月 {s3:+.1f}pp" if s3 is not None else ""
                dur_str = f"50%→70% 用时 {d50} 天（{m50} 月）" if d50 is not None else "待跨过 70%"
                gen_parts.append(f"{g.get('name')} 峰值 {g.get('peak_sota')}%（{dur_str}{s3_str}）")
            comp_v3 = arc_comp.get("v1_to_v3_compression_pct")
            if comp_v3 is not None and comp_v3 > 0:
                comp_note = f"，v1→v3 饱和耗时缩短 **{comp_v3}%**"
            elif comp_v3 is not None and comp_v3 < 0:
                comp_note = f"，v1→v3 饱和耗时变化 **+{abs(comp_v3)}%**"
            else:
                comp_note = ""
            lines.append(
                f"- **ARC-AGI 代际对照（非 Adapter 标准口径，50%→70%）**："
                + "；".join(gen_parts)
                + comp_note
            )
        for pair in tau_comp.get("pairs") or []:
            s3 = pair.get("next_slope_3m_pp")
            s3_str = f"（近3月 {s3:+.1f}pp）" if s3 is not None else ""
            lines.append(
                f"- **τ-bench {pair.get('title_zh')}**："
                f"{pair.get('legacy_name')} {pair.get('legacy_sota')}%（已饱和） vs "
                f"{pair.get('next_name')} **{pair.get('next_sota')}%**{s3_str}"
            )
        low_list = quads.get("low_saturation") or []
        if low_list:
            low_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in low_list[:5])
            lines.append(f"- **低饱和先导窗口（<40%）**：{low_str}")
        climb_list = quads.get("climbing") or []
        if climb_list:
            climb_str = "、".join(
                f"{x['name']} {x['peak_sota']}%"
                + (f"（近3月 {x['slope_3m_pp']:+.1f}pp）" if x.get("slope_3m_pp") else "")
                for x in climb_list[:5]
            )
            lines.append(f"- **爬坡放量主战场（40%–70%）**：{climb_str}")
        arena_tracks = (quads.get("arena_corroboration") or {}).get("tracks") or []
        if arena_tracks:
            arena_parts = []
            for at in arena_tracks:
                if at.get("metric_unit") == "elo":
                    d3 = f"（近3月 {at['delta_3m']:+.0f} Elo）" if at.get("delta_3m") is not None else ""
                    arena_parts.append(f"{at['name']} {at['latest_top_score']} Elo{d3}")
                else:
                    d3 = f"（近3月 {at['delta_3m']:+.1f}pp）" if at.get("delta_3m") is not None else ""
                    arena_parts.append(f"{at['name']} {at['latest_top_score']}%{d3}")
            lines.append(f"- **LMArena 前沿旁证（独立于百分比饱和象限）**：" + "；".join(arena_parts))
        lines.append("")

    section_text = "\n".join(lines).strip() + "\n"
    assert_payload_sanitized(section_text, context="halflife insights_prompt section")
    return section_text
