"""Unified Half-Life Observatory snapshot builder and anonymized prompt formatter.

Combines pure public signals from:
  - P0: Epoch AI benchmark_data.zip (CC-BY 4.0) — strict release-year cohorts
    (2019–2022 / 2023–2024 / 2025–2026), stderr noise filtering (SE <= 5%,
    crossing jump >= 1.5 sigma), 4PL IRT EDI difficulty & capability slopes,
    and built-in eval cost columns
  - P0: SWE-bench public leaderboards.json (Verified SOTA frontier & contamination retirement)
  - P1/P2 (5 zero-anti-bot pure-static frontier benchmark sources):
      * Every Eval Ever (CC BY 4.0) warehouse Parquet + global model_release_dates meta
      * ARC Prize official JSON (comparable non-adapter runs + per-task cost distribution)
      * LiveBench 2.0 direct livebench.ai CSVs (rolling live benchmark, separated from static retreat)
      * Sierra τ-bench S3 submissions (pass^1 -> pass^4 consistency decay + voice/text splits)
      * LMArena HF Parquet (Agent percentage task-success slope reference only; WebDev Elo removed)
  - P0/P2: 20 public Greenhouse/Ashby ATS job boards (Top-2 technical hiring tracks, anonymized)
  - P0/P2: Public overseas expert annotation marketplace (high-barrier premium band, anonymized)

Enforces absolute external sanitization (zero specific company/platform names and zero
non-commercial CC BY-NC / BenchLM / BenchGap sources) via ``assert_payload_sanitized``
before emitting JSON or Markdown prompt sections.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized

SCHEMA_VERSION = "2.0"
SATURATION_LOW_MAX_PCT = 40.0
SATURATION_CLIMBING_MAX_PCT = 60.0
SATURATION_THRESHOLD_PCT = 70.0
SLOPE_QUADRANT_SPLIT = 0.15

SCOPE_NOTE = {
    "zh": (
        "基于 7 大纯公开商用友好评测源（Epoch AI CC BY 4.0、SWE-bench、Every Eval Ever CC BY 4.0、"
        "ARC Prize、LiveBench 2.0、Sierra τ-bench MIT 与 LMArena Agent）及匿名聚合需求侧公开信号"
        "（零新增密钥、排除禁商用源）。全口径统一以 70% SOTA 为饱和撤退线，50%→70% 耗时经标准误门槛"
        "（stderr ≤ 5% 且跨线幅度 ≥ 1.5σ）去噪并合并 2023–2024 组；公开评测半衰期衡量公开基准能力压缩速度，"
        "不等同于私有 NDA 商业售卖窗口，且单次 pass^1 过 70% 不等同于连续 pass^4 生产可部署。"
    ),
    "en": (
        "Built strictly on 7 commercial-safe public benchmark sources (Epoch AI CC BY 4.0, SWE-bench, "
        "Every Eval Ever CC BY 4.0, ARC Prize, LiveBench 2.0, Sierra τ-bench MIT, and LMArena Agent) "
        "plus anonymized public demand-side aggregates (zero added API keys; non-commercial sources excluded). "
        "All panels use a unified 70% SOTA saturation threshold, filter 50%→70% crossings by stderr ≤ 5% & "
        "≥ 1.5σ jump, and merge 2023–2024 cohorts. Public benchmark half-life measures capability compression—"
        "not private NDA commercial windows—and single-trial pass^1 ≥ 70% does not equal pass^4 production reliability."
    ),
}

# Curated Epoch AI benchmarks to merge into the unified percentage saturation radar
# (avoids overlapping with Every Eval Ever / ARC Prize / SWE-bench / τ-bench first-party feeds).
_EPOCH_RADAR_SPECS: tuple[dict[str, str], ...] = (
    {
        "file": "osworld_2_external.csv",
        "id": "epoch_osworld_2",
        "name": "OSWorld 2.0",
        "track_zh": "真实桌面 OS 环境",
        "track_en": "Real Desktop OS Env",
        "demand_key": "agent_env",
    },
    {
        "file": "mazebench_external.csv",
        "id": "epoch_mazebench",
        "name": "MazeBench",
        "track_zh": "空间推理与多步探索",
        "track_en": "Spatial Multi-Step Env",
        "demand_key": "safety_memory",
    },
    {
        "file": "cl_bench_external.csv",
        "id": "epoch_cl_bench",
        "name": "CL-bench",
        "track_zh": "上下文规律习得",
        "track_en": "In-Context Rule Learning",
        "demand_key": "post_training",
    },
    {
        "file": "cl_bench_life_external.csv",
        "id": "epoch_cl_bench_life",
        "name": "CL-bench Life",
        "track_zh": "长程生活场景上下文学习",
        "track_en": "Long-Horizon Context Learning",
        "demand_key": "post_training",
    },
    {
        "file": "rli_external.csv",
        "id": "epoch_rli",
        "name": "Remote Labor Index",
        "track_zh": "真实远程经济项目交付",
        "track_en": "Real Remote Labor Delivery",
        "demand_key": "enterprise_work",
    },
    {
        "file": "posttrainbench_external.csv",
        "id": "epoch_posttrainbench",
        "name": "PostTrainBench",
        "track_zh": "自主模型后训练",
        "track_en": "Autonomous Post-Training",
        "demand_key": "post_training",
    },
    {
        "file": "frontiercode_external.csv",
        "id": "epoch_frontiercode",
        "name": "FrontierCode",
        "track_zh": "前沿算法竞赛编程",
        "track_en": "Frontier Competitive Coding",
        "demand_key": "eval_bench",
    },
    {
        "file": "frontierswe_external.csv",
        "id": "epoch_frontierswe",
        "name": "FrontierSWE",
        "track_zh": "高难系统软件工程",
        "track_en": "Frontier Systems SWE",
        "demand_key": "coding_swe",
    },
    {
        "file": "spireclimb.csv",
        "id": "epoch_spireclimb",
        "name": "SpireClimb",
        "track_zh": "长程策略规划环境",
        "track_en": "Long-Horizon Strategy Env",
        "demand_key": "agent_env",
    },
    {
        "file": "weirdml_v3_external.csv",
        "id": "epoch_weirdml_v3",
        "name": "WeirdML v3",
        "track_zh": "非常规机器学习实验",
        "track_en": "Non-Standard ML Experiments",
        "demand_key": "eval_bench",
    },
)

# Curated high-signal featured labels for the Slope × Current SOTA research scatter SVG
# (avoids cluttering with pre-2023 saturated NLP baselines while retaining full point cloud).
_SCATTER_FEATURED_NAMES: dict[str, str] = {
    "cl-bench": "CL-bench",
    "cl-bench life": "CL-bench Life",
    "osworld 2.0": "OSWorld 2.0",
    "mazebench": "MazeBench",
    "remote labor index": "RLI",
    "posttrainbench": "PostTrainBench",
    "frontiercode": "FrontierCode",
    "gdpval": "GDPval",
    "deepresearch bench": "DeepResearch",
    "frontierswe": "FrontierSWE",
    "weirdml v3": "WeirdML v3",
    "spireclimb": "SpireClimb",
    "balrog": "Balrog",
    "osworld": "OSWorld v1",
    "terminal bench": "Terminal Bench",
    "apex-agents": "APEX-Agents",
    "simpleqa verified": "SimpleQA",
    "gpqa diamond": "GPQA Diamond",
    "arc-agi-2": "ARC-AGI-2",
    "frontiermath-tier-4-v2-private": "FrontierMath T4 v2",
}


def _durability_labels(band: Optional[str]) -> tuple[str, str]:
    if band == "durable":
        return ("长窗口·耐久", "Durable Window")
    if band == "flash":
        return ("高斜率·抢窗口", "High-Slope Sprint")
    if band == "moderate":
        return ("稳步爬坡", "Steady Climb")
    return ("", "")


def _classify_scatter_zone(sota_pct: float, slope: float) -> tuple[str, str, str]:
    if sota_pct < SATURATION_LOW_MAX_PCT:
        if slope < SLOPE_QUADRANT_SPLIT:
            return ("long_window_bet", "长窗口高难押注", "Long-Window Hard Bet")
        return ("high_slope_bet", "高斜率抢窗口", "High-Slope Sprint Bet")
    if sota_pct < SATURATION_CLIMBING_MAX_PCT:
        return ("climbing_40_60", "可切入爬坡", "Actionable Climb")
    if sota_pct < SATURATION_THRESHOLD_PCT:
        return ("warning_60_70", "临线警戒", "Pre-Saturation Warning")
    return ("saturated_retreat", "饱和撤退", "Saturated Retreat")


def _build_slope_sota_quadrant(epoch_data: Mapping[str, Any]) -> dict[str, Any]:
    """Build structured dataset for the 'Capability Slope × Current SOTA' quadrant scatter chart."""
    edi_rows = epoch_data.get("edi_benchmarks") or []
    points: list[dict[str, Any]] = []
    zone_counts: dict[str, int] = {
        "long_window_bet": 0,
        "high_slope_bet": 0,
        "climbing_40_60": 0,
        "warning_60_70": 0,
        "saturated_retreat": 0,
    }

    for row in edi_rows:
        if not isinstance(row, Mapping):
            continue
        sota = row.get("peak_sota")
        slope = row.get("edi_slope")
        rel_year = int(row.get("release_year") or 0)
        if sota is None or slope is None:
            continue
        # Focus scatter plot on 2023-2026 frontier era (exclude legacy 2019-2022 NLP QA clutter)
        if rel_year < 2023:
            continue
        sota_f = round(float(sota), 1)
        slope_f = round(float(slope), 4)
        bname = str(row.get("name") or "").strip()
        key_l = bname.lower()
        zone_id, zone_zh, zone_en = _classify_scatter_zone(sota_f, slope_f)
        zone_counts[zone_id] = zone_counts.get(zone_id, 0) + 1
        short_lbl = _SCATTER_FEATURED_NAMES.get(key_l, bname)
        is_featured = key_l in _SCATTER_FEATURED_NAMES
        dur_band = row.get("durability_band")
        dur_zh, dur_en = _durability_labels(dur_band)
        points.append(
            {
                "id": str(row.get("file") or bname).replace("_external.csv", "").replace(".csv", ""),
                "name": bname,
                "short_label": short_lbl,
                "sota_pct": sota_f,
                "slope": slope_f,
                "slope_source": "epoch_edi_4pl_irt",
                "edi": row.get("edi"),
                "stderr_pct": row.get("peak_stderr"),
                "durability_band": dur_band,
                "durability_zh": dur_zh,
                "durability_en": dur_en,
                "zone": zone_id,
                "zone_zh": zone_zh,
                "zone_en": zone_en,
                "cost_summary": row.get("cost_summary"),
                "release_year": rel_year,
                "latest_eval_date": row.get("latest_eval_date"),
                "is_featured_plot": is_featured,
            }
        )

    points.sort(key=lambda p: (p["sota_pct"], -p["slope"]))
    return {
        "x_metric": "current_sota_pct",
        "y_metric": "epoch_edi_slope_scaled",
        "x_thresholds": [SATURATION_LOW_MAX_PCT, SATURATION_CLIMBING_MAX_PCT, SATURATION_THRESHOLD_PCT],
        "y_slope_split": SLOPE_QUADRANT_SPLIT,
        "source_attribution": "Epoch AI 4PL IRT (edi_scores.csv, CC BY 4.0)",
        "frontier_eci_latest": epoch_data.get("frontier_eci_latest"),
        "points_count": len(points),
        "featured_count": sum(1 for p in points if p["is_featured_plot"]),
        "zone_counts": zone_counts,
        "methodology_note_zh": (
            "横轴为最新公开 SOTA（%），竖向分区线为 40% / 60% / 70%（统一饱和撤退线）；"
            "纵轴为 Epoch AI 4PL IRT 能力斜率（estimated_slope_scaled，斜率越低窗口越耐久，斜率越高突破越迅猛）；"
            "水平误差棒标注原始 CSV 报告的 ±1 SE 标准误，仅纳入 2023–2026 现役未替代基准。"
        ),
        "methodology_note_en": (
            "X-axis: latest public SOTA (%) with 40% / 60% / 70% (unified retreat) zone lines. "
            "Y-axis: Epoch AI 4PL IRT capability slope (estimated_slope_scaled; lower = longer durable window, "
            "higher = steeper capability sweep). Horizontal whiskers show reported ±1 SE; active 2023–2026 benchmarks only."
        ),
        "points": points,
    }


def _build_environment_rotation(
    *,
    epoch_data: Mapping[str, Any],
    swebench_data: Mapping[str, Any],
    eee_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build 'Legacy >=70% Retired -> <40% Next-Gen Environments' contrast pairs."""
    edi_by_file = {
        str(x.get("file") or ""): x
        for x in (epoch_data.get("edi_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    eee_by_id = {
        str(b.get("id") or ""): b
        for b in ((eee_data or {}).get("benchmarks") or [])
        if isinstance(b, Mapping)
    }

    swe_peak = swebench_data.get("peak_sota") if swebench_data.get("status") == "ok" else None
    swe_last = swebench_data.get("last_submission_date") or "2026-02-26"
    osw2 = edi_by_file.get("osworld_2_external.csv") or {}
    cua = eee_by_id.get("eee_cua_bench") or {}
    gpqa_epoch = edi_by_file.get("gpqa_diamond.csv") or {}
    gpqa_eee = eee_by_id.get("eee_gpqa_diamond") or {}
    clb = edi_by_file.get("cl_bench_external.csv") or {}
    hlab = eee_by_id.get("eee_hlab_legal") or {}

    pairs: list[dict[str, Any]] = []

    # Pair 1: Legacy static code benchmark retired -> <40% real desktop/CUA environments
    osw2_sota = osw2.get("peak_sota")
    cua_sota = cua.get("peak_sota")
    if swe_peak is not None and (osw2_sota is not None or cua_sota is not None):
        next_targets = []
        if osw2_sota is not None:
            next_targets.append(
                {
                    "name": "OSWorld 2.0",
                    "sota_pct": round(float(osw2_sota), 1),
                    "edi_slope": osw2.get("edi_slope"),
                    "cost_summary": osw2.get("cost_summary"),
                }
            )
        if cua_sota is not None:
            next_targets.append(
                {
                    "name": "CUA-Bench",
                    "sota_pct": round(float(cua_sota), 1),
                    "edi_slope": None,
                    "cost_summary": None,
                }
            )
        pairs.append(
            {
                "id": "code_to_desktop_env",
                "title_zh": "旧代静态代码题污染退役 → <40% 真实桌面 / CUA 环境",
                "title_en": "Legacy Code Bench Retired → <40% Real Desktop / CUA Envs",
                "legacy_name": "SWE-bench Verified",
                "legacy_sota": round(float(swe_peak), 1),
                "legacy_reason_zh": f"污染退役 · 自 {swe_last} 停更",
                "legacy_reason_en": f"Contaminated · Stalled {swe_last}",
                "next_targets": next_targets,
                "next_note_zh": "长程真实 GUI 操作 · <40% 蓝海窗口开启",
                "next_note_en": "Real multi-app GUI envs · <40% frontier window",
            }
        )

    # Pair 2: Saturated PhD static QA -> <40% durable in-context learning & specialized practice
    gpqa_sota = gpqa_eee.get("peak_sota") or gpqa_epoch.get("peak_sota")
    clb_sota = clb.get("peak_sota")
    hlab_sota = hlab.get("peak_sota")
    if gpqa_sota is not None and (clb_sota is not None or hlab_sota is not None):
        next_targets = []
        if clb_sota is not None:
            next_targets.append(
                {
                    "name": "CL-bench",
                    "sota_pct": round(float(clb_sota), 1),
                    "edi_slope": clb.get("edi_slope"),
                    "cost_summary": clb.get("cost_summary"),
                }
            )
        if hlab_sota is not None:
            next_targets.append(
                {
                    "name": "HLAB Legal",
                    "sota_pct": round(float(hlab_sota), 1),
                    "edi_slope": None,
                    "cost_summary": None,
                }
            )
        pairs.append(
            {
                "id": "static_qa_to_context_legal",
                "title_zh": "博士静态知识 QA 见顶 → <40% 上下文习得与执业判断",
                "title_en": "Static PhD QA Ceiling → <40% In-Context & Legal Practice",
                "legacy_name": "GPQA Diamond",
                "legacy_sota": round(float(gpqa_sota), 1),
                "legacy_reason_zh": "静态见顶 · 公开题集区分度耗尽",
                "legacy_reason_en": "Static ceiling · headroom exhausted",
                "next_targets": next_targets,
                "next_note_zh": "低斜率耐久难题（EDI slope 0.052）· 专家策展高壁垒",
                "next_note_en": "Low-slope durable tasks (EDI 0.052) · expert-curated moat",
            }
        )

    return {
        "title_zh": "老代 70% 退役 → <40% 新环境开启",
        "title_en": "Legacy ≥70% Retired → <40% New Environments",
        "pairs": pairs,
    }


def _build_demand_highlights(
    ats_data: Mapping[str, Any],
    marketplace_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Build anonymized L0 Top-2 hiring tracks & L1 high-barrier expert premium band summaries."""
    ats_total = int(ats_data.get("data_eval_roles_total") or 0)
    ats_boards = int(ats_data.get("tracked_boards_count") or 20)
    raw_top_tracks = ats_data.get("top_hiring_tracks") or []
    if not raw_top_tracks:
        by_dom = [d for d in (ats_data.get("by_domain") or []) if isinstance(d, Mapping) and d.get("active_count", 0) > 0]
        spec = [d for d in by_dom if d.get("domain_id") != "human_data_ops"]
        chosen = spec if len(spec) >= 2 else by_dom
        raw_top_tracks = [
            {
                "domain_id": d.get("domain_id"),
                "label_zh": d.get("label_zh"),
                "label_en": d.get("label_en"),
                "active_count": int(d.get("active_count") or 0),
                "share_pct": round(int(d.get("active_count") or 0) / ats_total * 100.0, 1) if ats_total else 0.0,
                "net_change": int(d.get("net_change") or 0),
            }
            for d in chosen[:2]
        ]

    mkt_total = int(marketplace_data.get("active_projects_total") or 0)
    hr = marketplace_data.get("hourly_rate_usd") or {}
    hb = dict(marketplace_data.get("high_barrier_premium") or {})
    if not hb or hb.get("band_low_usd") is None:
        # Derive gracefully from older cached marketplace snapshots
        by_dom = [d for d in (marketplace_data.get("by_domain") or []) if isinstance(d, Mapping)]
        hb_ids = {"finance_consulting", "agent_eval_env", "medical_science", "legal_compliance", "coding_swe_ml"}
        hb_rated = sorted(
            [d for d in by_dom if d.get("domain_id") in hb_ids and d.get("rate_median_usd") is not None],
            key=lambda d: (-float(d["rate_median_usd"]), -int(d.get("active_count") or 0)),
        )
        hb_vals = [float(d["rate_median_usd"]) for d in hb_rated]
        baseline = hr.get("median") or hr.get("min")
        if hr.get("p75") is not None:
            b_low = int(round(float(hr["p75"])))
            b_high = hr.get("max") or b_low
        elif len(hb_vals) >= 2:
            b_low = int(round(min(hb_vals)))
            b_high = int(round(max(hb_vals)))
        elif len(hb_vals) == 1:
            b_low = int(round(hb_vals[0]))
            b_high = hr.get("max") or b_low
        else:
            b_low = hr.get("median")
            b_high = hr.get("max")
        top_vol = [
            {
                "domain_id": d.get("domain_id"),
                "label_zh": d.get("label_zh"),
                "label_en": d.get("label_en"),
                "active_count": int(d.get("active_count") or 0),
                "share_pct": d.get("share_pct"),
                "rate_median_usd": d.get("rate_median_usd"),
            }
            for d in by_dom
            if d.get("domain_id") != "other_specialist"
        ][:2]
        hb = {
            "band_low_usd": b_low,
            "band_high_usd": b_high,
            "general_baseline_usd": baseline,
            "premium_multiple_low": round(b_low / baseline, 1) if (b_low and baseline) else None,
            "premium_multiple_high": round(b_high / baseline, 1) if (b_high and baseline) else None,
            "top_premium_domains": [
                {
                    "domain_id": d.get("domain_id"),
                    "label_zh": d.get("label_zh"),
                    "label_en": d.get("label_en"),
                    "rate_median_usd": d.get("rate_median_usd"),
                    "active_count": int(d.get("active_count") or 0),
                    "share_pct": d.get("share_pct"),
                }
                for d in hb_rated[:2]
            ],
            "top_volume_domains": top_vol,
        }

    return {
        "l0_top_hiring_tracks": {
            "tracked_boards_count": ats_boards,
            "data_eval_roles_total": ats_total,
            "top_tracks": list(raw_top_tracks)[:2],
        },
        "l1_expert_premium_band": {
            "active_projects_total": mkt_total,
            "sampled_count": int(hr.get("sampled_count") or 0),
            **hb,
        },
    }


def _build_transmission_lanes(
    epoch_data: Mapping[str, Any],
    swebench_data: Mapping[str, Any],
    ats_data: Mapping[str, Any],
    marketplace_data: Mapping[str, Any],
    eee_data: Optional[Mapping[str, Any]] = None,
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
    eee_by_id = {
        str(b.get("id") or ""): b
        for b in ((eee_data or {}).get("benchmarks") or [])
        if isinstance(b, Mapping)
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

    # L0: Early Leading Warnings (unsaturated benchmarks + public hiring / specialist demand)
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

    # L1: Commercial Expansion (high active volume & specialist hourly-rate premium)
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
            "benchmark_name_en": "Marketplace Rank #1",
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
            "benchmark_name_en": "Marketplace Rank #2",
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

    # L2: Open-Source Diffusion (lagging 2-6 months; single consistent SciCode source — HLE/SciCode split cleanly)
    scicode_eee = eee_by_id.get("eee_scicode") or {}
    scicode_sota = scicode_eee.get("peak_sota")
    scicode_slope = scicode_eee.get("slope_3m_pp")
    if scicode_sota is None:
        _, scicode_sota, scicode_slope = _sota_of("scientific_reasoning_eval", "SciCode")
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
            "title_zh": "科学计算编程（临线扩散）",
            "title_en": "Scientific Computing (Pre-Saturation Diffusion)",
            "benchmark_name": "SciCode",
            "sota_pct": round(float(scicode_sota), 1) if scicode_sota is not None else None,
            "gain_6m": round(float(scicode_slope), 1) if scicode_slope is not None else None,
            "evidence_zh": "与主雷达同口径（Every Eval Ever），已进入 60%–70% 临线警戒带",
            "evidence_en": "Unified Every Eval Ever score; now in 60%–70% pre-saturation warning band",
        },
    ]

    # L3: Saturation & Fade (strictly stderr-filtered >=70% benchmarks + contamination-retired SWE-bench)
    swe_peak = swebench_data.get("peak_sota") if swebench_data.get("status") == "ok" else 79.2
    swe_last = swebench_data.get("last_submission_date") or "2026-02-26"
    l3_cards: list[dict[str, Any]] = [
        {
            "id": "coding_agent_generic",
            "title_zh": "通用代码修复（污染退役）",
            "title_en": "Generic Code Patching (Contaminated · Retired)",
            "benchmark_name": "SWE-bench Verified",
            "sota_pct": swe_peak,
            "gain_6m": 0.0,
            "retreat_reason": "contaminated_retired",
            "evidence_zh": f"峰值 {swe_peak}% 后自 {swe_last} 停更（公开题集污染与测试缺陷退役）",
            "evidence_en": f"Stalled at {swe_peak}% since {swe_last} (retired due to contamination & test defects)",
        },
    ]

    # Only include statistically reliable newly_saturated items (EBR-bench 0.1m / MirrorCode 0.4m excluded!)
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
                "retreat_reason": "static_ceiling",
                "evidence_zh": f"50%→70% 耗时 {m50} 个月（峰值 {peak}% · 通过 stderr ≤ 5% 统计门槛）",
                "evidence_en": f"50%→70% in {m50} mo (peak {peak}% · passed stderr ≤ 5% filter)",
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
    """Assemble compact, strictly anonymized per-source summaries for the 5 P1/P2 static feeds."""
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
            "source_attribution": "Every Eval Ever (CC BY 4.0)",
            "license": "CC BY 4.0",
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
            "benchmark_lifecycle": "rolling_live",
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
            "source_attribution": tau_bench_data.get("source_attribution") or "Sierra τ-bench Public Submissions (MIT)",
            "source_url": tau_bench_data.get("source_url") or "https://taubench.com/",
            "latest_eval_date": tau_bench_data.get("latest_eval_date"),
            "parsed_submissions_total": int(tau_bench_data.get("parsed_submissions_total") or 0),
            "consistency_decay": dict(tau_bench_data.get("consistency_decay") or {}),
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
        # Keep only non-Elo Agent slope reference in primary snapshot view
        agent_tracks = [
            {
                **{k: v for k, v in t.items() if k != "frontier_points"},
                "frontier_points": _compact_frontier_points(t.get("frontier_points"), 16),
            }
            for t in (lmarena_data.get("tracks") or [])
            if isinstance(t, Mapping) and str(t.get("metric_unit") or "") != "elo"
        ]
        sources["lmarena"] = {
            "status": lmarena_data.get("status", "unavailable"),
            "is_stale_fallback": bool(lmarena_data.get("is_stale_fallback", False)),
            "degrade_reason": str(lmarena_data.get("degrade_reason") or ""),
            "source_attribution": lmarena_data.get("source_attribution")
            or "LMArena Public Leaderboard Dataset (CC BY 4.0)",
            "source_url": lmarena_data.get("source_url")
            or "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset",
            "latest_eval_date": lmarena_data.get("latest_eval_date"),
            "mix_into_pct_saturation": False,
            "excludes_elo_from_primary_view": True,
            "tracks": agent_tracks,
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
    """Build cross-generation saturation comparisons (retaining τ-bench split & pass^k decay)."""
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
                    "cost_summary": g.get("cost_summary"),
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
        decay = tau_bench_data.get("consistency_decay") or {}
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
                "consistency_decay": decay,
            }

    return out


def _build_saturation_quadrants(
    *,
    epoch_data: Optional[Mapping[str, Any]],
    swebench_data: Optional[Mapping[str, Any]],
    ats_data: Optional[Mapping[str, Any]],
    marketplace_data: Optional[Mapping[str, Any]],
    eee_data: Optional[Mapping[str, Any]],
    arc_prize_data: Optional[Mapping[str, Any]],
    livebench_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
    lmarena_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Group unified percentage benchmarks into 4 decision bands + rolling live benchmarks.

    Bands:
      - ``low_saturation`` (<40%): priority next-gen bets (with L0/L1 demand link & durability tag)
      - ``climbing`` (40%–60%): actionable climbing band
      - ``warning`` (60%–70%): pre-saturation warning (<2 mo production cycle; stop new projects)
      - ``near_saturated`` (>=70%): static/retired retreat pool (with ``static_ceiling`` / ``contaminated_retired``)
      - ``rolling_live``: continuously refreshed LiveBench 2.0 (excluded from static retreat pool)

    LMArena WebDev Elo is completely removed from ``arena_corroboration``; only LMArena Agent
    percentage task-success slope reference is preserved separately.
    """
    pct_items: list[dict[str, Any]] = []
    rolling_live_items: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    ats_domains = {
        d["domain_id"]: int(d.get("active_count") or 0)
        for d in ((ats_data or {}).get("by_domain") or [])
        if isinstance(d, Mapping) and d.get("domain_id")
    }
    mkt_domains = {
        d["domain_id"]: int(d.get("active_count") or 0)
        for d in ((marketplace_data or {}).get("by_domain") or [])
        if isinstance(d, Mapping) and d.get("domain_id")
    }

    def _demand_pair(demand_key: str) -> tuple[str, str]:
        if demand_key == "agent_env":
            a = ats_domains.get("agent_eval_env", 0)
            m = mkt_domains.get("agent_eval_env", 0)
            if a or m:
                return (f"L0 环境/Agent {a} 岗 · L1 评测 {m} 项目", f"L0 {a} env/agent roles · L1 {m} eval projects")
        elif demand_key == "post_training":
            p = ats_domains.get("post_training_rlhf", 0)
            e = ats_domains.get("eval_benchmark", 0)
            if p or e:
                return (f"L0 后训练/记忆 {p} 岗 · 评测研发 {e} 岗", f"L0 {p} post-training · {e} eval R&D roles")
        elif demand_key == "safety_memory":
            s = ats_domains.get("safety_red_team", 0)
            p = ats_domains.get("post_training_rlhf", 0)
            if s or p:
                return (f"L0 安全红队 {s} 岗 · 后训练/记忆 {p} 岗", f"L0 {s} red-team · {p} post-training roles")
        elif demand_key == "legal":
            l_cnt = mkt_domains.get("legal_compliance", 0)
            if l_cnt:
                return (f"L1 法律合规专家 {l_cnt} 个活跃项目", f"L1 {l_cnt} active legal compliance projects")
        elif demand_key == "voice_banking":
            mm = mkt_domains.get("multimodal_creative", 0)
            fin = mkt_domains.get("finance_consulting", 0)
            if mm or fin:
                return (f"L1 音视频 {mm} 项目 · 金融专家 {fin} 项目", f"L1 {mm} audio/MM · {fin} finance projects")
        elif demand_key == "enterprise_work":
            fin = mkt_domains.get("finance_consulting", 0)
            law = mkt_domains.get("legal_compliance", 0)
            ops = mkt_domains.get("enterprise_ops", 0)
            if fin or law or ops:
                return (f"L1 金融/法律/运营 {fin + law + ops} 个活跃项目", f"L1 {fin + law + ops} finance/legal/ops projects")
        elif demand_key == "eval_bench":
            e = ats_domains.get("eval_benchmark", 0)
            if e:
                return (f"L0 评测/基准研发 {e} 岗", f"L0 {e} eval/benchmark R&D roles")
        elif demand_key == "coding_swe":
            c = mkt_domains.get("coding_swe_ml", 0)
            if c:
                return (f"L1 代码/ML 专家 {c} 个活跃项目", f"L1 {c} coding/ML specialist projects")
        return ("", "")

    def _add_pct_item(
        *,
        item_id: str,
        name: str,
        source_id: str,
        source_label: str,
        track_zh: str,
        track_en: str,
        peak_sota: Optional[float],
        slope_3m_pp: Optional[float] = None,
        months_50_to_70: Optional[float] = None,
        latest_date: Optional[str] = None,
        edi: Optional[float] = None,
        edi_slope: Optional[float] = None,
        durability_band: Optional[str] = None,
        stderr_pct: Optional[float] = None,
        cost_summary: Optional[Mapping[str, Any]] = None,
        consistency_decay: Optional[Mapping[str, Any]] = None,
        retreat_reason: Optional[str] = None,
        demand_key: str = "",
        note_zh: str = "",
        note_en: str = "",
    ) -> None:
        if peak_sota is None:
            return
        norm_name = name.strip().lower()
        if norm_name in seen_names:
            return
        seen_names.add(norm_name)

        val = round(float(peak_sota), 2)
        if val < SATURATION_LOW_MAX_PCT:
            q = "low_saturation"
        elif val < SATURATION_CLIMBING_MAX_PCT:
            q = "climbing"
        elif val < SATURATION_THRESHOLD_PCT:
            q = "warning"
        else:
            q = "near_saturated"

        dur_zh, dur_en = _durability_labels(durability_band)
        dem_zh, dem_en = _demand_pair(demand_key) if demand_key else ("", "")

        rr = retreat_reason
        if q == "near_saturated" and not rr:
            rr = "static_ceiling"
        rr_zh = "污染退役" if rr == "contaminated_retired" else ("静态见顶" if rr == "static_ceiling" else "")
        rr_en = "Contaminated" if rr == "contaminated_retired" else ("Static Ceiling" if rr == "static_ceiling" else "")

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
                "edi": edi,
                "edi_slope": edi_slope,
                "durability_band": durability_band,
                "durability_zh": dur_zh,
                "durability_en": dur_en,
                "stderr_pct": stderr_pct,
                "cost_summary": dict(cost_summary) if isinstance(cost_summary, Mapping) else None,
                "consistency_decay": dict(consistency_decay) if isinstance(consistency_decay, Mapping) else None,
                "retreat_reason": rr,
                "retreat_reason_zh": rr_zh,
                "retreat_reason_en": rr_en,
                "demand_signal_zh": dem_zh,
                "demand_signal_en": dem_en,
                "note_zh": note_zh,
                "note_en": note_en,
            }
        )

    # 1. Every Eval Ever curated benchmarks (CC BY 4.0)
    eee_demand_map = {
        "eee_cua_bench": "agent_env",
        "eee_hlab_legal": "legal",
        "eee_finance_agent": "enterprise_work",
    }
    if isinstance(eee_data, Mapping):
        for b in eee_data.get("benchmarks") or []:
            if not isinstance(b, Mapping):
                continue
            bid = str(b.get("id") or "")
            _add_pct_item(
                item_id=bid,
                name=str(b.get("name") or ""),
                source_id="every_eval_ever",
                source_label="Every Eval Ever",
                track_zh=str(b.get("track_zh") or ""),
                track_en=str(b.get("track_en") or ""),
                peak_sota=b.get("peak_sota"),
                slope_3m_pp=b.get("slope_3m_pp"),
                months_50_to_70=b.get("months_50_to_70"),
                latest_date=b.get("latest_date"),
                demand_key=eee_demand_map.get(bid, ""),
            )

    # 2. Epoch AI frontier environments & high-difficulty benchmarks (fills <40% & 40%-70% gaps!)
    edi_by_file = {
        str(x.get("file") or ""): x
        for x in ((epoch_data or {}).get("edi_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    for spec in _EPOCH_RADAR_SPECS:
        ep = edi_by_file.get(spec["file"])
        if not ep:
            continue
        _add_pct_item(
            item_id=spec["id"],
            name=spec["name"],
            source_id="epoch_ai",
            source_label="Epoch AI",
            track_zh=spec["track_zh"],
            track_en=spec["track_en"],
            peak_sota=ep.get("peak_sota"),
            slope_3m_pp=None,
            months_50_to_70=ep.get("months_50_to_70"),
            latest_date=ep.get("latest_eval_date"),
            edi=ep.get("edi"),
            edi_slope=ep.get("edi_slope"),
            durability_band=ep.get("durability_band"),
            stderr_pct=ep.get("peak_stderr"),
            cost_summary=ep.get("cost_summary"),
            demand_key=spec["demand_key"],
        )

    # 3. SWE-bench Verified (explicitly labeled contaminated_retired in >=70% retreat pool)
    if isinstance(swebench_data, Mapping) and swebench_data.get("peak_sota") is not None:
        swe_last = swebench_data.get("last_submission_date") or "2026-02-26"
        _add_pct_item(
            item_id="swebench_verified",
            name="SWE-bench Verified",
            source_id="swebench",
            source_label="SWE-bench",
            track_zh="通用代码补丁",
            track_en="Generic Code Patching",
            peak_sota=swebench_data.get("peak_sota"),
            months_50_to_70=swebench_data.get("months_50_to_70"),
            latest_date=swe_last,
            retreat_reason="contaminated_retired",
            note_zh=f"自 {swe_last} 停更 · 公开污染与测试缺陷退役",
            note_en=f"Stalled since {swe_last} · contamination & test defects",
        )

    # 4. ARC Prize (v1 / v2 / v3 comparable non-adapter, with per-task cost_summary)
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
                cost_summary=g.get("cost_summary"),
                retreat_reason="static_ceiling",
                note_zh=note_zh,
                note_en=note_en,
            )

    # 5. LiveBench 2.0 -> explicitly marked 'rolling_live' and kept OUT of static retreat pool!
    if isinstance(livebench_data, Mapping) and livebench_data.get("overall_weighted_sota") is not None:
        rel_id = livebench_data.get("latest_release_id")
        delta = livebench_data.get("cross_release_delta_pp")
        rolling_live_items.append(
            {
                "id": "livebench_v2_overall",
                "name": "LiveBench 2.0 (Weighted)",
                "source_id": "livebench_v2",
                "source_label": "LiveBench 2.0",
                "track_zh": "防污染动态综合",
                "track_en": "Contamination-Free Composite",
                "metric_unit": "pct",
                "peak_sota": round(float(livebench_data["overall_weighted_sota"]), 2),
                "slope_3m_pp": round(float(delta), 2) if delta is not None else None,
                "latest_date": livebench_data.get("latest_eval_date"),
                "benchmark_lifecycle": "rolling_live",
                "lifecycle_zh": "滚动活基准",
                "lifecycle_en": "Rolling Live",
                "note_zh": f"月度换题主动加难（{rel_id}），不归入静态撤退池",
                "note_en": f"Monthly question refresh ({rel_id}); excluded from static retreat",
            }
        )
        for s in livebench_data.get("suites") or []:
            if isinstance(s, Mapping) and s.get("suite_key") == "long_agentic":
                s_delta = s.get("delta_vs_prev_release_pp")
                rolling_live_items.append(
                    {
                        "id": "livebench_v2_long_agentic",
                        "name": "LiveBench 2.0 · Long Agentic",
                        "source_id": "livebench_v2",
                        "source_label": "LiveBench 2.0",
                        "track_zh": "长程 Agent 交付",
                        "track_en": "Long Agentic Delivery",
                        "metric_unit": "pct",
                        "peak_sota": round(float(s["peak_sota"]), 2),
                        "slope_3m_pp": round(float(s_delta), 2) if s_delta is not None else None,
                        "latest_date": livebench_data.get("latest_eval_date"),
                        "benchmark_lifecycle": "rolling_live",
                        "lifecycle_zh": "滚动活基准",
                        "lifecycle_en": "Rolling Live",
                        "note_zh": f"月度刷新（{rel_id}）",
                        "note_en": f"Monthly refresh ({rel_id})",
                    }
                )
                break

    # 6. Sierra τ-bench (attach pass^1 -> pass^4 consistency decay + demand links)
    if isinstance(tau_bench_data, Mapping):
        tau_track_labels = {
            "tau2_core_text": ("文本客服工具流", "Text Tool-Use Agent", ""),
            "tau3_banking_knowledge": ("银行合规知识检索", "Banking Policy Retrieval", "enterprise_work"),
            "tau_voice_v1": ("语音交互 Agent", "Voice Agent v1", ""),
            "tau_voice_banking_knowledge": ("语音银行合规检索", "Voice Banking Compliance", "voice_banking"),
            "tau_voice_v2_domain": ("语音专域实体", "Voice v2 Entity Domain", ""),
        }
        decay_map = tau_bench_data.get("consistency_decay") or {}
        for t in tau_bench_data.get("tracks") or []:
            if not isinstance(t, Mapping):
                continue
            tid = str(t.get("id") or "")
            if tid not in tau_track_labels:
                continue
            t_zh, t_en, dkey = tau_track_labels[tid]
            t_decay = t.get("consistency_decay") or decay_map.get(tid)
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
                consistency_decay=t_decay,
                demand_key=dkey,
            )

    low_sat = sorted(
        [x for x in pct_items if x["quadrant"] == "low_saturation"],
        key=lambda x: (x["peak_sota"], x["name"]),
    )
    climbing = sorted(
        [x for x in pct_items if x["quadrant"] == "climbing"],
        key=lambda x: (x["peak_sota"], x["name"]),
    )
    warning = sorted(
        [x for x in pct_items if x["quadrant"] == "warning"],
        key=lambda x: (-x["peak_sota"], x["name"]),
    )
    near_sat = sorted(
        [x for x in pct_items if x["quadrant"] == "near_saturated"],
        key=lambda x: (0 if x.get("retreat_reason") == "contaminated_retired" else 1, -x["peak_sota"], x["name"]),
    )

    # 7. LMArena Agent corroboration ONLY (WebDev Elo removed from primary view!)
    arena_tracks: list[dict[str, Any]] = []
    if isinstance(lmarena_data, Mapping):
        for t in lmarena_data.get("tracks") or []:
            if not isinstance(t, Mapping):
                continue
            if str(t.get("metric_unit") or "") == "elo" or str(t.get("arena") or "") == "webdev":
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
        "thresholds": {
            "low_max_pct": SATURATION_LOW_MAX_PCT,
            "climbing_max_pct": SATURATION_CLIMBING_MAX_PCT,
            "warning_max_pct": SATURATION_THRESHOLD_PCT,
            "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        },
        "excludes_elo_from_pct_quadrants": True,
        "excludes_elo_from_primary_view": True,
        "counts": {
            "low_saturation": len(low_sat),
            "climbing": len(climbing),
            "warning": len(warning),
            "near_saturated": len(near_sat),
            "rolling_live": len(rolling_live_items),
            "total_pct_benchmarks": len(pct_items) + len(rolling_live_items),
            "arena_corroboration": len(arena_tracks),
        },
        "low_saturation": low_sat,
        "climbing": climbing,
        "warning": warning,
        "near_saturated": near_sat,
        "rolling_live": rolling_live_items,
        "arena_corroboration": {
            "mix_into_pct_saturation": False,
            "excludes_elo_from_primary_view": True,
            "note_zh": "仅保留 LMArena Agent 真实任务成功率作斜率旁证（已移除无饱和上限的 WebDev Elo 胶囊）。",
            "note_en": "Retains LMArena Agent task-success slope reference only (unbounded WebDev Elo removed from primary view).",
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
            1 if len(rep_curves) >= 1 else len(rep_curves),
            {
                "id": "swebench_verified",
                "name": f"SWE-bench {swebench.get('leaderboard', 'Verified')}",
                "era": "2023-2024",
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
            "Epoch AI (CC BY 4.0), SWE-bench, Every Eval Ever (CC BY 4.0), ARC Prize, "
            "LiveBench 2.0, Sierra τ-bench (MIT) & LMArena Agent (CC BY 4.0)"
            if p1_sources_present
            else "Epoch AI (CC BY 4.0) & SWE-bench Public Leaderboard"
        ),
        "source_urls": source_urls,
        "latest_eval_date": latest_eval_date,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "total_parsed_curves": int(epoch.get("total_parsed_curves") or 0),
        "percentage_curves": int(epoch.get("percentage_curves") or 0),
        "cohort_eligible_benchmarks": int(epoch.get("cohort_eligible_benchmarks") or 0),
        "cohort_definition": str(epoch.get("cohort_definition") or "strict_release_year"),
        "noise_filter_rule": dict(epoch.get("noise_filter_rule") or {}),
        "noise_filtered_crossings": list(epoch.get("noise_filtered_crossings") or []),
        "frontier_eci_latest": epoch.get("frontier_eci_latest"),
        "pre_2019_excluded": list(epoch.get("pre_2019_excluded") or []),
        "cohorts": list(epoch.get("cohorts") or []),
        "headline_metrics": dict(epoch.get("headline_metrics") or {}),
        "representative_curves": rep_curves,
        "track_saturation": list(epoch.get("track_saturation") or []),
        "edi_benchmarks": list(epoch.get("edi_benchmarks") or []),
        "unsaturated_rising": list(epoch.get("unsaturated_rising") or []),
        "newly_saturated": list(epoch.get("newly_saturated") or []),
        "swebench_summary": swebench,
    }

    transmission_lanes = _build_transmission_lanes(epoch, swebench, ats, marketplace, eee_data=eee_data)
    p1_benchmarks = _build_p1_benchmarks_block(
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        livebench_data=livebench_data,
        tau_bench_data=tau_bench_data,
        lmarena_data=lmarena_data,
    )
    generational_compression = _build_generational_compression(arc_prize_data, tau_bench_data)
    environment_rotation = _build_environment_rotation(
        epoch_data=epoch,
        swebench_data=swebench,
        eee_data=eee_data,
    )
    slope_sota_quadrant = _build_slope_sota_quadrant(epoch)
    saturation_quadrants = _build_saturation_quadrants(
        epoch_data=epoch,
        swebench_data=swebench,
        ats_data=ats,
        marketplace_data=marketplace,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        livebench_data=livebench_data,
        tau_bench_data=tau_bench_data,
        lmarena_data=lmarena_data,
    )
    demand_highlights = _build_demand_highlights(ats, marketplace)

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_date": as_of,
        "scope_note": dict(SCOPE_NOTE),
        "benchmark_saturation": benchmark_block,
        "p1_benchmarks": p1_benchmarks,
        "slope_sota_quadrant": slope_sota_quadrant,
        "environment_rotation": environment_rotation,
        "generational_compression": generational_compression,
        "saturation_quadrants": saturation_quadrants,
        "demand_highlights": demand_highlights,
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
    highlights = snapshot.get("demand_highlights") or {}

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
        lines.append("### 6.1 评测能力饱和压缩统计（Epoch AI CC BY 4.0，统一 70% 饱和线，经 stderr ≤ 5% 去噪）")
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
        lines.append("### 6.2 近期突破 70% 饱和警戒线的基准（L3 饱和信号，已剔除高标准误毛刺）")
        lines.append("")
        for item in newly_sat[:6]:
            lines.append(
                f"- **{item['name']}**（发布 {item.get('release_date', 'N/A')}）：峰值 SOTA "
                f"{item['peak_sota']}%，50%→70% 用时 {item['months_50_to_70']} 个月"
            )
        swe = bench.get("swebench_summary") or {}
        if swe.get("status") == "ok" and swe.get("peak_sota") is not None:
            lines.append(
                f"- **SWE-bench {swe.get('leaderboard', 'Verified')}（污染退役）**：峰值 {swe['peak_sota']}% "
                f"（{swe.get('peak_date')}），自 {swe.get('last_submission_date')} 起停更退役"
            )
        lines.append("")

    unsat = bench.get("unsaturated_rising") or []
    if unsat:
        lines.append("### 6.3 尚未饱和的前沿基准（L0 先行预警候选）")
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
        top_t = (highlights.get("l0_top_hiring_tracks") or {}).get("top_tracks") or []
        top_t_str = (
            "；Top 2 研发赛道：" + "、".join(f"{t['label_zh']}（{t['active_count']} 岗）" for t in top_t)
            if top_t
            else ""
        )
        net = ats.get("net_change_this_week", 0)
        net_str = f"{net:+d}" if not ats.get("is_baseline_snapshot") else "基线首期"
        lines.append(
            f"- 后训练 / 人类数据 / 评测相关在招岗：**{ats.get('data_eval_roles_total', 0)}** 个"
            f"（周净变动：{net_str}；成功采样 {ats.get('boards_succeeded', 0)}/{ats.get('tracked_boards_count', 20)} 家公开招聘板{top_t_str}）"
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
        prem = highlights.get("l1_expert_premium_band") or {}
        if prem.get("band_low_usd") and prem.get("band_high_usd"):
            prem_str = f"高壁垒专家溢价带 ${prem['band_low_usd']}–${prem['band_high_usd']}/hr"
        else:
            hr = mkt.get("hourly_rate_usd") or {}
            prem_str = (
                f"${hr['min']}–${hr['max']}/hr"
                if hr.get("min") is not None and hr.get("max") is not None
                else "暂未抽样到时薪"
            )
        lines.append(
            f"- 活跃公开专家项目：**{mkt.get('active_projects_total', 0)}** 个{stale_note}；{prem_str}"
        )
        for dom in (mkt.get("by_domain") or [])[:6]:
            lines.append(
                f"  - 领域「{dom['label_zh']}」：{dom['active_count']} 个（占 {dom['share_pct']}%）"
            )
        lines.append("")

    tau_comp = gen_comp.get("tau_family") or {}
    q_counts = quads.get("counts") or {}
    if tau_comp.get("pairs") or q_counts.get("total_pct_benchmarks"):
        lines.append("### 6.6 前沿基准进退分区（<40% 押注 / 40%–60% 爬坡 / 60%–70% 临线警戒 / ≥70% 撤退）")
        lines.append("")
        for pair in tau_comp.get("pairs") or []:
            s3 = pair.get("next_slope_3m_pp")
            s3_str = f"（近3月 {s3:+.1f}pp）" if s3 is not None else ""
            lines.append(
                f"- **τ-bench {pair.get('title_zh')}**："
                f"{pair.get('legacy_name')} {pair.get('legacy_sota')}%（已饱和） vs "
                f"{pair.get('next_name')} **{pair.get('next_sota')}%**{s3_str}"
            )
        retail_decay = (tau_comp.get("consistency_decay") or {}).get("tau2_retail") or {}
        if retail_decay.get("best_pass_1") is not None and retail_decay.get("best_pass_4") is not None:
            lines.append(
                f"- **τ²-bench 一致性衰减（防误撤）**：Retail 域单次 pass^1 {retail_decay['best_pass_1']}% "
                f"→ 连续 pass^4 跌至 **{retail_decay['best_pass_4']}%**（-{retail_decay['best_drop_pp']}pp），单次过 70% 不等于生产可部署"
            )
        low_list = quads.get("low_saturation") or []
        if low_list:
            low_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in low_list[:6])
            lines.append(f"- **优先押注（<40%）**：{low_str}")
        climb_list = quads.get("climbing") or []
        if climb_list:
            climb_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in climb_list[:6])
            lines.append(f"- **可切入爬坡（40%–60%）**：{climb_str}")
        warn_list = quads.get("warning") or []
        if warn_list:
            warn_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in warn_list[:6])
            lines.append(f"- **临线撤退警戒（60%–70%，只收尾不新立项）**：{warn_str}")
        rolling_list = quads.get("rolling_live") or []
        if rolling_list:
            roll_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in rolling_list)
            lines.append(f"- **滚动活基准（月度换题，移出静态撤退池）**：{roll_str}")
        arena_tracks = (quads.get("arena_corroboration") or {}).get("tracks") or []
        if arena_tracks:
            arena_parts = []
            for at in arena_tracks:
                d3 = f"（近3月 {at['delta_3m']:+.1f}pp）" if at.get("delta_3m") is not None else ""
                arena_parts.append(f"{at['name']} {at['latest_top_score']}%{d3}")
            lines.append("- **LMArena Agent 斜率参考（已去除 WebDev Elo 干扰）**：" + "；".join(arena_parts))
        lines.append("")

    section_text = "\n".join(lines).strip() + "\n"
    assert_payload_sanitized(section_text, context="halflife insights_prompt section")
    return section_text
