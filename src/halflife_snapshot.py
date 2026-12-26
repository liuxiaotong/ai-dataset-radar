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

import calendar
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import re
import statistics
from typing import Any, Mapping, Optional

from halflife_forecast import build_prediction_radar, build_recent_changes
from halflife_sanitizer import assert_payload_external_clean, assert_payload_sanitized
from scrapers.epoch_benchmarks import (
    COHORT_SPECS,
    compute_kaplan_meier,
    compute_log_rank_test,
)

SCHEMA_VERSION = "3.0"
SATURATION_LOW_MAX_PCT = 40.0
SATURATION_CLIMBING_MAX_PCT = 60.0
SATURATION_THRESHOLD_PCT = 70.0
SLOPE_LOW_MAX = 0.10
SLOPE_HIGH_MIN = 0.20
SLOPE_QUADRANT_SPLIT = SLOPE_HIGH_MIN
STALE_H2_CUTOFF_DATE = "2026-07-01"

SCOPE_NOTE = {
    "zh": (
        "基于 14 个独立公开基准源（12 个采集器，含 Epoch AI、Every Eval Ever、SWE-bench、SWE-rebench V2、AndroidWorld、"
        "MCPMark Verified、ARC Prize、LiveBench 2.0、Sierra τ-bench / τ-Voice v2、LMArena Agent、Terminal-Bench、"
        "OSWorld-V2、KernelBench 与 CyberGym / CyberBinGym）及 2 类匿名聚合需求侧源（行业公开招聘板与专家任务市场，共 16 个独立源）持续追踪；"
        "各上游源均逐源保留并标注其原始许可（尚未公开声明数据条款者如实标注为待核实，不对汇总层整体套用单一许可）。"
        "全口径采用统一 70% 饱和线：主口径为「发布 → 跨过 70%」Kaplan-Meier 右删失生存中位寿命（Greenwood 95% CI，排除发布前已过 70% 的追溯评测并过滤 superseded_by 与同家族重复），"
        "辅口径为「50%→70%」起飞爬坡速度（KM 校正并纳入 0 天突破）；上游报告标准误者按 stderr ≤ 5% 且跨线幅度 ≥ 1.5σ 校验，未报告标准误者默认保留并在方法论审计中如实列明。"
        "公开基准饱和速度反映公开评测集的区分度衰减，不等同于真实专有任务的复杂度，且单次 pass¹ 过 70% 不等同于连续 pass⁴ 生产可用。"
        "样本边界与稳健性说明：默认 KM 生存曲线基于 Epoch AI 全集（含恢复的 non-ECI 基准与 CMU TheAgentCompany，已去重，三代共 n=49，2019–2022 为 n=9、2023–2024 为 n=10、2025–2026 为 n=30，2025–2026 单源中位 10.7 个月；"
        "Log-Rank p 值对应首尾队列比较，相邻年代差异单独披露）；快照并同步产出多源去重全集 KM（multi_source_km，共 n=70，2019–2022 为 n=9、2023–2024 为 n=16、2025–2026 为 n=45，2025–2026 中位寿命 11.7 个月，融合 Every Eval Ever 清洗日期后的中文、多语言与医疗/法律/金融垂直基准及第一方活源，并按活源更新删失日期）。"
        "4PL IRT 能力斜率象限仅覆盖 Epoch ECI 拟合子集；虽已补入 BrowseComp-ZH、Global-MMLU-Lite、HealthBench Hard、Legal Research Bench 与 Finance Agent v2 等中文及垂直基准，"
        "全站整体与需求侧信号仍以英文公开评测与海外市场为主，且 2025–2026 队列中 2026 年发布基准观察期仅 0–12 个月（短窗口易放大早期快饱和事件权重，已拆分 2025 vs 2026 窗口披露）。"
        "敏感性检验表明：「2023 年后公开基准寿命较 2019–2022 显著缩短」的大方向稳健，但多源并入高难与垂直基准后 2025–2026 综合中位寿命长于单源点估计，"
        "且 2023–2024 至 2025–2026 段的二次加速幅度对样本构成敏感，请结合下方单基准分赛道数据综合解读。"
    ),
    "en": (
        "Continuously compiled from 14 independent public benchmark feeds (12 collectors covering Epoch AI, Every Eval Ever, "
        "SWE-bench, SWE-rebench V2, AndroidWorld, MCPMark Verified, ARC Prize, LiveBench 2.0, Sierra τ-bench / τ-Voice v2, "
        "LMArena Agent, Terminal-Bench, OSWorld-V2, KernelBench, and CyberGym / CyberBinGym) plus 2 anonymized demand feeds "
        "(public hiring boards and a specialist task marketplace; 16 independent sources total). Each upstream feed retains its "
        "own original license record (unverified leaderboard data terms are explicitly marked rather than assumed, with no "
        "blanket license applied to the combined bundle). Panels use a unified 70% saturation threshold: the primary metric "
        "reports Kaplan-Meier right-censored effective shelf-life (release → 70%, Greenwood 95% CI, excluding retrospective "
        "benchmarks saturated before release and deduplicating superseded_by and same-family siblings), paired with a secondary "
        "50%→70% takeoff pace (KM-adjusted, including 0-day breakthroughs). Upstream-reported standard errors are filtered at "
        "stderr ≤ 5% and ≥ 1.5σ step size; benchmarks omitting upstream stderr are retained and disclosed in the methodology audit. "
        "Public benchmark compression reflects test-set headroom rather than real-world task difficulty, and single-trial pass¹ ≥ 70% "
        "does not imply pass⁴ operational reliability. "
        "Sample Boundary & Robustness Disclosure: The default KM survival series uses the cleaned Epoch AI full pool (including "
        "recovered non-ECI benchmarks and CMU TheAgentCompany; n=49 across 2019–2022 n=9, 2023–2024 n=10, 2025–2026 n=30, "
        "2025–2026 single-source median 10.7 mo; headline log-rank p-values compare 2019–2022 vs. 2025–2026 with adjacent-cohort "
        "tests disclosed separately); a companion multi-source deduplicated KM pool (multi_source_km, n=70: 2019–2022 n=9, "
        "2023–2024 n=16, 2025–2026 n=45, 2025–2026 median 11.7 mo) merges cleaned Every Eval Ever verticals and first-party "
        "live feeds with updated censoring dates. The 4PL IRT capability-slope quadrant covers only Epoch's ECI-fitted subset. "
        "Although Chinese-native (BrowseComp-ZH), multilingual (Global-MMLU-Lite), and clinical/legal/finance benchmarks "
        "(HealthBench Hard, Legal Research Bench, Finance Agent v2) have been added, overall benchmark and demand coverage remains "
        "skewed toward English benchmarks and international hiring/task boards, and 2026 releases within the 2025–2026 cohort have "
        "only 0–12 months of follow-up (disclosed via an explicit 2025 vs. 2026 window split). Sensitivity checks confirm that "
        "post-2023 shelf-life compression versus 2019–2022 is directionally robust, whereas expanding to unsaturated hard and "
        "vertical benchmarks extends the 2025–2026 median beyond the single-source point estimate and attenuates apparent 2023–2024 → 2025–2026 "
        "acceleration. Interpret the headline survival metric alongside the per-track panels below."
    ),
}

# Curated Epoch AI benchmarks to merge into the unified percentage saturation radar
# (avoids overlapping with Every Eval Ever / ARC Prize / SWE-bench / τ-bench / OSWorld-V2 first-party feeds).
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
        "file": "rli_external.csv",
        "id": "epoch_rli",
        "name": "Remote Labor Index",
        "source_label": "CAIS / Epoch AI",
        "track_zh": "真实远程任务交付",
        "track_en": "End-to-End Remote Tasks",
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
        "track_zh": "开放式机器学习实验",
        "track_en": "Open-Ended ML Research",
        "demand_key": "eval_bench",
    },
)

# Benchmarks whose last public scoring predates 2026 H2 flagships (Spring/Summer models only):
# explicitly excluded from core <40% priority bets and downgraded to pending-retest warning.
_EPOCH_STALE_PENDING_SPECS: tuple[dict[str, str], ...] = (
    {
        "file": "cl_bench_external.csv",
        "id": "epoch_cl_bench",
        "name": "CL-bench",
        "track_zh": "上下文规律习得",
        "track_en": "In-Context Rule Learning",
    },
    {
        "file": "cl_bench_life_external.csv",
        "id": "epoch_cl_bench_life",
        "name": "CL-bench Life",
        "track_zh": "长程生活场景上下文学习",
        "track_en": "Long-Horizon Context Learning",
    },
)

# Curated high-signal featured labels for the Slope × Current SOTA research scatter SVG
# (avoids cluttering with pre-2023 saturated NLP baselines & excludes vendor-owned suites).
_SCATTER_FEATURED_NAMES: dict[str, str] = {
    "cl-bench": "CL-bench*",
    "cl-bench life": "CL-bench Life*",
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
    "osworld": "OSWorld Verified",
    "terminal bench": "Terminal-Bench 4.1",
    "simpleqa verified": "SimpleQA",
    "gpqa diamond": "GPQA Diamond",
    "arc-agi-2": "ARC-AGI-2",
    "frontiermath-tier-4-v2-private": "FrontierMath T4 v2",
}


def _slope_tier_band(slope: Optional[float]) -> Optional[str]:
    if slope is None:
        return None
    val = float(slope)
    if val < SLOPE_LOW_MAX:
        return "durable"
    if val < SLOPE_HIGH_MIN:
        return "moderate"
    return "flash"


def _durability_labels(band: Optional[str]) -> tuple[str, str]:
    if band == "durable":
        return ("低斜率·缓升", "Low-Slope, Gradual")
    if band == "flash":
        return ("高斜率·加速", "High-Slope Rise")
    if band == "moderate":
        return ("中斜率·稳步爬坡", "Moderate Slope")
    return ("", "")


def _classify_scatter_zone(sota_pct: float, slope: float) -> tuple[str, str, str]:
    if sota_pct < SATURATION_LOW_MAX_PCT:
        if slope < SLOPE_HIGH_MIN:
            return ("low_slope_frontier", "低斜率高难前沿", "Low-Slope Hard Frontier")
        return ("high_slope_frontier", "高斜率加速前沿", "High-Slope Accelerating Frontier")
    if sota_pct < SATURATION_CLIMBING_MAX_PCT:
        return ("climbing_40_60", "中段爬坡带 (40%–60%)", "Climbing Band (40%–60%)")
    if sota_pct < SATURATION_THRESHOLD_PCT:
        return ("warning_60_70", "临饱和预警 (60%–70%)", "Near-Saturation Watch (60%–70%)")
    return ("saturated_70_plus", "已饱和区间 (≥70%)", "Saturated Benchmarks (≥70%)")


def _build_slope_sota_quadrant(
    epoch_data: Mapping[str, Any],
    *,
    osworld_v2_data: Optional[Mapping[str, Any]] = None,
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    eee_data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build structured dataset for the 'Capability Slope × Current SOTA' quadrant scatter chart."""
    edi_rows = epoch_data.get("edi_benchmarks") or []
    points: list[dict[str, Any]] = []
    zone_counts: dict[str, int] = {
        "low_slope_frontier": 0,
        "high_slope_frontier": 0,
        "climbing_40_60": 0,
        "warning_60_70": 0,
        "saturated_70_plus": 0,
    }
    osw_live_ok = (
        isinstance(osworld_v2_data, Mapping)
        and osworld_v2_data.get("status") in ("ok", "degraded_fallback")
        and osworld_v2_data.get("peak_sota") is not None
    )
    tb_live_ok = (
        isinstance(terminal_bench_data, Mapping)
        and terminal_bench_data.get("status") in ("ok", "degraded_fallback")
        and (
            terminal_bench_data.get("single_model_peak_sota") is not None
            or terminal_bench_data.get("peak_sota") is not None
        )
    )
    eee_by_id = {
        str(b.get("id") or ""): b
        for b in ((eee_data or {}).get("benchmarks") or [])
        if isinstance(b, Mapping)
    }
    osw_v1_eee = eee_by_id.get("eee_osworld_verified") or {}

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
        bname = str(row.get("name") or "").strip()
        key_l = bname.lower()
        file_name = str(row.get("file") or "").strip()
        latest_dt = str(row.get("latest_eval_date") or "")
        sota_f = round(float(sota), 1)
        slope_f = round(float(slope), 4)
        se_val = row.get("peak_stderr")
        short_lbl = _SCATTER_FEATURED_NAMES.get(key_l, bname)

        # Override lagged Epoch OSWorld 2.0 (31.4% July) with live first-party rolling OSWorld-V2
        if file_name == "osworld_2_external.csv" and osw_live_ok:
            sota_f = round(float(osworld_v2_data["peak_sota"]), 1)
            bname = str(osworld_v2_data.get("display_name") or "OSWorld-V2")
            short_lbl = bname
            latest_dt = str(osworld_v2_data.get("latest_eval_date") or latest_dt)

        # Unify OSWorld v1 (Epoch 72.1%) with OSWorld Verified (86.1%) to eliminate same-page drift
        if file_name == "os_world_external.csv" and osw_v1_eee.get("peak_sota") is not None:
            sota_f = round(float(osw_v1_eee["peak_sota"]), 1)
            bname = "OSWorld Verified"
            short_lbl = "OSWorld Verified"
            latest_dt = str(osw_v1_eee.get("latest_date") or latest_dt)

        # Unify legacy Epoch Terminal Bench (84.7%) with live Terminal-Bench 4.1 single-model (68.2% ± 2.1%)
        if file_name == "terminalbench_external.csv" and tb_live_ok:
            tb_s = float(terminal_bench_data.get("single_model_peak_sota") or terminal_bench_data["peak_sota"])
            sota_f = round(tb_s, 1)
            bname = str(terminal_bench_data.get("display_name") or "Terminal-Bench 4.1")
            short_lbl = bname
            se_val = terminal_bench_data.get("single_model_ci95_half_width") or se_val
            latest_dt = str(terminal_bench_data.get("latest_eval_date") or latest_dt)

        # Mark CL-bench / CL-bench Life missing 2026 H2 flagships explicitly as stale pending retest
        is_stale_pending = file_name in ("cl_bench_external.csv", "cl_bench_life_external.csv") or (
            sota_f < SATURATION_LOW_MAX_PCT and bool(latest_dt) and latest_dt < STALE_H2_CUTOFF_DATE
        )

        zone_id, zone_zh, zone_en = _classify_scatter_zone(sota_f, slope_f)
        if not is_stale_pending:
            zone_counts[zone_id] = zone_counts.get(zone_id, 0) + 1
        is_featured = key_l in _SCATTER_FEATURED_NAMES
        dur_band = _slope_tier_band(slope_f)
        dur_zh, dur_en = _durability_labels(dur_band)
        points.append(
            {
                "id": str(row.get("file") or bname).replace("_external.csv", "").replace(".csv", ""),
                "name": bname,
                "short_label": short_lbl,
                "sota_pct": sota_f,
                "slope": slope_f,
                "slope_source": "epoch_eci_4pl_irt",
                "edi": row.get("edi"),
                "stderr_pct": se_val,
                "durability_band": dur_band,
                "durability_zh": dur_zh,
                "durability_en": dur_en,
                "zone": zone_id,
                "zone_zh": zone_zh,
                "zone_en": zone_en,
                "is_stale_pending": is_stale_pending,
                "stale_tag_zh": "缺 2026 H2 旗舰·待复测" if is_stale_pending else "",
                "stale_tag_en": "Missing 2026 H2 Flagships · Pending Retest" if is_stale_pending else "",
                "cost_summary": row.get("cost_summary"),
                "release_year": rel_year,
                "latest_eval_date": latest_dt,
                "is_featured_plot": is_featured,
            }
        )

    points.sort(key=lambda p: (p["sota_pct"], -p["slope"]))
    se_reported_count = sum(1 for p in points if p.get("stderr_pct") is not None and float(p["stderr_pct"]) > 0.2)
    return {
        "x_metric": "current_sota_pct",
        "y_metric": "epoch_eci_slope_scaled",
        "x_thresholds": [SATURATION_LOW_MAX_PCT, SATURATION_CLIMBING_MAX_PCT, SATURATION_THRESHOLD_PCT],
        "y_slope_split": SLOPE_HIGH_MIN,
        "y_slope_thresholds": [SLOPE_LOW_MAX, SLOPE_HIGH_MIN],
        "se_reported_count": se_reported_count,
        "source_attribution": "Epoch AI 4PL IRT (CC BY 4.0)",
        "frontier_eci_latest": epoch_data.get("frontier_eci_latest"),
        "points_count": len(points),
        "featured_count": sum(1 for p in points if p["is_featured_plot"]),
        "zone_counts": zone_counts,
        "methodology_note_zh": (
            f"横轴为最新公开 SOTA（%），竖向参考线为 40% / 60% / 70%（统一 70% 饱和线）；"
            f"纵轴为 Epoch AI 4PL IRT 能力斜率，水平虚线与下方卡片统一三档口径（<0.10 低斜率·缓升 / 0.10–0.20 中斜率·稳步爬坡 / ≥0.20 高斜率·加速）；"
            f"水平误差棒对重点标注基准中上游报告标准误者绘制 ±1 SE（或 95% CI）（全集 {len(points)} 项中共 {se_reported_count} 项报告标准误），带 * 灰点表示缺 2026 H2 旗舰待复测。"
        ),
        "methodology_note_en": (
            f"X-axis: latest public SOTA (%) with 40% / 60% / 70% (unified 70% saturation threshold) reference lines. "
            f"Y-axis: Epoch AI 4PL IRT capability slope with unified three-tier bands (<0.10 Low-Slope, Gradual / 0.10–0.20 Moderate Slope / ≥0.20 High-Slope Rise) aligned with cards below. "
            f"Whiskers show ±1 SE (or 95% CI) for featured benchmarks reporting upstream error bars ({se_reported_count}/{len(points)} overall report SE); muted * points denote missing 2026 H2 flagships (pending retest)."
        ),
        "points": points,
    }


def _build_environment_rotation(
    *,
    epoch_data: Mapping[str, Any],
    swebench_data: Mapping[str, Any],
    eee_data: Optional[Mapping[str, Any]],
    osworld_v2_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build 'Legacy >=70% Retired -> Next-Gen Active Environments' contrast pairs (zero stale spring data)."""
    edi_by_file = {
        str(x.get("file") or ""): x
        for x in (epoch_data.get("edi_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    extra_by_file = {
        str(x.get("file") or ""): x
        for x in (epoch_data.get("frontier_extra_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    eee_by_id = {
        str(b.get("id") or ""): b
        for b in ((eee_data or {}).get("benchmarks") or [])
        if isinstance(b, Mapping)
    }

    swe_peak = swebench_data.get("peak_sota") if swebench_data.get("status") == "ok" else None
    swe_last = swebench_data.get("last_submission_date") or "2026-02-26"
    osw_live = (
        osworld_v2_data
        if isinstance(osworld_v2_data, Mapping) and osworld_v2_data.get("peak_sota") is not None
        else None
    )
    osw2_epoch = edi_by_file.get("osworld_2_external.csv") or {}
    gpqa_epoch = extra_by_file.get("gpqa_diamond.csv") or edi_by_file.get("gpqa_diamond.csv") or {}
    gpqa_eee = eee_by_id.get("eee_gpqa_diamond") or {}
    erdos = extra_by_file.get("frontiermath_erdos.csv") or {}
    kb_live = (
        kernelbench_data
        if isinstance(kernelbench_data, Mapping) and kernelbench_data.get("peak_sota") is not None
        else None
    )
    cbg_live = next(
        (
            t
            for t in ((cybergym_data or {}).get("tracks") or [])
            if isinstance(t, Mapping) and t.get("id") == "cybergym_cyberbingym"
        ),
        None,
    )
    hlab = eee_by_id.get("eee_hlab_legal") or {}

    pairs: list[dict[str, Any]] = []

    # Pair 1: Legacy static code benchmark retired -> Live OSWorld-V2 real multi-app desktop OS
    osw2_sota = osw_live["peak_sota"] if osw_live else osw2_epoch.get("peak_sota")
    osw2_name = str(osw_live.get("display_name") or "OSWorld-V2") if osw_live else "OSWorld 2.0"
    if swe_peak is not None and osw2_sota is not None:
        next_targets = [
            {
                "name": osw2_name,
                "sota_pct": round(float(osw2_sota), 1),
                "edi_slope": None if osw_live else osw2_epoch.get("edi_slope"),
                "cost_summary": (osw_live.get("cost_summary") if osw_live else osw2_epoch.get("cost_summary")),
            }
        ]
        osw2_partial = osw_live.get("peak_partial_score") if osw_live else None
        pairs.append(
            {
                "id": "code_to_desktop_env",
                "title_zh": "旧代静态代码题污染退役 → 真实桌面 OS 交互环境接棒",
                "title_en": "Legacy Code Bench Retired → Real Desktop OS Environments",
                "legacy_name": "SWE-bench Verified",
                "legacy_sota": round(float(swe_peak), 1),
                "legacy_reason_zh": f"污染退役 · 自 {swe_last} 停更",
                "legacy_reason_en": f"Deprecated (Contamination) · Stalled {swe_last}",
                "next_targets": next_targets,
                "next_note_zh": (
                    f"真实跨应用桌面环境 · 108 题全量二值 {float(osw2_sota):.1f}%（部分分 {float(osw2_partial):.1f}%）"
                    if osw2_partial is not None
                    else "真实跨应用桌面环境 · 交互式 OS 任务仍具充足区分度"
                ),
                "next_note_en": (
                    f"Real multi-app desktop OS · {float(osw2_sota):.1f}% binary across 108 tasks ({float(osw2_partial):.1f}% partial)"
                    if osw2_partial is not None
                    else "Real multi-app desktop OS environments with substantial headroom"
                ),
            }
        )

    # Pair 2: Saturated PhD static QA -> True 2026 H2 <40% Math / Hardware Roofline / Security
    gpqa_sota = gpqa_epoch.get("peak_sota") or gpqa_eee.get("peak_sota")
    next_hard: list[dict[str, Any]] = []
    if erdos.get("peak_sota") is not None:
        next_hard.append({"name": "FrontierMath Erdős", "sota_pct": round(float(erdos["peak_sota"]), 1), "edi_slope": None, "cost_summary": None})
    if kb_live and kb_live.get("peak_sota") is not None:
        next_hard.append({"name": "KernelBench (Roofline)", "sota_pct": round(float(kb_live["peak_sota"]), 1), "edi_slope": None, "cost_summary": None})
    if cbg_live and cbg_live.get("peak_sota") is not None:
        next_hard.append({"name": "CyberBinGym", "sota_pct": round(float(cbg_live["peak_sota"]), 1), "edi_slope": None, "cost_summary": None})
    if not next_hard and hlab.get("peak_sota") is not None:
        next_hard.append({"name": "HLAB Legal", "sota_pct": round(float(hlab["peak_sota"]), 1), "edi_slope": None, "cost_summary": None})

    if gpqa_sota is not None and next_hard:
        pairs.append(
            {
                "id": "static_qa_to_frontier_math_sys",
                "title_zh": "博士静态知识 QA 饱和 → <40% 开放数学、硬件算子与安全",
                "title_en": "Static PhD QA Saturated → <40% Open Math, GPU Kernels & Security",
                "legacy_name": "GPQA Diamond",
                "legacy_sota": round(float(gpqa_sota), 1),
                "legacy_reason_zh": "静态饱和 · 公开题集区分度耗尽",
                "legacy_reason_en": "Saturated (Static) · headroom exhausted",
                "next_targets": next_hard[:3],
                "next_note_zh": "2026 H2 实测低饱和前沿（<40% · 已移出缺 H2 旗舰的 CL-bench）",
                "next_note_en": "Verified 2026 H2 low-saturation frontier (<40%; stale CL-bench excluded)",
            }
        )

    return {
        "title_zh": "旧代 ≥70% 饱和基准 → 新代交互与前沿环境接棒",
        "title_en": "Saturated ≥70% Benchmarks → Live Next-Gen Environments",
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

    # Open-Source Diffusion (lagging 2-6 months; uses active FrontierMath Erdős instead of archived Legacy SciCode)
    extra_by_file = {
        str(x.get("file") or ""): x
        for x in (epoch_data.get("frontier_extra_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    erdos_l2 = extra_by_file.get("frontiermath_erdos.csv") or {}
    erdos_sota = erdos_l2.get("peak_sota")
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
            "title_zh": "前沿开放数学与科研评测",
            "title_en": "Frontier Math & Research Evals",
            "benchmark_name": "FrontierMath Erdős",
            "sota_pct": round(float(erdos_sota), 1) if erdos_sota is not None else None,
            "gain_6m": None,
            "evidence_zh": "Epoch AI 公开开放数学难题，当前仍处于低饱和前沿区间",
            "evidence_en": "Epoch AI open math problems remaining in the low-saturation frontier band",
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


def _extract_source_timestamps(data: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Extract canonical real-fetch timestamp fields from a collector payload."""
    if not isinstance(data, Mapping):
        return {
            "last_success_date": None,
            "as_of": None,
            "fetched_at": None,
        }
    status = str(data.get("status") or "unavailable")
    if status == "unavailable":
        last_ok = data.get("last_success_date")
        as_of = data.get("as_of")
    else:
        last_ok = (
            data.get("last_success_date")
            or data.get("as_of")
            or data.get("snapshot_date")
        )
        as_of = data.get("as_of") or last_ok
    last_ok_str = str(last_ok)[:10] if last_ok else None
    as_of_str = str(as_of)[:10] if as_of else None
    fetched_at = data.get("fetched_at") or (
        f"{last_ok_str}T00:00:00+00:00" if last_ok_str else None
    )
    out: dict[str, Any] = {
        "last_success_date": last_ok_str,
        "as_of": as_of_str,
        "fetched_at": str(fetched_at) if fetched_at else None,
    }
    if data.get("fallback_attempt_date"):
        out["fallback_attempt_date"] = str(data["fallback_attempt_date"])[:10]
    return out


def _build_source_health_block(
    *,
    snapshot_date: str,
    benchmark_sources: Mapping[str, Optional[Mapping[str, Any]]],
    demand_sources: Mapping[str, Optional[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Assemble backward-compatible per-source freshness & degradation summary."""
    sources_map: dict[str, dict[str, Any]] = {}
    degraded: list[dict[str, Any]] = []
    unavailable: list[str] = []
    ok_dates: list[str] = []
    bench_ok = 0
    total_ok = 0

    all_entries: list[tuple[str, bool, Optional[Mapping[str, Any]]]] = [
        *((k, True, v) for k, v in benchmark_sources.items()),
        *((k, False, v) for k, v in demand_sources.items()),
    ]
    configured_total = 0
    configured_bench = 0
    for sid, is_bench, payload in all_entries:
        if payload is None:
            continue
        configured_total += 1
        if is_bench:
            configured_bench += 1
        status = str(payload.get("status") or "unavailable")
        is_stale = bool(payload.get("is_stale_fallback", False)) or status == "degraded_fallback"
        reason = str(payload.get("degrade_reason") or "")
        ts = _extract_source_timestamps(payload)
        entry = {
            "status": status,
            "is_stale_fallback": is_stale,
            "degrade_reason": reason,
            "last_success_date": ts["last_success_date"],
            "as_of": ts["as_of"],
            "fetched_at": ts["fetched_at"],
            "latest_eval_date": payload.get("latest_eval_date"),
        }
        if ts.get("fallback_attempt_date"):
            entry["fallback_attempt_date"] = ts["fallback_attempt_date"]
        sources_map[sid] = entry

        if ts["last_success_date"]:
            ok_dates.append(ts["last_success_date"])
        if status == "ok" and not is_stale:
            total_ok += 1
            if is_bench:
                bench_ok += 1
        elif status == "partial" and not is_stale:
            total_ok += 1
        elif is_stale:
            degraded.append(
                {
                    "source": sid,
                    "status": status,
                    "last_success_date": ts["last_success_date"],
                    "as_of": ts["as_of"],
                    "degrade_reason": reason,
                }
            )
        else:
            unavailable.append(sid)

    # Compute unified expanded leaf counts (generational_anchors -> 3 independent leaf sources)
    # so 12 collectors / 14 public benchmark leaf sources / 16 total sources are explicitly reconciled.
    leaf_bench_total = 0
    leaf_bench_ok = 0
    for sid, payload in benchmark_sources.items():
        if payload is None:
            continue
        if sid == "generational_anchors" and isinstance(payload.get("anchors"), Mapping) and payload["anchors"]:
            for a_obj in payload["anchors"].values():
                if not isinstance(a_obj, Mapping):
                    continue
                leaf_bench_total += 1
                a_stale = bool(a_obj.get("is_stale_fallback", False))
                a_status = str(a_obj.get("status") or ("degraded_fallback" if a_stale else "ok"))
                if a_status == "ok" and not a_stale:
                    leaf_bench_ok += 1
        else:
            leaf_bench_total += 1
            st = str(payload.get("status") or "unavailable")
            is_st = bool(payload.get("is_stale_fallback", False)) or st == "degraded_fallback"
            if st == "ok" and not is_st:
                leaf_bench_ok += 1

    demand_configured = sum(1 for v in demand_sources.values() if v is not None)
    demand_ok = sum(
        1
        for v in demand_sources.values()
        if isinstance(v, Mapping)
        and str(v.get("status") or "") in ("ok", "partial")
        and not bool(v.get("is_stale_fallback", False))
    )

    # Canonical per-source license registry (D3-5=A: individual original licenses only, no blanket CC BY 4.0)
    source_licenses: dict[str, dict[str, str]] = {
        "epoch_ai": {
            "license": "CC BY 4.0",
            "license_zh": "CC BY 4.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "swebench": {
            "license": "MIT (code repository; leaderboard data terms unverified)",
            "license_zh": "代码仓库 MIT（榜单数据条款待核实）",
            "license_status": "partial_unverified",
            "role": "benchmark_feed",
        },
        "every_eval_ever": {
            "license": "CC BY 4.0",
            "license_zh": "CC BY 4.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "arc_prize": {
            "license": "MIT (toolchain; leaderboard data terms unverified)",
            "license_zh": "工具链 MIT（排行榜数据条款待核实）",
            "license_status": "partial_unverified",
            "role": "benchmark_feed",
        },
        "livebench_v2": {
            "license": "CC BY 4.0",
            "license_zh": "CC BY 4.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "tau_bench": {
            "license": "MIT",
            "license_zh": "MIT",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "lmarena": {
            "license": "CC BY 4.0",
            "license_zh": "CC BY 4.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "terminal_bench": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "osworld_v2": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "kernelbench": {
            "license": "MIT",
            "license_zh": "MIT",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "cybergym": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "swe_rebench_v2": {
            "license": "CC BY 4.0 / MIT",
            "license_zh": "CC BY 4.0 / MIT",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "androidworld": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "mcpmark_verified": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "opencompass_vlm": {
            "license": "Apache 2.0 (framework; commercial-safe subsets only; leaderboard data terms unverified)",
            "license_zh": "Apache 2.0（框架；仅可商用子集，排行榜聚合数据条款待核实）",
            "license_status": "partial_unverified",
            "role": "benchmark_feed",
        },
        "medhelm": {
            "license": "Apache 2.0",
            "license_zh": "Apache 2.0",
            "license_status": "stated",
            "role": "benchmark_feed",
        },
        "metr_time_horizons": {
            "license": "CC BY 4.0",
            "license_zh": "CC BY 4.0",
            "license_status": "stated",
            "role": "time_horizon_feed",
        },
        "ats": {
            "license": "Public job board JSON (anonymized aggregate statistics only)",
            "license_zh": "公开职位 JSON（仅匿名聚合统计）",
            "license_status": "public_aggregate",
            "role": "demand_feed",
        },
        "expert_marketplace": {
            "license": "Public sitemap & JSON-LD (anonymized aggregate statistics only)",
            "license_zh": "公开 sitemap 与 JSON-LD（仅匿名聚合统计）",
            "license_status": "public_aggregate",
            "role": "demand_feed",
        },
    }

    return {
        "snapshot_date": snapshot_date,
        "sources_total": configured_total,
        "sources_ok_count": total_ok,
        "benchmark_sources_total": configured_bench,
        "benchmark_sources_ok_count": bench_ok,
        "benchmark_collectors_total": configured_bench,
        "benchmark_leaf_sources_total": leaf_bench_total,
        "benchmark_leaf_sources_ok_count": leaf_bench_ok,
        "demand_sources_total": demand_configured,
        "demand_sources_ok_count": demand_ok,
        "leaf_sources_total": leaf_bench_total + demand_configured,
        "leaf_sources_ok_count": leaf_bench_ok + demand_ok,
        "count_definition_zh": (
            f"{leaf_bench_total} 个独立公开基准源（{configured_bench} 个采集器，其中 generational_anchors "
            f"展开为 SWE-rebench V2、AndroidWorld、MCPMark Verified 3 源）+ {demand_configured} 类匿名聚合需求侧源"
            f"（共 {leaf_bench_total + demand_configured} 个独立源）"
        ),
        "count_definition_en": (
            f"{leaf_bench_total} independent public benchmark feeds ({configured_bench} collectors, with "
            f"generational_anchors expanding into SWE-rebench V2, AndroidWorld, and MCPMark Verified) + "
            f"{demand_configured} anonymized demand feeds ({leaf_bench_total + demand_configured} independent sources total)"
        ),
        "source_licenses": source_licenses,
        "degraded_sources": degraded,
        "unavailable_sources": unavailable,
        "oldest_source_date": min(ok_dates) if ok_dates else None,
        "sources": sources_map,
    }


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
        eee_ts = _extract_source_timestamps(eee_data)
        sources["every_eval_ever"] = {
            "status": eee_data.get("status", "unavailable"),
            "is_stale_fallback": bool(eee_data.get("is_stale_fallback", False)),
            "degrade_reason": str(eee_data.get("degrade_reason") or ""),
            **eee_ts,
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
                if isinstance(b, Mapping) and str(b.get("id") or "") != "eee_cua_bench"
            ],
            "km_extra_benchmarks": [
                {
                    **{k: v for k, v in b.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(b.get("frontier_points"), 12),
                }
                for b in (eee_data.get("km_extra_benchmarks") or [])
                if isinstance(b, Mapping)
            ],
        }

    if isinstance(arc_prize_data, Mapping):
        if _is_active(arc_prize_data):
            active_count += 1
        arc_ts = _extract_source_timestamps(arc_prize_data)
        sources["arc_prize"] = {
            "status": arc_prize_data.get("status", "unavailable"),
            "is_stale_fallback": bool(arc_prize_data.get("is_stale_fallback", False)),
            "degrade_reason": str(arc_prize_data.get("degrade_reason") or ""),
            **arc_ts,
            "source_attribution": arc_prize_data.get("source_attribution") or "ARC Prize Foundation (Public JSON)",
            "license": arc_prize_data.get("license") or "MIT (toolchain; leaderboard data terms unverified)",
            "license_zh": arc_prize_data.get("license_zh") or "工具链 MIT（排行榜数据条款待核实）",
            "license_status": arc_prize_data.get("license_status") or "partial_unverified",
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
        lb_ts = _extract_source_timestamps(livebench_data)
        sources["livebench_v2"] = {
            "status": livebench_data.get("status", "unavailable"),
            "is_stale_fallback": bool(livebench_data.get("is_stale_fallback", False)),
            "degrade_reason": str(livebench_data.get("degrade_reason") or ""),
            **lb_ts,
            "source_attribution": livebench_data.get("source_attribution") or "LiveBench 2.0 (livebench.ai · CC BY 4.0)",
            "license": livebench_data.get("license") or "CC BY 4.0",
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
        tau_ts = _extract_source_timestamps(tau_bench_data)
        sources["tau_bench"] = {
            "status": tau_bench_data.get("status", "unavailable"),
            "is_stale_fallback": bool(tau_bench_data.get("is_stale_fallback", False)),
            "degrade_reason": str(tau_bench_data.get("degrade_reason") or ""),
            **tau_ts,
            "source_attribution": tau_bench_data.get("source_attribution") or "Sierra τ-bench Public Submissions (MIT)",
            "license": tau_bench_data.get("license") or "MIT",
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
        lma_ts = _extract_source_timestamps(lmarena_data)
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
            **lma_ts,
            "source_attribution": lmarena_data.get("source_attribution")
            or "LMArena Public Leaderboard Dataset (CC BY 4.0)",
            "license": lmarena_data.get("license") or "CC BY 4.0",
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


def _build_p3_benchmarks_block(
    *,
    terminal_bench_data: Optional[Mapping[str, Any]],
    osworld_v2_data: Optional[Mapping[str, Any]],
    kernelbench_data: Optional[Mapping[str, Any]],
    cybergym_data: Optional[Mapping[str, Any]],
    generational_anchors_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble compact, strictly anonymized per-source summaries for P3 rolling 2026 H2 sources."""
    sources: dict[str, dict[str, Any]] = {}
    active_count = 0

    def _is_active(d: Optional[Mapping[str, Any]]) -> bool:
        return isinstance(d, Mapping) and d.get("status") in ("ok", "degraded_fallback")

    if isinstance(terminal_bench_data, Mapping):
        if _is_active(terminal_bench_data):
            active_count += 1
        sources["terminal_bench"] = {
            **{k: v for k, v in terminal_bench_data.items() if k != "frontier_points"},
            "frontier_points": _compact_frontier_points(terminal_bench_data.get("frontier_points"), 16),
        }

    if isinstance(osworld_v2_data, Mapping):
        if _is_active(osworld_v2_data):
            active_count += 1
        sources["osworld_v2"] = dict(osworld_v2_data)

    if isinstance(kernelbench_data, Mapping):
        if _is_active(kernelbench_data):
            active_count += 1
        sources["kernelbench"] = {
            **{k: v for k, v in kernelbench_data.items() if k != "frontier_points"},
            "frontier_points": _compact_frontier_points(kernelbench_data.get("frontier_points"), 16),
        }

    if isinstance(cybergym_data, Mapping):
        if _is_active(cybergym_data):
            active_count += 1
        sources["cybergym"] = {
            **{k: v for k, v in cybergym_data.items() if k != "tracks"},
            "tracks": [
                {
                    **{k: v for k, v in t.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(t.get("frontier_points"), 16),
                }
                for t in (cybergym_data.get("tracks") or [])
                if isinstance(t, Mapping)
            ],
        }

    if isinstance(generational_anchors_data, Mapping):
        if _is_active(generational_anchors_data):
            active_count += 1
        sources["generational_anchors"] = dict(generational_anchors_data)

    return {
        "configured_sources_count": 5,
        "active_sources_count": active_count,
        "sources": sources,
    }


def _build_p2_benchmarks_block(
    *,
    opencompass_vlm_data: Optional[Mapping[str, Any]],
    medhelm_data: Optional[Mapping[str, Any]],
    metr_horizons_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble compact, strictly anonymized per-source summaries for P2 Wave 1 feeds."""
    sources: dict[str, dict[str, Any]] = {}
    active_count = 0

    def _is_active(d: Optional[Mapping[str, Any]]) -> bool:
        return isinstance(d, Mapping) and d.get("status") in ("ok", "degraded_fallback")

    if isinstance(opencompass_vlm_data, Mapping):
        if _is_active(opencompass_vlm_data):
            active_count += 1
        oc_ts = _extract_source_timestamps(opencompass_vlm_data)
        sources["opencompass_vlm"] = {
            **{k: v for k, v in opencompass_vlm_data.items() if k != "benchmarks"},
            **oc_ts,
            "benchmarks": [
                {
                    **{k: v for k, v in b.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(b.get("frontier_points"), 16),
                }
                for b in (opencompass_vlm_data.get("benchmarks") or [])
                if isinstance(b, Mapping)
            ],
        }

    if isinstance(medhelm_data, Mapping):
        if _is_active(medhelm_data):
            active_count += 1
        mh_ts = _extract_source_timestamps(medhelm_data)
        sources["medhelm"] = {
            **{k: v for k, v in medhelm_data.items() if k != "benchmarks"},
            **mh_ts,
            "benchmarks": [
                {
                    **{k: v for k, v in b.items() if k != "frontier_points"},
                    "frontier_points": _compact_frontier_points(b.get("frontier_points"), 16),
                }
                for b in (medhelm_data.get("benchmarks") or [])
                if isinstance(b, Mapping)
            ],
        }

    if isinstance(metr_horizons_data, Mapping):
        if _is_active(metr_horizons_data):
            active_count += 1
        metr_ts = _extract_source_timestamps(metr_horizons_data)
        sources["metr_time_horizons"] = {
            **{
                k: v
                for k, v in metr_horizons_data.items()
                if k not in ("p50_frontier_points", "p80_frontier_points")
            },
            **metr_ts,
            "metric_unit": "minutes",
            "mix_into_pct_saturation": False,
            "mix_into_km": False,
            "p50_frontier_points": _compact_frontier_points(
                metr_horizons_data.get("p50_frontier_points"), 24
            ),
            "p80_frontier_points": _compact_frontier_points(
                metr_horizons_data.get("p80_frontier_points"), 24
            ),
        }

    return {
        "configured_sources_count": 3,
        "active_sources_count": active_count,
        "sources": sources,
    }


def _build_time_horizon_panel(
    metr_horizons_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build dedicated non-percentage autonomous task duration panel (METR Time Horizons, CC BY 4.0).

    Strictly isolated from 0–100% percentage saturation bands and 70% Kaplan-Meier survival pools.
    """
    if not isinstance(metr_horizons_data, Mapping) or metr_horizons_data.get("status") not in (
        "ok",
        "degraded_fallback",
    ):
        return {
            "status": "unavailable",
            "source_id": "metr_time_horizons",
            "source_attribution": "METR Time Horizons (CC BY 4.0)",
            "license": "CC BY 4.0",
            "source_url": "https://metr.org/time-horizons/",
            "repo_url": "https://github.com/METR/eval-analysis-public",
            "metric_unit": "minutes",
            "mix_into_pct_saturation": False,
            "mix_into_km": False,
            "peak_p50_horizon": None,
            "peak_p80_horizon": None,
            "doubling_time": {},
            "era_horizons": [],
            "p50_frontier_points": [],
            "p80_frontier_points": [],
        }

    metr_ts = _extract_source_timestamps(metr_horizons_data)
    return {
        "status": str(metr_horizons_data.get("status") or "ok"),
        "is_stale_fallback": bool(metr_horizons_data.get("is_stale_fallback", False)),
        "degrade_reason": str(metr_horizons_data.get("degrade_reason") or ""),
        **metr_ts,
        "source_id": "metr_time_horizons",
        "source_attribution": str(
            metr_horizons_data.get("source_attribution") or "METR Time Horizons (CC BY 4.0)"
        ),
        "license": str(metr_horizons_data.get("license") or "CC BY 4.0"),
        "source_url": str(metr_horizons_data.get("source_url") or "https://metr.org/time-horizons/"),
        "repo_url": str(
            metr_horizons_data.get("repo_url") or "https://github.com/METR/eval-analysis-public"
        ),
        "benchmark_version": str(metr_horizons_data.get("benchmark_version") or "METR-Horizon"),
        "metric_unit": "minutes",
        "mix_into_pct_saturation": False,
        "mix_into_km": False,
        "title_zh": "长程自主任务时间视界（METR Time Horizons · 非百分比独立副面板）",
        "title_en": "Autonomous Task Time Horizons (METR Time Horizons · Non-Percentage Panel)",
        "earliest_eval_date": metr_horizons_data.get("earliest_eval_date"),
        "latest_eval_date": metr_horizons_data.get("latest_eval_date"),
        "models_evaluated_count": int(metr_horizons_data.get("models_evaluated_count") or 0),
        "peak_p50_horizon": dict(metr_horizons_data["peak_p50_horizon"])
        if isinstance(metr_horizons_data.get("peak_p50_horizon"), Mapping)
        else None,
        "peak_p80_horizon": dict(metr_horizons_data["peak_p80_horizon"])
        if isinstance(metr_horizons_data.get("peak_p80_horizon"), Mapping)
        else None,
        "doubling_time": dict(metr_horizons_data.get("doubling_time") or {}),
        "era_horizons": [
            dict(e) for e in (metr_horizons_data.get("era_horizons") or []) if isinstance(e, Mapping)
        ],
        "p50_frontier_points": _compact_frontier_points(
            metr_horizons_data.get("p50_frontier_points"), 24
        ),
        "p80_frontier_points": _compact_frontier_points(
            metr_horizons_data.get("p80_frontier_points"), 24
        ),
        "isolation_note_zh": str(metr_horizons_data.get("isolation_note_zh") or ""),
        "isolation_note_en": str(metr_horizons_data.get("isolation_note_en") or ""),
    }


def _build_generational_swimlanes(
    *,
    epoch_data: Mapping[str, Any],
    swebench_data: Mapping[str, Any],
    eee_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
    terminal_bench_data: Optional[Mapping[str, Any]],
    osworld_v2_data: Optional[Mapping[str, Any]],
    kernelbench_data: Optional[Mapping[str, Any]],
    cybergym_data: Optional[Mapping[str, Any]],
    generational_anchors_data: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build 4 core-track 'Legacy ≥70% Retired -> Next-Gen Baton' generational swimlanes."""
    anchors = (
        generational_anchors_data.get("anchors")
        if isinstance(generational_anchors_data, Mapping) and isinstance(generational_anchors_data.get("anchors"), Mapping)
        else {}
    )
    extra_by_file = {
        str(x.get("file") or ""): x
        for x in (epoch_data.get("frontier_extra_benchmarks") or [])
        if isinstance(x, Mapping)
    }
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
    tau_by_id = {
        str(t.get("id") or ""): t
        for t in ((tau_bench_data or {}).get("tracks") or [])
        if isinstance(t, Mapping)
    }
    tau_decay = (tau_bench_data or {}).get("consistency_decay") or {}
    cg_by_id = {
        str(t.get("id") or ""): t
        for t in ((cybergym_data or {}).get("tracks") or [])
        if isinstance(t, Mapping)
    }

    def _band_of(val: Optional[float]) -> str:
        if val is None:
            return "unknown"
        if float(val) < SATURATION_LOW_MAX_PCT:
            return "low_saturation"
        if float(val) < SATURATION_CLIMBING_MAX_PCT:
            return "climbing"
        if float(val) < SATURATION_THRESHOLD_PCT:
            return "warning"
        return "near_saturated"

    def _apply_baton_pass_guard(
        legacy_items: list[dict[str, Any]],
        candidate_next: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Enforce dynamic 70% baton-pass invariant: >=70% moves to legacy; right side is strictly <70%."""
        guarded_legacy = list(legacy_items)
        guarded_next: list[dict[str, Any]] = []
        for item in candidate_next:
            sota_val = item.get("sota_pct")
            if sota_val is not None and float(sota_val) >= SATURATION_THRESHOLD_PCT:
                promoted = dict(item)
                promoted["status"] = "static_ceiling"
                promoted["band"] = "near_saturated"
                promoted.setdefault("tag_zh", "已跨过 70%")
                promoted.setdefault("tag_en", "Crossed ≥70%")
                if not promoted.get("tag_zh") or "临饱和预警" in str(promoted["tag_zh"]):
                    promoted["tag_zh"] = "单模型 ≥70% 饱和"
                if not promoted.get("tag_en") or "Near-Saturation" in str(promoted["tag_en"]):
                    promoted["tag_en"] = "Single ≥70% Saturated"
                guarded_legacy.append(promoted)
            else:
                guarded_next.append(item)
        return guarded_legacy, guarded_next

    lanes: list[dict[str, Any]] = []

    # ── Lane 1: Coding / Terminal ──
    coding_legacy: list[dict[str, Any]] = []
    if swebench_data.get("peak_sota") is not None:
        swe_dt = swebench_data.get("last_submission_date") or swebench_data.get("peak_date") or ""
        coding_legacy.append(
            {
                "name": "SWE-bench Verified",
                "sota_pct": round(float(swebench_data["peak_sota"]), 1),
                "sota_display": f"{float(swebench_data['peak_sota']):.1f}%",
                "updated_date": swe_dt,
                "status": "contaminated_retired",
                "tag_zh": "污染退役",
                "tag_en": "Contaminated · Retired",
            }
        )
    swe_rb = anchors.get("swe_rebench_v2")
    if isinstance(swe_rb, Mapping) and swe_rb.get("peak_sota") is not None:
        coding_legacy.append(
            {
                "name": "SWE-rebench V2",
                "sota_pct": round(float(swe_rb["peak_sota"]), 1),
                "sota_display": f"{float(swe_rb['peak_sota']):.1f}%",
                "updated_date": str(swe_rb.get("latest_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "全语言过线",
                "tag_en": "All Langs ≥70%",
            }
        )
    coding_next_candidates: list[dict[str, Any]] = []
    if isinstance(terminal_bench_data, Mapping) and terminal_bench_data.get("peak_sota") is not None:
        tb_single = float(terminal_bench_data.get("single_model_peak_sota") or terminal_bench_data["peak_sota"])
        tb_single_ci = terminal_bench_data.get("single_model_ci95_half_width")
        tb_router = terminal_bench_data.get("router_peak_sota")
        tb_router_ci = terminal_bench_data.get("router_ci95_half_width")
        tb_name = str(terminal_bench_data.get("display_name") or "Terminal-Bench")
        tb_dt = str(terminal_bench_data.get("latest_eval_date") or "")
        s_ci_s = f" ± {float(tb_single_ci):.1f}%" if tb_single_ci is not None else ""
        r_ci_s = f" ± {float(tb_router_ci):.1f}%" if tb_router_ci is not None else ""
        if tb_single >= SATURATION_THRESHOLD_PCT:
            tb_tag_zh = (
                f"单模型 ≥70%（路由 {float(tb_router):.1f}%）"
                if tb_router is not None
                else "单模型 ≥70% 饱和"
            )
            tb_tag_en = (
                f"Single ≥70% (Router {float(tb_router):.1f}%)"
                if tb_router is not None
                else "Single ≥70% Saturated"
            )
        else:
            tb_tag_zh = (
                f"单模型{s_ci_s} · 路由 {float(tb_router):.1f}%{r_ci_s}"
                if tb_router is not None
                else f"单模型{s_ci_s} · 临饱和预警"
            )
            tb_tag_en = (
                f"Single{s_ci_s} · Router {float(tb_router):.1f}%{r_ci_s}"
                if tb_router is not None
                else f"Single{s_ci_s} · Near-Saturation"
            )
        coding_next_candidates.append(
            {
                "name": tb_name,
                "source_id": "terminal_bench",
                "sota_pct": round(tb_single, 1),
                "sota_display": f"{tb_single:.1f}%",
                "updated_date": tb_dt,
                "band": _band_of(tb_single),
                "tag_zh": tb_tag_zh,
                "tag_en": tb_tag_en,
            }
        )
    lcb_pro = eee_by_id.get("eee_livecodebench_pro")
    if isinstance(lcb_pro, Mapping) and lcb_pro.get("peak_sota") is not None:
        lcb_s = float(lcb_pro["peak_sota"])
        coding_next_candidates.append(
            {
                "name": "LiveCodeBench Pro",
                "source_id": "every_eval_ever",
                "sota_pct": round(lcb_s, 1),
                "sota_display": f"{lcb_s:.1f}%",
                "updated_date": str(lcb_pro.get("latest_date") or ""),
                "band": _band_of(lcb_s),
                "tag_zh": "高难算法竞赛接棒",
                "tag_en": "Hard Competitive Coding",
            }
        )
    coding_legacy, coding_next = _apply_baton_pass_guard(coding_legacy, coding_next_candidates)
    if coding_legacy:
        lanes.append(
            {
                "id": "coding_terminal",
                "index": "01",
                "track_zh": "Coding / Terminal",
                "track_en": "Coding / Terminal",
                "sub_zh": "软件工程与终端运维",
                "sub_en": "SWE & Terminal Agents",
                "legacy": coding_legacy,
                "next_gen": coding_next,
                "has_active_successor": bool(coding_next),
                "empty_next_zh": "" if coding_next else "暂无未饱和接棒",
                "empty_next_en": "" if coding_next else "No unsaturated successor yet",
            }
        )

    # ── Lane 2: OS / CUA ──
    os_legacy: list[dict[str, Any]] = []
    aw = anchors.get("androidworld")
    if isinstance(aw, Mapping) and aw.get("peak_sota") is not None:
        os_legacy.append(
            {
                "name": "AndroidWorld",
                "sota_pct": round(float(aw["peak_sota"]), 1),
                "sota_display": f"{float(aw['peak_sota']):.0f}%",
                "updated_date": str(aw.get("latest_date") or ""),
                "status": "archived",
                "tag_zh": "100% 封榜",
                "tag_en": "100% Archived",
            }
        )
    osw_v1 = eee_by_id.get("eee_osworld_verified") or extra_by_file.get("os_world_external.csv") or {}
    if osw_v1.get("peak_sota") is not None:
        os_legacy.append(
            {
                "name": "OSWorld Verified",
                "sota_pct": round(float(osw_v1["peak_sota"]), 1),
                "sota_display": f"{float(osw_v1['peak_sota']):.1f}%",
                "updated_date": str(osw_v1.get("latest_date") or osw_v1.get("latest_eval_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "旧代饱和",
                "tag_en": "v1 Saturated",
            }
        )
    os_next: list[dict[str, Any]] = []
    if isinstance(osworld_v2_data, Mapping) and osworld_v2_data.get("peak_sota") is not None:
        osw2_s = float(osworld_v2_data["peak_sota"])
        osw2_p = osworld_v2_data.get("peak_partial_score")
        os_next.append(
            {
                "name": str(osworld_v2_data.get("display_name") or "OSWorld-V2"),
                "sota_pct": round(osw2_s, 1),
                "sota_display": f"{osw2_s:.1f}%",
                "updated_date": str(osworld_v2_data.get("latest_eval_date") or ""),
                "band": _band_of(osw2_s),
                "tag_zh": f"全量 108 题 · 部分分 {float(osw2_p):.1f}%" if osw2_p is not None else "全量爬坡",
                "tag_en": f"108 tasks · partial {float(osw2_p):.1f}%" if osw2_p is not None else "Full Climb",
            }
        )
    os_legacy, os_next = _apply_baton_pass_guard(os_legacy, os_next)
    if os_legacy:
        lanes.append(
            {
                "id": "os_cua",
                "index": "02",
                "track_zh": "OS / CUA",
                "track_en": "OS / CUA",
                "sub_zh": "桌面与移动操作系统操控",
                "sub_en": "Desktop & Mobile Computer Use",
                "legacy": os_legacy,
                "next_gen": os_next,
                "has_active_successor": bool(os_next),
                "empty_next_zh": "" if os_next else "暂无未饱和接棒",
                "empty_next_en": "" if os_next else "No unsaturated successor yet",
            }
        )

    # ── Lane 3: Enterprise / Voice / Tool ──
    ent_legacy: list[dict[str, Any]] = []
    mcp = anchors.get("mcpmark_verified")
    if isinstance(mcp, Mapping) and mcp.get("peak_sota") is not None:
        ent_legacy.append(
            {
                "name": "MCPMark Verified",
                "sota_pct": round(float(mcp["peak_sota"]), 1),
                "sota_display": f"{float(mcp['peak_sota']):.1f}%",
                "updated_date": str(mcp.get("latest_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "全员 ≥70%",
                "tag_en": "Saturated",
            }
        )
    t2 = tau_by_id.get("tau2_core_text")
    if t2 and t2.get("peak_sota") is not None:
        ent_legacy.append(
            {
                "name": "τ² Core",
                "sota_pct": round(float(t2["peak_sota"]), 1),
                "sota_display": f"{float(t2['peak_sota']):.1f}%",
                "updated_date": str(t2.get("latest_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "文本三域饱和",
                "tag_en": "Text Core Sat.",
            }
        )
    tv1 = tau_by_id.get("tau_voice_v1")
    if tv1 and tv1.get("peak_sota") is not None:
        ent_legacy.append(
            {
                "name": "τ-Voice Core",
                "sota_pct": round(float(tv1["peak_sota"]), 1),
                "sota_display": f"{float(tv1['peak_sota']):.1f}%",
                "updated_date": str(tv1.get("latest_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "常规语音饱和",
                "tag_en": "Voice Core Sat.",
            }
        )
    def _fmt1(val: float) -> str:
        return f"{float(val) + 1e-9:.1f}%"

    ent_next: list[dict[str, Any]] = []
    t3_sm = tau_by_id.get("tau3_banking_single_model")
    if t3_sm and t3_sm.get("peak_sota") is not None:
        sm_s = float(t3_sm["peak_sota"])
        p4_v = (tau_decay.get("tau3_banking_knowledge") or {}).get("best_pass_4")
        ent_next.append(
            {
                "name": "τ³-Banking (Single-Model)",
                "name_zh": "τ³-Banking 单模型",
                "sota_pct": round(sm_s, 2),
                "sota_display": _fmt1(sm_s),
                "updated_date": str(t3_sm.get("latest_date") or ""),
                "band": _band_of(sm_s),
                "tag_zh": f"pass⁴ {_fmt1(float(p4_v))}（<40%）" if p4_v is not None else "单模型爬坡",
                "tag_en": f"pass⁴ {_fmt1(float(p4_v))} (<40%)" if p4_v is not None else "Single-Model",
            }
        )
    tv2_bk = tau_by_id.get("tau_voice_v2_banking_knowledge") or tau_by_id.get("tau_voice_banking_knowledge")
    if tv2_bk and tv2_bk.get("peak_sota") is not None:
        v2_s = float(tv2_bk["peak_sota"])
        v2_en = tv2_bk.get("en_peak_sota")
        ent_next.append(
            {
                "name": "τ-Voice v2 Banking",
                "sota_pct": round(v2_s, 1),
                "sota_display": f"{v2_s:.1f}%",
                "updated_date": str(tv2_bk.get("latest_date") or ""),
                "band": _band_of(v2_s),
                "tag_zh": f"6 语种 · 英文 {float(v2_en):.1f}%" if v2_en is not None else "语音银行合规",
                "tag_en": f"6-lang · EN {float(v2_en):.1f}%" if v2_en is not None else "Voice Banking",
            }
        )
    ent_legacy, ent_next = _apply_baton_pass_guard(ent_legacy, ent_next)
    if ent_legacy:
        lanes.append(
            {
                "id": "enterprise_voice_tool",
                "index": "03",
                "track_zh": "Enterprise / Voice / Tool",
                "track_en": "Enterprise / Voice / Tool",
                "sub_zh": "企业合规、多语语音与工具链",
                "sub_en": "Enterprise Policy, Voice & MCP Tools",
                "legacy": ent_legacy,
                "next_gen": ent_next,
                "has_active_successor": bool(ent_next),
                "empty_next_zh": "" if ent_next else "暂无未饱和接棒",
                "empty_next_en": "" if ent_next else "No unsaturated successor yet",
            }
        )

    # ── Lane 4: Math / Systems / Security ──
    math_legacy: list[dict[str, Any]] = []
    gpqa = extra_by_file.get("gpqa_diamond.csv") or edi_by_file.get("gpqa_diamond.csv") or eee_by_id.get("eee_gpqa_diamond")
    if isinstance(gpqa, Mapping) and gpqa.get("peak_sota") is not None:
        math_legacy.append(
            {
                "name": "GPQA Diamond",
                "sota_pct": round(float(gpqa["peak_sota"]), 1),
                "sota_display": f"{float(gpqa['peak_sota']):.1f}%",
                "updated_date": str(gpqa.get("latest_eval_date") or gpqa.get("latest_date") or ""),
                "status": "static_ceiling",
                "tag_zh": "静态 QA 见顶",
                "tag_en": "Static QA Ceiling",
            }
        )
    fm_t13 = extra_by_file.get("frontiermath_tiers_1_3_v2.csv")
    fm_t4 = extra_by_file.get("frontiermath_tier_4_v2.csv") or edi_by_file.get("frontiermath_tier_4_v2.csv")
    if isinstance(fm_t4, Mapping) and fm_t4.get("peak_sota") is not None:
        t4_s = float(fm_t4["peak_sota"])
        t13_s = float(fm_t13["peak_sota"]) if (isinstance(fm_t13, Mapping) and fm_t13.get("peak_sota") is not None) else None
        fm_disp = f"{t4_s:.0f}%" if abs(t4_s - round(t4_s)) < 0.05 else f"{t4_s:.1f}%"
        math_legacy.append(
            {
                "name": "FrontierMath T1–4",
                "sota_pct": round(t4_s, 1),
                "sota_display": fm_disp,
                "updated_date": str(fm_t4.get("latest_eval_date") or ""),
                "status": "static_ceiling",
                "tag_zh": f"T1–3 {t13_s + 1e-9:.1f}% · T4 全破" if t13_s is not None else "全阶打穿",
                "tag_en": f"T1–3 {t13_s + 1e-9:.1f}% · T4 {fm_disp}" if t13_s is not None else "All Tiers ≥70%",
            }
        )
    math_next: list[dict[str, Any]] = []
    erdos = extra_by_file.get("frontiermath_erdos.csv")
    if isinstance(erdos, Mapping) and erdos.get("peak_sota") is not None:
        e_s = float(erdos["peak_sota"])
        math_next.append(
            {
                "name": "FrontierMath Erdős",
                "sota_pct": round(e_s, 1),
                "sota_display": f"{e_s:.1f}%",
                "updated_date": str(erdos.get("latest_eval_date") or ""),
                "band": _band_of(e_s),
                "tag_zh": "开放数学前沿",
                "tag_en": "Open Problems",
            }
        )
    if isinstance(kernelbench_data, Mapping) and kernelbench_data.get("peak_sota") is not None:
        kb_s = float(kernelbench_data["peak_sota"])
        math_next.append(
            {
                "name": "KernelBench Roofline",
                "sota_pct": round(kb_s, 1),
                "sota_display": f"{kb_s:.1f}%",
                "updated_date": str(kernelbench_data.get("latest_eval_date") or ""),
                "band": _band_of(kb_s),
                "tag_zh": "GPU 绝对利用率",
                "tag_en": "GPU Roofline %",
            }
        )
    cbg = cg_by_id.get("cybergym_cyberbingym")
    if isinstance(cbg, Mapping) and cbg.get("peak_sota") is not None:
        cbg_s = float(cbg["peak_sota"])
        math_next.append(
            {
                "name": "CyberBinGym",
                "sota_pct": round(cbg_s, 1),
                "sota_display": f"{cbg_s:.1f}%",
                "updated_date": str(cbg.get("latest_date") or ""),
                "band": _band_of(cbg_s),
                "tag_zh": "二进制安全前沿",
                "tag_en": "Binary Security",
            }
        )
    math_legacy, math_next = _apply_baton_pass_guard(math_legacy, math_next)
    if math_legacy:
        lanes.append(
            {
                "id": "math_systems_security",
                "index": "04",
                "track_zh": "Math / Systems / Security",
                "track_en": "Math / Systems / Security",
                "sub_zh": "前沿数学、GPU 算子与安全攻防",
                "sub_en": "Frontier Math, GPU Systems & Security",
                "legacy": math_legacy,
                "next_gen": math_next,
                "has_active_successor": bool(math_next),
                "empty_next_zh": "" if math_next else "暂无未饱和接棒",
                "empty_next_en": "" if math_next else "No unsaturated successor yet",
            }
        )

    return {
        "title_zh": "核心赛道代际接棒谱系：旧代 ≥70% 退役 → 新代活源接棒",
        "title_en": "Core-Track Generational Baton-Pass: Legacy ≥70% Retired → Next-Gen Active",
        "lanes_count": len(lanes),
        "lanes": lanes,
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
        t3 = by_id.get("tau3_banking_single_model") or by_id.get("tau3_banking_knowledge")
        if t2 and t3:
            pairs.append(
                {
                    "id": "tau_text_to_knowledge",
                    "modality": "text",
                    "title_zh": "文本客服三域 → τ³ 银行合规知识检索（单模型口径）"
                    if t3.get("id") == "tau3_banking_single_model"
                    else "文本客服三域 → 银行合规知识检索",
                    "title_en": "Text Core Domains → τ³ Banking Knowledge (Single-Model)"
                    if t3.get("id") == "tau3_banking_single_model"
                    else "Text Core Domains → Banking Knowledge Retrieval",
                    "legacy_name": t2.get("name"),
                    "legacy_sota": t2.get("peak_sota"),
                    "legacy_quadrant": t2.get("quadrant"),
                    "legacy_months_50_to_70": t2.get("months_50_to_70"),
                    "next_name": t3.get("name"),
                    "next_sota": t3.get("peak_sota"),
                    "next_quadrant": t3.get("quadrant"),
                    "next_months_50_to_70": t3.get("months_50_to_70"),
                    "next_slope_3m_pp": t3.get("slope_3m_pp"),
                    "next_note_zh": t3.get("note_zh") or "",
                    "next_note_en": t3.get("note_en") or "",
                }
            )
        tv1 = by_id.get("tau_voice_v1")
        tvbk = by_id.get("tau_voice_v2_banking_knowledge") or by_id.get("tau_voice_banking_knowledge")
        if tv1 and tvbk:
            is_v2 = tvbk.get("id") == "tau_voice_v2_banking_knowledge"
            pairs.append(
                {
                    "id": "tau_voice_to_banking",
                    "modality": "voice",
                    "title_zh": "τ-Voice 常规语音 → τ-Voice v2 语音银行知识（6 语种新爬坡）"
                    if is_v2
                    else "τ-Voice 常规语音 → 语音银行知识（低饱和新窗口）",
                    "title_en": "τ-Voice Core → τ-Voice v2 Banking Knowledge (6-Lang Climb)"
                    if is_v2
                    else "τ-Voice Core → Voice Banking Knowledge (Low-Saturation Window)",
                    "legacy_name": tv1.get("name"),
                    "legacy_sota": tv1.get("peak_sota"),
                    "legacy_quadrant": tv1.get("quadrant"),
                    "legacy_months_50_to_70": tv1.get("months_50_to_70"),
                    "next_name": tvbk.get("name"),
                    "next_sota": tvbk.get("peak_sota"),
                    "next_quadrant": tvbk.get("quadrant"),
                    "next_months_50_to_70": tvbk.get("months_50_to_70"),
                    "next_slope_3m_pp": tvbk.get("slope_3m_pp"),
                    "next_note_zh": tvbk.get("note_zh") or "",
                    "next_note_en": tvbk.get("note_en") or "",
                }
            )
        if pairs:
            out["tau_family"] = {
                "family_id": "tau_family",
                "title_zh": "τ-bench 代际与模态分化：已饱和常规流 vs 爬坡新区间",
                "title_en": "τ-bench Split: Saturated Core Flows vs. Climbing Domains",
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
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    osworld_v2_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
    generational_anchors_data: Optional[Mapping[str, Any]] = None,
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Group unified percentage benchmarks into 4 decision bands + rolling live + stale pending retest.

    Bands:
      - ``low_saturation`` (<40%): true 2026 H2 priority bets (FrontierMath Erdős, KernelBench Roofline,
        CyberBinGym, CUA-Bench, MazeBench, HLAB Legal; stale spring CL-bench explicitly excluded!)
      - ``climbing`` (40%–60%): actionable climbing band (OSWorld-V2 v2.1, τ-Voice v2 Banking, ExploitGym,
        τ³-Banking single-model, PostTrainBench, RLI, FrontierCode, WeirdML v3)
      - ``warning`` (60%–70%): pre-saturation warning (rolling Terminal-Bench single-model vs router >70%,
        FrontierSWE, Finance Agent, SciCode, SpireClimb, MedCode)
      - ``near_saturated`` (>=70%): static/retired retreat pool (SWE-bench Verified, SWE-rebench V2,
        AndroidWorld 100% archived, MCPMark Verified, GPQA, ARC-AGI-1/2/3, τ² Core, τ-Voice Core, etc.)
      - ``rolling_live``: continuously refreshed LiveBench 2.0 (excluded from static retreat pool)
      - ``stale_pending_retest``: downgraded Spring/Summer benchmarks missing 2026 H2 flagships (CL-bench)
    """
    pct_items: list[dict[str, Any]] = []
    rolling_live_items: list[dict[str, Any]] = []
    stale_pending_items: list[dict[str, Any]] = []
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
                return (f"行业招聘环境/Agent {a} 岗 · 专家市场评测 {m} 项目", f"{a} public env/agent roles · {m} marketplace eval projects")
        elif demand_key == "post_training":
            p = ats_domains.get("post_training_rlhf", 0)
            e = ats_domains.get("eval_benchmark", 0)
            if p or e:
                return (f"行业招聘后训练/记忆 {p} 岗 · 评测研发 {e} 岗", f"{p} post-training · {e} eval R&D roles")
        elif demand_key == "safety_memory":
            s = ats_domains.get("safety_red_team", 0)
            p = ats_domains.get("post_training_rlhf", 0)
            if s or p:
                return (f"行业招聘安全红队 {s} 岗 · 后训练/记忆 {p} 岗", f"{s} red-team · {p} post-training roles")
        elif demand_key == "legal":
            l_cnt = mkt_domains.get("legal_compliance", 0)
            if l_cnt:
                return (f"专家市场法律合规 {l_cnt} 个活跃项目", f"{l_cnt} active legal compliance projects")
        elif demand_key == "voice_banking":
            mm = mkt_domains.get("multimodal_creative", 0)
            fin = mkt_domains.get("finance_consulting", 0)
            if mm or fin:
                return (f"专家市场音视频 {mm} 项目 · 金融 {fin} 项目", f"{mm} audio/MM · {fin} finance projects")
        elif demand_key == "enterprise_work":
            fin = mkt_domains.get("finance_consulting", 0)
            law = mkt_domains.get("legal_compliance", 0)
            ops = mkt_domains.get("enterprise_ops", 0)
            if fin or law or ops:
                return (f"专家市场金融/法律/运营 {fin + law + ops} 个活跃项目", f"{fin + law + ops} finance/legal/ops projects")
        elif demand_key == "eval_bench":
            e = ats_domains.get("eval_benchmark", 0)
            if e:
                return (f"行业招聘评测/基准研发 {e} 岗", f"{e} eval/benchmark R&D roles")
        elif demand_key == "coding_swe":
            c = mkt_domains.get("coding_swe_ml", 0)
            if c:
                return (f"专家市场代码/ML {c} 个活跃项目", f"{c} coding/ML specialist projects")
        elif demand_key == "medical":
            med = mkt_domains.get("medical_science", 0)
            if med:
                return (f"专家市场医疗临床 {med} 个活跃项目", f"{med} medical & clinical projects")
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

        if edi_slope is not None:
            durability_band = _slope_tier_band(edi_slope)
        dur_zh, dur_en = _durability_labels(durability_band)
        dem_zh, dem_en = _demand_pair(demand_key) if demand_key else ("", "")

        rr = retreat_reason
        if q == "near_saturated" and not rr:
            rr = "static_ceiling"
        rr_zh = "污染退役" if rr == "contaminated_retired" else ("静态饱和" if rr == "static_ceiling" else "")
        rr_en = "Deprecated (Contamination)" if rr == "contaminated_retired" else ("Saturated (Static)" if rr == "static_ceiling" else "")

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

    # 0. P3 2026 H2 first-party rolling live sources (added first so they supersede lagged third-party mirrors)
    has_live_tb = (
        isinstance(terminal_bench_data, Mapping)
        and terminal_bench_data.get("status") in ("ok", "degraded_fallback")
        and terminal_bench_data.get("peak_sota") is not None
    )
    if has_live_tb:
        tb_s = terminal_bench_data.get("single_model_peak_sota") or terminal_bench_data.get("peak_sota")
        tb_s_ci = terminal_bench_data.get("single_model_ci95_half_width")
        tb_r = terminal_bench_data.get("router_peak_sota")
        tb_r_ci = terminal_bench_data.get("router_ci95_half_width")
        tb_n_zh = str(terminal_bench_data.get("note_zh") or "")
        tb_n_en = str(terminal_bench_data.get("note_en") or "")
        if tb_s is not None and tb_r is not None:
            s_part = f"{float(tb_s):.1f}% ± {float(tb_s_ci):.1f}%" if tb_s_ci is not None else f"{float(tb_s):.1f}%"
            r_part = f"{float(tb_r):.1f}% ± {float(tb_r_ci):.1f}%" if tb_r_ci is not None else f"{float(tb_r):.1f}%"
            tb_n_zh = f"单模型 {s_part} · 路由系统 {r_part}（已过 70%）" if float(tb_r) >= 70.0 else f"单模型 {s_part} · 路由系统 {r_part}"
            tb_n_en = f"Single-model {s_part} · Router {r_part} (>70%)" if float(tb_r) >= 70.0 else f"Single-model {s_part} · Router {r_part}"
        _add_pct_item(
            item_id="terminal_bench_rolling",
            name=str(terminal_bench_data.get("display_name") or "Terminal-Bench"),
            source_id="terminal_bench",
            source_label="Terminal-Bench / Harbor",
            track_zh="终端运维 Agent",
            track_en="Terminal Agent",
            peak_sota=tb_s,
            slope_3m_pp=terminal_bench_data.get("slope_3m_pp"),
            months_50_to_70=terminal_bench_data.get("months_50_to_70"),
            latest_date=terminal_bench_data.get("latest_eval_date"),
            stderr_pct=tb_s_ci,
            cost_summary=terminal_bench_data.get("cost_summary"),
            demand_key="coding_swe",
            note_zh=tb_n_zh,
            note_en=tb_n_en,
        )

    has_live_osw2 = (
        isinstance(osworld_v2_data, Mapping)
        and osworld_v2_data.get("status") in ("ok", "degraded_fallback")
        and osworld_v2_data.get("peak_sota") is not None
    )
    if has_live_osw2:
        _add_pct_item(
            item_id="osworld_v2_rolling",
            name=str(osworld_v2_data.get("display_name") or "OSWorld-V2"),
            source_id="osworld_v2",
            source_label="OSWorld-V2 Official",
            track_zh="真实桌面 OS 环境",
            track_en="Real Desktop OS Env",
            peak_sota=osworld_v2_data.get("peak_sota"),
            latest_date=osworld_v2_data.get("latest_eval_date"),
            cost_summary=osworld_v2_data.get("cost_summary"),
            demand_key="agent_env",
            note_zh=str(osworld_v2_data.get("note_zh") or ""),
            note_en=str(osworld_v2_data.get("note_en") or ""),
        )

    if (
        isinstance(kernelbench_data, Mapping)
        and kernelbench_data.get("status") in ("ok", "degraded_fallback")
        and kernelbench_data.get("peak_sota") is not None
    ):
        _add_pct_item(
            item_id="kernelbench_roofline",
            name=str(kernelbench_data.get("display_name") or "KernelBench (Roofline)"),
            source_id="kernelbench",
            source_label="KernelBench",
            track_zh="GPU 算子硬件优化",
            track_en="GPU Kernel Roofline",
            peak_sota=kernelbench_data.get("peak_sota"),
            slope_3m_pp=kernelbench_data.get("slope_3m_pp"),
            latest_date=kernelbench_data.get("latest_eval_date"),
            demand_key="coding_swe",
            note_zh=str(kernelbench_data.get("note_zh") or ""),
            note_en=str(kernelbench_data.get("note_en") or ""),
        )

    if isinstance(cybergym_data, Mapping) and cybergym_data.get("status") in ("ok", "degraded_fallback"):
        for t in cybergym_data.get("tracks") or []:
            if not isinstance(t, Mapping) or t.get("peak_sota") is None:
                continue
            _add_pct_item(
                item_id=str(t.get("id") or ""),
                name=str(t.get("name") or ""),
                source_id="cybergym",
                source_label="CyberGym",
                track_zh=str(t.get("track_zh") or "网络安全攻防"),
                track_en=str(t.get("track_en") or "Cyber Security"),
                peak_sota=t.get("peak_sota"),
                slope_3m_pp=t.get("slope_3m_pp"),
                latest_date=t.get("latest_date"),
                cost_summary=t.get("cost_summary"),
                demand_key="safety_memory",
                note_zh=str(t.get("note_zh") or ""),
                note_en=str(t.get("note_en") or ""),
            )

    # 1. Every Eval Ever curated benchmarks (with accurate upstream attribution; CUA-bench Game excluded; SciCode -> Legacy)
    eee_demand_map = {
        "eee_hlab_legal": "legal",
        "eee_legal_research_bench": "legal",
        "eee_finance_agent": "enterprise_work",
        "eee_finance_agent_v2": "enterprise_work",
        "eee_medcode": "medical",
        "eee_healthbench_hard": "medical",
        "eee_livecodebench_pro": "coding_swe",
        "eee_bigcodebench": "coding_swe",
        "eee_supergpqa": "eval_bench",
    }
    eee_source_map = {
        "eee_hlab_legal": "Vals AI",
        "eee_legal_research_bench": "Vals AI",
        "eee_medcode": "Vals AI",
        "eee_healthbench_hard": "HealthBench / EEE",
        "eee_finance_agent": "Vals AI",
        "eee_finance_agent_v2": "Vals AI",
        "eee_livecodebench_pro": "LiveCodeBench Pro / EEE",
        "eee_bigcodebench": "BigCode / EEE",
        "eee_mmmu": "Vals AI",
        "eee_mmmu_pro": "MMMU-Pro / EEE",
        "eee_ocrbench_v2_zh": "OCRBench v2 / EEE",
        "eee_mathvista": "MathVista / EEE",
        "eee_terminal_bench_4": "Vals AI",
        "eee_osworld_verified": "OSWorld",
        "eee_hle": "CAIS / Every Eval Ever",
        "eee_supergpqa": "SuperGPQA / EEE",
        "eee_browsecomp": "Every Eval Ever",
        "eee_browsecomp_zh": "BrowseComp-ZH / EEE",
        "eee_global_mmlu_lite": "Global-MMLU / EEE",
        "eee_gpqa_diamond": "Every Eval Ever",
        "eee_scicode": "SciCode (Legacy)",
    }
    eee_note_map = {
        "eee_browsecomp_zh": ("中文原生多跳深度检索基准", "Chinese-native multi-hop web search"),
        "eee_ocrbench_v2_zh": ("中文多模态文档与场景 OCR（MIT）", "Chinese multimodal OCR (MIT)"),
        "eee_mmmu_pro": ("防捷径多学科高难视觉推理（Apache 2.0）", "Hard multi-discipline vision QA (Apache 2.0)"),
        "eee_global_mmlu_lite": ("多语言综合知识覆盖", "Multilingual knowledge coverage"),
        "eee_healthbench_hard": ("医生 Rubric 高难临床对话", "Clinician-rubric hard clinical dialogue"),
        "eee_livecodebench_pro": ("防污染高难竞赛编程 · 泳道 01 接棒", "Hard competitive coding · Lane 01 successor"),
        "eee_finance_agent_v2": ("Vals AI 金融分析 v2（替代旧 v1）", "Vals AI Finance Agent v2 (supersedes v1)"),
    }
    eee_track_override = {
        "eee_hlab_legal": ("执业法律推理", "Legal Reasoning & Practice"),
    }
    extra_by_file = {
        str(x.get("file") or ""): x
        for x in ((epoch_data or {}).get("frontier_extra_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    eee_list = [b for b in ((eee_data or {}).get("benchmarks") or []) if isinstance(b, Mapping)]
    has_finance_v2 = any(
        str(b.get("id") or "") == "eee_finance_agent_v2" and b.get("peak_sota") is not None
        for b in eee_list
    )
    if isinstance(eee_data, Mapping):
        for b in eee_list:
            bid = str(b.get("id") or "")
            # Never surface CUA-bench Game (19.2% video-game benchmark) as Desktop CUA
            if bid == "eee_cua_bench":
                continue
            # Supersede stale EEE Terminal-Bench 4.0 when rolling first-party Terminal-Bench is active
            if bid == "eee_terminal_bench_4" and has_live_tb:
                continue
            # Supersede Finance Agent v1 with Finance Agent v2 when v2 is available
            if bid == "eee_finance_agent" and has_finance_v2:
                continue
            # Demote archived Legacy SciCode out of active 60%–70% near-saturation watch
            if bid == "eee_scicode" or b.get("is_legacy"):
                if b.get("peak_sota") is not None:
                    stale_pending_items.append(
                        {
                            "id": bid,
                            "name": str(b.get("name") or "SciCode"),
                            "source_id": "every_eval_ever",
                            "source_label": "SciCode (Legacy)",
                            "track_zh": str(b.get("track_zh") or "科学计算编程"),
                            "track_en": str(b.get("track_en") or "Scientific Coding"),
                            "peak_sota": round(float(b["peak_sota"]), 2),
                            "latest_date": b.get("latest_date"),
                            "edi_slope": None,
                            "status_tag_zh": "原榜停更 · Legacy",
                            "status_tag_en": "Upstream Archived · Legacy",
                            "note_zh": "原官网已停更并标注 Legacy，已移出临饱和活跃预警区",
                            "note_en": "Upstream leaderboard archived as Legacy; excluded from active near-saturation watch",
                        }
                    )
                continue
            peak_val = b.get("peak_sota")
            latest_d = b.get("latest_date")
            src_label = str(b.get("source_label") or eee_source_map.get(bid) or "Every Eval Ever")
            t_zh = str(b.get("track_zh") or "")
            t_en = str(b.get("track_en") or "")
            if bid in eee_track_override:
                t_zh, t_en = eee_track_override[bid]
            if bid == "eee_gpqa_diamond" and isinstance(extra_by_file.get("gpqa_diamond.csv"), Mapping):
                ep_gpqa = extra_by_file["gpqa_diamond.csv"]
                if ep_gpqa.get("peak_sota") is not None and float(ep_gpqa["peak_sota"]) > float(peak_val or 0.0):
                    peak_val = ep_gpqa["peak_sota"]
                    latest_d = ep_gpqa.get("latest_eval_date") or latest_d
                    src_label = "Epoch AI"
            n_zh, n_en = eee_note_map.get(bid, ("", ""))
            _add_pct_item(
                item_id=bid,
                name=str(b.get("name") or ""),
                source_id="every_eval_ever",
                source_label=src_label,
                track_zh=t_zh,
                track_en=t_en,
                peak_sota=peak_val,
                slope_3m_pp=b.get("slope_3m_pp"),
                months_50_to_70=b.get("months_50_to_70"),
                latest_date=latest_d,
                demand_key=eee_demand_map.get(bid, ""),
                note_zh=n_zh,
                note_en=n_en,
            )

    # 2. Epoch AI frontier environments, FrontierMath Erdős (<40% frontier) & CL-bench demotion
    erdos = extra_by_file.get("frontiermath_erdos.csv")
    if isinstance(erdos, Mapping) and erdos.get("peak_sota") is not None:
        _add_pct_item(
            item_id="epoch_frontiermath_erdos",
            name="FrontierMath Erdős",
            source_id="epoch_ai",
            source_label="Epoch AI",
            track_zh="前沿开放数学研究",
            track_en="Frontier Open Math",
            peak_sota=erdos.get("peak_sota"),
            latest_date=erdos.get("latest_eval_date"),
            stderr_pct=erdos.get("peak_stderr"),
            demand_key="eval_bench",
            note_zh="Epoch 自建开放数学前沿",
            note_en="Epoch-authored open math frontier",
        )

    edi_by_file = {
        str(x.get("file") or ""): x
        for x in ((epoch_data or {}).get("edi_benchmarks") or [])
        if isinstance(x, Mapping)
    }
    for spec in _EPOCH_RADAR_SPECS:
        # Supersede lagged Epoch OSWorld 2.0 (31.4% July) when first-party rolling OSWorld-V2 is active
        if spec["file"] == "osworld_2_external.csv" and has_live_osw2:
            continue
        ep = edi_by_file.get(spec["file"])
        if not ep:
            continue
        note_zh = str(spec.get("note_zh") or "")
        note_en = str(spec.get("note_en") or "")
        if spec["file"] == "weirdml_v3_external.csv" and ep.get("peak_sota") is not None:
            eff_sota = float(ep["peak_sota"])
            comp_peak = ep.get("companion_peak_sota")
            if comp_peak is not None:
                note_zh = f"效率加权分 {eff_sota:.1f}%（全预算上限 {float(comp_peak):.1f}%）"
                note_en = f"Efficiency-weighted {eff_sota:.1f}% ({float(comp_peak):.1f}% full-budget max)"
            else:
                note_zh = f"效率加权分 {eff_sota:.1f}%"
                note_en = f"Efficiency-weighted {eff_sota:.1f}%"
        _add_pct_item(
            item_id=spec["id"],
            name=spec["name"],
            source_id="epoch_ai",
            source_label=str(spec.get("source_label") or "Epoch AI"),
            track_zh=spec["track_zh"],
            track_en=spec["track_en"],
            peak_sota=ep.get("peak_sota"),
            slope_3m_pp=None,
            months_50_to_70=ep.get("months_50_to_70"),
            latest_date=ep.get("latest_eval_date"),
            edi=ep.get("edi"),
            edi_slope=ep.get("edi_slope"),
            durability_band=_slope_tier_band(ep.get("edi_slope")),
            stderr_pct=ep.get("peak_stderr"),
            cost_summary=ep.get("cost_summary"),
            demand_key=spec["demand_key"],
            note_zh=note_zh,
            note_en=note_en,
        )

    # Demote CL-bench / CL-bench Life (stalled on Spring/Summer models, missing 2026 H2 flagships)
    for spec in _EPOCH_STALE_PENDING_SPECS:
        ep = edi_by_file.get(spec["file"])
        if not ep or ep.get("peak_sota") is None:
            continue
        stale_pending_items.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "source_id": "epoch_ai",
                "source_label": "Epoch AI",
                "track_zh": spec["track_zh"],
                "track_en": spec["track_en"],
                "peak_sota": round(float(ep["peak_sota"]), 2),
                "latest_date": ep.get("latest_eval_date"),
                "edi_slope": ep.get("edi_slope"),
                "status_tag_zh": "缺 2026 H2 旗舰·待复测",
                "status_tag_en": "Missing 2026 H2 Flagships · Pending Retest",
                "note_zh": f"最新仅测至 {ep.get('latest_eval_date') or '2026 春夏'} 旧模型，已移出低饱和前沿区间",
                "note_en": f"Last scored {ep.get('latest_eval_date') or 'Spring 2026'} (no H2 flagships); excluded from low-saturation frontier",
            }
        )

    # 3. SWE-bench Verified + Live Saturated Anchors (SWE-rebench V2 / AndroidWorld / MCPMark Verified)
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

    if isinstance(generational_anchors_data, Mapping):
        anchors_map = generational_anchors_data.get("anchors") or {}
        anchor_tracks = {
            "swe_rebench_v2": ("多语言去污染 SWE", "Decontaminated Multi-Lang SWE", "SWE-rebench V2"),
            "androidworld": ("移动端 OS Agent", "Mobile OS Agent", "AndroidWorld"),
            "mcpmark_verified": ("MCP 工具执行链", "MCP Tool-Use Suite", "MCPMark Verified"),
        }
        for akey, (t_zh, t_en, src_lbl) in anchor_tracks.items():
            aobj = anchors_map.get(akey)
            if not isinstance(aobj, Mapping) or aobj.get("peak_sota") is None:
                continue
            _add_pct_item(
                item_id=akey,
                name=str(aobj.get("name") or src_lbl),
                source_id=akey,
                source_label=src_lbl,
                track_zh=t_zh,
                track_en=t_en,
                peak_sota=aobj.get("peak_sota"),
                latest_date=aobj.get("latest_date"),
                retreat_reason=str(aobj.get("retreat_reason") or "static_ceiling"),
                note_zh=str(aobj.get("note_zh") or ""),
                note_en=str(aobj.get("note_en") or ""),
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
                "note_zh": f"月度换题主动加难（{rel_id}），不归入静态已饱和区间",
                "note_en": f"Monthly question refresh ({rel_id}); excluded from static saturated pool",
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

    # 6. Sierra τ-bench (prefer live Voice v2 Banking 40.7% & Single-Model τ³-Banking 55.2% / pass^4 35.1%)
    if isinstance(tau_bench_data, Mapping):
        tau_tracks_by_id = {
            str(t.get("id") or ""): t
            for t in (tau_bench_data.get("tracks") or [])
            if isinstance(t, Mapping) and t.get("id")
        }
        has_v2_bk = "tau_voice_v2_banking_knowledge" in tau_tracks_by_id
        has_t3_sm = "tau3_banking_single_model" in tau_tracks_by_id
        tau_track_labels = {
            "tau2_core_text": ("文本客服工具流", "Text Tool-Use Agent", ""),
            "tau3_banking_single_model": ("银行合规检索（单模型）", "Banking Policy (Single-Model)", "enterprise_work"),
            "tau3_banking_knowledge": ("银行合规知识检索", "Banking Policy Retrieval", "enterprise_work"),
            "tau_voice_v1": ("语音交互 Agent", "Voice Agent v1", ""),
            "tau_voice_v2_banking_knowledge": ("多语语音银行合规", "Multilingual Voice Banking", "voice_banking"),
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
            # Prefer live Voice v2 Banking Knowledge (6-lang 40.7% / EN 37.1%) over legacy v1 English-only
            if tid == "tau_voice_banking_knowledge" and has_v2_bk:
                continue
            # When single-model τ³-Banking is present alongside a custom-system score, keep single-model in
            # climbing and clearly label the >=70% custom-system record in the retreat pool.
            # Custom-system records MUST NOT inherit single-model pass⁴ consistency_decay.
            t_name = str(t.get("name") or "")
            is_custom_system_tau3 = False
            if tid == "tau3_banking_knowledge" and has_t3_sm:
                if float(t.get("peak_sota") or 0.0) < SATURATION_THRESHOLD_PCT:
                    continue
                t_name = "τ³ Banking Knowledge (Custom System)"
                is_custom_system_tau3 = True
            t_zh, t_en, dkey = tau_track_labels[tid]
            t_decay = None if is_custom_system_tau3 else (t.get("consistency_decay") or decay_map.get(tid))
            _add_pct_item(
                item_id=tid,
                name=t_name,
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
                note_zh=str(t.get("note_zh") or ""),
                note_en=str(t.get("note_en") or ""),
            )

    # 6b. P2 OpenCompass / VLMEvalKit commercial-safe Chinese & multimodal benchmarks
    if isinstance(opencompass_vlm_data, Mapping) and opencompass_vlm_data.get("status") in (
        "ok",
        "degraded_fallback",
    ):
        for b in opencompass_vlm_data.get("benchmarks") or []:
            if not isinstance(b, Mapping) or b.get("peak_sota") is None:
                continue
            lang = str(b.get("language") or "en")
            up_lic = str(b.get("upstream_license") or "")
            lang_zh = "中文原生多模态" if lang == "zh" else ("中英双语多模态" if lang == "bilingual_zh_en" else "视觉多模态")
            lang_en = "Chinese-native multimodal" if lang == "zh" else ("Bilingual ZH/EN multimodal" if lang == "bilingual_zh_en" else "Vision multimodal")
            n_zh = f"{lang_zh}（原许可 {up_lic}）" if up_lic else lang_zh
            n_en = f"{lang_en} ({up_lic})" if up_lic else lang_en
            _add_pct_item(
                item_id=str(b.get("id") or ""),
                name=str(b.get("name") or ""),
                source_id="opencompass_vlm",
                source_label=str(b.get("source_label") or "OpenCompass / VLMEvalKit"),
                track_zh=str(b.get("track_zh") or "多模态理解"),
                track_en=str(b.get("track_en") or "Multimodal QA"),
                peak_sota=b.get("peak_sota"),
                slope_3m_pp=b.get("slope_3m_pp"),
                months_50_to_70=b.get("months_50_to_70"),
                latest_date=b.get("latest_date"),
                demand_key="eval_bench",
                note_zh=n_zh,
                note_en=n_en,
            )

    # 6c. P2 Stanford MedHELM clinical medical benchmarks (0-100% absolute accuracy / EM only)
    if isinstance(medhelm_data, Mapping) and medhelm_data.get("status") in (
        "ok",
        "degraded_fallback",
    ):
        for b in medhelm_data.get("benchmarks") or []:
            if not isinstance(b, Mapping) or b.get("peak_sota") is None:
                continue
            _add_pct_item(
                item_id=str(b.get("id") or ""),
                name=str(b.get("name") or ""),
                source_id="medhelm",
                source_label=str(b.get("source_label") or "Stanford MedHELM"),
                track_zh=str(b.get("track_zh") or "临床医疗评测"),
                track_en=str(b.get("track_en") or "Clinical Medical Eval"),
                peak_sota=b.get("peak_sota"),
                slope_3m_pp=b.get("slope_3m_pp"),
                months_50_to_70=b.get("months_50_to_70"),
                latest_date=b.get("latest_date"),
                demand_key="medical",
                note_zh=str(b.get("note_zh") or ""),
                note_en=str(b.get("note_en") or ""),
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
            "stale_pending_retest": len(stale_pending_items),
            "total_pct_benchmarks": len(pct_items) + len(rolling_live_items),
            "arena_corroboration": len(arena_tracks),
        },
        "low_saturation": low_sat,
        "climbing": climbing,
        "warning": warning,
        "near_saturated": near_sat,
        "rolling_live": rolling_live_items,
        "stale_pending_retest": stale_pending_items,
        "arena_corroboration": {
            "mix_into_pct_saturation": False,
            "excludes_elo_from_primary_view": True,
            "note_zh": "仅保留 LMArena Agent 真实任务成功率作斜率旁证（已移除无饱和上限的 WebDev Elo 胶囊）。",
            "note_en": "Retains LMArena Agent task-success slope reference only (unbounded WebDev Elo removed from primary view).",
            "tracks": arena_tracks,
        },
    }


_KM_CANONICAL_ALIASES: dict[str, str] = {
    "gpqadiamond": "gpqa_diamond",
    "gpqa": "gpqa_diamond",
    "swebenchverified": "swe_bench_verified",
    "scicode": "scicode",
    "osworld": "osworld_v1",
    "osworldverified": "osworld_v1",
    "osworldv1": "osworld_v1",
    "osworld20": "osworld_v2",
    "osworldv2": "osworld_v2",
    "hle": "hle",
    "humanityslastexam": "hle",
    "arcagi": "arc_agi_1",
    "arcagi1": "arc_agi_1",
    "arcagi2": "arc_agi_2",
    "arcagi3": "arc_agi_3",
    "critpt": "critpt",
    "critptv2": "critpt",
    "terminalbench": "terminal_bench",
    "terminalbench40": "terminal_bench",
    "terminalbench41": "terminal_bench",
    "financeagent": "finance_agent",
    "financeagentv2": "finance_agent",
    "mmbenchcnv11": "mmbench_cn",
    "mmbenchtestcnv11": "mmbench_cn",
    "mmbenchcn": "mmbench_cn",
    "ccbench": "ccbench",
    "ocrbench": "ocrbench",
    "ocrbenchv2zh": "ocrbench_v2_zh",
    "hallusionbench": "hallusionbench",
    "mmvet": "mmvet",
    "blink": "blink",
    "mathvision": "mathvision",
    "mmmupro": "mmmu_pro",
    "medcalcbench": "medcalc_bench",
    "ehrsql": "ehrsql",
    "medec": "medec",
    "ehrshot": "ehrshot",
    "pubmedqa": "pubmedqa",
    "medqa": "medqa",
    "medmcqa": "medmcqa",
}

_KM_EXCLUDED_SLUGS: frozenset[str] = frozenset(
    {
        "videomme",
        "videommev2",
        "swebenchpro",
        "cuabench",
        "ceval",
        "chinesesimpleqa",
        "cmmlu",
    }
)


def _canonical_km_key(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())
    if slug.startswith("osworldv2"):
        return "osworld_v2"
    if slug.startswith("terminalbench"):
        return "terminal_bench"
    return _KM_CANONICAL_ALIASES.get(slug, slug)


def _parse_km_date(raw: Any) -> Optional[date]:
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            pass
    if len(s) == 7 and s[4] == "-":
        try:
            yr = int(s[:4])
            mo = int(s[5:7])
            return date(yr, mo, calendar.monthrange(yr, mo)[1])
        except (ValueError, calendar.IllegalMonthError):
            return None
    return None


def _era_for_year(year: int) -> Optional[str]:
    for era, _, _, y0, y1 in COHORT_SPECS:
        if y0 <= year <= y1:
            return era
    return None


def _build_multi_source_km(
    *,
    epoch_data: Mapping[str, Any],
    eee_data: Optional[Mapping[str, Any]],
    arc_prize_data: Optional[Mapping[str, Any]],
    tau_bench_data: Optional[Mapping[str, Any]],
    osworld_v2_data: Optional[Mapping[str, Any]],
    kernelbench_data: Optional[Mapping[str, Any]],
    cybergym_data: Optional[Mapping[str, Any]],
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build P1/P2 deduplicated multi-source Kaplan-Meier survival analysis (release -> 70%).

    Combines cleaned Epoch Full KM records (updating stale OSWorld 2.0 censoring dates from
    the live first-party OSWorld-V2 feed) with unique verified non-Epoch benchmarks from
    Every Eval Ever (cleaned dates), first-party P1/P3 feeds, and P2 commercial-safe
    percentage sources (OpenCompass / VLMEvalKit and Stanford MedHELM).
    Strictly excludes non-percentage METR Time Horizons, Video-MME, anomalous
    paperswithcode/swe-bench-pro, non-commercial datasets, left-truncated legacy events,
    and overlapping benchmarks already counted in Epoch Full.
    """
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    censoring_updates: list[dict[str, Any]] = []
    retro_excluded: list[str] = []
    left_truncated_excluded: list[str] = []
    dedup_skipped: list[str] = []

    osw_live_dt = (
        _parse_km_date(osworld_v2_data.get("latest_eval_date"))
        if isinstance(osworld_v2_data, Mapping)
        and osworld_v2_data.get("status") in ("ok", "degraded_fallback")
        and osworld_v2_data.get("peak_sota") is not None
        and float(osworld_v2_data["peak_sota"]) < SATURATION_THRESHOLD_PCT
        else None
    )

    # 1. Start from Epoch Full cleaned KM records (updating OSWorld 2.0 censoring date when live OSWorld-V2 is fresher)
    for rec in epoch_data.get("km_benchmark_records") or []:
        if not isinstance(rec, Mapping):
            continue
        bname = str(rec.get("benchmark") or "").strip()
        if not bname:
            continue
        ckey = _canonical_km_key(bname)
        if not ckey or ckey in _KM_EXCLUDED_SLUGS or ckey in seen_keys:
            continue
        item = dict(rec)
        if ckey == "osworld_v2" and not item.get("is_event") and osw_live_dt is not None:
            rel_d = _parse_km_date(item.get("release_date"))
            old_end_d = _parse_km_date(item.get("latest_eval_date"))
            if rel_d and (old_end_d is None or osw_live_dt > old_end_d) and osw_live_dt >= rel_d:
                new_dur = round((osw_live_dt - rel_d).days / 30.44, 2)
                censoring_updates.append(
                    {
                        "benchmark": bname,
                        "old_latest_date": str(item.get("latest_eval_date") or ""),
                        "new_latest_date": osw_live_dt.isoformat(),
                        "old_duration_months": item.get("duration_months"),
                        "new_duration_months": new_dur,
                        "updated_from_source": "osworld_v2",
                    }
                )
                item["latest_eval_date"] = osw_live_dt.isoformat()
                item["duration_months"] = new_dur
        seen_keys.add(ckey)
        records.append(item)

    epoch_n = len(records)

    def _add_external_km_candidate(
        *,
        name: str,
        source_id: str,
        release_date_raw: Any,
        cross_70_raw: Any,
        latest_date_raw: Any,
        peak_sota: Any,
        km_domain: str,
        earliest_date_raw: Any = None,
    ) -> None:
        ckey = _canonical_km_key(name)
        if not ckey or ckey in _KM_EXCLUDED_SLUGS:
            return
        if ckey in seen_keys:
            dedup_skipped.append(name)
            return
        rel_d = _parse_km_date(release_date_raw)
        if rel_d is None or rel_d.year < 2019:
            return
        era = _era_for_year(rel_d.year)
        if not era:
            return
        c70_d = _parse_km_date(cross_70_raw)
        lat_d = _parse_km_date(latest_date_raw)
        ear_d = _parse_km_date(earliest_date_raw)

        if c70_d is not None:
            diff = (c70_d - rel_d).days / 30.44
            if diff < 0:
                retro_excluded.append(name)
                return
            # Left-truncation guard: if the VERY FIRST evaluated model already exceeded 70%
            # more than 6 months after benchmark release, we missed the true crossing date.
            if ear_d is not None and c70_d == ear_d and (ear_d - rel_d).days > 180:
                left_truncated_excluded.append(name)
                return
            dur = round(diff, 2)
            is_ev = True
            end_iso = (lat_d or c70_d).isoformat()
            c70_iso: Optional[str] = c70_d.isoformat()
        else:
            if peak_sota is not None and float(peak_sota) >= SATURATION_THRESHOLD_PCT:
                # Reached >=70% without a dated crossing point -> do not falsely mark censored
                return
            if lat_d is None or lat_d < rel_d:
                return
            dur = round((lat_d - rel_d).days / 30.44, 2)
            is_ev = False
            end_iso = lat_d.isoformat()
            c70_iso = None

        seen_keys.add(ckey)
        records.append(
            {
                "benchmark": name,
                "source_id": source_id,
                "in_eci": False,
                "era": era,
                "release_date": rel_d.isoformat(),
                "release_year": rel_d.year,
                "km_domain": km_domain,
                "is_event": is_ev,
                "duration_months": dur,
                "cross_70_date": c70_iso,
                "latest_eval_date": end_iso,
                "peak_sota": round(float(peak_sota), 1) if isinstance(peak_sota, (int, float)) else None,
            }
        )

    # 2. First-party non-Epoch P1/P3 benchmarks (ARC-AGI-3, KernelBench, CyberBinGym, ExploitGym, tau3-Banking)
    if isinstance(arc_prize_data, Mapping) and arc_prize_data.get("status") in ("ok", "degraded_fallback"):
        arc_rel_dates = {"arc_agi_1": "2019-11-05", "arc_agi_2": "2025-03-24", "arc_agi_3": "2026-03-25"}
        for g in arc_prize_data.get("generations") or []:
            if not isinstance(g, Mapping):
                continue
            gid = str(g.get("id") or "")
            _add_external_km_candidate(
                name=str(g.get("name") or gid),
                source_id="arc_prize",
                release_date_raw=arc_rel_dates.get(gid),
                cross_70_raw=g.get("cross_70_date"),
                latest_date_raw=g.get("latest_date"),
                peak_sota=g.get("peak_sota"),
                km_domain="Abstract_Spatial_MM",
            )

    if (
        isinstance(kernelbench_data, Mapping)
        and kernelbench_data.get("status") in ("ok", "degraded_fallback")
        and kernelbench_data.get("peak_sota") is not None
    ):
        _add_external_km_candidate(
            name=str(kernelbench_data.get("display_name") or "KernelBench (Roofline)"),
            source_id="kernelbench",
            release_date_raw="2025-02-14",
            cross_70_raw=None,
            latest_date_raw=kernelbench_data.get("latest_eval_date"),
            peak_sota=kernelbench_data.get("peak_sota"),
            km_domain="Coding_SWE",
        )

    if isinstance(cybergym_data, Mapping) and cybergym_data.get("status") in ("ok", "degraded_fallback"):
        for t in cybergym_data.get("tracks") or []:
            if not isinstance(t, Mapping) or t.get("peak_sota") is None:
                continue
            _add_external_km_candidate(
                name=str(t.get("name") or ""),
                source_id="cybergym",
                release_date_raw="2025-05-28",
                cross_70_raw=None,
                latest_date_raw=t.get("latest_date"),
                peak_sota=t.get("peak_sota"),
                km_domain="Security",
            )

    if isinstance(tau_bench_data, Mapping) and tau_bench_data.get("status") in ("ok", "degraded_fallback"):
        for t in tau_bench_data.get("tracks") or []:
            if not isinstance(t, Mapping) or str(t.get("id") or "") != "tau3_banking_single_model":
                continue
            _add_external_km_candidate(
                name=str(t.get("name") or "τ³-Banking (Single-Model)"),
                source_id="tau_bench",
                release_date_raw="2026-02-01",
                cross_70_raw=None,
                latest_date_raw=t.get("latest_date"),
                peak_sota=t.get("peak_sota"),
                km_domain="Vertical_Domain",
            )

    # 3. Unique verified Every Eval Ever benchmarks (using cleaned models.parquet dates; Finance Agent v1 preferred over v2 for verified launch date)
    if isinstance(eee_data, Mapping) and eee_data.get("status") in ("ok", "degraded_fallback"):
        eee_all = [
            b
            for b in list(eee_data.get("benchmarks") or []) + list(eee_data.get("km_extra_benchmarks") or [])
            if isinstance(b, Mapping)
        ]
        # Process eee_finance_agent before eee_finance_agent_v2 so verified v1 launch date wins if both exist
        eee_all.sort(key=lambda b: (1 if str(b.get("id") or "") == "eee_finance_agent_v2" else 0))
        for b in eee_all:
            if int(b.get("n_dated_points") or 0) < 5:
                continue
            rel_raw = b.get("release_date")
            if not rel_raw:
                continue
            _add_external_km_candidate(
                name=str(b.get("name") or ""),
                source_id="every_eval_ever",
                release_date_raw=rel_raw,
                cross_70_raw=b.get("cross_70_date"),
                latest_date_raw=b.get("latest_date"),
                peak_sota=b.get("peak_sota"),
                km_domain=str(b.get("km_domain") or "NLP_Knowledge"),
                earliest_date_raw=b.get("earliest_date"),
            )

    # 4. P2 commercial-safe OpenCompass / VLMEvalKit & Stanford MedHELM percentage benchmarks
    #    (METR Time Horizons is non-percentage minutes and NEVER enters KM!)
    for p2_sid, p2_payload in (
        ("opencompass_vlm", opencompass_vlm_data),
        ("medhelm", medhelm_data),
    ):
        if not isinstance(p2_payload, Mapping) or p2_payload.get("status") not in (
            "ok",
            "degraded_fallback",
        ):
            continue
        for b in p2_payload.get("benchmarks") or []:
            if not isinstance(b, Mapping):
                continue
            if int(b.get("n_dated_points") or 0) < 5:
                continue
            rel_raw = b.get("release_date")
            if not rel_raw:
                continue
            _add_external_km_candidate(
                name=str(b.get("name") or ""),
                source_id=p2_sid,
                release_date_raw=rel_raw,
                cross_70_raw=b.get("cross_70_date"),
                latest_date_raw=b.get("latest_date"),
                peak_sota=b.get("peak_sota"),
                km_domain=str(b.get("km_domain") or "Vertical_Domain"),
                earliest_date_raw=b.get("earliest_date"),
            )

    # Assemble cohort-level KM & Log-Rank statistics matching benchmark_saturation.cohorts schema
    by_era_recs: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    by_era_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_25_26: dict[str, list[tuple[float, bool]]] = {"2025": [], "2026": []}
    for r in records:
        era = str(r["era"])
        pair = (float(r["duration_months"]), bool(r["is_event"]))
        by_era_recs[era].append(pair)
        by_era_items[era].append(r)
        if int(r["release_year"]) in (2025, 2026):
            split_25_26[str(r["release_year"])].append(pair)

    cohorts_out: list[dict[str, Any]] = []
    for era, label_zh, label_en, yr_start, yr_end in COHORT_SPECS:
        km = compute_kaplan_meier(by_era_recs.get(era, []))
        era_items = by_era_items.get(era, [])
        ev_durs = sorted(float(x["duration_months"]) for x in era_items if x["is_event"])
        cohorts_out.append(
            {
                "era": era,
                "label_zh": label_zh,
                "label_en": label_en,
                "release_year_range": [yr_start, yr_end],
                "total_benchmarks": len(era_items),
                "reached_70_count": km["events"],
                "n_rel_to_70": len(ev_durs),
                "median_months_rel_to_70": round(statistics.median(ev_durs), 2) if ev_durs else None,
                "median_months_rel_to_70_km": km["median_months"],
                "ci_95_rel_to_70_km": km["ci_95"],
                "km_rel_to_70": km,
                "source_counts": dict(sorted(Counter(str(x["source_id"]) for x in era_items).items())),
                "domain_counts": dict(sorted(Counter(str(x["km_domain"]) for x in era_items).items())),
            }
        )

    lr_19_25 = compute_log_rank_test(by_era_recs.get("2019-2022", []), by_era_recs.get("2025-2026", []))
    lr_19_23 = compute_log_rank_test(by_era_recs.get("2019-2022", []), by_era_recs.get("2023-2024", []))
    lr_23_25 = compute_log_rank_test(by_era_recs.get("2023-2024", []), by_era_recs.get("2025-2026", []))

    base_c = next((c for c in cohorts_out if c["era"] == "2019-2022"), None)
    lat_c = next((c for c in cohorts_out if c["era"] == "2025-2026"), None)
    b_km = (base_c or {}).get("km_rel_to_70") or {}
    l_km = (lat_c or {}).get("km_rel_to_70") or {}
    b_med = b_km.get("median_months")
    l_med = l_km.get("median_months")
    comp_pct = (
        round((1.0 - l_med / b_med) * 100.0, 1)
        if (b_med and l_med is not None and b_med > 0)
        else None
    )

    return {
        "pool_definition": "multi_source_deduplicated_km",
        "estimator": "kaplan_meier_greenwood_95ci",
        "censoring_rule": "per_benchmark_latest_eval_date_with_first_party_updates",
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "total_n": len(records),
        "total_events": sum(1 for r in records if r["is_event"]),
        "total_censored": sum(1 for r in records if not r["is_event"]),
        "epoch_n": epoch_n,
        "non_epoch_n": len(records) - epoch_n,
        "cohorts": cohorts_out,
        "headline_metrics": {
            "primary_metric": "km_rel_to_70",
            "baseline_era": "2019-2022",
            "latest_era": "2025-2026",
            "baseline_km_rel_to_70_months": b_med,
            "baseline_km_rel_to_70_ci_95": b_km.get("ci_95") or [None, None],
            "baseline_km_rel_to_70_n": b_km.get("n", 0),
            "baseline_km_rel_to_70_events": b_km.get("events", 0),
            "baseline_km_rel_to_70_censored": b_km.get("censored", 0),
            "latest_km_rel_to_70_months": l_med,
            "latest_km_rel_to_70_ci_95": l_km.get("ci_95") or [None, None],
            "latest_km_rel_to_70_n": l_km.get("n", 0),
            "latest_km_rel_to_70_events": l_km.get("events", 0),
            "latest_km_rel_to_70_censored": l_km.get("censored", 0),
            "km_rel_to_70_compression_pct": comp_pct,
            "log_rank_rel_to_70": lr_19_25,
            "adjacent_log_rank_rel_to_70": {
                "2019-2022_vs_2025-2026": lr_19_25,
                "2019-2022_vs_2023-2024": lr_19_23,
                "2023-2024_vs_2025-2026": lr_23_25,
            },
        },
        "followup_window_split_2025_vs_2026": {
            "2025_releases": {
                **compute_kaplan_meier(split_25_26["2025"]),
                "followup_window_months": "12–24",
            },
            "2026_releases": {
                **compute_kaplan_meier(split_25_26["2026"]),
                "followup_window_months": "0–12",
            },
        },
        "source_breakdown": dict(sorted(Counter(str(r["source_id"]) for r in records).items())),
        "domain_breakdown": dict(sorted(Counter(str(r["km_domain"]) for r in records).items())),
        "censoring_date_updates": censoring_updates,
        "retrospective_excluded": sorted(set(retro_excluded)),
        "left_truncated_excluded": sorted(set(left_truncated_excluded)),
        "dedup_skipped_overlap": sorted(set(dedup_skipped)),
        "recommended_website_usage": {
            "default_primary_path": "benchmark_saturation.cohorts",
            "multi_source_path": "multi_source_km.cohorts",
            "epoch_eci_reference_path": "methodology_audit.epoch_eci_subset_km",
            "toggle_modes": ["epoch_full", "multi_source"],
        },
    }


def _build_dynamic_scope_note(
    epoch: Mapping[str, Any],
    multi_source_km: Mapping[str, Any],
    source_health: Mapping[str, Any],
) -> dict[str, str]:
    """Generate scope_note synchronized with actual snapshot sample sizes & KM results."""
    ep_cohorts = {
        str(c.get("era") or ""): (c.get("km_rel_to_70") or {})
        for c in (epoch.get("cohorts") or [])
        if isinstance(c, Mapping) and isinstance(c.get("km_rel_to_70"), Mapping)
    }
    ep_n_19 = int(ep_cohorts.get("2019-2022", {}).get("n") or 0)
    ep_n_23 = int(ep_cohorts.get("2023-2024", {}).get("n") or 0)
    ep_n_25 = int(ep_cohorts.get("2025-2026", {}).get("n") or 0)
    ep_tot = ep_n_19 + ep_n_23 + ep_n_25

    ms_tot = int(multi_source_km.get("total_n") or 0)
    if ep_tot <= 0:
        return dict(SCOPE_NOTE)

    ms_cohorts = {
        str(c.get("era") or ""): (c.get("km_rel_to_70") or {})
        for c in (multi_source_km.get("cohorts") or [])
        if isinstance(c, Mapping) and isinstance(c.get("km_rel_to_70"), Mapping)
    }
    ms_n_19 = int(ms_cohorts.get("2019-2022", {}).get("n") or 0)
    ms_n_23 = int(ms_cohorts.get("2023-2024", {}).get("n") or 0)
    ms_n_25 = int(ms_cohorts.get("2025-2026", {}).get("n") or 0)

    ms_hm = multi_source_km.get("headline_metrics") or {}
    ms_lat_med = ms_hm.get("latest_km_rel_to_70_months")
    ep_hm = epoch.get("headline_metrics") or {}
    ep_lat_med = ep_hm.get("latest_km_rel_to_70_months")

    leaf_bench = int(source_health.get("benchmark_leaf_sources_total") or 14)
    collectors_bench = int(source_health.get("benchmark_collectors_total") or 12)
    demand_cnt = int(source_health.get("demand_sources_total") or 2)
    leaf_total = int(source_health.get("leaf_sources_total") or (leaf_bench + demand_cnt))

    ms_clause_zh = ""
    ms_clause_en = ""
    if ms_tot > ep_tot and ms_lat_med is not None:
        ms_clause_zh = (
            f"；快照并同步产出多源去重全集 KM（multi_source_km，共 n={ms_tot}，2019–2022 为 n={ms_n_19}、"
            f"2023–2024 为 n={ms_n_23}、2025–2026 为 n={ms_n_25}，2025–2026 中位寿命 {ms_lat_med:.1f} 个月，"
            f"融合 Every Eval Ever 清洗日期后的中文、多语言与医疗/法律/金融垂直基准及第一方活源，并按活源更新删失日期）"
        )
        ms_clause_en = (
            f"; a companion multi-source deduplicated KM pool (multi_source_km, n={ms_tot}: 2019–2022 n={ms_n_19}, "
            f"2023–2024 n={ms_n_23}, 2025–2026 n={ms_n_25}, 2025–2026 median {ms_lat_med:.1f} mo) merges cleaned "
            f"Every Eval Ever verticals and first-party live feeds with updated censoring dates"
        )
    elif ms_tot > 0:
        ms_clause_zh = f"；快照同步提供多源 KM 结构（multi_source_km，n={ms_tot}）"
        ms_clause_en = f"; a companion multi-source KM block (multi_source_km, n={ms_tot}) is included alongside"

    ep_med_zh = f"，2025–2026 单源中位 {ep_lat_med:.1f} 个月" if ep_lat_med is not None else ""
    ep_med_en = f", 2025–2026 single-source median {ep_lat_med:.1f} mo" if ep_lat_med is not None else ""

    sh_sources = source_health.get("sources") if isinstance(source_health.get("sources"), Mapping) else {}
    has_p2_in_health = any(
        k in sh_sources for k in ("opencompass_vlm", "medhelm", "metr_time_horizons")
    )
    p2_list_zh = (
        "、OpenCompass / VLMEvalKit、Stanford MedHELM 与 METR Time Horizons（非百分比任务时长独立副面板）"
        if has_p2_in_health
        else ""
    )
    p2_list_en = (
        ", OpenCompass / VLMEvalKit, Stanford MedHELM, and METR Time Horizons (isolated non-percentage duration panel)"
        if has_p2_in_health
        else ""
    )
    p2_cov_zh = (
        "、MMBench-CN / CCBench / OCRBench v2 (ZH) 与 Stanford MedHELM（MedCalc-Bench、EHRSQL、MEDEC）等中文多模态与临床医疗基准"
        if has_p2_in_health
        else "等中文及垂直基准"
    )
    p2_cov_en = (
        ", MMBench-CN / CCBench / OCRBench v2 (ZH), and Stanford MedHELM clinical tasks (MedCalc-Bench, EHRSQL, MEDEC) "
        if has_p2_in_health
        else " "
    )

    zh = (
        f"基于 {leaf_bench} 个独立公开基准源（{collectors_bench} 个采集器，含 Epoch AI、Every Eval Ever、SWE-bench、SWE-rebench V2、"
        f"AndroidWorld、MCPMark Verified、ARC Prize、LiveBench 2.0、Sierra τ-bench / τ-Voice v2、LMArena Agent、Terminal-Bench、"
        f"OSWorld-V2、KernelBench、CyberGym / CyberBinGym{p2_list_zh}）及 {demand_cnt} 类匿名聚合需求侧源（行业公开招聘板与专家任务市场，共 {leaf_total} 个独立源）持续追踪；"
        "各上游源均逐源保留并标注其原始许可（尚未公开声明数据条款者如实标注为待核实，不对汇总层整体套用单一许可）。"
        "全口径采用统一 70% 饱和线：主口径为「发布 → 跨过 70%」Kaplan-Meier 右删失生存中位寿命（Greenwood 95% CI，排除发布前已过 70% 的追溯评测并过滤 superseded_by 与同家族重复），"
        "辅口径为「50%→70%」起飞爬坡速度（KM 校正并纳入 0 天突破）；上游报告标准误者按 stderr ≤ 5% 且跨线幅度 ≥ 1.5σ 校验，未报告标准误者默认保留并在方法论审计中如实列明。"
        "公开基准饱和速度反映公开评测集的区分度衰减，不等同于真实专有任务的复杂度，且单次 pass¹ 过 70% 不等同于连续 pass⁴ 生产可用。"
        f"样本边界与稳健性说明：默认 KM 生存曲线基于 Epoch AI 全集（含恢复的 non-ECI 基准与 CMU TheAgentCompany，已去重，三代共 n={ep_tot}，"
        f"2019–2022 为 n={ep_n_19}、2023–2024 为 n={ep_n_23}、2025–2026 为 n={ep_n_25}{ep_med_zh}；"
        f"Log-Rank p 值对应首尾队列比较，相邻年代差异单独披露）{ms_clause_zh}。"
        f"4PL IRT 能力斜率象限仅覆盖 Epoch ECI 拟合子集；虽已补入 BrowseComp-ZH、Global-MMLU-Lite、HealthBench Hard、Legal Research Bench、Finance Agent v2{p2_cov_zh}，"
        "全站整体与需求侧信号仍以英文公开评测与海外市场为主，且 2025–2026 队列中 2026 年发布基准观察期仅 0–12 个月（短窗口易放大早期快饱和事件权重，已拆分 2025 vs 2026 窗口披露）。"
        "敏感性检验表明：「2023 年后公开基准寿命较 2019–2022 显著缩短」的大方向稳健，但多源并入高难与垂直基准后 2025–2026 综合中位寿命长于单源点估计，"
        "且 2023–2024 至 2025–2026 段的二次加速幅度对样本构成敏感，请结合下方单基准分赛道数据综合解读。"
    )
    en = (
        f"Continuously compiled from {leaf_bench} independent public benchmark feeds ({collectors_bench} collectors covering Epoch AI, "
        "Every Eval Ever, SWE-bench, SWE-rebench V2, AndroidWorld, MCPMark Verified, ARC Prize, LiveBench 2.0, "
        f"Sierra τ-bench / τ-Voice v2, LMArena Agent, Terminal-Bench, OSWorld-V2, KernelBench, CyberGym / CyberBinGym{p2_list_en}) "
        f"plus {demand_cnt} anonymized demand feeds (public hiring boards and a specialist task marketplace; {leaf_total} independent sources total). "
        "Each upstream feed retains its own original license record (unverified leaderboard data terms are explicitly marked rather than assumed, "
        "with no blanket license applied to the combined bundle). Panels use a unified 70% saturation threshold: the primary metric reports "
        "Kaplan-Meier right-censored effective shelf-life (release → 70%, Greenwood 95% CI, excluding retrospective benchmarks saturated before "
        "release and deduplicating superseded_by and same-family siblings), paired with a secondary 50%→70% takeoff pace (KM-adjusted, including "
        "0-day breakthroughs). Upstream-reported standard errors are filtered at stderr ≤ 5% and ≥ 1.5σ step size; benchmarks omitting upstream "
        "stderr are retained and disclosed in the methodology audit. Public benchmark compression reflects test-set headroom rather than real-world "
        "task difficulty, and single-trial pass¹ ≥ 70% does not imply pass⁴ operational reliability. "
        f"Sample Boundary & Robustness Disclosure: The default KM survival series uses the cleaned Epoch AI full pool (including recovered non-ECI "
        f"benchmarks and CMU TheAgentCompany; n={ep_tot} across 2019–2022 n={ep_n_19}, 2023–2024 n={ep_n_23}, 2025–2026 n={ep_n_25}{ep_med_en}; "
        f"headline log-rank p-values compare 2019–2022 vs. 2025–2026 with adjacent-cohort tests disclosed separately){ms_clause_en}. "
        "The 4PL IRT capability-slope quadrant covers only Epoch's ECI-fitted subset. Although Chinese-native (BrowseComp-ZH), multilingual "
        "(Global-MMLU-Lite), and clinical/legal/finance benchmarks (HealthBench Hard, Legal Research Bench, Finance Agent v2)"
        f"{p2_cov_en}have been added, "
        "overall benchmark and demand coverage remains skewed toward English benchmarks and international hiring/task boards, and 2026 releases "
        "within the 2025–2026 cohort have only 0–12 months of follow-up (disclosed via an explicit 2025 vs. 2026 window split). Sensitivity checks "
        "confirm that post-2023 shelf-life compression versus 2019–2022 is directionally robust, whereas expanding to unsaturated hard and vertical "
        "benchmarks extends the 2025–2026 median beyond the single-source point estimate and attenuates apparent 2023–2024 → 2025–2026 acceleration. "
        "Interpret the headline survival metric alongside the per-track panels below."
    )
    return {"zh": zh, "en": en}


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
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    osworld_v2_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
    generational_anchors_data: Optional[Mapping[str, Any]] = None,
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
    metr_horizons_data: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
    previous_snapshot: Optional[Mapping[str, Any]] = None,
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
    p3_sources_present = any(
        x is not None
        for x in (terminal_bench_data, osworld_v2_data, kernelbench_data, cybergym_data, generational_anchors_data)
    )
    if p3_sources_present:
        source_urls.update(
            {
                "terminal_bench": "https://www.tbench.ai/",
                "osworld_v2": "https://osworld-v2.xlang.ai/",
                "kernelbench": "https://kernelbench.com/",
                "cybergym": "https://www.cybergym.io/",
                "swe_rebench_v2": "https://swe-rebench.com/",
                "androidworld": "https://github.com/google-research/android_world",
                "mcpmark_verified": "https://mcpmark.ai/leaderboard/verified",
            }
        )
    p2_sources_present = any(
        x is not None for x in (opencompass_vlm_data, medhelm_data, metr_horizons_data)
    )
    if p2_sources_present:
        if opencompass_vlm_data is not None:
            source_urls["opencompass_vlm"] = "https://rank.opencompass.org.cn/leaderboard-multimodal"
        if medhelm_data is not None:
            source_urls["medhelm"] = "https://crfm.stanford.edu/helm/medhelm/latest/"
        if metr_horizons_data is not None:
            source_urls["metr_time_horizons"] = "https://metr.org/time-horizons/"

    latest_eval_candidates = [
        d
        for d in (
            epoch.get("latest_eval_date"),
            (eee_data or {}).get("latest_eval_date"),
            (arc_prize_data or {}).get("latest_eval_date"),
            (livebench_data or {}).get("latest_eval_date"),
            (tau_bench_data or {}).get("latest_eval_date"),
            (lmarena_data or {}).get("latest_eval_date"),
            (terminal_bench_data or {}).get("latest_eval_date"),
            (osworld_v2_data or {}).get("latest_eval_date"),
            (kernelbench_data or {}).get("latest_eval_date"),
            (cybergym_data or {}).get("latest_eval_date"),
            (generational_anchors_data or {}).get("latest_eval_date"),
            (opencompass_vlm_data or {}).get("latest_eval_date"),
            (medhelm_data or {}).get("latest_eval_date"),
            (metr_horizons_data or {}).get("latest_eval_date"),
        )
        if d
    ]
    latest_eval_date = max(latest_eval_candidates) if latest_eval_candidates else as_of

    if p3_sources_present:
        src_attr = (
            "Epoch AI (CC BY 4.0), SWE-bench, SWE-rebench V2 (CC BY 4.0 / MIT), AndroidWorld (Apache 2.0), "
            "MCPMark Verified (Apache 2.0), Every Eval Ever (CC BY 4.0), ARC Prize, LiveBench 2.0 (CC BY 4.0), "
            "Sierra τ-bench / τ-Voice v2 (MIT), LMArena Agent (CC BY 4.0), Terminal-Bench (Apache 2.0), "
            "OSWorld-V2 (Apache 2.0), KernelBench (MIT) & CyberGym (Apache 2.0)"
        )
    elif p1_sources_present:
        src_attr = (
            "Epoch AI (CC BY 4.0), SWE-bench, Every Eval Ever (CC BY 4.0), ARC Prize, "
            "LiveBench 2.0 (CC BY 4.0), Sierra τ-bench (MIT) & LMArena Agent (CC BY 4.0)"
        )
    else:
        src_attr = "Epoch AI (CC BY 4.0) & SWE-bench Public Leaderboard"
    if p2_sources_present:
        p2_attr_parts: list[str] = []
        if opencompass_vlm_data is not None:
            p2_attr_parts.append("OpenCompass / VLMEvalKit (Apache 2.0 framework)")
        if medhelm_data is not None:
            p2_attr_parts.append("Stanford MedHELM (Apache 2.0)")
        if metr_horizons_data is not None:
            p2_attr_parts.append("METR Time Horizons (CC BY 4.0)")
        if p2_attr_parts:
            src_attr = f"{src_attr}, {', '.join(p2_attr_parts)}"

    # Enrich cohorts with interquartile range (IQR) when values_50_to_70 are present
    enriched_cohorts: list[dict[str, Any]] = []
    for raw_c in epoch.get("cohorts") or []:
        c = dict(raw_c) if isinstance(raw_c, Mapping) else {}
        vals = [float(v) for v in (c.get("values_50_to_70") or []) if isinstance(v, (int, float))]
        if len(vals) >= 4 and c.get("q1_months_50_to_70") is None:
            qs = statistics.quantiles(sorted(vals), n=4, method="inclusive")
            c["q1_months_50_to_70"] = round(qs[0], 1)
            c["q3_months_50_to_70"] = round(qs[2], 1)
        enriched_cohorts.append(c)

    epoch_ts = _extract_source_timestamps(epoch)
    benchmark_block = {
        "status": epoch.get("status", "unavailable"),
        "is_stale_fallback": bool(epoch.get("is_stale_fallback", False)),
        "degrade_reason": str(epoch.get("degrade_reason") or ""),
        **epoch_ts,
        "source_attribution": src_attr,
        "license": epoch.get("license") or "CC BY 4.0",
        "source_urls": source_urls,
        "latest_eval_date": latest_eval_date,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "total_parsed_curves": int(epoch.get("total_parsed_curves") or 0),
        "percentage_curves": int(epoch.get("percentage_curves") or 0),
        "cohort_eligible_benchmarks": int(epoch.get("cohort_eligible_benchmarks") or 0),
        "cohort_definition": str(epoch.get("cohort_definition") or "strict_release_year"),
        "noise_filter_rule": dict(epoch.get("noise_filter_rule") or {}),
        "noise_filtered_crossings": list(epoch.get("noise_filtered_crossings") or []),
        "methodology_audit": dict(epoch.get("methodology_audit") or {}),
        "frontier_eci_latest": epoch.get("frontier_eci_latest"),
        "pre_2019_excluded": list(epoch.get("pre_2019_excluded") or []),
        "cohorts": enriched_cohorts,
        "headline_metrics": dict(epoch.get("headline_metrics") or {}),
        "representative_curves": rep_curves,
        "frontier_extra_benchmarks": list(epoch.get("frontier_extra_benchmarks") or []),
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
    p3_benchmarks = _build_p3_benchmarks_block(
        terminal_bench_data=terminal_bench_data,
        osworld_v2_data=osworld_v2_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        generational_anchors_data=generational_anchors_data,
    )
    p2_benchmarks = _build_p2_benchmarks_block(
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
        metr_horizons_data=metr_horizons_data,
    )
    time_horizon_panel = _build_time_horizon_panel(metr_horizons_data)
    generational_compression = _build_generational_compression(arc_prize_data, tau_bench_data)
    generational_swimlanes = _build_generational_swimlanes(
        epoch_data=epoch,
        swebench_data=swebench,
        eee_data=eee_data,
        tau_bench_data=tau_bench_data,
        terminal_bench_data=terminal_bench_data,
        osworld_v2_data=osworld_v2_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        generational_anchors_data=generational_anchors_data,
    )
    environment_rotation = _build_environment_rotation(
        epoch_data=epoch,
        swebench_data=swebench,
        eee_data=eee_data,
        osworld_v2_data=osworld_v2_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
    )
    slope_sota_quadrant = _build_slope_sota_quadrant(
        epoch,
        osworld_v2_data=osworld_v2_data,
        terminal_bench_data=terminal_bench_data,
        eee_data=eee_data,
    )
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
        terminal_bench_data=terminal_bench_data,
        osworld_v2_data=osworld_v2_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        generational_anchors_data=generational_anchors_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )
    demand_highlights = _build_demand_highlights(ats, marketplace)

    source_health = _build_source_health_block(
        snapshot_date=as_of,
        benchmark_sources={
            "epoch_ai": epoch_data,
            "swebench": swebench_data,
            "every_eval_ever": eee_data,
            "arc_prize": arc_prize_data,
            "livebench_v2": livebench_data,
            "tau_bench": tau_bench_data,
            "lmarena": lmarena_data,
            "terminal_bench": terminal_bench_data,
            "osworld_v2": osworld_v2_data,
            "kernelbench": kernelbench_data,
            "cybergym": cybergym_data,
            "generational_anchors": generational_anchors_data,
            "opencompass_vlm": opencompass_vlm_data,
            "medhelm": medhelm_data,
            "metr_time_horizons": metr_horizons_data,
        },
        demand_sources={
            "ats": ats_data,
            "expert_marketplace": marketplace_data,
        },
    )

    multi_source_km = _build_multi_source_km(
        epoch_data=epoch,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        tau_bench_data=tau_bench_data,
        osworld_v2_data=osworld_v2_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )
    dynamic_scope_note = _build_dynamic_scope_note(epoch, multi_source_km, source_health)

    prediction_radar = build_prediction_radar(
        saturation_quadrants=saturation_quadrants,
        reference_date=latest_eval_date or as_of,
        epoch_data=epoch,
        swebench_data=swebench,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        tau_bench_data=tau_bench_data,
        terminal_bench_data=terminal_bench_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )
    recent_changes = build_recent_changes(
        saturation_quadrants=saturation_quadrants,
        snapshot_date=as_of,
        latest_eval_date=latest_eval_date or as_of,
        previous_snapshot=previous_snapshot,
        epoch_data=epoch,
        swebench_data=swebench,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        tau_bench_data=tau_bench_data,
        terminal_bench_data=terminal_bench_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )

    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_date": as_of,
        "scope_note": dynamic_scope_note,
        "source_health": source_health,
        "methodology_audit": dict(epoch.get("methodology_audit") or {}),
        "benchmark_saturation": benchmark_block,
        "multi_source_km": multi_source_km,
        "p1_benchmarks": p1_benchmarks,
        "p2_benchmarks": p2_benchmarks,
        "p3_benchmarks": p3_benchmarks,
        "time_horizon_panel": time_horizon_panel,
        "slope_sota_quadrant": slope_sota_quadrant,
        "prediction_radar": prediction_radar,
        "recent_changes": recent_changes,
        "generational_swimlanes": generational_swimlanes,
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

    # Hard Constraint: guarantee external snapshot contains zero forbidden company/platform/NC/internal planning terms
    assert_payload_external_clean(snapshot, context="halflife_snapshot.json")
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
        "严禁将公开评测饱和时长过度推断为专有任务复杂度，亦严禁使用内部排期话术或引用受限非商用源。",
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
        ms_km = snapshot.get("multi_source_km") or {}
        ms_hm = ms_km.get("headline_metrics") or {}
        if int(ms_km.get("total_n") or 0) > 0 and ms_hm.get("latest_km_rel_to_70_months") is not None:
            ms_lr = (ms_hm.get("log_rank_rel_to_70") or {}).get("p_two_sided")
            ms_p_str = f"，首尾 Log-Rank p={ms_lr}" if ms_lr is not None else ""
            lines.append(
                f"- **多源去重 KM 稳健性对照（n={ms_km['total_n']}）**：发布→70% 中位寿命由 "
                f"{ms_hm.get('baseline_km_rel_to_70_months')} 个月变至 "
                f"{ms_hm.get('latest_km_rel_to_70_months')} 个月"
                f"（压缩 {ms_hm.get('km_rel_to_70_compression_pct')}%{ms_p_str}）"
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
        lines.append("### 6.6 前沿基准饱和分区（<40% 低饱和前沿 / 40%–60% 中段爬坡带 / 60%–70% 临饱和预警 / ≥70% 已饱和区间）")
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
                f"- **τ²-bench 一致性衰减（防误判）**：Retail 域单次 pass^1 {retail_decay['best_pass_1']}% "
                f"→ 连续 pass^4 跌至 **{retail_decay['best_pass_4']}%**（-{retail_decay['best_drop_pp']}pp），单次过 70% 不等于生产可部署"
            )
        low_list = quads.get("low_saturation") or []
        if low_list:
            low_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in low_list[:6])
            lines.append(f"- **低饱和前沿（<40%）**：{low_str}")
        climb_list = quads.get("climbing") or []
        if climb_list:
            climb_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in climb_list[:6])
            lines.append(f"- **中段爬坡带（40%–60%）**：{climb_str}")
        warn_list = quads.get("warning") or []
        if warn_list:
            warn_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in warn_list[:6])
            lines.append(f"- **临饱和预警（60%–70%）**：{warn_str}")
        rolling_list = quads.get("rolling_live") or []
        if rolling_list:
            roll_str = "、".join(f"{x['name']} {x['peak_sota']}%" for x in rolling_list)
            lines.append(f"- **滚动活基准（月度换题，独立于静态饱和区间）**：{roll_str}")
        stale_list = quads.get("stale_pending_retest") or []
        if stale_list:
            stale_str = "、".join(
                f"{x['name']} {x['peak_sota']}%（{x.get('status_tag_zh', '缺 2026 H2 旗舰·待复测')}）"
                for x in stale_list
            )
            lines.append(f"- **待复测 / Legacy 归档基准**：{stale_str}")
        swim_lanes = (snapshot.get("generational_swimlanes") or {}).get("lanes") or []
        if swim_lanes:
            lines.append("- **核心赛道代际接棒谱系（旧代 ≥70% 退役 → 新代活源）**：")
            for ln in swim_lanes:
                leg_s = " / ".join(f"{x['name']} {x['sota_display']}" for x in (ln.get("legacy") or []))
                nxt_list = ln.get("next_gen") or []
                nxt_s = (
                    " / ".join(
                        f"{x.get('name_zh') or x['name']} {x['sota_display']}" for x in nxt_list
                    )
                    if nxt_list
                    else (ln.get("empty_next_zh") or "暂无未饱和接棒")
                )
                lines.append(f"  - **{ln.get('track_zh')}**：{leg_s} → {nxt_s}")
        arena_tracks = (quads.get("arena_corroboration") or {}).get("tracks") or []
        if arena_tracks:
            arena_parts = []
            for at in arena_tracks:
                d3 = f"（近3月 {at['delta_3m']:+.1f}pp）" if at.get("delta_3m") is not None else ""
                arena_parts.append(f"{at['name']} {at['latest_top_score']}%{d3}")
            lines.append("- **LMArena Agent 斜率参考（已去除 WebDev Elo 干扰）**：" + "；".join(arena_parts))
        th_panel = snapshot.get("time_horizon_panel") or {}
        if isinstance(th_panel, Mapping) and th_panel.get("status") in ("ok", "degraded_fallback"):
            p50 = th_panel.get("peak_p50_horizon") or {}
            p80 = th_panel.get("peak_p80_horizon") or {}
            dbl = th_panel.get("doubling_time") or {}
            if p50.get("hours") is not None:
                p80_str = f" / 80% 视界 {p80['hours']} 小时" if p80.get("hours") is not None else ""
                dbl_str = (
                    f"，2023 年以来倍增周期约 {dbl['from_2023_days']} 天（{dbl.get('from_2023_months')} 个月）"
                    if dbl.get("from_2023_days") is not None
                    else ""
                )
                lines.append(
                    f"- **METR 时间视界独立副面板（CC BY 4.0 · 非百分比量纲）**："
                    f"前沿模型 50% 自主任务视界达 **{p50['hours']} 小时**（{p50.get('minutes')} 分钟）{p80_str}{dbl_str}"
                )
        lines.append("")

    section_text = "\n".join(lines).strip() + "\n"
    assert_payload_sanitized(section_text, context="halflife insights_prompt section")
    return section_text
