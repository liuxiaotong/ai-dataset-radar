"""Epoch AI public benchmark_data.zip scraper and saturation half-life analyzer.

Fetches https://epoch.ai/data/benchmark_data.zip (CC-BY 4.0) and computes:
  1. Strict release-year cohort medians for 50% -> 70% SOTA saturation duration
     (explicitly excluding pre-2019 benchmarks from the 2019-2022 cohort so labels
     and statistics are 100% consistent).
  2. Anonymized representative SOTA frontier curves ([date, score_pct] only —
     no model names or company/organization names in external outputs; full curve
     points preserved without truncation).
  3. Per-track saturation status, newly saturated benchmarks (>=70%), and
     fast-climbing unsaturated frontier benchmarks (<70%).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import statistics
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import aiohttp

from halflife_sanitizer import find_forbidden_company_mentions
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("epoch_benchmarks")

DEFAULT_EPOCH_ZIP_URL = "https://epoch.ai/data/benchmark_data.zip"
EPOCH_ZIP_TIMEOUT = aiohttp.ClientTimeout(total=90, connect=10, sock_read=60)
EPOCH_ATTRIBUTION = "Epoch AI (CC-BY 4.0)"
EPOCH_LICENSE = "CC BY 4.0"
SATURATION_THRESHOLD_PCT = 70.0
MAX_CROSSING_STDERR_PCT = 5.0
MIN_CROSSING_SIGMA = 1.5
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Explicit allowlist for CSVs intentionally using a non-metadata score column.
# WeirdML v3 keeps efficiency-weighted `Score` as primary while dynamically exposing
# `Max performance` (full-budget ceiling) via COMPANION_SCORE_COLUMNS.
EXPLICIT_SCORE_COLUMN_OVERRIDES: dict[str, str] = {
    "weirdml_v3_external.csv": "Score",
}
COMPANION_SCORE_COLUMNS: dict[str, str] = {
    "weirdml_v3_external.csv": "Max performance",
}

# Canonical release-year cohort buckets (strict: <2019 never mixed into 2019-2022;
# 2023 & 2024 merged into 2023-2024 to eliminate n=1 single-benchmark cohort noise).
COHORT_SPECS: tuple[tuple[str, str, str, int, int], ...] = (
    ("2019-2022", "2019–2022", "2019–2022", 2019, 2022),
    ("2023-2024", "2023–2024", "2023–2024", 2023, 2024),
    ("2025-2026", "2025–2026", "2025–2026", 2025, 2026),
)

# Commercial data-vendor-owned, non-commercial, academic-restricted, or archived/dead CSVs
# inside Epoch ZIP that must NEVER enter external observatory outputs.
# Note: CMU/MSR TheAgentCompany (`the_agent_company_external.csv`, CC BY 4.0) was previously
# mis-blacklisted and is now allowed; `video_mme_external.csv` stays excluded due to
# academic-only original video dataset terms.
EXCLUDED_VENDOR_BENCHMARK_FILES: frozenset[str] = frozenset(
    {
        "gdp_pdf_external.csv",
        "apex_agents_external.csv",
        "deepswe_external.csv",
        "swe_bench_pro_external.csv",
        "swe_bench_pro.csv",
        "bfcl_external.csv",
        "bfcl_v4_external.csv",
        "workarena_external.csv",
        "multi_swe_bench_external.csv",
        "crmarena_external.csv",
        "audiobench_external.csv",
        "maniskill_external.csv",
        "video_mme_external.csv",
    }
)

# Same-family sibling variants deduplicated from Kaplan-Meier cohorts when the primary
# base family member is already present in the same Epoch ZIP (they remain visible in
# edi_benchmarks / saturation panels).
_KM_FAMILY_DEDUP_PAIRS: dict[str, str] = {
    "cl_bench_life_external.csv": "cl_bench_external.csv",
    "weirdml_v3_external.csv": "weirdml_external.csv",
    "critpt_v2_external.csv": "critpt_external.csv",
}

_EPOCH_KM_DOMAIN_BY_FILE: dict[str, str] = {
    # General NLP / Knowledge / Context / Writing
    "adversarial_nli_external.csv": "NLP_Knowledge",
    "bbh_external.csv": "NLP_Knowledge",
    "mmlu_external.csv": "NLP_Knowledge",
    "wino_grande_external.csv": "NLP_Knowledge",
    "hella_swag_external.csv": "NLP_Knowledge",
    "piqa_external.csv": "NLP_Knowledge",
    "simplebench_external.csv": "NLP_Knowledge",
    "simpleqa_verified.csv": "NLP_Knowledge",
    "cl_bench_external.csv": "NLP_Knowledge",
    "cl_bench_life_external.csv": "NLP_Knowledge",
    "lmca_external.csv": "NLP_Knowledge",
    "fictionlivebench_external.csv": "NLP_Knowledge",
    "dtbench_external.csv": "NLP_Knowledge",
    "bool_q_external.csv": "NLP_Knowledge",
    "science_qa_external.csv": "NLP_Knowledge",
    "lech_mazur_writing_external.csv": "NLP_Knowledge",
    "forecastbench_external.csv": "NLP_Knowledge",
    # Math & Science Reasoning
    "gsm8k_external.csv": "Math_Science",
    "math_level_5.csv": "Math_Science",
    "gpqa_diamond.csv": "Math_Science",
    "otis_mock_aime_2024_2025.csv": "Math_Science",
    "frontiermath.csv": "Math_Science",
    "frontiermath_tier_4.csv": "Math_Science",
    "frontiermath_tiers_1_3_v2.csv": "Math_Science",
    "frontiermath_tier_4_v2.csv": "Math_Science",
    "frontiermath_erdos.csv": "Math_Science",
    "proofbench_external.csv": "Math_Science",
    "critpt_external.csv": "Math_Science",
    "critpt_v2_external.csv": "Math_Science",
    "hle_external.csv": "Math_Science",
    "surface_evolver_bench_external.csv": "Math_Science",
    # Coding / SWE / Terminal / ML Eng
    "aider_polyglot_external.csv": "Coding_SWE",
    "terminalbench_external.csv": "Coding_SWE",
    "weirdml_external.csv": "Coding_SWE",
    "weirdml_v3_external.csv": "Coding_SWE",
    "gso_external.csv": "Coding_SWE",
    "posttrainbench_external.csv": "Coding_SWE",
    "frontiercode_external.csv": "Coding_SWE",
    "frontierswe_external.csv": "Coding_SWE",
    "mirrorcode.csv": "Coding_SWE",
    "swe_bench_verified.csv": "Coding_SWE",
    "scicode_external.csv": "Coding_SWE",
    "cursorbench_external.csv": "Coding_SWE",
    "algotune_external.csv": "Coding_SWE",
    "cad_eval_external.csv": "Coding_SWE",
    "blueprint_bench_2_external.csv": "Coding_SWE",
    # Agent / OS / Enterprise / Long-Horizon
    "os_world_external.csv": "Agent_OS_Enterprise",
    "osworld_2_external.csv": "Agent_OS_Enterprise",
    "balrog_external.csv": "Agent_OS_Enterprise",
    "rli_external.csv": "Agent_OS_Enterprise",
    "gdpval_external.csv": "Agent_OS_Enterprise",
    "metr_time_horizons_external.csv": "Agent_OS_Enterprise",
    "spireclimb.csv": "Agent_OS_Enterprise",
    "the_agent_company_external.csv": "Agent_OS_Enterprise",
    "deepresearchbench_external.csv": "Agent_OS_Enterprise",
    # Abstract / Spatial / Puzzles
    "arc_agi_external.csv": "Abstract_Spatial_MM",
    "arc_agi_2_external.csv": "Abstract_Spatial_MM",
    "vpct_external.csv": "Abstract_Spatial_MM",
    "chess_puzzles.csv": "Abstract_Spatial_MM",
    "mystery_game_puzzles.csv": "Abstract_Spatial_MM",
    "mazebench_external.csv": "Abstract_Spatial_MM",
    "furniture_assembly.csv": "Abstract_Spatial_MM",
    "geobench_external.csv": "Abstract_Spatial_MM",
    "ebr_bench.csv": "Abstract_Spatial_MM",
    "enigma_eval_external.csv": "Abstract_Spatial_MM",
    "mindcube_external.csv": "Abstract_Spatial_MM",
    "spatialviz_bench_external.csv": "Abstract_Spatial_MM",
    "gbaeval_external.csv": "Abstract_Spatial_MM",
    # Security
    "cybench_external.csv": "Security",
    "exploitbench_external.csv": "Security",
}


def _normalize_benchmark_slug(raw: str) -> str:
    """Normalize a benchmark name or CSV filename to an alphanumeric lookup key."""
    s = re.sub(r"(?:_external)?\.csv$", "", str(raw or "").strip().lower())
    return _NON_ALNUM_RE.sub("", s)


def _classify_epoch_km_domain(filename: str, benchmark_name: str = "") -> str:
    if filename in _EPOCH_KM_DOMAIN_BY_FILE:
        return _EPOCH_KM_DOMAIN_BY_FILE[filename]
    low = f"{filename} {benchmark_name}".lower()
    if any(k in low for k in ("cyber", "exploit", "sec")):
        return "Security"
    if any(k in low for k in ("swe", "code", "terminal", "cursor", "algo", "ml")):
        return "Coding_SWE"
    if any(k in low for k in ("math", "gpqa", "hle", "critpt", "proof", "aime", "science")):
        return "Math_Science"
    if any(k in low for k in ("osworld", "agent", "labor", "metr", "research", "spire")):
        return "Agent_OS_Enterprise"
    if any(k in low for k in ("arc", "maze", "spatial", "chess", "puzzle", "enigma", "vision")):
        return "Abstract_Spatial_MM"
    return "NLP_Knowledge"

# Representative benchmarks chosen for the saturation acceleration curve chart.
# Prefers Epoch-authored <40% FrontierMath Erdős over lagged July OSWorld 2.0 CSV
# (with osworld_2_external.csv retained as fallback only when frontiermath_erdos.csv is absent).
REPRESENTATIVE_CURVE_FILES: tuple[tuple[str, str, str], ...] = (
    ("gpqa_diamond.csv", "gpqa_diamond", "GPQA Diamond"),
    ("arc_agi_2_external.csv", "arc_agi_2", "ARC-AGI-2"),
    ("frontiermath_tier_4_v2.csv", "frontiermath_t4_v2", "FrontierMath T4 v2"),
    ("frontiermath_erdos.csv", "frontiermath_erdos", "FrontierMath Erdős"),
)
_LEGACY_FALLBACK_CURVE = ("osworld_2_external.csv", "osworld_2", "OSWorld 2.0")

# Curated key Epoch CSVs exposed explicitly (even when absent from benchmark_metadata.csv / edi_scores.csv)
# so FrontierMath Erdős (<40% true blue ocean) and Math/OS generational anchors always stay live.
FRONTIER_EXTRA_SPECS: tuple[tuple[str, str, str], ...] = (
    ("frontiermath_erdos.csv", "epoch_frontiermath_erdos", "FrontierMath Erdős"),
    ("frontiermath_tiers_1_3_v2.csv", "epoch_frontiermath_t1_3_v2", "FrontierMath T1–3 v2"),
    ("frontiermath_tier_4_v2.csv", "epoch_frontiermath_t4_v2", "FrontierMath T4 v2"),
    ("gpqa_diamond.csv", "epoch_gpqa_diamond", "GPQA Diamond"),
    ("os_world_external.csv", "epoch_osworld_v1", "OSWorld v1"),
)

# Anchor benchmarks per capability track (percentage-scale CSV filenames)
TRACK_ANCHORS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "coding_agent",
        "代码 Agent 与软件工程",
        "Coding Agent & SWE",
        ("swe_bench_verified.csv", "frontierswe_external.csv", "frontiercode_external.csv", "cursorbench_external.csv"),
    ),
    (
        "enterprise_knowledge_work",
        "企业知识工作与真实任务",
        "Enterprise Knowledge Work",
        ("rli_external.csv", "gdpval_external.csv"),
    ),
    (
        "web_gui_agent",
        "网页与 GUI / 电脑操作",
        "Web, GUI & Computer Use",
        ("osworld_2_external.csv", "os_world_external.csv", "terminalbench_external.csv"),
    ),
    (
        "context_learning_posttrain",
        "上下文学习与自主后训练",
        "In-Context Learning & Post-Training",
        ("posttrainbench_external.csv", "cl_bench_external.csv", "cl_bench_life_external.csv"),
    ),
    (
        "math_proof_reasoning",
        "前沿数学与形式化证明",
        "Frontier Math & Proof",
        ("frontiermath_tier_4_v2.csv", "frontiermath_tiers_1_3_v2.csv", "proofbench_external.csv", "frontiermath_erdos.csv"),
    ),
    (
        "scientific_reasoning_eval",
        "科学推理与前沿研究",
        "Scientific Reasoning & Research",
        ("gpqa_diamond.csv", "critpt_v2_external.csv", "hle_external.csv", "scicode_external.csv"),
    ),
    (
        "agent_safety_audit",
        "网络安全与攻防评测",
        "Cyber & Agent Security",
        ("cybench_external.csv", "simpleqa_verified.csv"),
    ),
    (
        "simulation_3d_spatial",
        "空间推理与抽象泛化",
        "Spatial & Abstract Generalization",
        ("arc_agi_2_external.csv", "mazebench_external.csv", "spatialviz_bench_external.csv", "weirdml_v3_external.csv", "spireclimb.csv"),
    ),
)

_SCORE_COL_CANDIDATES = (
    "mean_score",
    "Best score (across scorers)",
    "Binary accuracy",
    "Main score",
    "Pass@1 score",
    "Overall",
    "Average (%)",
    "Average progress",
    "score",
    "Score",
    "Accuracy",
    "accuracy",
    "Pass@1",
    "pass@1",
    "Resolved",
    "resolved",
    "Average",
    "average",
    "Elo",
    "elo",
)
_STDERR_COL_CANDIDATES = (
    "stderr",
    "Accuracy Standard Error",
    "Pass@1 Standard Error",
    "Mean Standard Error",
    "Average Standard error",
    "Raw score standard error",
    "Standard Error",
    "standard_error",
    "Overall std dev",
    "Average SD (%)",
)
_SCORE_COL_SUBSTRINGS = (
    "score",
    "acc",
    "pass",
    "rate",
    "pct",
    "percent",
    "solve",
    "resolve",
    "horizon",
    "rating",
    "win",
)
_DATE_COL_CANDIDATES = (
    "Release date",
    "release_date",
    "Date",
    "date",
    "Publication date",
)


def _round_clean(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _identify_columns(
    cols: list[str],
    preferred_score_col: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    score_col: Optional[str] = None
    if preferred_score_col:
        for c in cols:
            if c.lower() == preferred_score_col.strip().lower():
                score_col = c
                break
    if not score_col:
        for cand in _SCORE_COL_CANDIDATES:
            for c in cols:
                if c.lower() == cand.lower():
                    score_col = c
                    break
            if score_col:
                break
    if not score_col:
        for c in cols:
            if any(tok in c.lower() for tok in _SCORE_COL_SUBSTRINGS):
                score_col = c
                break

    date_col: Optional[str] = None
    for cand in _DATE_COL_CANDIDATES:
        for c in cols:
            if c.lower() == cand.lower():
                date_col = c
                break
        if date_col:
            break

    stderr_col: Optional[str] = None
    for cand in _STDERR_COL_CANDIDATES:
        for c in cols:
            if c.lower() == cand.lower():
                stderr_col = c
                break
        if stderr_col:
            break
    if not stderr_col:
        for c in cols:
            cl = c.lower()
            if "stderr" in cl or "standard error" in cl:
                stderr_col = c
                break

    cost_col: Optional[str] = None
    for c in cols:
        cl = c.lower()
        if ("cost" in cl or "spend" in cl) and "note" not in cl:
            cost_col = c
            break

    return score_col, date_col, stderr_col, cost_col


def _classify_durability_band(edi_slope: Optional[float]) -> Optional[str]:
    if edi_slope is None:
        return None
    if edi_slope < 0.10:
        return "durable"
    if edi_slope <= 0.20:
        return "moderate"
    return "flash"


def _evaluate_crossing_reliability(
    *,
    score_50: Optional[float],
    se_50: Optional[float],
    score_70: Optional[float],
    se_70: Optional[float],
) -> tuple[bool, str]:
    """Verify 50%->70% crossing passes strict statistical quality gates.

    Gate 1: Reported standard error at either crossing point must be <= 5.0 pp.
    Gate 2: Score step across the crossing must be >= 1.5x combined standard error.
    External CSVs without a stderr column pass by default.
    """
    if score_50 is None or score_70 is None:
        return True, ""
    if (se_50 is not None and se_50 > MAX_CROSSING_STDERR_PCT + 1e-9) or (
        se_70 is not None and se_70 > MAX_CROSSING_STDERR_PCT + 1e-9
    ):
        return False, "stderr_exceeds_5pct"
    if se_50 is not None or se_70 is not None:
        combined_se = math.hypot(se_50 or 0.0, se_70 or 0.0)
        jump = score_70 - score_50
        if combined_se > 0.0 and jump < MIN_CROSSING_SIGMA * combined_se:
            return False, "jump_below_1_5_sigma"
    return True, ""


def compute_kaplan_meier(
    records: Sequence[tuple[float, bool]],
) -> dict[str, Any]:
    """Pure-stdlib Kaplan-Meier right-censored survival estimator with Greenwood 95% CI.

    Args:
        records: Sequence of ``(duration_months, is_event)`` pairs where ``duration_months >= 0``
            and ``is_event=True`` indicates crossing the 70% saturation threshold while
            ``is_event=False`` indicates right-censoring at the latest observed evaluation date.

    Returns:
        Dict with ``n``, ``events``, ``censored``, ``median_months``, ``ci_95`` (``[low, high]``),
        and ``tail_survival``.
    """
    clean = [(max(0.0, float(t)), bool(ev)) for t, ev in records]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "events": 0,
            "censored": 0,
            "median_months": None,
            "ci_95": [None, None],
            "tail_survival": None,
        }

    events_total = sum(1 for _, ev in clean if ev)
    censored_total = n - events_total
    unique_times = sorted({t for t, _ in clean})

    at_risk = n
    surv = 1.0
    greenwood_sum = 0.0
    # Each step: (time_months, S(t), lower_95_S(t), upper_95_S(t))
    curve: list[tuple[float, float, float, float]] = [(-1.0, 1.0, 1.0, 1.0)]

    for t in unique_times:
        d = sum(1 for rt, ev in clean if rt == t and ev)
        c = sum(1 for rt, ev in clean if rt == t and not ev)
        if d > 0:
            surv *= 1.0 - (d / at_risk)
            if at_risk > d:
                greenwood_sum += d / (at_risk * (at_risk - d))
                se = surv * math.sqrt(greenwood_sum)
            else:
                se = 0.0
            lo = max(0.0, surv - 1.96 * se)
            hi = min(1.0, surv + 1.96 * se)
            curve.append((t, surv, lo, hi))
        at_risk -= d + c

    def _median_crossing(col_idx: int) -> Optional[float]:
        for i in range(1, len(curve)):
            val = curve[i][col_idx]
            if val < 0.5 - 1e-12:
                return curve[i][0]
            if abs(val - 0.5) <= 1e-12:
                if i + 1 < len(curve):
                    return (curve[i][0] + curve[i + 1][0]) / 2.0
                return curve[i][0]
        return None

    med = _median_crossing(1)
    ci_low = _median_crossing(2)
    ci_high = _median_crossing(3)
    tail_surv = curve[-1][1] if len(curve) > 1 else 1.0

    return {
        "n": n,
        "events": events_total,
        "censored": censored_total,
        "median_months": round(med, 1) if med is not None else None,
        "ci_95": [
            round(ci_low, 1) if ci_low is not None else None,
            round(ci_high, 1) if ci_high is not None else None,
        ],
        "tail_survival": round(tail_surv, 3),
    }


def compute_log_rank_test(
    group_a: Sequence[tuple[float, bool]],
    group_b: Sequence[tuple[float, bool]],
) -> dict[str, Any]:
    """Two-sample Mantel-Cox log-rank test comparing saturation hazards of two cohorts.

    Negative ``z`` means ``group_b`` (newer cohort) saturates faster than ``group_a`` (baseline).
    """
    a = [(max(0.0, float(t)), bool(ev)) for t, ev in group_a]
    b = [(max(0.0, float(t)), bool(ev)) for t, ev in group_b]
    event_times = sorted({t for t, ev in (a + b) if ev})
    obs_a = 0.0
    exp_a = 0.0
    var = 0.0
    for t in event_times:
        n_a = sum(1 for rt, _ in a if rt >= t)
        n_b = sum(1 for rt, _ in b if rt >= t)
        d_a = sum(1 for rt, ev in a if rt == t and ev)
        d_b = sum(1 for rt, ev in b if rt == t and ev)
        n_tot = n_a + n_b
        d_tot = d_a + d_b
        if n_tot <= 1 or d_tot == 0:
            continue
        obs_a += d_a
        exp_a += d_tot * (n_a / n_tot)
        var += (n_a * n_b * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1))

    if var <= 0.0:
        return {
            "z": None,
            "chi2": None,
            "p_two_sided": None,
            "p_one_sided": None,
        }
    z = (obs_a - exp_a) / math.sqrt(var)
    p_two = math.erfc(abs(z) / math.sqrt(2.0))
    # One-sided test for H1: group_b saturates faster (obs_a < exp_a => z < 0)
    p_one = 0.5 * math.erfc(-z / math.sqrt(2.0))
    return {
        "z": round(z, 3),
        "chi2": round(z * z, 3),
        "p_two_sided": round(p_two, 4),
        "p_one_sided": round(p_one, 4),
    }


def _parse_single_benchmark_csv(
    filename: str,
    text: str,
    *,
    preferred_score_col: Optional[str] = None,
    companion_score_col: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return None
    cols = list(rows[0].keys())
    score_col, date_col, stderr_col, cost_col = _identify_columns(
        cols, preferred_score_col=preferred_score_col
    )
    if not score_col or not date_col:
        return None

    matched_companion_col: Optional[str] = None
    if companion_score_col:
        for c in cols:
            if c.lower() == companion_score_col.strip().lower():
                matched_companion_col = c
                break

    pts: list[tuple[date, float, Optional[float], Optional[float]]] = []
    all_costs: list[tuple[float, float]] = []
    companion_vals: list[float] = []
    for r in rows:
        d_raw = (r.get(date_col) or "").strip()[:10]
        s_raw = (r.get(score_col) or "").strip().replace("%", "")
        if not d_raw or not s_raw:
            continue
        try:
            d = date.fromisoformat(d_raw)
            s = float(s_raw)
        except ValueError:
            continue
        se_val: Optional[float] = None
        if stderr_col:
            se_raw = (r.get(stderr_col) or "").strip().replace("%", "")
            if se_raw:
                try:
                    se_f = float(se_raw)
                    if se_f >= 0.0:
                        se_val = se_f
                except ValueError:
                    pass
        c_val: Optional[float] = None
        if cost_col:
            c_raw = (r.get(cost_col) or "").strip().replace("$", "").replace(",", "")
            if c_raw:
                try:
                    cf = float(c_raw)
                    if cf > 0.0:
                        c_val = cf
                except ValueError:
                    pass
        if matched_companion_col:
            comp_raw = (r.get(matched_companion_col) or "").strip().replace("%", "")
            if comp_raw:
                try:
                    companion_vals.append(float(comp_raw))
                except ValueError:
                    pass
        pts.append((d, s, se_val, c_val))
        if c_val is not None:
            all_costs.append((s, c_val))

    if len(pts) < 5:
        return None
    pts.sort(key=lambda x: x[0])

    max_s = max(p[1] for p in pts)
    min_s = min(p[1] for p in pts)
    is_unit_pct = 0.0 <= min_s and max_s <= 1.05
    is_100_pct = 0.0 <= min_s and max_s <= 105.0 and max_s > 1.05
    if not (is_unit_pct or is_100_pct):
        scale = "non_pct"
    else:
        scale = "pct"
        if is_unit_pct:
            pts = [
                (
                    d,
                    s * 100.0,
                    (se * 100.0 if (se is not None and se <= 1.05) else se),
                    c_val,
                )
                for d, s, se, c_val in pts
            ]

    companion_peak_sota: Optional[float] = None
    if companion_vals:
        comp_max = max(companion_vals)
        comp_min = min(companion_vals)
        if 0.0 <= comp_min and comp_max <= 1.05:
            companion_peak_sota = round(comp_max * 100.0, 1)
        elif 0.0 <= comp_min and comp_max <= 105.0:
            companion_peak_sota = round(comp_max, 1)

    # Cumulative SOTA frontier (date, sota_score, stderr, cost) — zero model/company IDs
    frontier: list[tuple[date, float, Optional[float], Optional[float]]] = []
    best = -1e9
    for d, s, se, c_val in pts:
        if s > best:
            best = s
            frontier.append((d, best, se, c_val))

    first_d, first_s, _, _ = frontier[0]
    last_d, last_s, last_se, last_cost = frontier[-1]
    latest_eval_d = pts[-1][0]

    def _first_crossing_entry(
        threshold: float,
    ) -> Optional[tuple[date, float, Optional[float]]]:
        if scale != "pct":
            return None
        for d, s, se, _ in frontier:
            if s >= threshold:
                return d, s, se
        return None

    c30_entry = _first_crossing_entry(30.0)
    c50_entry = _first_crossing_entry(50.0)
    c70_entry = _first_crossing_entry(SATURATION_THRESHOLD_PCT)

    c30 = c30_entry[0] if c30_entry else None
    c50 = c50_entry[0] if c50_entry else None
    c70 = c70_entry[0] if c70_entry else None

    m_30_70 = round((c70 - c30).days / 30.44, 1) if (c30 and c70) else None
    m_50_70 = round((c70 - c50).days / 30.44, 1) if (c50 and c70) else None

    c50_score = round(c50_entry[1], 2) if c50_entry else None
    c50_se = round(c50_entry[2], 2) if (c50_entry and c50_entry[2] is not None) else None
    c70_score = round(c70_entry[1], 2) if c70_entry else None
    c70_se = round(c70_entry[2], 2) if (c70_entry and c70_entry[2] is not None) else None
    crossing_jump = (
        round(c70_score - c50_score, 2)
        if (c50_score is not None and c70_score is not None)
        else None
    )
    reliable, noise_reason = _evaluate_crossing_reliability(
        score_50=c50_score,
        se_50=c50_se,
        score_70=c70_score,
        se_70=c70_se,
    )

    def _gain_over_days(delta_days: int) -> Optional[float]:
        if scale != "pct":
            return None
        cutoff = date.fromordinal(latest_eval_d.toordinal() - delta_days)
        prev_sota = None
        for d, s, _, _ in frontier:
            if d <= cutoff:
                prev_sota = s
        if prev_sota is None:
            return None
        return round(last_s - prev_sota, 1)

    # Compact frontier points (deduplicate same-date updates keeping highest score)
    compact_by_date: dict[str, float] = {}
    for d, s, _, _ in frontier:
        ds = d.isoformat()
        compact_by_date[ds] = round(s, 1)
    frontier_points = [[k, v] for k, v in sorted(compact_by_date.items())]

    cost_summary: Optional[dict[str, Any]] = None
    if cost_col and all_costs:
        cost_vals = [c for _, c in all_costs]
        cl = cost_col.lower()
        unit = "per_task" if ("task" in cl or "test" in cl) else "per_eval_run"
        top_costed = max(all_costs, key=lambda x: x[0])[1]
        cost_summary = {
            "unit": unit,
            "col_name": cost_col,
            "sample_count": len(cost_vals),
            "min_usd": round(min(cost_vals), 2),
            "median_usd": round(statistics.median(cost_vals), 2),
            "max_usd": round(max(cost_vals), 2),
            "peak_sota_cost_usd": round(last_cost, 2) if last_cost is not None else round(top_costed, 2),
        }

    return {
        "file": filename,
        "name": filename.replace("_external.csv", "").replace(".csv", ""),
        "score_column": score_col,
        "companion_score_column": matched_companion_col,
        "companion_peak_sota": companion_peak_sota,
        "has_stderr_column": bool(stderr_col),
        "rows": len(pts),
        "scale": scale,
        "first_date": first_d.isoformat(),
        "latest_eval_date": latest_eval_d.isoformat(),
        "first_sota": round(first_s, 1),
        "peak_sota": round(last_s, 1),
        "peak_stderr": round(last_se, 2) if last_se is not None else None,
        "peak_date": last_d.isoformat(),
        "cross_30": c30.isoformat() if c30 else None,
        "cross_50": c50.isoformat() if c50 else None,
        "cross_70": c70.isoformat() if c70 else None,
        "cross_50_stderr": c50_se,
        "cross_70_stderr": c70_se,
        "crossing_jump_pp": crossing_jump,
        "crossing_50_to_70_reliable": reliable,
        "crossing_noise_reason": noise_reason,
        "months_30_to_70": m_30_70,
        "months_50_to_70": m_50_70,
        "gain_6m": _gain_over_days(182),
        "gain_12m": _gain_over_days(365),
        "cost_summary": cost_summary,
        "frontier_points": frontier_points,
    }


def _classify_benchmark_status(peak_sota: float, gain_6m: Optional[float]) -> str:
    if peak_sota >= SATURATION_THRESHOLD_PCT:
        return "saturated"
    if peak_sota >= 60.0:
        return "near_saturation"
    if peak_sota >= 40.0 or (gain_6m is not None and gain_6m >= 20.0):
        return "fast_climbing"
    return "unsaturated"


def _sanitize_benchmark_label(name: str) -> str:
    """Return a clean benchmark display label that never leaks forbidden company names."""
    cleaned = str(name or "").strip()
    if find_forbidden_company_mentions(cleaned, include_hosts=False):
        # Fallback to neutral slug if an upstream benchmark title ever embeds a vendor name
        return "Public Frontier Benchmark"
    return cleaned


def _parse_edi_scores(zf: zipfile.ZipFile) -> dict[str, dict[str, Any]]:
    """Parse Epoch AI 4PL IRT ``edi_scores.csv`` (difficulty index & capability slope)."""
    edi_member = None
    for cand in ("epoch_capabilities_index/edi_scores.csv", "edi_scores.csv"):
        if cand in zf.namelist():
            edi_member = cand
            break
    if not edi_member:
        return {}
    rows = list(
        csv.DictReader(io.StringIO(zf.read(edi_member).decode("utf-8", errors="replace")))
    )
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        bname = (r.get("benchmark_name") or r.get("benchmark") or "").strip()
        if not bname:
            continue
        try:
            edi_val = float(r["edi"]) if (r.get("edi") or "").strip() else None
            slope_val = (
                float(r["estimated_slope_scaled"])
                if (r.get("estimated_slope_scaled") or "").strip()
                else None
            )
        except ValueError:
            continue
        out[bname.lower()] = {
            "benchmark_name": _sanitize_benchmark_label(bname),
            "edi": round(edi_val, 2) if edi_val is not None else None,
            "edi_slope": round(slope_val, 4) if slope_val is not None else None,
            "durability_band": _classify_durability_band(slope_val),
        }
    return out


def _parse_frontier_eci_latest(zf: zipfile.ZipFile) -> Optional[dict[str, Any]]:
    """Extract strictly anonymized frontier max ECI scalar & date from ``eci_scores.csv``."""
    eci_member = None
    for cand in ("epoch_capabilities_index/eci_scores.csv", "eci_scores.csv"):
        if cand in zf.namelist():
            eci_member = cand
            break
    if not eci_member:
        return None
    rows = list(
        csv.DictReader(io.StringIO(zf.read(eci_member).decode("utf-8", errors="replace")))
    )
    scores: list[float] = []
    dates: list[str] = []
    for r in rows:
        raw_s = (r.get("ECI Score") or r.get("eci_score") or r.get("eci") or "").strip()
        raw_d = (r.get("Release date") or r.get("release_date") or "").strip()[:10]
        if raw_s:
            try:
                scores.append(float(raw_s))
            except ValueError:
                pass
        if len(raw_d) == 10:
            dates.append(raw_d)
    if not scores:
        return None
    return {
        "max_eci": round(max(scores), 2),
        "models_scored_count": len(scores),
        "latest_release_date": max(dates) if dates else None,
    }


def parse_epoch_benchmark_zip(
    zip_bytes: bytes,
    *,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse Epoch AI ``benchmark_data.zip`` bytes into a strictly anonymized summary dict."""
    as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        meta_rows: list[dict[str, str]] = []
        if "benchmark_metadata.csv" in zf.namelist():
            meta_rows = list(
                csv.DictReader(
                    io.StringIO(zf.read("benchmark_metadata.csv").decode("utf-8", errors="replace"))
                )
            )
        preferred_score_by_file: dict[str, str] = {}
        for mr in meta_rows:
            sf = (mr.get("source_file") or "").strip()
            sc = (mr.get("score_column") or "").strip()
            if sf and sc:
                preferred_score_by_file[sf] = sc

        edi_by_name = _parse_edi_scores(zf)
        frontier_eci_latest = _parse_frontier_eci_latest(zf)

        parsed_curves: list[dict[str, Any]] = []
        undeclared_column_mismatches: list[dict[str, str]] = []
        applied_overrides: dict[str, str] = {}
        for fn in sorted(zf.namelist()):
            if (
                not fn.endswith(".csv")
                or "/" in fn
                or fn in EXCLUDED_VENDOR_BENCHMARK_FILES
                or fn
                in (
                    "benchmark_metadata.csv",
                    "model_metadata.csv",
                    "edi_scores.csv",
                    "eci_scores.csv",
                )
            ):
                continue
            text = zf.read(fn).decode("utf-8", errors="replace")
            override_col = EXPLICIT_SCORE_COLUMN_OVERRIDES.get(fn)
            meta_col = preferred_score_by_file.get(fn)
            preferred_col = override_col or meta_col
            companion_col = COMPANION_SCORE_COLUMNS.get(fn)
            rec = _parse_single_benchmark_csv(
                fn,
                text,
                preferred_score_col=preferred_col,
                companion_score_col=companion_col,
            )
            if rec is not None:
                parsed_curves.append(rec)
                if override_col and rec["score_column"].lower() == override_col.lower():
                    applied_overrides[fn] = rec["score_column"]
                elif meta_col and not override_col:
                    # Record only if metadata column actually existed in header yet was not chosen
                    hdr = next(csv.reader(io.StringIO(text)), [])
                    hdr_low = {c.strip().lower() for c in hdr}
                    if meta_col.lower() in hdr_low and rec["score_column"].lower() != meta_col.lower():
                        undeclared_column_mismatches.append(
                            {
                                "file": fn,
                                "metadata_column": meta_col,
                                "selected_column": rec["score_column"],
                            }
                        )

    by_file = {r["file"]: r for r in parsed_curves}
    pct_curves = [r for r in parsed_curves if r["scale"] == "pct"]
    latest_eval_date = max((r["latest_eval_date"] for r in parsed_curves), default=as_of)

    # Index parsed pct CSVs not explicitly claimed by a non-empty `source_file` in
    # benchmark_metadata.csv so `in_eci=False` rows (whose `source_file` is blank in Epoch ZIP)
    # are recovered by standardized benchmark-name matching instead of silently dropped.
    explicit_meta_files = {
        (r.get("source_file") or "").strip()
        for r in meta_rows
        if (r.get("source_file") or "").strip()
    }
    unmatched_pct_by_slug: dict[str, str] = {}
    for curve in pct_curves:
        fn = curve["file"]
        if fn not in explicit_meta_files:
            slug = _normalize_benchmark_slug(fn)
            if slug:
                unmatched_pct_by_slug.setdefault(slug, fn)

    # Join with benchmark_metadata.csv for authoritative release_date & EDI slopes
    joined: list[dict[str, Any]] = []
    pre_2019_excluded: list[dict[str, Any]] = []
    noise_filtered_crossings: list[dict[str, Any]] = []
    meta_by_file: dict[str, dict[str, str]] = {}
    non_eci_recovered: list[str] = []
    matched_files: set[str] = set()

    for row in meta_rows:
        sf = (row.get("source_file") or "").strip()
        raw_in_eci = (row.get("in_eci") or "").strip().lower()
        in_eci = (raw_in_eci == "true") if raw_in_eci else True
        matched_via = "source_file"
        if not sf:
            cand_slug = _normalize_benchmark_slug(row.get("benchmark") or "")
            cand_file = unmatched_pct_by_slug.get(cand_slug) if cand_slug else None
            if cand_file and cand_file not in matched_files:
                sf = cand_file
                matched_via = "normalized_name_fallback"
        if not sf or sf in matched_files:
            continue
        meta_by_file[sf] = row
        if sf not in by_file:
            continue
        curve = by_file[sf]
        if curve["scale"] != "pct":
            continue
        matched_files.add(sf)

        rel = (row.get("release_date") or "").strip()[:10]
        if len(rel) >= 4 and rel[:4].isdigit():
            rel_year = int(rel[:4])
        else:
            rel_year = int(curve["first_date"][:4])

        m_rel_70: Optional[float] = None
        is_retrospective_70 = False
        if len(rel) == 10 and curve["cross_70"]:
            try:
                diff = (date.fromisoformat(curve["cross_70"]) - date.fromisoformat(rel)).days / 30.44
                if diff < 0:
                    is_retrospective_70 = True
                else:
                    m_rel_70 = round(diff, 2)
            except ValueError:
                pass

        raw_bench = (row.get("benchmark") or curve["name"]).strip()
        label = _sanitize_benchmark_label(raw_bench)
        if matched_via == "normalized_name_fallback":
            non_eci_recovered.append(label)
        edi_rec = edi_by_name.get(raw_bench.lower()) or edi_by_name.get(label.lower()) or {}
        rel_to_70_reliable = (
            curve["cross_70_stderr"] is None
            or curve["cross_70_stderr"] <= MAX_CROSSING_STDERR_PCT + 1e-9
        )
        has_stderr = bool(
            curve.get("has_stderr_column")
            or curve["peak_stderr"] is not None
            or curve["cross_50_stderr"] is not None
            or curve["cross_70_stderr"] is not None
        )

        item = {
            "benchmark": label,
            "file": sf,
            "in_eci": in_eci,
            "matched_via": matched_via,
            "km_domain": _classify_epoch_km_domain(sf, label),
            "score_column": curve.get("score_column"),
            "companion_score_column": curve.get("companion_score_column"),
            "companion_peak_sota": curve.get("companion_peak_sota"),
            "has_stderr": has_stderr,
            "release_date": rel,
            "release_year": rel_year,
            "peak_sota": curve["peak_sota"],
            "peak_stderr": curve["peak_stderr"],
            "months_30_to_70": curve["months_30_to_70"],
            "months_50_to_70": curve["months_50_to_70"],
            "months_rel_to_70": m_rel_70,
            "is_retrospective_70": is_retrospective_70,
            "rel_to_70_reliable": rel_to_70_reliable,
            "cross_50": curve["cross_50"],
            "cross_70": curve["cross_70"],
            "cross_50_stderr": curve["cross_50_stderr"],
            "cross_70_stderr": curve["cross_70_stderr"],
            "crossing_jump_pp": curve["crossing_jump_pp"],
            "crossing_50_to_70_reliable": curve["crossing_50_to_70_reliable"],
            "crossing_noise_reason": curve["crossing_noise_reason"],
            "gain_6m": curve["gain_6m"],
            "gain_12m": curve["gain_12m"],
            "latest_eval_date": curve["latest_eval_date"],
            "superseded_by": _sanitize_benchmark_label(row.get("superseded_by") or "") if row.get("superseded_by") else "",
            "edi": edi_rec.get("edi"),
            "edi_slope": edi_rec.get("edi_slope"),
            "durability_band": edi_rec.get("durability_band"),
            "cost_summary": curve["cost_summary"],
            "frontier_points": curve["frontier_points"],
        }
        if rel_year < 2019:
            pre_2019_excluded.append(
                {
                    "benchmark": label,
                    "release_year": rel_year,
                    "release_date": rel,
                    "peak_sota": curve["peak_sota"],
                    "months_50_to_70": curve["months_50_to_70"],
                    "months_rel_to_70": m_rel_70,
                }
            )
            continue
        if (
            item["months_50_to_70"] is not None
            and item["months_50_to_70"] >= 0
            and not item["crossing_50_to_70_reliable"]
        ):
            noise_filtered_crossings.append(
                {
                    "benchmark": label,
                    "release_year": rel_year,
                    "months_50_to_70": item["months_50_to_70"],
                    "crossing_jump_pp": item["crossing_jump_pp"],
                    "cross_50_stderr": item["cross_50_stderr"],
                    "cross_70_stderr": item["cross_70_stderr"],
                    "reason": item["crossing_noise_reason"],
                }
            )
        joined.append(item)

    def _run_km_cohort_analysis(
        subset_items: Sequence[Mapping[str, Any]],
        *,
        apply_dedup: bool = True,
        exclude_pre_release_censored: bool = True,
    ) -> dict[str, Any]:
        subset_files = {str(x["file"]) for x in subset_items}
        c_list: list[dict[str, Any]] = []
        km_rel_by_era: dict[str, list[tuple[float, bool]]] = {}
        km_50_by_era: dict[str, list[tuple[float, bool]]] = {}
        retro_map: dict[str, list[str]] = {}
        zday_all: list[str] = []
        cross_era_retro_50: list[str] = []
        superseded_excluded: list[str] = []
        family_dup_excluded: list[str] = []
        pre_rel_cens_excluded: list[str] = []
        split_2025_2026_recs: dict[str, list[tuple[float, bool]]] = {"2025": [], "2026": []}
        km_records_out: list[dict[str, Any]] = []

        for era, label_zh, label_en, yr_start, yr_end in COHORT_SPECS:
            raw_era_items = [x for x in subset_items if yr_start <= int(x["release_year"]) <= yr_end]
            items: list[Mapping[str, Any]] = []
            for x in raw_era_items:
                if apply_dedup and x.get("superseded_by"):
                    superseded_excluded.append(str(x["benchmark"]))
                    continue
                sib = _KM_FAMILY_DEDUP_PAIRS.get(str(x["file"]))
                if apply_dedup and sib and sib in subset_files:
                    family_dup_excluded.append(str(x["benchmark"]))
                    continue
                items.append(x)

            rel_records: list[tuple[float, bool]] = []
            retro_names: list[str] = []
            rel_noise_filtered = 0

            r50_records: list[tuple[float, bool]] = []
            zero_day_era: list[str] = []
            m50_70_events: list[float] = []
            m30_70_events: list[float] = []
            m_rel_70_events: list[float] = []

            for x in items:
                rel_s = str(x["release_date"] or "")
                c50_s = x["cross_50"]
                c70_s = x["cross_70"]
                latest_s = str(x["latest_eval_date"] or "")
                is_retro_70 = bool(x["is_retrospective_70"])
                c70_year = int(c70_s[:4]) if (c70_s and len(c70_s) >= 4 and c70_s[:4].isdigit()) else None
                is_cross_era_retro = bool(is_retro_70 and c70_year is not None and c70_year < yr_start)

                # 1. Primary KM: release -> 70% (exclude retrospective cross_70 < release_date)
                if is_retro_70:
                    retro_names.append(str(x["benchmark"]))
                elif len(rel_s) == 10:
                    try:
                        rel_d = date.fromisoformat(rel_s)
                        if c70_s:
                            if x["rel_to_70_reliable"]:
                                diff_m = max(0.0, (date.fromisoformat(c70_s) - rel_d).days / 30.44)
                                dur_r = round(diff_m, 2)
                                rel_records.append((dur_r, True))
                                m_rel_70_events.append(round(diff_m, 1))
                                if int(x["release_year"]) in (2025, 2026):
                                    split_2025_2026_recs[str(x["release_year"])].append((dur_r, True))
                                km_records_out.append(
                                    {
                                        "benchmark": str(x["benchmark"]),
                                        "file": str(x["file"]),
                                        "source_id": "epoch_ai",
                                        "in_eci": bool(x.get("in_eci", True)),
                                        "era": era,
                                        "release_date": rel_s,
                                        "release_year": int(x["release_year"]),
                                        "km_domain": str(x.get("km_domain") or "NLP_Knowledge"),
                                        "is_event": True,
                                        "duration_months": dur_r,
                                        "cross_70_date": c70_s,
                                        "latest_eval_date": latest_s[:10],
                                        "peak_sota": x["peak_sota"],
                                    }
                                )
                            else:
                                rel_noise_filtered += 1
                        else:
                            end_d = date.fromisoformat(latest_s[:10])
                            if exclude_pre_release_censored and end_d < rel_d:
                                pre_rel_cens_excluded.append(str(x["benchmark"]))
                            else:
                                cens_m = max(0.0, (end_d - rel_d).days / 30.44)
                                dur_r = round(cens_m, 2)
                                rel_records.append((dur_r, False))
                                if int(x["release_year"]) in (2025, 2026):
                                    split_2025_2026_recs[str(x["release_year"])].append((dur_r, False))
                                km_records_out.append(
                                    {
                                        "benchmark": str(x["benchmark"]),
                                        "file": str(x["file"]),
                                        "source_id": "epoch_ai",
                                        "in_eci": bool(x.get("in_eci", True)),
                                        "era": era,
                                        "release_date": rel_s,
                                        "release_year": int(x["release_year"]),
                                        "km_domain": str(x.get("km_domain") or "NLP_Knowledge"),
                                        "is_event": False,
                                        "duration_months": dur_r,
                                        "cross_70_date": None,
                                        "latest_eval_date": latest_s[:10],
                                        "peak_sota": x["peak_sota"],
                                    }
                                )
                    except ValueError:
                        pass

                # 2. Secondary KM: 50% -> 70% (incl. 0-day breakthroughs, excl. cross-era retrospective)
                if is_cross_era_retro:
                    cross_era_retro_50.append(str(x["benchmark"]))
                elif c50_s:
                    try:
                        c50_d = date.fromisoformat(c50_s)
                        if c70_s:
                            if x["crossing_50_to_70_reliable"]:
                                diff50 = max(0.0, (date.fromisoformat(c70_s) - c50_d).days / 30.44)
                                diff50_r = round(diff50, 2)
                                r50_records.append((diff50_r, True))
                                m50_70_events.append(round(diff50, 1))
                                if diff50 == 0.0:
                                    zero_day_era.append(str(x["benchmark"]))
                                    zday_all.append(str(x["benchmark"]))
                        else:
                            end_d = date.fromisoformat(latest_s[:10])
                            cens50 = max(0.0, (end_d - c50_d).days / 30.44)
                            r50_records.append((round(cens50, 2), False))
                    except ValueError:
                        pass

                if (
                    not is_cross_era_retro
                    and x["months_30_to_70"] is not None
                    and x["months_30_to_70"] >= 0
                    and x["crossing_50_to_70_reliable"]
                ):
                    m30_70_events.append(x["months_30_to_70"])

            km_rel_by_era[era] = rel_records
            km_50_by_era[era] = r50_records
            retro_map[era] = retro_names

            km_rel = compute_kaplan_meier(rel_records)
            km_rel["retrospective_excluded_count"] = len(retro_names)
            km_rel["retrospective_benchmarks"] = retro_names
            km_rel["noise_filtered_count"] = rel_noise_filtered

            km_50 = compute_kaplan_meier(r50_records)
            km_50["zero_day_breakthrough_count"] = len(zero_day_era)
            km_50["zero_day_benchmarks"] = zero_day_era

            m50_70 = sorted(m50_70_events)
            m30_70 = sorted(m30_70_events)
            m_rel_70_vals = sorted(m_rel_70_events)
            reached_70 = sum(1 for x in items if x["peak_sota"] >= SATURATION_THRESHOLD_PCT)
            c_list.append(
                {
                    "era": era,
                    "label_zh": label_zh,
                    "label_en": label_en,
                    "release_year_range": [yr_start, yr_end],
                    "total_benchmarks": len(items),
                    "reached_70_count": reached_70,
                    "n_50_to_70": len(m50_70),
                    "median_months_50_to_70": _round_clean(statistics.median(m50_70), 2) if m50_70 else None,
                    "values_50_to_70": m50_70,
                    "n_30_to_70": len(m30_70),
                    "median_months_30_to_70": _round_clean(statistics.median(m30_70), 2) if m30_70 else None,
                    "n_rel_to_70": len(m_rel_70_vals),
                    "median_months_rel_to_70": _round_clean(statistics.median(m_rel_70_vals), 2) if m_rel_70_vals else None,
                    "median_months_rel_to_70_km": km_rel["median_months"],
                    "ci_95_rel_to_70_km": km_rel["ci_95"],
                    "km_rel_to_70": km_rel,
                    "median_months_50_to_70_km": km_50["median_months"],
                    "ci_95_50_to_70_km": km_50["ci_95"],
                    "km_50_to_70": km_50,
                }
            )

        lr_19_25 = compute_log_rank_test(km_rel_by_era.get("2019-2022", []), km_rel_by_era.get("2025-2026", []))
        lr_19_23 = compute_log_rank_test(km_rel_by_era.get("2019-2022", []), km_rel_by_era.get("2023-2024", []))
        lr_23_25 = compute_log_rank_test(km_rel_by_era.get("2023-2024", []), km_rel_by_era.get("2025-2026", []))
        lr_50_19_25 = compute_log_rank_test(km_50_by_era.get("2019-2022", []), km_50_by_era.get("2025-2026", []))

        split_25_km = compute_kaplan_meier(split_2025_2026_recs["2025"])
        split_26_km = compute_kaplan_meier(split_2025_2026_recs["2026"])
        base_c = next((c for c in c_list if c["era"] == "2019-2022"), None)
        lat_c = next((c for c in c_list if c["era"] == "2025-2026"), None)
        b_km_med = ((base_c or {}).get("km_rel_to_70") or {}).get("median_months")
        l_km_med = ((lat_c or {}).get("km_rel_to_70") or {}).get("median_months")
        km_comp = (
            round((1.0 - l_km_med / b_km_med) * 100.0, 1)
            if (b_km_med and l_km_med is not None and b_km_med > 0)
            else None
        )
        return {
            "cohorts": c_list,
            "log_rank_rel_to_70": lr_19_25,
            "adjacent_log_rank_rel_to_70": {
                "2019-2022_vs_2025-2026": lr_19_25,
                "2019-2022_vs_2023-2024": lr_19_23,
                "2023-2024_vs_2025-2026": lr_23_25,
            },
            "log_rank_50_to_70": lr_50_19_25,
            "km_rel_to_70_compression_pct": km_comp,
            "retro_by_era": retro_map,
            "zero_day_all": zday_all,
            "cross_era_retro_excluded_50": cross_era_retro_50,
            "superseded_excluded": sorted(set(superseded_excluded)),
            "family_duplicate_excluded": sorted(set(family_dup_excluded)),
            "pre_release_only_censored_excluded": sorted(set(pre_rel_cens_excluded)),
            "followup_window_split_2025_vs_2026": {
                "2025_releases": {
                    **split_25_km,
                    "followup_window_months": "12–24",
                },
                "2026_releases": {
                    **split_26_km,
                    "followup_window_months": "0–12",
                },
                "note_zh": (
                    "2025 年发布基准已追踪 12–24 个月，而 2026 年发布基准观察期仅 0–12 个月；"
                    "短窗口内仅快速饱和基准来得及过线，未达线基准较早右删失，合算 2025–2026 队列时会放大早期过线事件权重。"
                ),
                "note_en": (
                    "2025 releases have 12–24 months of follow-up whereas 2026 releases have only 0–12 months; "
                    "within a short window only fast-saturating benchmarks cross 70% while harder ones censor early, "
                    "which can pull down the pooled 2025–2026 median."
                ),
            },
            "km_records": km_records_out,
        }

    # Primary Epoch Full (cleaned): includes recovered in_eci=False + TheAgentCompany,
    # filters superseded_by, conditional family duplicates, and zero-post-release-followup rows.
    full_km = _run_km_cohort_analysis(joined, apply_dedup=True, exclude_pre_release_censored=True)
    # Reference Epoch ECI-only subset (in_eci=True, same dedup hygiene) for audit comparability.
    eci_only_items = [x for x in joined if x.get("in_eci", True)]
    eci_km = _run_km_cohort_analysis(eci_only_items, apply_dedup=True, exclude_pre_release_censored=True)

    cohorts = full_km["cohorts"]
    retro_by_era = full_km["retro_by_era"]
    zero_day_all = full_km["zero_day_all"]
    cross_era_retro_excluded_50 = full_km["cross_era_retro_excluded_50"]

    baseline_cohort = next((c for c in cohorts if c["era"] == "2019-2022"), None)
    latest_cohort = next((c for c in cohorts if c["era"] == "2025-2026"), None)
    base_med = baseline_cohort["median_months_50_to_70"] if baseline_cohort else None
    latest_med = latest_cohort["median_months_50_to_70"] if latest_cohort else None
    compression_pct = (
        round((1.0 - latest_med / base_med) * 100.0, 1)
        if (base_med and latest_med and base_med > 0)
        else None
    )

    base_km_rel = (baseline_cohort or {}).get("km_rel_to_70") or {}
    latest_km_rel = (latest_cohort or {}).get("km_rel_to_70") or {}
    base_km_rel_med = base_km_rel.get("median_months")
    latest_km_rel_med = latest_km_rel.get("median_months")
    km_rel_compression_pct = full_km["km_rel_to_70_compression_pct"]
    base_km_50 = (baseline_cohort or {}).get("km_50_to_70") or {}
    latest_km_50 = (latest_cohort or {}).get("km_50_to_70") or {}

    log_rank_rel = full_km["log_rank_rel_to_70"]
    log_rank_50 = full_km["log_rank_50_to_70"]

    # Honest stderr reporting audit (discloses exact share lacking upstream stderr)
    with_se_benchmarks = [x["benchmark"] for x in joined if x["has_stderr"]]
    without_se_benchmarks = [x["benchmark"] for x in joined if not x["has_stderr"]]
    total_retro_count = sum(len(v) for v in retro_by_era.values())
    all_retro_benchmarks = [b for era_list in retro_by_era.values() for b in era_list]
    methodology_audit = {
        "estimator": "kaplan_meier_greenwood_95ci",
        "censoring_rule": "per_benchmark_latest_eval_date",
        "epoch_pool_definition": "epoch_full_incl_non_eci_deduped",
        "primary_metric": "release_to_70_km",
        "secondary_metric": "50_to_70_km_incl_zero_day",
        "cohorts_km_rel_to_70": {
            c["era"]: dict(c["km_rel_to_70"]) for c in cohorts
        },
        "cohorts_km_50_to_70": {
            c["era"]: dict(c["km_50_to_70"]) for c in cohorts
        },
        "log_rank_rel_to_70": log_rank_rel,
        "adjacent_log_rank_rel_to_70": full_km["adjacent_log_rank_rel_to_70"],
        "log_rank_50_to_70": log_rank_50,
        "followup_window_split_2025_vs_2026": full_km["followup_window_split_2025_vs_2026"],
        "non_eci_recovered": {
            "count": len(non_eci_recovered),
            "benchmarks": sorted(non_eci_recovered),
        },
        "km_hygiene_exclusions": {
            "superseded_excluded": full_km["superseded_excluded"],
            "family_duplicate_excluded": full_km["family_duplicate_excluded"],
            "pre_release_only_censored_excluded": full_km["pre_release_only_censored_excluded"],
        },
        "epoch_eci_subset_km": {
            "pool_definition": "epoch_in_eci_true_deduped",
            "total_n": sum(int(c["km_rel_to_70"]["n"]) for c in eci_km["cohorts"]),
            "cohorts_km_rel_to_70": {
                c["era"]: dict(c["km_rel_to_70"]) for c in eci_km["cohorts"]
            },
            "km_rel_to_70_compression_pct": eci_km["km_rel_to_70_compression_pct"],
            "log_rank_rel_to_70": eci_km["log_rank_rel_to_70"],
            "adjacent_log_rank_rel_to_70": eci_km["adjacent_log_rank_rel_to_70"],
        },
        "retrospective_saturated_before_release": {
            "total_count": total_retro_count,
            "by_era": {era: len(names) for era, names in retro_by_era.items()},
            "benchmarks": all_retro_benchmarks,
            "cross_era_excluded_from_50_to_70": cross_era_retro_excluded_50,
        },
        "zero_day_breakthroughs": {
            "total_count": len(zero_day_all),
            "benchmarks": zero_day_all,
        },
        "stderr_reporting": {
            "total_eligible": len(joined),
            "with_stderr_count": len(with_se_benchmarks),
            "without_stderr_count": len(without_se_benchmarks),
            "without_stderr_benchmarks": without_se_benchmarks,
            "disclosure_zh": (
                f"纳入 {len(joined)} 项公开基准中，{len(with_se_benchmarks)} 项由上游报告标准误并按 stderr ≤ 5% 校验，"
                f"其余 {len(without_se_benchmarks)} 项上游未提供标准误列（按默认规则放行并在本审计表如实披露）。"
            ),
            "disclosure_en": (
                f"Of {len(joined)} eligible benchmarks, {len(with_se_benchmarks)} report upstream standard errors "
                f"(filtered at stderr ≤ 5%); the remaining {len(without_se_benchmarks)} omit stderr upstream and are "
                f"retained with explicit disclosure."
            ),
        },
        "score_column_audit": {
            "explicit_overrides": applied_overrides,
            "undeclared_mismatches": undeclared_column_mismatches,
        },
    }

    # Representative anonymized curves for chart overlay (preserve complete frontier points)
    representative_curves: list[dict[str, Any]] = []
    curve_specs = list(REPRESENTATIVE_CURVE_FILES)
    if "frontiermath_erdos.csv" not in by_file and _LEGACY_FALLBACK_CURVE[0] in by_file:
        curve_specs.append(_LEGACY_FALLBACK_CURVE)
    for filename, cid, display_name in curve_specs:
        curve = by_file.get(filename)
        if not curve or curve["scale"] != "pct":
            continue
        meta = meta_by_file.get(filename, {})
        rel = (meta.get("release_date") or curve["first_date"])[:10]
        rel_year = int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else int(curve["first_date"][:4])
        era = "2025-2026"
        for c_era, _, _, y0, y1 in COHORT_SPECS:
            if y0 <= rel_year <= y1:
                era = c_era
                break
        representative_curves.append(
            {
                "id": cid,
                "name": display_name,
                "era": era,
                "release_date": rel,
                "peak_sota": curve["peak_sota"],
                "months_50_to_70": curve["months_50_to_70"],
                "points": curve["frontier_points"],
            }
        )

    # Curated key Epoch benchmarks (including Epoch-authored FrontierMath Erdős even without metadata row)
    frontier_extra_benchmarks: list[dict[str, Any]] = []
    for fn, fid, disp_name in FRONTIER_EXTRA_SPECS:
        curve = by_file.get(fn)
        if not curve or curve["scale"] != "pct":
            continue
        meta = meta_by_file.get(fn, {})
        raw_b = (meta.get("benchmark") or disp_name).strip()
        edi_rec = edi_by_name.get(raw_b.lower()) or edi_by_name.get(disp_name.lower()) or {}
        frontier_extra_benchmarks.append(
            {
                "id": fid,
                "file": fn,
                "name": disp_name,
                "peak_sota": curve["peak_sota"],
                "peak_stderr": curve["peak_stderr"],
                "peak_date": curve["peak_date"],
                "latest_eval_date": curve["latest_eval_date"],
                "rows": curve["rows"],
                "months_50_to_70": curve["months_50_to_70"] if curve["crossing_50_to_70_reliable"] else None,
                "gain_6m": curve["gain_6m"],
                "edi": edi_rec.get("edi"),
                "edi_slope": edi_rec.get("edi_slope"),
                "durability_band": edi_rec.get("durability_band"),
                "cost_summary": curve["cost_summary"],
                "frontier_points": curve["frontier_points"][:20]
                if len(curve["frontier_points"]) <= 20
                else [
                    curve["frontier_points"][i]
                    for i in sorted(
                        {round(j * (len(curve["frontier_points"]) - 1) / 19.0) for j in range(19)}
                        | {len(curve["frontier_points"]) - 1}
                    )
                ],
            }
        )

    # Track saturation snapshot across capability tracks
    track_saturation: list[dict[str, Any]] = []
    for track_id, label_zh, label_en, anchor_files in TRACK_ANCHORS:
        anchors: list[dict[str, Any]] = []
        for fn in anchor_files:
            curve = by_file.get(fn)
            if not curve or curve["scale"] != "pct":
                continue
            meta = meta_by_file.get(fn, {})
            raw_b = (meta.get("benchmark") or curve["name"]).strip()
            bname = _sanitize_benchmark_label(raw_b)
            edi_rec = edi_by_name.get(raw_b.lower()) or edi_by_name.get(bname.lower()) or {}
            anchors.append(
                {
                    "name": bname,
                    "peak_sota": curve["peak_sota"],
                    "peak_stderr": curve["peak_stderr"],
                    "gain_6m": curve["gain_6m"],
                    "months_50_to_70": curve["months_50_to_70"] if curve["crossing_50_to_70_reliable"] else None,
                    "edi": edi_rec.get("edi"),
                    "edi_slope": edi_rec.get("edi_slope"),
                    "durability_band": edi_rec.get("durability_band"),
                    "cost_summary": curve["cost_summary"],
                    "latest_eval_date": curve["latest_eval_date"],
                    "status": _classify_benchmark_status(curve["peak_sota"], curve["gain_6m"]),
                }
            )
        if not anchors:
            continue
        max_peak = max(a["peak_sota"] for a in anchors)
        min_peak = min(a["peak_sota"] for a in anchors)
        if all(a["peak_sota"] >= SATURATION_THRESHOLD_PCT for a in anchors):
            track_status = "saturated"
        elif max_peak >= SATURATION_THRESHOLD_PCT and min_peak < 40.0:
            track_status = "rotating"
        elif max_peak >= 60.0:
            track_status = "approaching_saturation"
        elif any((a["gain_6m"] or 0) >= 20.0 for a in anchors):
            track_status = "fast_climbing"
        else:
            track_status = "unsaturated"
        track_saturation.append(
            {
                "track_id": track_id,
                "label_zh": label_zh,
                "label_en": label_en,
                "status": track_status,
                "lead_benchmark": anchors[0]["name"],
                "lead_sota": anchors[0]["peak_sota"],
                "anchor_benchmarks": anchors,
            }
        )

    # Active unsaturated fast-climbing frontier benchmarks (<70%, for L0 early warning)
    recent_cutoff = date.fromordinal(date.fromisoformat(latest_eval_date).toordinal() - 210).isoformat()
    unsaturated_rising = [
        {
            "name": x["benchmark"],
            "release_date": x["release_date"],
            "peak_sota": x["peak_sota"],
            "gain_6m": x["gain_6m"],
            "latest_eval_date": x["latest_eval_date"],
        }
        for x in joined
        if x["latest_eval_date"] >= recent_cutoff and x["peak_sota"] < SATURATION_THRESHOLD_PCT
    ]
    unsaturated_rising.sort(
        key=lambda item: (-(item["gain_6m"] if item["gain_6m"] is not None else -1.0), item["peak_sota"])
    )

    # Recently saturated 2025-2026 benchmarks (reached >=70% with statistically reliable 50->70; excludes cross-era retrospective)
    newly_saturated = [
        {
            "name": x["benchmark"],
            "release_date": x["release_date"],
            "peak_sota": x["peak_sota"],
            "peak_stderr": x["peak_stderr"],
            "months_50_to_70": x["months_50_to_70"],
            "months_rel_to_70": x["months_rel_to_70"],
            "cross_50_stderr": x["cross_50_stderr"],
            "cross_70_stderr": x["cross_70_stderr"],
            "cross_70_date": x["cross_70"],
            "edi": x["edi"],
            "edi_slope": x["edi_slope"],
            "latest_eval_date": x["latest_eval_date"],
        }
        for x in joined
        if x["release_year"] >= 2025
        and x["peak_sota"] >= SATURATION_THRESHOLD_PCT
        and x["months_50_to_70"] is not None
        and x["months_50_to_70"] >= 0
        and x["crossing_50_to_70_reliable"]
        and not (
            x["is_retrospective_70"]
            and x["cross_70"]
            and int(str(x["cross_70"])[:4]) < 2025
        )
    ]
    newly_saturated.sort(key=lambda item: (item["months_50_to_70"], item["name"]))

    # Active (non-superseded) benchmarks with Epoch 4PL IRT EDI & slope for quadrant scatter plot
    edi_benchmarks = [
        {
            "name": x["benchmark"],
            "file": x["file"],
            "score_column": x.get("score_column"),
            "companion_score_column": x.get("companion_score_column"),
            "companion_peak_sota": x.get("companion_peak_sota"),
            "release_date": x["release_date"],
            "release_year": x["release_year"],
            "peak_sota": x["peak_sota"],
            "peak_stderr": x["peak_stderr"],
            "edi": x["edi"],
            "edi_slope": x["edi_slope"],
            "durability_band": x["durability_band"],
            "gain_6m": x["gain_6m"],
            "gain_12m": x["gain_12m"],
            "months_50_to_70": x["months_50_to_70"] if x["crossing_50_to_70_reliable"] else None,
            "months_rel_to_70": x["months_rel_to_70"],
            "crossing_50_to_70_reliable": x["crossing_50_to_70_reliable"],
            "cost_summary": x["cost_summary"],
            "latest_eval_date": x["latest_eval_date"],
            "superseded_by": x["superseded_by"],
            "frontier_points": x["frontier_points"]
            if len(x["frontier_points"]) <= 20
            else [
                x["frontier_points"][i]
                for i in sorted(
                    {round(j * (len(x["frontier_points"]) - 1) / 19.0) for j in range(19)}
                    | {len(x["frontier_points"]) - 1}
                )
            ],
        }
        for x in joined
        if x["edi"] is not None and x["edi_slope"] is not None and not x["superseded_by"]
    ]
    edi_benchmarks.sort(key=lambda item: (item["peak_sota"], -(item["edi_slope"] or 0.0)))

    # Recent SOTA activity in the last 30 days relative to latest_eval_date
    recent_30d_cutoff = date.fromordinal(date.fromisoformat(latest_eval_date).toordinal() - 30).isoformat()
    recent_sota_updates_count = sum(
        1 for r in pct_curves if r["peak_date"] >= recent_30d_cutoff
    )
    near_saturation_count = sum(
        1 for x in joined if x["release_year"] >= 2025 and x["peak_sota"] >= SATURATION_THRESHOLD_PCT
    )
    fast_climbing_unsaturated_count = sum(
        1
        for x in unsaturated_rising
        if x["peak_sota"] < 60.0 and (x["gain_6m"] is None or x["gain_6m"] >= 15.0)
    )

    return {
        "status": "ok",
        "snapshot_date": as_of,
        "source_attribution": EPOCH_ATTRIBUTION,
        "license": EPOCH_LICENSE,
        "source_url": DEFAULT_EPOCH_ZIP_URL,
        "latest_eval_date": latest_eval_date,
        "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
        "total_parsed_curves": len(parsed_curves),
        "percentage_curves": len(pct_curves),
        "cohort_eligible_benchmarks": len(joined),
        "cohort_definition": "strict_release_year",
        "noise_filter_rule": {
            "max_stderr_pct": MAX_CROSSING_STDERR_PCT,
            "min_crossing_sigma": MIN_CROSSING_SIGMA,
            "filtered_count": len(noise_filtered_crossings),
        },
        "noise_filtered_crossings": noise_filtered_crossings,
        "methodology_audit": methodology_audit,
        "frontier_eci_latest": frontier_eci_latest,
        "pre_2019_excluded": pre_2019_excluded,
        "cohorts": cohorts,
        "km_benchmark_records": full_km["km_records"],
        "headline_metrics": {
            "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
            "primary_metric": "km_rel_to_70",
            "latest_era": "2025-2026",
            "latest_median_months_50_to_70": latest_med,
            "latest_sample_size": latest_cohort["n_50_to_70"] if latest_cohort else 0,
            "baseline_era": "2019-2022",
            "baseline_median_months_50_to_70": base_med,
            "baseline_sample_size": baseline_cohort["n_50_to_70"] if baseline_cohort else 0,
            "compression_pct": compression_pct,
            "latest_km_rel_to_70_months": latest_km_rel_med,
            "latest_km_rel_to_70_ci_95": latest_km_rel.get("ci_95") or [None, None],
            "latest_km_rel_to_70_n": latest_km_rel.get("n", 0),
            "latest_km_rel_to_70_events": latest_km_rel.get("events", 0),
            "latest_km_rel_to_70_censored": latest_km_rel.get("censored", 0),
            "baseline_km_rel_to_70_months": base_km_rel_med,
            "baseline_km_rel_to_70_ci_95": base_km_rel.get("ci_95") or [None, None],
            "baseline_km_rel_to_70_n": base_km_rel.get("n", 0),
            "baseline_km_rel_to_70_events": base_km_rel.get("events", 0),
            "baseline_km_rel_to_70_censored": base_km_rel.get("censored", 0),
            "km_rel_to_70_compression_pct": km_rel_compression_pct,
            "latest_km_50_to_70_months": latest_km_50.get("median_months"),
            "latest_km_50_to_70_ci_95": latest_km_50.get("ci_95") or [None, None],
            "latest_km_50_to_70_n": latest_km_50.get("n", 0),
            "latest_km_50_to_70_events": latest_km_50.get("events", 0),
            "latest_km_50_to_70_censored": latest_km_50.get("censored", 0),
            "baseline_km_50_to_70_months": base_km_50.get("median_months"),
            "baseline_km_50_to_70_ci_95": base_km_50.get("ci_95") or [None, None],
            "log_rank_rel_to_70": log_rank_rel,
            "log_rank_50_to_70": log_rank_50,
            "recent_sota_updates_count": recent_sota_updates_count,
            "near_saturation_count": near_saturation_count,
            "fast_climbing_unsaturated_count": fast_climbing_unsaturated_count,
        },
        "representative_curves": representative_curves,
        "frontier_extra_benchmarks": frontier_extra_benchmarks,
        "track_saturation": track_saturation,
        "edi_benchmarks": edi_benchmarks,
        "unsaturated_rising": unsaturated_rising[:12],
        "newly_saturated": newly_saturated[:12],
    }


class EpochBenchmarksScraper:
    """Async scraper for Epoch AI public ``benchmark_data.zip`` with local cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        epoch_cfg = cfg.get("epoch_ai", {}) or {}
        self.url: str = str(epoch_cfg.get("url") or DEFAULT_EPOCH_ZIP_URL)
        self.user_agent: str = str(
            epoch_cfg.get("user_agent") or "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/)"
        )
        self._http = http_client
        self._owns_http = http_client is None
        default_cache = Path((config or {}).get("report", {}).get("output_dir", "data")) / "cache" / "epoch_benchmarks_last_ok.json"
        self.cache_path = Path(cache_path) if cache_path else default_cache

    def _load_fallback(self, reason: str, snapshot_date: str) -> dict[str, Any]:
        if self.cache_path.is_file():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("cohorts"):
                    orig_date = (
                        cached.get("last_success_date")
                        or cached.get("as_of")
                        or cached.get("snapshot_date")
                    )
                    orig_fetched_at = cached.get("fetched_at") or (
                        f"{orig_date}T00:00:00+00:00" if orig_date else None
                    )
                    cached["status"] = "degraded_fallback"
                    cached["is_stale_fallback"] = True
                    cached["degrade_reason"] = reason
                    if orig_date:
                        cached["last_success_date"] = str(orig_date)[:10]
                        cached["as_of"] = str(orig_date)[:10]
                        cached["snapshot_date"] = str(orig_date)[:10]
                    if orig_fetched_at:
                        cached["fetched_at"] = orig_fetched_at
                    cached["fallback_attempt_date"] = str(snapshot_date)[:10]
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "snapshot_date": snapshot_date,
            "as_of": None,
            "last_success_date": None,
            "fetched_at": None,
            "source_attribution": EPOCH_ATTRIBUTION,
            "license": EPOCH_LICENSE,
            "source_url": self.url,
            "total_parsed_curves": 0,
            "percentage_curves": 0,
            "cohort_eligible_benchmarks": 0,
            "cohort_definition": "strict_release_year",
            "noise_filter_rule": {
                "max_stderr_pct": MAX_CROSSING_STDERR_PCT,
                "min_crossing_sigma": MIN_CROSSING_SIGMA,
                "filtered_count": 0,
            },
            "noise_filtered_crossings": [],
            "frontier_eci_latest": None,
            "pre_2019_excluded": [],
            "cohorts": [],
            "headline_metrics": {},
            "representative_curves": [],
            "frontier_extra_benchmarks": [],
            "track_saturation": [],
            "edi_benchmarks": [],
            "unsaturated_rising": [],
            "newly_saturated": [],
        }

    def _save_cache(self, payload: dict[str, Any]) -> None:
        if payload.get("status") != "ok" or bool(payload.get("is_stale_fallback")):
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to write Epoch benchmark cache: %s", exc)

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        """Download and parse Epoch AI benchmark_data.zip, gracefully falling back on failure."""
        as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
        client = self._http or AsyncHTTPClient(timeout=EPOCH_ZIP_TIMEOUT)
        try:
            raw = await client.get(
                self.url,
                headers={"User-Agent": self.user_agent, "Accept": "application/zip, */*"},
                timeout=EPOCH_ZIP_TIMEOUT,
            )
            if not raw:
                logger.warning("Epoch AI benchmark_data.zip fetch returned empty/None; using fallback")
                return self._load_fallback("empty_response_or_http_error", as_of)
            parsed = parse_epoch_benchmark_zip(raw, snapshot_date=as_of)
            parsed["is_stale_fallback"] = False
            parsed["degrade_reason"] = ""
            parsed["last_success_date"] = as_of
            parsed["as_of"] = as_of
            parsed["fetched_at"] = datetime.now(timezone.utc).isoformat()
            if parsed.get("status") == "ok":
                self._save_cache(parsed)
            return parsed
        except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
            logger.warning("Epoch AI benchmark_data.zip parse failed (%s); using fallback", exc)
            return self._load_fallback(f"parse_error: {exc}", as_of)
        except Exception as exc:
            logger.warning("Epoch AI benchmark_data.zip fetch failed (%s); using fallback", exc)
            return self._load_fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
