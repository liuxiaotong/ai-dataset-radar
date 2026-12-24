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
import statistics
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from halflife_sanitizer import find_forbidden_company_mentions
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("epoch_benchmarks")

DEFAULT_EPOCH_ZIP_URL = "https://epoch.ai/data/benchmark_data.zip"
EPOCH_ATTRIBUTION = "Epoch AI (CC-BY 4.0)"
SATURATION_THRESHOLD_PCT = 70.0
MAX_CROSSING_STDERR_PCT = 5.0
MIN_CROSSING_SIGMA = 1.5

# Canonical release-year cohort buckets (strict: <2019 never mixed into 2019-2022;
# 2023 & 2024 merged into 2023-2024 to eliminate n=1 single-benchmark cohort noise).
COHORT_SPECS: tuple[tuple[str, str, str, int, int], ...] = (
    ("2019-2022", "2019–2022", "2019–2022", 2019, 2022),
    ("2023-2024", "2023–2024", "2023–2024", 2023, 2024),
    ("2025-2026", "2025–2026", "2025–2026", 2025, 2026),
)

# Commercial data-vendor-owned, non-commercial, or archived/dead CSVs inside Epoch ZIP
# that must NEVER enter external observatory outputs.
EXCLUDED_VENDOR_BENCHMARK_FILES: frozenset[str] = frozenset(
    {
        "gdp_pdf_external.csv",
        "apex_agents_external.csv",
        "deepswe_external.csv",
        "swe_bench_pro_external.csv",
        "swe_bench_pro.csv",
        "the_agent_company_external.csv",
        "bfcl_external.csv",
        "bfcl_v4_external.csv",
        "workarena_external.csv",
        "multi_swe_bench_external.csv",
        "crmarena_external.csv",
        "audiobench_external.csv",
        "maniskill_external.csv",
    }
)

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


def _parse_single_benchmark_csv(
    filename: str,
    text: str,
    *,
    preferred_score_col: Optional[str] = None,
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

    pts: list[tuple[date, float, Optional[float], Optional[float]]] = []
    all_costs: list[tuple[float, float]] = []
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
            rec = _parse_single_benchmark_csv(fn, text)
            if rec is not None:
                parsed_curves.append(rec)

    by_file = {r["file"]: r for r in parsed_curves}
    pct_curves = [r for r in parsed_curves if r["scale"] == "pct"]
    latest_eval_date = max((r["latest_eval_date"] for r in parsed_curves), default=as_of)

    # Join with benchmark_metadata.csv for authoritative release_date & EDI slopes
    joined: list[dict[str, Any]] = []
    pre_2019_excluded: list[dict[str, Any]] = []
    noise_filtered_crossings: list[dict[str, Any]] = []
    meta_by_file: dict[str, dict[str, str]] = {}

    for row in meta_rows:
        sf = (row.get("source_file") or "").strip()
        if not sf:
            continue
        meta_by_file[sf] = row
        if sf not in by_file:
            continue
        curve = by_file[sf]
        if curve["scale"] != "pct":
            continue

        rel = (row.get("release_date") or "").strip()[:10]
        if len(rel) >= 4 and rel[:4].isdigit():
            rel_year = int(rel[:4])
        else:
            rel_year = int(curve["first_date"][:4])

        m_rel_70: Optional[float] = None
        if len(rel) == 10 and curve["cross_70"]:
            try:
                diff = (date.fromisoformat(curve["cross_70"]) - date.fromisoformat(rel)).days / 30.44
                if diff >= 0:
                    m_rel_70 = round(diff, 1)
            except ValueError:
                pass

        raw_bench = (row.get("benchmark") or curve["name"]).strip()
        label = _sanitize_benchmark_label(raw_bench)
        edi_rec = edi_by_name.get(raw_bench.lower()) or edi_by_name.get(label.lower()) or {}

        item = {
            "benchmark": label,
            "file": sf,
            "release_date": rel,
            "release_year": rel_year,
            "peak_sota": curve["peak_sota"],
            "peak_stderr": curve["peak_stderr"],
            "months_30_to_70": curve["months_30_to_70"],
            "months_50_to_70": curve["months_50_to_70"],
            "months_rel_to_70": m_rel_70,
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
            and item["months_50_to_70"] > 0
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

    # Strict release-year cohort statistics (50% -> 70% unified saturation line, stderr-filtered)
    cohorts: list[dict[str, Any]] = []
    for era, label_zh, label_en, yr_start, yr_end in COHORT_SPECS:
        items = [x for x in joined if yr_start <= x["release_year"] <= yr_end]
        m50_70 = sorted(
            x["months_50_to_70"]
            for x in items
            if x["months_50_to_70"] is not None
            and x["months_50_to_70"] > 0
            and x["crossing_50_to_70_reliable"]
        )
        m30_70 = sorted(
            x["months_30_to_70"]
            for x in items
            if x["months_30_to_70"] is not None
            and x["months_30_to_70"] > 0
            and x["crossing_50_to_70_reliable"]
        )
        m_rel_70_vals = sorted(
            x["months_rel_to_70"]
            for x in items
            if x["months_rel_to_70"] is not None and x["crossing_50_to_70_reliable"]
        )
        reached_70 = sum(1 for x in items if x["peak_sota"] >= SATURATION_THRESHOLD_PCT)
        cohorts.append(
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
            }
        )

    baseline_cohort = next((c for c in cohorts if c["era"] == "2019-2022"), None)
    latest_cohort = next((c for c in cohorts if c["era"] == "2025-2026"), None)
    base_med = baseline_cohort["median_months_50_to_70"] if baseline_cohort else None
    latest_med = latest_cohort["median_months_50_to_70"] if latest_cohort else None
    compression_pct = (
        round((1.0 - latest_med / base_med) * 100.0, 1)
        if (base_med and latest_med and base_med > 0)
        else None
    )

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

    # Recently saturated 2025-2026 benchmarks (reached >=70% with statistically reliable 50->70)
    newly_saturated = [
        {
            "name": x["benchmark"],
            "release_date": x["release_date"],
            "peak_sota": x["peak_sota"],
            "peak_stderr": x["peak_stderr"],
            "months_50_to_70": x["months_50_to_70"],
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
        and x["months_50_to_70"] > 0
        and x["crossing_50_to_70_reliable"]
    ]
    newly_saturated.sort(key=lambda item: (item["months_50_to_70"], item["name"]))

    # Active (non-superseded) benchmarks with Epoch 4PL IRT EDI & slope for quadrant scatter plot
    edi_benchmarks = [
        {
            "name": x["benchmark"],
            "file": x["file"],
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
            "crossing_50_to_70_reliable": x["crossing_50_to_70_reliable"],
            "cost_summary": x["cost_summary"],
            "latest_eval_date": x["latest_eval_date"],
            "superseded_by": x["superseded_by"],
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
        "frontier_eci_latest": frontier_eci_latest,
        "pre_2019_excluded": pre_2019_excluded,
        "cohorts": cohorts,
        "headline_metrics": {
            "saturation_threshold_pct": SATURATION_THRESHOLD_PCT,
            "latest_era": "2025-2026",
            "latest_median_months_50_to_70": latest_med,
            "latest_sample_size": latest_cohort["n_50_to_70"] if latest_cohort else 0,
            "baseline_era": "2019-2022",
            "baseline_median_months_50_to_70": base_med,
            "baseline_sample_size": baseline_cohort["n_50_to_70"] if baseline_cohort else 0,
            "compression_pct": compression_pct,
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
        client = self._http or AsyncHTTPClient()
        try:
            raw = await client.get(
                self.url,
                headers={"User-Agent": self.user_agent, "Accept": "application/zip, */*"},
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
