"""Every Eval Ever (CC BY 4.0) public warehouse collector & model release date builder.

Fetches static Hugging Face Parquet artifacts from ``evaleval/card_backend``:
  - ``warehouse/latest/snapshot_meta.json``
  - ``warehouse/latest/models.parquet`` -> global ``model_release_dates`` dimension table
  - ``warehouse/latest/evals_view.parquet`` -> catalog & native saturation overview
  - ``warehouse/latest/eval_results_view.parquet`` -> dated headline frontier trajectories

License compliance: CC BY 4.0 / MIT only; explicitly skips any forbidden vendor or
non-commercial (CC BY-NC / BenchLM / BenchGap) entries. External outputs contain zero
model names or company names.
"""

from __future__ import annotations

import io
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized, find_forbidden_company_mentions
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    LARGE_DOWNLOAD_TIMEOUT,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    normalize_model_key,
    parse_iso_date,
    sanitize_benchmark_label,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.every_eval_ever")

EEE_ATTRIBUTION = "Every Eval Ever (CC BY 4.0)"
EEE_PUBLIC_URL = "https://huggingface.co/datasets/evaleval/card_backend"
EEE_WAREHOUSE_BASE = (
    "https://huggingface.co/datasets/evaleval/card_backend/resolve/main/warehouse/latest"
)
DEFAULT_EEE_SNAPSHOT_META_URL = f"{EEE_WAREHOUSE_BASE}/snapshot_meta.json"
DEFAULT_EEE_MODELS_URL = f"{EEE_WAREHOUSE_BASE}/models.parquet"
DEFAULT_EEE_EVALS_VIEW_URL = f"{EEE_WAREHOUSE_BASE}/evals_view.parquet"
DEFAULT_EEE_EVAL_RESULTS_URL = f"{EEE_WAREHOUSE_BASE}/eval_results_view.parquet"

MIN_VALID_MODEL_RELEASE_DATE = "2018-01-01"
_SLUG_EMBEDDED_DATE_RE = re.compile(r"(?<!\d)(202[2-9])[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)")

# Upstream EEE models.parquet entries known to carry corrupted release dates predating
# their real public launch by ~5–12 months. Conditional on ``rd < min_valid_date`` so
# any future upstream correction passes automatically without code edits.
_KNOWN_CORRUPTED_MIN_RELEASE_DATES: dict[str, str] = {
    "xai/grok-3": "2025-01-01",
    "x-ai/grok-3": "2025-01-01",
    "xai/grok-3-mini": "2025-01-01",
    "x-ai/grok-3-mini": "2025-01-01",
    "xai/grok-4": "2025-07-01",
    "x-ai/grok-4": "2025-07-01",
    "xai/grok-4-1": "2025-11-01",
    "x-ai/grok-4-1": "2025-11-01",
    "xai/grok-4-1-fast-non": "2025-11-01",
    "x-ai/grok-4-1-fast-non": "2025-11-01",
    "raphgg/test-2.5-72b": "2025-01-01",
}

# Evaluation IDs explicitly excluded due to anomalous scoring, academic-only original media
# terms, non-commercial upstream data licenses (C-Eval LICENSE-DATA), or unrelated game benchmarks.
EXCLUDED_EEE_EVALUATION_IDS: frozenset[str] = frozenset(
    {
        "paperswithcode%2Fswe-bench-pro",
        "paperswithcode%2Fvideo-mme",
        "paperswithcode%2Fvideo%20mme%20v2",
        "paperswithcode%2Fc-eval",
        "vals-ai%2Fcua-bench",
    }
)

# Curated, non-vendor, commercial-safe headline benchmarks in EEE spanning all bands,
# vertical domains (medical / legal / finance), Chinese-native & multilingual coverage,
# and coding/science tracks (intentionally excludes ARC-AGI / LiveBench / tau-bench /
# SWE-bench to avoid overlap with dedicated first-party scrapers).
CURATED_EEE_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "evaluation_id": "vals-ai%2Fhlab",
        "id": "eee_hlab_legal",
        "name": "HLAB Legal",
        "source_label": "Vals AI",
        "track_id": "legal",
        "track_zh": "执业法律推理",
        "track_en": "Legal Reasoning & Practice",
        "release_date": "2025-09-01",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "vals-ai%2Fmedcode",
        "id": "eee_medcode",
        "name": "MedCode",
        "source_label": "Vals AI",
        "track_id": "medical",
        "track_zh": "医疗临床编码",
        "track_en": "Medical Coding",
        "release_date": "2025-07-01",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "llm-stats%2Fhealthbench-hard",
        "id": "eee_healthbench_hard",
        "name": "HealthBench Hard",
        "source_label": "HealthBench / EEE",
        "track_id": "medical_clinical",
        "track_zh": "高难临床医疗对话",
        "track_en": "Hard Clinical Dialogue",
        "release_date": "2025-05-12",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Fscicode",
        "id": "eee_scicode",
        "name": "SciCode",
        "source_label": "SciCode (Legacy)",
        "is_legacy": True,
        "track_id": "scientific_computing",
        "track_zh": "科学计算编程",
        "track_en": "Scientific Coding",
        "release_date": "2024-07-18",
        "km_domain": "Coding_SWE",
    },
    {
        "evaluation_id": "vals-ai%2Ffinance-agent",
        "id": "eee_finance_agent",
        "name": "Finance Agent",
        "source_label": "Vals AI",
        "track_id": "finance",
        "track_zh": "金融分析 Agent",
        "track_en": "Finance Agent",
        "release_date": "2025-05-15",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "vals-ai%2Ffinance-agent-v2",
        "id": "eee_finance_agent_v2",
        "name": "Finance Agent v2",
        "source_label": "Vals AI",
        "track_id": "finance",
        "track_zh": "金融分析 Agent v2",
        "track_en": "Finance Agent v2",
        "release_date": "2026-02-17",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "vals-ai%2Flegal-research-bench",
        "id": "eee_legal_research_bench",
        "name": "Legal Research Bench",
        "source_label": "Vals AI",
        "track_id": "legal",
        "track_zh": "法律检索与研究",
        "track_en": "Legal Research",
        "release_date": "2025-06-01",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "livecodebenchpro%2Flivecodebench-pro",
        "id": "eee_livecodebench_pro",
        "name": "LiveCodeBench Pro",
        "source_label": "LiveCodeBench Pro / EEE",
        "track_id": "competitive_coding",
        "track_zh": "高难算法竞赛编程",
        "track_en": "Competitive Coding (Pro)",
        "release_date": "2025-06-13",
        "km_domain": "Coding_SWE",
    },
    {
        "evaluation_id": "wild%2Fbigcodebench",
        "id": "eee_bigcodebench",
        "name": "BigCodeBench",
        "source_label": "BigCode / EEE",
        "track_id": "coding_engineering",
        "track_zh": "工程库调用编程",
        "track_en": "Practical Library Coding",
        "release_date": "2024-06-23",
        "km_domain": "Coding_SWE",
    },
    {
        "evaluation_id": "vals-ai%2Fterminal-bench-4",
        "id": "eee_terminal_bench_4",
        "name": "Terminal-Bench 4.0",
        "source_label": "Vals AI",
        "track_id": "terminal_agent",
        "track_zh": "终端运维 Agent",
        "track_en": "Terminal Agent",
        "release_date": "2025-05-19",
        "km_domain": "Coding_SWE",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Fhle",
        "id": "eee_hle",
        "name": "Humanity's Last Exam",
        "source_label": "CAIS / Every Eval Ever",
        "track_id": "frontier_research",
        "track_zh": "前沿综合科研",
        "track_en": "Frontier Research",
        "release_date": "2025-01-23",
        "km_domain": "Math_Science",
    },
    {
        "evaluation_id": "paperswithcode%2Fsupergpqa",
        "id": "eee_supergpqa",
        "name": "SuperGPQA",
        "source_label": "SuperGPQA / EEE",
        "track_id": "science_qa",
        "track_zh": "跨学科研究生问答",
        "track_en": "Graduate Multi-Discipline QA",
        "release_date": "2025-02-26",
        "km_domain": "Math_Science",
    },
    {
        "evaluation_id": "llm-stats%2Fosworld-verified",
        "id": "eee_osworld_verified",
        "name": "OSWorld Verified",
        "source_label": "OSWorld",
        "track_id": "desktop_agent",
        "track_zh": "单机桌面 Agent",
        "track_en": "Desktop OS Agent",
        "release_date": "2024-04-11",
        "km_domain": "Agent_OS_Enterprise",
    },
    {
        "evaluation_id": "vals-ai%2Fmmmu",
        "id": "eee_mmmu",
        "name": "MMMU",
        "source_label": "Vals AI",
        "track_id": "multimodal",
        "track_zh": "多模态图文 QA",
        "track_en": "Multimodal QA",
        "release_date": "2023-11-28",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "evaluation_id": "paperswithcode%2Fmmmu-pro",
        "id": "eee_mmmu_pro",
        "name": "MMMU-Pro",
        "source_label": "MMMU-Pro / EEE",
        "track_id": "multimodal_pro",
        "track_zh": "多学科高难视觉推理",
        "track_en": "Hard Multi-Discipline Vision QA",
        "release_date": "2024-09-04",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "evaluation_id": "llm-stats%2Focrbench-v2-zh",
        "id": "eee_ocrbench_v2_zh",
        "name": "OCRBench v2 (ZH)",
        "source_label": "OCRBench v2 / EEE",
        "track_id": "chinese_multimodal_ocr",
        "track_zh": "中文多模态文档 OCR",
        "track_en": "Chinese Multimodal OCR",
        "release_date": "2024-12-31",
        "km_domain": "Abstract_Spatial_MM",
        "language": "zh",
    },
    {
        "evaluation_id": "paperswithcode%2Fmathvista",
        "id": "eee_mathvista",
        "name": "MathVista",
        "source_label": "MathVista / EEE",
        "track_id": "multimodal_math",
        "track_zh": "视觉数学多模态推理",
        "track_en": "Visual Math Reasoning",
        "release_date": "2023-10-03",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "evaluation_id": "paperswithcode%2Fbrowsecomp",
        "id": "eee_browsecomp",
        "name": "BrowseComp",
        "source_label": "Every Eval Ever",
        "track_id": "web_search_agent",
        "track_zh": "深度网页检索 Agent",
        "track_en": "Web Search Agent",
        "release_date": "2025-04-10",
        "km_domain": "Agent_OS_Enterprise",
    },
    {
        "evaluation_id": "paperswithcode%2Fbrowsecomp-zh",
        "id": "eee_browsecomp_zh",
        "name": "BrowseComp-ZH",
        "source_label": "BrowseComp-ZH / EEE",
        "track_id": "chinese_web_search",
        "track_zh": "中文多跳深度检索",
        "track_en": "Chinese Multi-Hop Web Search",
        "release_date": "2025-04-28",
        "km_domain": "Agent_OS_Enterprise",
        "language": "zh",
    },
    {
        "evaluation_id": "global-mmlu-lite%2Fglobal-mmlu-lite",
        "id": "eee_global_mmlu_lite",
        "name": "Global-MMLU-Lite",
        "source_label": "Global-MMLU / EEE",
        "track_id": "multilingual",
        "track_zh": "多语言综合知识",
        "track_en": "Multilingual Knowledge",
        "release_date": "2024-12-04",
        "km_domain": "NLP_Knowledge",
        "language": "multilingual",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Fgpqa",
        "id": "eee_gpqa_diamond",
        "name": "GPQA Diamond",
        "source_label": "Every Eval Ever",
        "track_id": "science_qa",
        "track_zh": "博士科学 QA",
        "track_en": "PhD Science QA",
        "release_date": "2023-11-20",
        "km_domain": "Math_Science",
    },
)

# Additional commercial-safe EEE benchmarks tracked solely for multi-source Kaplan-Meier
# survival analysis (not surfaced in the 4-band saturation table to avoid clutter).
KM_EXTRA_EEE_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "evaluation_id": "vals-ai%2Flegalbench",
        "id": "eee_km_legalbench",
        "name": "LegalBench",
        "source_label": "Vals AI",
        "track_id": "legal",
        "track_zh": "法律综合推理",
        "track_en": "Legal Reasoning",
        "release_date": "2023-08-22",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Flivecodebench",
        "id": "eee_km_livecodebench",
        "name": "LiveCodeBench",
        "source_label": "LiveCodeBench / EEE",
        "track_id": "competitive_coding",
        "track_zh": "防污染算法编程",
        "track_en": "Contamination-Free Coding",
        "release_date": "2024-03-12",
        "km_domain": "Coding_SWE",
    },
    {
        "evaluation_id": "vals-ai%2Fcorp-fin-v2",
        "id": "eee_km_corp_fin_v2",
        "name": "Corp Fin v2",
        "source_label": "Vals AI",
        "track_id": "finance",
        "track_zh": "公司金融分析",
        "track_en": "Corporate Finance v2",
        "release_date": "2025-06-01",
        "km_domain": "Vertical_Domain",
    },
    {
        "evaluation_id": "hf-open-llm-v2%2Fmusr",
        "id": "eee_km_musr",
        "name": "MuSR",
        "source_label": "Open LLM v2 / EEE",
        "track_id": "multistep_reasoning",
        "track_zh": "多步软推理",
        "track_en": "Multistep Soft Reasoning",
        "release_date": "2023-10-24",
        "km_domain": "NLP_Knowledge",
    },
)


def _read_parquet_rows(raw_bytes: bytes, columns: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    buf = io.BytesIO(raw_bytes)
    schema_cols = set(pq.read_schema(buf).names)
    buf.seek(0)
    use_cols = [c for c in columns if c in schema_cols] if columns else None
    tbl = pq.read_table(buf, columns=use_cols)
    return tbl.to_pylist()


def validate_model_release_date(
    model_key: str,
    raw_date: Any,
    *,
    max_date: str,
    min_date: str = MIN_VALID_MODEL_RELEASE_DATE,
) -> tuple[Optional[str], str]:
    """Validate a model release date from ``models.parquet`` against hygiene gates.

    Rejects:
      - unparseable / missing dates
      - future dates (``> max_date``)
      - pre-modern-LLM dates (``< min_date``)
      - ``YYYY-01-01`` year-only placeholder dates
      - known upstream corrupted dates predating real family launches
      - dates conflicting with an explicit ``YYYY-MM-DD`` / ``YYYYMMDD`` token inside ``model_key`` by > 180 days
    """
    rd = parse_iso_date(raw_date)
    if not rd:
        return None, "missing_or_unparseable"
    if rd > max_date:
        return None, "future_date"
    if rd < min_date:
        return None, "pre_2018_date"
    if rd.endswith("-01-01"):
        return None, "placeholder_jan1"

    mk_low = str(model_key or "").strip().lower()
    min_corrupted = _KNOWN_CORRUPTED_MIN_RELEASE_DATES.get(mk_low)
    if min_corrupted and rd < min_corrupted:
        return None, "known_corrupted_date"

    if mk_low:
        m_emb = _SLUG_EMBEDDED_DATE_RE.search(mk_low)
        if m_emb:
            emb_iso = f"{m_emb.group(1)}-{m_emb.group(2)}-{m_emb.group(3)}"
            try:
                emb_d = date.fromisoformat(emb_iso)
                rd_d = date.fromisoformat(rd)
                if abs((rd_d - emb_d).days) > 180:
                    return None, "slug_date_mismatch"
            except ValueError:
                pass

    return rd, ""


def build_model_release_dates_table(
    models_rows: Sequence[Mapping[str, Any]],
    *,
    snapshot_date: Optional[str] = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build global ``model_release_dates`` lookup map (internal) + sanitized aggregate stats.

    Applies strict date hygiene gates (future/pre-2018/Jan-01 placeholder/corrupted dates)
    before indexing. Returns ``(release_dates_map, sanitized_meta)``. The ``release_dates_map``
    contains raw model keys and MUST stay in internal cache/memory — never embed it in external JSON.
    """
    max_d = today_iso(snapshot_date)
    release_map: dict[str, str] = {}
    dated_models = 0
    valid_dates: list[str] = []
    rejected_counts: dict[str, int] = {
        "future_date": 0,
        "pre_2018_date": 0,
        "placeholder_jan1": 0,
        "known_corrupted_date": 0,
        "slug_date_mismatch": 0,
    }

    for row in models_rows:
        if not isinstance(row, Mapping):
            continue
        raw_rd = row.get("release_date")
        if raw_rd is None or str(raw_rd).strip() == "":
            continue
        mk = str(row.get("model_key") or row.get("model_id") or "").strip()
        rd, reason = validate_model_release_date(mk, raw_rd, max_date=max_d)
        if not rd:
            if reason in rejected_counts:
                rejected_counts[reason] += 1
            continue
        dated_models += 1
        valid_dates.append(rd)
        for field in ("model_key", "model_id", "display_name"):
            val = row.get(field)
            if not val:
                continue
            s = str(val).strip()
            if not s:
                continue
            release_map.setdefault(s, rd)
            release_map.setdefault(s.lower(), rd)
            norm = normalize_model_key(s)
            if norm:
                release_map.setdefault(norm, rd)

    total_rejected = sum(rejected_counts.values())
    meta = {
        "total_models_count": len(models_rows),
        "dated_models_count": dated_models,
        "lookup_keys_count": len(release_map),
        "earliest_release_date": min(valid_dates) if valid_dates else None,
        "latest_release_date": max(valid_dates) if valid_dates else None,
        "date_hygiene": {
            "max_allowed_date": max_d,
            "min_allowed_date": MIN_VALID_MODEL_RELEASE_DATE,
            "rejected_future_count": rejected_counts["future_date"],
            "rejected_pre_2018_count": rejected_counts["pre_2018_date"],
            "rejected_placeholder_jan1_count": rejected_counts["placeholder_jan1"],
            "rejected_known_corrupted_count": rejected_counts["known_corrupted_date"],
            "rejected_slug_mismatch_count": rejected_counts["slug_date_mismatch"],
            "total_rejected_count": total_rejected,
        },
    }
    return release_map, meta


def _parse_clean_eval_timestamp(raw_ts: Any, *, max_date: str) -> Optional[str]:
    ts = parse_iso_date(raw_ts)
    if not ts:
        return None
    if ts > max_date or ts < MIN_VALID_MODEL_RELEASE_DATE or ts.endswith("-01-01"):
        return None
    return ts


def parse_eee_rows(
    *,
    models_rows: Sequence[Mapping[str, Any]],
    evals_view_rows: Sequence[Mapping[str, Any]],
    eval_results_rows: Sequence[Mapping[str, Any]],
    snapshot_meta: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse Every Eval Ever warehouse tables into an anonymized P1 summary + internal date map."""
    as_of = today_iso(snapshot_date)
    release_map, dates_meta = build_model_release_dates_table(models_rows, snapshot_date=as_of)

    ev_by_id: dict[str, Mapping[str, Any]] = {}
    for row in evals_view_rows:
        if not isinstance(row, Mapping):
            continue
        eid = str(row.get("evaluation_id") or "").strip()
        if eid and eid not in EXCLUDED_EEE_EVALUATION_IDS:
            ev_by_id[eid] = row

    all_specs = list(CURATED_EEE_BENCHMARKS) + list(KM_EXTRA_EEE_BENCHMARKS)
    wanted_ids = {
        spec["evaluation_id"]
        for spec in all_specs
        if spec["evaluation_id"] not in EXCLUDED_EEE_EVALUATION_IDS
    }
    results_by_eid: dict[str, list[tuple[Optional[str], float]]] = defaultdict(list)

    for row in eval_results_rows:
        if not isinstance(row, Mapping):
            continue
        eid = str(row.get("evaluation_id") or "").strip()
        if eid not in wanted_ids or eid in EXCLUDED_EEE_EVALUATION_IDS:
            continue
        if row.get("is_slice") is True or row.get("is_headline") is False or row.get("lower_is_better") is True:
            continue
        # Defensive check against any forbidden non-commercial collection
        cid = str(row.get("collection_id") or "")
        if cid and find_forbidden_company_mentions(cid, include_hosts=True, include_noncommercial=True):
            continue
        sc = row.get("score_canonical")
        if sc is None:
            sc = row.get("score")
        if not isinstance(sc, (int, float)):
            continue
        mk = str(row.get("model_key") or "").strip()
        mid = str(row.get("model_id") or "").strip()
        rd = (
            release_map.get(mk)
            or release_map.get(mk.lower())
            or release_map.get(mid)
            or release_map.get(mid.lower())
            or _parse_clean_eval_timestamp(row.get("evaluation_timestamp"), max_date=as_of)
        )
        results_by_eid[eid].append((rd, float(sc)))

    def _build_entry(spec: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        eid = spec["evaluation_id"]
        if eid in EXCLUDED_EEE_EVALUATION_IDS:
            return None
        raw_pts = results_by_eid.get(eid) or []
        ev_meta = ev_by_id.get(eid) or {}

        if raw_pts:
            max_raw = max(s for _, s in raw_pts)
            factor = 100.0 if max_raw <= 1.05 else 1.0
            norm_pts = [(d, s * factor) for d, s in raw_pts if 0.0 <= s * factor <= 100.05]
            traj = compute_frontier_trajectory(
                norm_pts, snapshot_date=as_of, window_days=91, is_percentage=True
            )
            peak_sota = traj["peak_sota"]
        else:
            top_raw = ev_meta.get("top_score")
            if not isinstance(top_raw, (int, float)):
                return None
            peak_sota = round(float(top_raw) * (100.0 if float(top_raw) <= 1.05 else 1.0), 2)
            traj = {
                "n_total_points": int(ev_meta.get("scored_models_count") or 0),
                "n_dated_points": 0,
                "earliest_date": None,
                "latest_date": None,
                "peak_sota": peak_sota,
                "peak_date": None,
                "cross_50_date": None,
                "cross_70_date": None,
                "days_50_to_70": None,
                "months_50_to_70": None,
                "sota_3m_ago": None,
                "slope_3m": None,
                "frontier_points": [],
            }

        if peak_sota is None:
            return None

        sat_obj = ev_meta.get("saturation") if isinstance(ev_meta.get("saturation"), Mapping) else {}
        native_sat_index = (
            round(float(sat_obj["index"]), 3)
            if isinstance(sat_obj.get("index"), (int, float))
            else None
        )

        return {
            "id": spec["id"],
            "name": sanitize_benchmark_label(spec["name"]),
            "source_id": "every_eval_ever",
            "source_label": str(spec.get("source_label") or "Every Eval Ever"),
            "is_legacy": bool(spec.get("is_legacy", False)),
            "track_id": spec["track_id"],
            "track_zh": spec["track_zh"],
            "track_en": spec["track_en"],
            "release_date": spec.get("release_date"),
            "km_domain": spec.get("km_domain") or "NLP_Knowledge",
            "language": spec.get("language") or "en",
            "metric_unit": "pct",
            "peak_sota": peak_sota,
            "peak_date": traj["peak_date"],
            "earliest_date": traj["earliest_date"],
            "latest_date": traj["latest_date"],
            "cross_50_date": traj.get("cross_50_date"),
            "cross_70_date": traj.get("cross_70_date"),
            "n_scored_models": int(ev_meta.get("scored_models_count") or traj["n_total_points"]),
            "n_dated_points": traj["n_dated_points"],
            "days_50_to_70": traj["days_50_to_70"],
            "months_50_to_70": traj["months_50_to_70"],
            "sota_3m_ago": traj["sota_3m_ago"],
            "slope_3m_pp": traj["slope_3m"],
            "quadrant": classify_saturation_quadrant(peak_sota),
            "native_saturation_index": native_sat_index,
            "frontier_points": traj["frontier_points"],
        }

    benchmarks: list[dict[str, Any]] = []
    for spec in CURATED_EEE_BENCHMARKS:
        entry = _build_entry(spec)
        if entry is not None:
            benchmarks.append(entry)

    km_extra_benchmarks: list[dict[str, Any]] = []
    for spec in KM_EXTRA_EEE_BENCHMARKS:
        entry = _build_entry(spec)
        if entry is not None:
            km_extra_benchmarks.append(entry)

    meta_in = snapshot_meta if isinstance(snapshot_meta, Mapping) else {}
    warehouse_built = parse_iso_date(meta_in.get("built_at") or meta_in.get("generated_at") or meta_in.get("snapshot_id"))

    latest_dates = [b["latest_date"] for b in benchmarks if b.get("latest_date")]
    payload = {
        "status": "ok" if benchmarks else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "every_eval_ever",
        "source_attribution": EEE_ATTRIBUTION,
        "license": "CC BY 4.0",
        "source_url": EEE_PUBLIC_URL,
        "warehouse_built_date": warehouse_built or as_of,
        "latest_eval_date": max(latest_dates) if latest_dates else (warehouse_built or as_of),
        "catalog_stats": {
            "total_evaluations": len(evals_view_rows),
            "total_eval_results": len(eval_results_rows),
            "curated_benchmarks_count": len(benchmarks),
            "km_extra_benchmarks_count": len(km_extra_benchmarks),
        },
        "model_release_dates_meta": dates_meta,
        "benchmarks": benchmarks,
        "km_extra_benchmarks": km_extra_benchmarks,
    }
    assert_payload_sanitized(payload, context="every_eval_ever summary")
    return payload, release_map


def parse_eee_parquet_bytes(
    *,
    models_bytes: bytes,
    evals_view_bytes: bytes,
    eval_results_bytes: bytes,
    snapshot_meta: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Decode raw EEE Parquet payloads and build the anonymized summary + release date map."""
    models_rows = _read_parquet_rows(
        models_bytes, columns=("model_key", "model_id", "display_name", "release_date")
    )
    evals_view_rows = _read_parquet_rows(
        evals_view_bytes,
        columns=(
            "evaluation_id",
            "canonical_display_name",
            "primary_category",
            "is_slice",
            "scored_models_count",
            "top_score",
            "saturation",
        ),
    )
    eval_results_rows = _read_parquet_rows(
        eval_results_bytes,
        columns=(
            "evaluation_id",
            "model_key",
            "model_id",
            "score",
            "score_canonical",
            "lower_is_better",
            "is_slice",
            "is_headline",
            "evaluation_timestamp",
            "collection_id",
        ),
    )
    return parse_eee_rows(
        models_rows=models_rows,
        evals_view_rows=evals_view_rows,
        eval_results_rows=eval_results_rows,
        snapshot_meta=snapshot_meta,
        snapshot_date=snapshot_date,
    )


class EveryEvalEverScraper:
    """Async collector for Every Eval Ever (CC BY 4.0) warehouse Parquet files with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
        release_dates_cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        eee_cfg = cfg.get("every_eval_ever", {}) or {}
        self.snapshot_meta_url = str(eee_cfg.get("snapshot_meta_url") or DEFAULT_EEE_SNAPSHOT_META_URL)
        self.models_url = str(eee_cfg.get("models_url") or DEFAULT_EEE_MODELS_URL)
        self.evals_view_url = str(eee_cfg.get("evals_view_url") or DEFAULT_EEE_EVALS_VIEW_URL)
        self.eval_results_url = str(eee_cfg.get("eval_results_url") or DEFAULT_EEE_EVAL_RESULTS_URL)
        self.user_agent = str(eee_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = Path(cache_path) if cache_path else out_dir / "cache" / "every_eval_ever_last_ok.json"
        self.release_dates_cache_path = (
            Path(release_dates_cache_path)
            if release_dates_cache_path
            else out_dir / "cache" / "eee_model_release_dates_last_ok.json"
        )
        self.last_model_release_dates: dict[str, str] = {}

    def load_cached_model_release_dates(self) -> dict[str, str]:
        if self.release_dates_cache_path.is_file():
            try:
                loaded = json.loads(self.release_dates_cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return {str(k): str(v) for k, v in loaded.items() if v}
            except (OSError, json.JSONDecodeError):
                pass
        return {}

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        self.last_model_release_dates = self.load_cached_model_release_dates()
        cached = load_json_cache(
            self.cache_path,
            required_key="benchmarks",
            reason=reason,
            snapshot_date=as_of,
        )
        if cached is not None:
            return cached
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "snapshot_date": as_of,
            "source_id": "every_eval_ever",
            "source_attribution": EEE_ATTRIBUTION,
            "license": "CC BY 4.0",
            "source_url": EEE_PUBLIC_URL,
            "warehouse_built_date": None,
            "latest_eval_date": None,
            "catalog_stats": {
                "total_evaluations": 0,
                "total_eval_results": 0,
                "curated_benchmarks_count": 0,
                "km_extra_benchmarks_count": 0,
            },
            "model_release_dates_meta": {
                "total_models_count": 0,
                "dated_models_count": 0,
                "lookup_keys_count": 0,
                "earliest_release_date": None,
                "latest_release_date": None,
            },
            "benchmarks": [],
            "km_extra_benchmarks": [],
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        """Download and parse Every Eval Ever Parquet files, caching both summary and date map."""
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent}
        try:
            meta_bytes = await client.get(self.snapshot_meta_url, headers=headers)
            models_bytes = await client.get(self.models_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            evals_bytes = await client.get(self.evals_view_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            results_bytes = await client.get(self.eval_results_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)

            if not (models_bytes and evals_bytes and results_bytes):
                logger.warning("Every Eval Ever fetch returned missing parquet payload; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            meta_obj = {}
            if meta_bytes:
                try:
                    parsed_meta = json.loads(meta_bytes)
                    if isinstance(parsed_meta, dict):
                        meta_obj = parsed_meta
                except (json.JSONDecodeError, ValueError):
                    pass

            summary, release_map = parse_eee_parquet_bytes(
                models_bytes=models_bytes,
                evals_view_bytes=evals_bytes,
                eval_results_bytes=results_bytes,
                snapshot_meta=meta_obj,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(summary, as_of)
            self.last_model_release_dates = release_map
            if summary.get("status") == "ok":
                save_json_cache(self.cache_path, summary)
                if release_map:
                    save_json_cache(self.release_dates_cache_path, release_map)
            return summary
        except Exception as exc:
            logger.warning("Every Eval Ever fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
