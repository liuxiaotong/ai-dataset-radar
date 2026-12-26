"""Stanford MedHELM clinical medical benchmark static collector (Apache 2.0).

Fetches Stanford CRFM MedHELM public static artifacts (zero Playwright, zero LLM, zero auth):
  1. Dynamic version discovery: ``https://crfm.stanford.edu/helm/medhelm/latest/config.js``
     extracting ``window.RELEASE`` (e.g. ``v4.0.0``) and ``window.BENCHMARK_OUTPUT_BASE_URL``.
  2. Public GCS release JSONs under ``releases/{RELEASE}/``:
       - ``summary.json`` (official release version & publish date)
       - ``schema.json`` (official model catalog with verified model release dates)
       - ``groups/medhelm_scenarios.json`` (clinical scenario accuracy table)

Metric & compliance hygiene (D3-5=A):
  - ``stanford-crfm/helm`` is Apache 2.0 and MedHELM public benchmark outputs are openly
    accessible for exploration and study.
  - Strictly excludes non-percentage columns: ``Mean win rate`` (relative pairwise metric)
    and ``Jury Score`` columns (1–5 Likert judge rubric) are NEVER mixed into 0–100%
    saturation bands or Kaplan-Meier survival pools.
  - Only absolute 0–1 accuracy / EM clinical benchmarks with individually verified
    commercial-safe upstream licenses (CC BY-SA 4.0, CC BY 4.0, Apache 2.0, MIT) are curated.
  - Note on MedXpertQA (MIT): upstream official site ``medxpertqa.github.io`` froze at
    2025-01 models (17 entries), so it is intentionally not scraped as live 2026 SOTA.
  - Strictly anonymized: zero model or organization names in external outputs.
"""

from __future__ import annotations

import asyncio
import math
import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_external_clean
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    LARGE_DOWNLOAD_TIMEOUT,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    parse_iso_date,
    sanitize_benchmark_label,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.medhelm")

MEDHELM_ATTRIBUTION = "Stanford MedHELM (Apache 2.0)"
MEDHELM_LICENSE = "Apache 2.0"
MEDHELM_LICENSE_ZH = "Apache 2.0"
MEDHELM_LICENSE_STATUS = "stated"
MEDHELM_PUBLIC_URL = "https://crfm.stanford.edu/helm/medhelm/latest/"
DEFAULT_MEDHELM_CONFIG_JS_URL = "https://crfm.stanford.edu/helm/medhelm/latest/config.js"
DEFAULT_MEDHELM_OUTPUT_BASE = (
    "https://storage.googleapis.com/crfm-helm-public/medhelm/benchmark_output/"
)
DEFAULT_MEDHELM_FALLBACK_RELEASE = "v4.0.0"

MIN_VALID_DATE = "2018-01-01"
_CONFIG_RELEASE_RE = re.compile(r'window\.RELEASE\s*=\s*["\']([^"\']+)["\']')
_CONFIG_BASE_URL_RE = re.compile(r'window\.BENCHMARK_OUTPUT_BASE_URL\s*=\s*["\']([^"\']+)["\']')

# Curated absolute-percentage clinical benchmarks in MedHELM with verified commercial-safe licenses.
CURATED_MEDHELM_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "id": "medhelm_medcalc_bench",
        "name": "MedCalc-Bench",
        "column_prefix": "MedCalc-Bench",
        "release_date": "2024-06-17",
        "upstream_license": "CC BY-SA 4.0",
        "clinical_category": "Clinical Decision Support",
        "track_id": "medical_calculation",
        "track_zh": "临床医学数值计算",
        "track_en": "Clinical Medical Calculation",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_ehrsql",
        "name": "EHRSQL",
        "column_prefix": "EHRSQL",
        "release_date": "2022-10-18",
        "upstream_license": "CC BY 4.0",
        "clinical_category": "Medical Research Assistance",
        "track_id": "clinical_ehr_sql",
        "track_zh": "电子病历 SQL 临床检索",
        "track_en": "Clinical EHR SQL Querying",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_medec",
        "name": "MEDEC",
        "column_prefix": "Medec",
        "release_date": "2024-12-20",
        "upstream_license": "CC BY 4.0",
        "clinical_category": "Clinical Decision Support",
        "track_id": "clinical_error_detection",
        "track_zh": "临床病历纠错检测",
        "track_en": "Clinical Note Error Detection",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_ehrshot",
        "name": "EHRSHOT",
        "column_prefix": "EHRSHOT",
        "release_date": "2023-06-30",
        "upstream_license": "Apache 2.0",
        "clinical_category": "Clinical Decision Support",
        "track_id": "clinical_ehr_prediction",
        "track_zh": "纵向电子病历临床预测",
        "track_en": "Longitudinal EHR Prediction",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_pubmedqa",
        "name": "PubMedQA",
        "column_prefix": "PubMedQA",
        "release_date": "2019-09-13",
        "upstream_license": "MIT",
        "clinical_category": "Medical Research Assistance",
        "track_id": "biomedical_qa",
        "track_zh": "生物医学文献问答",
        "track_en": "Biomedical Literature QA",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_medqa",
        "name": "MedQA",
        "column_prefix": "MedQA",
        "release_date": "2020-09-28",
        "upstream_license": "MIT",
        "clinical_category": "Clinical Decision Support",
        "track_id": "medical_licensing_qa",
        "track_zh": "临床执业医师问答",
        "track_en": "Clinical Licensing Exam QA",
        "km_domain": "Vertical_Domain",
    },
    {
        "id": "medhelm_medmcqa",
        "name": "MedMCQA",
        "column_prefix": "MedMCQA",
        "release_date": "2022-03-28",
        "upstream_license": "MIT",
        "clinical_category": "Clinical Decision Support",
        "track_id": "medical_exam_qa",
        "track_zh": "医学多学科诊断问答",
        "track_en": "Medical Multi-Choice QA",
        "km_domain": "Vertical_Domain",
    },
)


def parse_medhelm_config_js(
    js_text: Optional[str],
    *,
    fallback_release: str = DEFAULT_MEDHELM_FALLBACK_RELEASE,
    fallback_base_url: str = DEFAULT_MEDHELM_OUTPUT_BASE,
) -> tuple[str, str]:
    """Extract ``(release, benchmark_output_base_url)`` from MedHELM ``config.js``."""
    raw = str(js_text or "")
    m_rel = _CONFIG_RELEASE_RE.search(raw)
    m_base = _CONFIG_BASE_URL_RE.search(raw)
    release = m_rel.group(1).strip() if m_rel else fallback_release
    base_url = m_base.group(1).strip() if m_base else fallback_base_url
    if not base_url.endswith("/"):
        base_url += "/"
    return release, base_url


def validate_medhelm_date(
    raw_date: Any,
    *,
    max_date: str,
    min_date: str = MIN_VALID_DATE,
) -> tuple[Optional[str], str]:
    """Validate a MedHELM model release date against dirty-date hygiene rules."""
    iso = parse_iso_date(raw_date)
    if not iso:
        return None, "missing_or_unparseable"
    try:
        date.fromisoformat(iso)
    except ValueError:
        return None, "missing_or_unparseable"
    if iso > max_date:
        return None, "future_date"
    if iso < min_date:
        return None, "pre_2018_date"
    if iso.endswith("-01-01"):
        return None, "placeholder_jan1"
    return iso, ""


def _is_non_pct_column(header_label: str) -> bool:
    low = str(header_label or "").strip().lower()
    return (
        "mean win rate" in low
        or "win rate" in low
        or "jury score" in low
        or low in ("model", "")
    )


def _validate_pct_cell(raw_val: Any) -> tuple[Optional[float], str]:
    """Validate an absolute 0..1 accuracy/EM cell and convert to 0..100%."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return None, "non_numeric"
    val = float(raw_val)
    if not math.isfinite(val):
        return None, "non_finite"
    # MedHELM EM / Accuracy / F1 columns are strictly 0..1 ratios (1..5 Jury Scores excluded)
    if val < 0.0 or val > 1.0001:
        return None, "out_of_range"
    return round(min(100.0, val * 100.0), 2), ""


def parse_medhelm_payloads(
    *,
    scenarios_tables: Any,
    schema_obj: Optional[Mapping[str, Any]] = None,
    summary_obj: Optional[Mapping[str, Any]] = None,
    release_version: str = DEFAULT_MEDHELM_FALLBACK_RELEASE,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse Stanford MedHELM ``groups/medhelm_scenarios.json`` + ``schema.json`` into anonymized stats."""
    as_of = today_iso(snapshot_date)
    hygiene: dict[str, int] = {
        "excluded_non_pct_columns_count": 0,
        "rejected_future_date_count": 0,
        "rejected_pre_2018_count": 0,
        "rejected_placeholder_jan1_count": 0,
        "rejected_unparseable_date_count": 0,
        "rejected_out_of_range_score_count": 0,
        "rejected_non_finite_score_count": 0,
    }

    # Build internal-only model display_name -> clean release_date lookup (NEVER emitted externally)
    model_dates: dict[str, str] = {}
    if isinstance(schema_obj, Mapping):
        for m in schema_obj.get("models") or []:
            if not isinstance(m, Mapping):
                continue
            raw_rd = m.get("release_date")
            clean_rd, reason = validate_medhelm_date(raw_rd, max_date=as_of)
            if not clean_rd:
                if raw_rd not in (None, ""):
                    if reason == "future_date":
                        hygiene["rejected_future_date_count"] += 1
                    elif reason == "pre_2018_date":
                        hygiene["rejected_pre_2018_count"] += 1
                    elif reason == "placeholder_jan1":
                        hygiene["rejected_placeholder_jan1_count"] += 1
                    else:
                        hygiene["rejected_unparseable_date_count"] += 1
                continue
            for key_field in ("display_name", "name"):
                val = str(m.get(key_field) or "").strip()
                if val:
                    model_dates[val] = clean_rd
                    model_dates[val.lower()] = clean_rd

    # Locate the primary Accuracy table
    acc_table: Optional[Mapping[str, Any]] = None
    if isinstance(scenarios_tables, list):
        for tbl in scenarios_tables:
            if isinstance(tbl, Mapping) and str(tbl.get("title") or "").strip().lower() == "accuracy":
                acc_table = tbl
                break
        if acc_table is None and scenarios_tables and isinstance(scenarios_tables[0], Mapping):
            acc_table = scenarios_tables[0]

    headers: list[str] = []
    rows: list[Any] = []
    if isinstance(acc_table, Mapping):
        headers = [
            str(h.get("value") or "").strip() if isinstance(h, Mapping) else str(h or "").strip()
            for h in (acc_table.get("header") or [])
        ]
        rows = list(acc_table.get("rows") or [])

    # Audit non-percentage columns (Mean win rate & 1-5 Jury Score) strictly excluded
    for col_idx, h_lbl in enumerate(headers):
        if col_idx == 0:
            continue
        if _is_non_pct_column(h_lbl):
            hygiene["excluded_non_pct_columns_count"] += 1

    # Map curated clinical benchmarks to their exact column index (never matching Jury Score / win rate)
    col_by_spec_id: dict[str, int] = {}
    for spec in CURATED_MEDHELM_BENCHMARKS:
        prefix_low = str(spec["column_prefix"]).strip().lower()
        for col_idx, h_lbl in enumerate(headers):
            if col_idx == 0 or _is_non_pct_column(h_lbl):
                continue
            h_low = h_lbl.lower()
            if h_low == prefix_low or h_low.startswith(prefix_low + " -") or h_low.startswith(prefix_low + " "):
                col_by_spec_id[spec["id"]] = col_idx
                break

    release_ver = str((summary_obj or {}).get("release") or release_version or DEFAULT_MEDHELM_FALLBACK_RELEASE)
    release_pub_date = parse_iso_date((summary_obj or {}).get("date"))

    benchmarks: list[dict[str, Any]] = []
    for spec in CURATED_MEDHELM_BENCHMARKS:
        col_idx = col_by_spec_id.get(spec["id"])
        if col_idx is None:
            continue
        pts: list[tuple[Optional[str], float]] = []
        for row in rows:
            if not isinstance(row, list) or col_idx >= len(row):
                continue
            first_cell = row[0]
            model_disp = (
                str(first_cell.get("value") or "").strip()
                if isinstance(first_cell, Mapping)
                else str(first_cell or "").strip()
            )
            cell = row[col_idx]
            raw_v = cell.get("value") if isinstance(cell, Mapping) else cell
            if raw_v is None:
                continue
            pct_v, sc_reason = _validate_pct_cell(raw_v)
            if pct_v is None:
                if sc_reason == "out_of_range":
                    hygiene["rejected_out_of_range_score_count"] += 1
                elif sc_reason == "non_finite":
                    hygiene["rejected_non_finite_score_count"] += 1
                continue
            rd = model_dates.get(model_disp) or model_dates.get(model_disp.lower())
            if not rd:
                # Fallback: attempt to extract clean date embedded in display name (e.g. "(2025-08-07)")
                rd_cand, _ = validate_medhelm_date(model_disp, max_date=as_of)
                rd = rd_cand
            pts.append((rd, pct_v))

        if not pts:
            continue
        traj = compute_frontier_trajectory(
            pts, snapshot_date=as_of, window_days=91, is_percentage=True
        )
        peak = traj["peak_sota"]
        if peak is None:
            continue
        latest_d = traj["latest_date"]
        note_zh = (
            f"Stanford MedHELM {release_ver}（公开榜模型截至 {latest_d[:7]}）"
            if latest_d
            else f"Stanford MedHELM {release_ver}"
        )
        note_en = (
            f"Stanford MedHELM {release_ver} (public runs through {latest_d[:7]})"
            if latest_d
            else f"Stanford MedHELM {release_ver}"
        )
        benchmarks.append(
            {
                "id": spec["id"],
                "name": sanitize_benchmark_label(spec["name"]),
                "source_id": "medhelm",
                "source_label": f"Stanford MedHELM {release_ver}",
                "clinical_category": spec["clinical_category"],
                "track_id": spec["track_id"],
                "track_zh": spec["track_zh"],
                "track_en": spec["track_en"],
                "release_date": spec["release_date"],
                "upstream_license": spec["upstream_license"],
                "km_domain": spec["km_domain"],
                "metric_unit": "pct",
                "peak_sota": peak,
                "peak_date": traj["peak_date"],
                "earliest_date": traj["earliest_date"],
                "latest_date": latest_d,
                "cross_50_date": traj.get("cross_50_date"),
                "cross_70_date": traj.get("cross_70_date"),
                "n_scored_models": traj["n_total_points"],
                "n_dated_points": traj["n_dated_points"],
                "days_50_to_70": traj["days_50_to_70"],
                "months_50_to_70": traj["months_50_to_70"],
                "sota_3m_ago": traj["sota_3m_ago"],
                "slope_3m_pp": traj["slope_3m"],
                "quadrant": classify_saturation_quadrant(peak),
                "note_zh": note_zh,
                "note_en": note_en,
                "frontier_points": traj["frontier_points"],
            }
        )

    latest_dates = [b["latest_date"] for b in benchmarks if b.get("latest_date")]
    payload: dict[str, Any] = {
        "status": "ok" if benchmarks else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "medhelm",
        "source_attribution": MEDHELM_ATTRIBUTION,
        "license": MEDHELM_LICENSE,
        "license_zh": MEDHELM_LICENSE_ZH,
        "license_status": MEDHELM_LICENSE_STATUS,
        "source_url": MEDHELM_PUBLIC_URL,
        "release_version": release_ver,
        "release_published_date": release_pub_date,
        "latest_eval_date": max(latest_dates) if latest_dates else release_pub_date,
        "models_evaluated_count": len(rows),
        "total_scenario_columns": max(0, len(headers) - 1),
        "benchmarks_count": len(benchmarks),
        "hygiene_stats": hygiene,
        "benchmarks": benchmarks,
    }
    assert_payload_external_clean(payload, context="medhelm summary")
    return payload


class MedHELMScraper:
    """Async collector for Stanford MedHELM static GCS JSONs with dynamic config.js discovery."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        mh_cfg = cfg.get("medhelm", {}) or {}
        self.config_js_url = str(mh_cfg.get("config_js_url") or DEFAULT_MEDHELM_CONFIG_JS_URL)
        self.fallback_base_url = str(
            mh_cfg.get("benchmark_output_base_url") or DEFAULT_MEDHELM_OUTPUT_BASE
        )
        self.fallback_release = str(
            mh_cfg.get("fallback_release") or DEFAULT_MEDHELM_FALLBACK_RELEASE
        )
        self.user_agent = str(mh_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "medhelm_last_ok.json"
        )

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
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
            "source_id": "medhelm",
            "source_attribution": MEDHELM_ATTRIBUTION,
            "license": MEDHELM_LICENSE,
            "license_zh": MEDHELM_LICENSE_ZH,
            "license_status": MEDHELM_LICENSE_STATUS,
            "source_url": MEDHELM_PUBLIC_URL,
            "release_version": "",
            "latest_eval_date": None,
            "models_evaluated_count": 0,
            "benchmarks_count": 0,
            "benchmarks": [],
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent}
        try:
            cfg_js = await client.get_text(self.config_js_url, headers=headers)
            release, base_url = parse_medhelm_config_js(
                cfg_js,
                fallback_release=self.fallback_release,
                fallback_base_url=self.fallback_base_url,
            )
            rel_base = f"{base_url}releases/{release}"
            json_headers = {**headers, "Accept": "application/json"}

            summary_obj, schema_obj, scenarios_obj = await asyncio.gather(
                client.get_json(f"{rel_base}/summary.json", headers=json_headers),
                client.get_json(f"{rel_base}/schema.json", headers=json_headers),
                client.get_json(f"{rel_base}/groups/medhelm_scenarios.json", headers=json_headers),
            )
            if not isinstance(scenarios_obj, list) or not scenarios_obj:
                logger.warning("MedHELM scenarios JSON fetch failed; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            parsed = parse_medhelm_payloads(
                scenarios_tables=scenarios_obj,
                schema_obj=schema_obj if isinstance(schema_obj, Mapping) else None,
                summary_obj=summary_obj if isinstance(summary_obj, Mapping) else None,
                release_version=release,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("MedHELM fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
