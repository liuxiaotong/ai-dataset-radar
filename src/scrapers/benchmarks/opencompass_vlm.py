"""OpenCompass / VLMEvalKit commercial-safe Chinese & multimodal benchmark collector.

Fetches public static JSON feeds (zero Playwright, zero LLM, zero auth):
  1. Dynamic discovery via OpenCompass Rank public endpoint
     (``POST https://rank.opencompass.org.cn/gw/opencompass-be/api/v1/rank/listRankTableAvailableMonths``)
     pointing to static CDN JSONs on ``https://cdn.opencompass.org.cn/``:
       - Multimodal official table (``assets/mm-rank/mmlb-data.REALTIME.*.json``)
       - Multimodal reasoning table (``assets/mmreason-rank/mathlb-data.REALTIME.*.json``)
  2. VLMEvalKit official OpenVLM leaderboard JSON
     (``http://opencompass.openxlab.space/assets/OpenVLM.json``) supplying Chinese-native
     multimodal benchmarks (``MMBench_TEST_CN_V11``, ``CCBench``) and full historical
     time series (2023-10 onward).

License & compliance audit (D3-5=A, verified 2026-12-26):
  - Frameworks ``open-compass/VLMEvalKit`` and ``open-compass/opencompass`` are Apache 2.0;
    leaderboard aggregate data terms are marked ``partial_unverified`` (no blanket license).
  - ONLY individually license-verified, commercial-safe benchmarks are allowlisted:
      * MMBench-CN v1.1 (CC BY 4.0 / Apache 2.0) — Chinese-native multimodal
      * CCBench (CC BY 4.0 / Apache 2.0) — Chinese-native cultural multimodal
      * OCRBench (MIT; 0–1000 score normalized ÷10 to 0–100%)
      * HallusionBench (BSD-3-Clause)
      * MMVet (Apache 2.0)
      * BLINK (Apache 2.0)
      * MathVision (MIT)
  - Explicitly EXCLUDED due to non-commercial / restricted / unstated data licenses:
      * Chinese-SimpleQA (HF dataset card declares non-commercial SA 4.0)
      * C-Eval (upstream LICENSE-DATA declares non-commercial SA 4.0)
      * CMMLU (upstream README declares non-commercial SA 4.0)
      * RealWorldQA (CC BY-ND 4.0 no-derivatives)
      * Video-MME (academic-only original media)
      * MMStar / MMT-Bench (upstream dataset license unstated)
      * MMMU_VAL / MathVista (already tracked via Every Eval Ever to avoid duplicates)
  - Strictly anonymized: zero model or organization names in external outputs.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import re
from collections import defaultdict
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
    sanitize_benchmark_label,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.opencompass_vlm")

OC_ATTRIBUTION = "OpenCompass / VLMEvalKit (Apache 2.0 framework; commercial-safe subsets)"
OC_LICENSE = "Apache 2.0 (framework; commercial-safe subsets only; leaderboard data terms unverified)"
OC_LICENSE_ZH = "Apache 2.0（框架；仅可商用子集，排行榜聚合数据条款待核实）"
OC_LICENSE_STATUS = "partial_unverified"
OC_PUBLIC_URL = "https://rank.opencompass.org.cn/leaderboard-multimodal"
OC_RANK_MONTHS_URL = (
    "https://rank.opencompass.org.cn/gw/opencompass-be/api/v1/rank/listRankTableAvailableMonths"
)
OC_CDN_BASE_URL = "https://cdn.opencompass.org.cn/"
DEFAULT_MMLB_FALLBACK_URL = (
    "https://cdn.opencompass.org.cn/assets/mm-rank/mmlb-data.REALTIME.20260903.json"
)
DEFAULT_MATHLB_FALLBACK_URL = (
    "https://cdn.opencompass.org.cn/assets/mmreason-rank/mathlb-data.REALTIME.20251125.json"
)
DEFAULT_OPENVLM_URL = "http://opencompass.openxlab.space/assets/OpenVLM.json"

MIN_VALID_DATE = "2018-01-01"
_SLASH_OR_DASH_DATE_RE = re.compile(r"^(20\d{2})[-/](\d{1,2})[-/](\d{1,2})")

# Allowlist of individually license-verified, commercial-safe Chinese & multimodal benchmarks.
CURATED_OPENCOMPASS_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "id": "oc_mmbench_cn",
        "name": "MMBench-CN v1.1",
        "openvlm_dataset": "MMBench_TEST_CN_V11",
        "openvlm_field": "Overall",
        "mmlb_key": None,
        "mathlb_key": None,
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2023-07-13",
        "upstream_license": "CC BY 4.0 / Apache 2.0",
        "language": "zh",
        "track_id": "chinese_multimodal",
        "track_zh": "中文原生多模态理解",
        "track_en": "Chinese-Native Multimodal QA",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_ccbench",
        "name": "CCBench",
        "openvlm_dataset": "CCBench",
        "openvlm_field": "Overall",
        "mmlb_key": None,
        "mathlb_key": None,
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2023-10-01",
        "upstream_license": "CC BY 4.0 / Apache 2.0",
        "language": "zh",
        "track_id": "chinese_culture_multimodal",
        "track_zh": "中文文化多模态推理",
        "track_en": "Chinese Culture Multimodal",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_ocrbench",
        "name": "OCRBench",
        "openvlm_dataset": "OCRBench",
        "openvlm_field": "Final Score",
        "mmlb_key": "OCRBench",
        "mathlb_key": None,
        "raw_max": 1000.0,
        "divisor": 10.0,
        "release_date": "2023-05-03",
        "upstream_license": "MIT",
        "language": "bilingual_zh_en",
        "track_id": "multimodal_ocr",
        "track_zh": "多模态文档与场景 OCR",
        "track_en": "Multimodal Document & Scene OCR",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_hallusionbench",
        "name": "HallusionBench",
        "openvlm_dataset": "HallusionBench",
        "openvlm_field": "Overall",
        "mmlb_key": "HallusionBench",
        "mathlb_key": None,
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2023-10-22",
        "upstream_license": "BSD-3-Clause",
        "language": "en",
        "track_id": "visual_hallucination",
        "track_zh": "视觉幻觉与错觉推理",
        "track_en": "Visual Illusion & Hallucination",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_mmvet",
        "name": "MMVet",
        "openvlm_dataset": "MMVet",
        "openvlm_field": "Overall",
        "mmlb_key": "MMVet",
        "mathlb_key": None,
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2023-08-04",
        "upstream_license": "Apache 2.0",
        "language": "en",
        "track_id": "multimodal_integrated",
        "track_zh": "综合多模态能力评测",
        "track_en": "Integrated Multimodal Capabilities",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_blink",
        "name": "BLINK",
        "openvlm_dataset": "BLINK",
        "openvlm_field": "Overall",
        "mmlb_key": None,
        "mathlb_key": None,
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2024-04-18",
        "upstream_license": "Apache 2.0",
        "language": "en",
        "track_id": "visual_perception",
        "track_zh": "细粒度视觉感知",
        "track_en": "Fine-Grained Visual Perception",
        "km_domain": "Abstract_Spatial_MM",
    },
    {
        "id": "oc_mathvision",
        "name": "MathVision",
        "openvlm_dataset": None,
        "openvlm_field": None,
        "mmlb_key": None,
        "mathlb_key": "MathVision",
        "raw_max": 100.0,
        "divisor": 1.0,
        "release_date": "2024-02-22",
        "upstream_license": "MIT",
        "language": "en",
        "track_id": "multimodal_math",
        "track_zh": "多模态竞赛数学推理",
        "track_en": "Visual Competition Math",
        "km_domain": "Abstract_Spatial_MM",
    },
)


def _decode_json_bytes(raw: Optional[bytes]) -> Optional[Any]:
    if not raw:
        return None
    buf = raw
    if len(buf) >= 2 and buf[:2] == b"\x1f\x8b":
        try:
            buf = gzip.decompress(buf)
        except OSError:
            return None
    try:
        return json.loads(buf.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None


def validate_opencompass_date(
    raw_date: Any,
    *,
    max_date: str,
    min_date: str = MIN_VALID_DATE,
) -> tuple[Optional[str], str]:
    """Validate an OpenCompass / OpenVLM date token against dirty-date hygiene rules.

    Parses ``YYYY/M/D``, ``YYYY/MM/DD``, and ``YYYY-MM-DD``. Rejects unparseable strings,
    future dates (``> max_date``), pre-2018 dates, and ``YYYY-01-01`` year-only placeholders.
    """
    if raw_date is None:
        return None, "missing_or_unparseable"
    txt = str(raw_date).strip()
    if not txt:
        return None, "missing_or_unparseable"
    m = _SLASH_OR_DASH_DATE_RE.match(txt)
    if not m:
        return None, "missing_or_unparseable"
    try:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        iso = date(yr, mo, dy).isoformat()
    except ValueError:
        return None, "missing_or_unparseable"
    if iso > max_date:
        return None, "future_date"
    if iso < min_date:
        return None, "pre_2018_date"
    if iso.endswith("-01-01"):
        return None, "placeholder_jan1"
    return iso, ""


def validate_opencompass_score(
    raw_val: Any,
    *,
    raw_max: float = 100.0,
    divisor: float = 1.0,
) -> tuple[Optional[float], str]:
    """Validate and normalize an OpenCompass benchmark score into ``[0.0, 100.0]``."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return None, "non_numeric"
    val = float(raw_val)
    if not math.isfinite(val):
        return None, "non_finite"
    if val < 0.0 or val > raw_max + 1e-6:
        return None, "out_of_range"
    pct = val / float(divisor) if divisor > 0 else val
    if pct < 0.0 or pct > 100.0 + 1e-6:
        return None, "out_of_range"
    return round(min(100.0, pct), 2), ""


def extract_latest_cdn_file_from_months_response(
    resp_obj: Any,
    *,
    cdn_base_url: str = OC_CDN_BASE_URL,
) -> Optional[str]:
    """Extract the newest ``fileName`` URL from ``listRankTableAvailableMonths`` JSON."""
    if not isinstance(resp_obj, Mapping):
        return None
    items = resp_obj.get("data")
    if not isinstance(items, list) or not items:
        return None
    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        fname = str(entry.get("fileName") or "").strip().lstrip("/")
        if fname.endswith(".json"):
            return f"{cdn_base_url.rstrip('/')}/{fname}"
    return None


def parse_opencompass_vlm_payloads(
    *,
    openvlm_obj: Optional[Mapping[str, Any]] = None,
    mmlb_obj: Optional[Mapping[str, Any]] = None,
    mathlb_obj: Optional[Mapping[str, Any]] = None,
    mmlb_url: str = "",
    mathlb_url: str = "",
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse OpenCompass / VLMEvalKit static JSONs into anonymized benchmark trajectories."""
    as_of = today_iso(snapshot_date)
    hygiene: dict[str, int] = {
        "rejected_future_date_count": 0,
        "rejected_pre_2018_count": 0,
        "rejected_placeholder_jan1_count": 0,
        "rejected_unparseable_date_count": 0,
        "rejected_out_of_range_score_count": 0,
        "rejected_non_finite_score_count": 0,
    }
    pts_by_id: dict[str, list[tuple[Optional[str], float]]] = defaultdict(list)
    feeds_loaded: list[str] = []
    models_scanned = 0

    def _record_date_rejection(reason: str) -> None:
        if reason == "future_date":
            hygiene["rejected_future_date_count"] += 1
        elif reason == "pre_2018_date":
            hygiene["rejected_pre_2018_count"] += 1
        elif reason == "placeholder_jan1":
            hygiene["rejected_placeholder_jan1_count"] += 1
        elif reason:
            hygiene["rejected_unparseable_date_count"] += 1

    def _record_score_rejection(reason: str) -> None:
        if reason == "out_of_range":
            hygiene["rejected_out_of_range_score_count"] += 1
        elif reason == "non_finite":
            hygiene["rejected_non_finite_score_count"] += 1

    # 1. VLMEvalKit OpenVLM.json (full historical matrix incl. Chinese MMBench-CN & CCBench)
    if isinstance(openvlm_obj, Mapping) and isinstance(openvlm_obj.get("results"), Mapping):
        feeds_loaded.append("openvlm_json")
        for rec in openvlm_obj["results"].values():
            if not isinstance(rec, Mapping):
                continue
            models_scanned += 1
            meta = rec.get("META") if isinstance(rec.get("META"), Mapping) else {}
            clean_dt, dt_reason = validate_opencompass_date(meta.get("Time"), max_date=as_of)
            if dt_reason and meta.get("Time") not in (None, ""):
                _record_date_rejection(dt_reason)
            for spec in CURATED_OPENCOMPASS_BENCHMARKS:
                ov_key = spec.get("openvlm_dataset")
                if not ov_key:
                    continue
                b_obj = rec.get(ov_key)
                if not isinstance(b_obj, Mapping):
                    continue
                raw_sc = b_obj.get(spec["openvlm_field"])
                if raw_sc is None:
                    continue
                sc, sc_reason = validate_opencompass_score(
                    raw_sc, raw_max=float(spec["raw_max"]), divisor=float(spec["divisor"])
                )
                if sc is None:
                    _record_score_rejection(sc_reason)
                    continue
                pts_by_id[spec["id"]].append((clean_dt, sc))

    # 2. OpenCompass Rank Multimodal official CDN table (live 2026 updates)
    if isinstance(mmlb_obj, Mapping) and isinstance(mmlb_obj.get("Main"), list):
        feeds_loaded.append("compass_mm_rank")
        for row in mmlb_obj["Main"]:
            if not isinstance(row, Mapping):
                continue
            models_scanned += 1
            clean_dt, dt_reason = validate_opencompass_date(row.get("Time"), max_date=as_of)
            if dt_reason and row.get("Time") not in (None, ""):
                _record_date_rejection(dt_reason)
            for spec in CURATED_OPENCOMPASS_BENCHMARKS:
                mm_key = spec.get("mmlb_key")
                if not mm_key or mm_key not in row:
                    continue
                raw_sc = row.get(mm_key)
                if raw_sc is None:
                    continue
                sc, sc_reason = validate_opencompass_score(
                    raw_sc, raw_max=float(spec["raw_max"]), divisor=float(spec["divisor"])
                )
                if sc is None:
                    _record_score_rejection(sc_reason)
                    continue
                pts_by_id[spec["id"]].append((clean_dt, sc))

    # 3. OpenCompass Multimodal Reasoning CDN table (MathVision MIT)
    if isinstance(mathlb_obj, Mapping) and isinstance(mathlb_obj.get("Main"), list):
        feeds_loaded.append("compass_mm_reasoning")
        for row in mathlb_obj["Main"]:
            if not isinstance(row, Mapping):
                continue
            models_scanned += 1
            clean_dt, dt_reason = validate_opencompass_date(row.get("Time"), max_date=as_of)
            if dt_reason and row.get("Time") not in (None, ""):
                _record_date_rejection(dt_reason)
            for spec in CURATED_OPENCOMPASS_BENCHMARKS:
                ml_key = spec.get("mathlb_key")
                if not ml_key or ml_key not in row:
                    continue
                raw_sc = row.get(ml_key)
                if raw_sc is None:
                    continue
                sc, sc_reason = validate_opencompass_score(
                    raw_sc, raw_max=float(spec["raw_max"]), divisor=float(spec["divisor"])
                )
                if sc is None:
                    _record_score_rejection(sc_reason)
                    continue
                pts_by_id[spec["id"]].append((clean_dt, sc))

    benchmarks: list[dict[str, Any]] = []
    for spec in CURATED_OPENCOMPASS_BENCHMARKS:
        raw_pts = pts_by_id.get(spec["id"]) or []
        if not raw_pts:
            continue
        traj = compute_frontier_trajectory(
            raw_pts, snapshot_date=as_of, window_days=91, is_percentage=True
        )
        peak = traj["peak_sota"]
        if peak is None:
            continue
        benchmarks.append(
            {
                "id": spec["id"],
                "name": sanitize_benchmark_label(spec["name"]),
                "source_id": "opencompass_vlm",
                "source_label": "OpenCompass / VLMEvalKit",
                "track_id": spec["track_id"],
                "track_zh": spec["track_zh"],
                "track_en": spec["track_en"],
                "release_date": spec["release_date"],
                "upstream_license": spec["upstream_license"],
                "language": spec["language"],
                "km_domain": spec["km_domain"],
                "metric_unit": "pct",
                "peak_sota": peak,
                "peak_date": traj["peak_date"],
                "earliest_date": traj["earliest_date"],
                "latest_date": traj["latest_date"],
                "cross_50_date": traj.get("cross_50_date"),
                "cross_70_date": traj.get("cross_70_date"),
                "n_scored_models": traj["n_total_points"],
                "n_dated_points": traj["n_dated_points"],
                "days_50_to_70": traj["days_50_to_70"],
                "months_50_to_70": traj["months_50_to_70"],
                "sota_3m_ago": traj["sota_3m_ago"],
                "slope_3m_pp": traj["slope_3m"],
                "quadrant": classify_saturation_quadrant(peak),
                "frontier_points": traj["frontier_points"],
            }
        )

    latest_dates = [b["latest_date"] for b in benchmarks if b.get("latest_date")]
    chinese_count = sum(1 for b in benchmarks if b.get("language") in ("zh", "bilingual_zh_en"))

    payload: dict[str, Any] = {
        "status": "ok" if benchmarks else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "opencompass_vlm",
        "source_attribution": OC_ATTRIBUTION,
        "license": OC_LICENSE,
        "license_zh": OC_LICENSE_ZH,
        "license_status": OC_LICENSE_STATUS,
        "source_url": OC_PUBLIC_URL,
        "feeds_loaded": feeds_loaded,
        "resolved_urls": {
            "mmlb": mmlb_url or DEFAULT_MMLB_FALLBACK_URL,
            "mathlb": mathlb_url or DEFAULT_MATHLB_FALLBACK_URL,
            "openvlm": DEFAULT_OPENVLM_URL,
        },
        "latest_eval_date": max(latest_dates) if latest_dates else None,
        "models_scanned_total": models_scanned,
        "benchmarks_count": len(benchmarks),
        "chinese_benchmarks_count": chinese_count,
        "hygiene_stats": hygiene,
        "benchmarks": benchmarks,
    }
    assert_payload_external_clean(payload, context="opencompass_vlm summary")
    return payload


class OpenCompassVLMScraper:
    """Async collector for OpenCompass / VLMEvalKit commercial-safe benchmarks with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        oc_cfg = cfg.get("opencompass_vlm", {}) or {}
        self.months_api_url = str(oc_cfg.get("months_api_url") or OC_RANK_MONTHS_URL)
        self.cdn_base_url = str(oc_cfg.get("cdn_base_url") or OC_CDN_BASE_URL)
        self.mmlb_fallback_url = str(oc_cfg.get("mmlb_fallback_url") or DEFAULT_MMLB_FALLBACK_URL)
        self.mathlb_fallback_url = str(
            oc_cfg.get("mathlb_fallback_url") or DEFAULT_MATHLB_FALLBACK_URL
        )
        self.openvlm_url = str(oc_cfg.get("openvlm_url") or DEFAULT_OPENVLM_URL)
        self.user_agent = str(oc_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "opencompass_vlm_last_ok.json"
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
            "source_id": "opencompass_vlm",
            "source_attribution": OC_ATTRIBUTION,
            "license": OC_LICENSE,
            "license_zh": OC_LICENSE_ZH,
            "license_status": OC_LICENSE_STATUS,
            "source_url": OC_PUBLIC_URL,
            "feeds_loaded": [],
            "latest_eval_date": None,
            "models_scanned_total": 0,
            "benchmarks_count": 0,
            "chinese_benchmarks_count": 0,
            "benchmarks": [],
        }

    async def _discover_url(
        self,
        client: AsyncHTTPClient,
        body: dict[str, Any],
        fallback_url: str,
        headers: dict[str, str],
    ) -> str:
        try:
            raw = await client.post(
                self.months_api_url,
                json_body=body,
                headers={**headers, "Content-Type": "application/json"},
                max_retries=2,
            )
            obj = _decode_json_bytes(raw)
            found = extract_latest_cdn_file_from_months_response(
                obj, cdn_base_url=self.cdn_base_url
            )
            if found:
                return found
        except Exception as exc:
            logger.debug("OpenCompass month discovery failed (%s); using fallback URL", exc)
        return fallback_url

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            mmlb_url, mathlb_url = await asyncio.gather(
                self._discover_url(
                    client,
                    {"rankingType": 1, "benchmarkType": 0},
                    self.mmlb_fallback_url,
                    headers,
                ),
                self._discover_url(
                    client,
                    {"rankingType": 1, "benchmarkType": 0, "specializedType": 1},
                    self.mathlb_fallback_url,
                    headers,
                ),
            )

            ov_raw, mm_raw, math_raw = await asyncio.gather(
                client.get(self.openvlm_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT),
                client.get(mmlb_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT),
                client.get(mathlb_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT),
                return_exceptions=True,
            )

            openvlm_obj = _decode_json_bytes(ov_raw) if isinstance(ov_raw, bytes) else None
            mmlb_obj = _decode_json_bytes(mm_raw) if isinstance(mm_raw, bytes) else None
            mathlb_obj = _decode_json_bytes(math_raw) if isinstance(math_raw, bytes) else None

            if openvlm_obj is None and mmlb_obj is None and mathlb_obj is None:
                logger.warning("OpenCompass / VLMEvalKit fetch returned no valid JSON; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            parsed = parse_opencompass_vlm_payloads(
                openvlm_obj=openvlm_obj,
                mmlb_obj=mmlb_obj,
                mathlb_obj=mathlb_obj,
                mmlb_url=mmlb_url,
                mathlb_url=mathlb_url,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("OpenCompass / VLMEvalKit fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
