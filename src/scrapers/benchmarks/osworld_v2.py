"""OSWorld-V2 official static JSON rolling collector (Apache 2.0).

Fetches ``https://osworld-v2.xlang.ai/static/data/leaderboard/official-results.json``
directly and dynamically selects the newest version from ``releaseVersions[-1]``
(zero hardcoded version strings — automatically tracks v2.1 -> v2.2 -> v3.0+).

Uses full-dataset binary accuracy (``datasetScope == "full"``) as the primary metric,
replacing lagged third-party CSV snapshots (e.g., stale 31.4% July records), and also
reports partial score and end-to-end single-model vs. agent-system splits.

Strictly anonymized: zero model or organization names in external outputs.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    classify_saturation_quadrant,
    load_json_cache,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.osworld_v2")

OSW2_ATTRIBUTION = "OSWorld-V2 Official (Apache 2.0)"
OSW2_LICENSE = "Apache 2.0"
OSW2_PUBLIC_URL = "https://osworld-v2.xlang.ai/"
DEFAULT_OSW2_JSON_URL = "https://osworld-v2.xlang.ai/static/data/leaderboard/official-results.json"


def _scale_pct(raw: Any, mult: float) -> Optional[float]:
    if not isinstance(raw, (int, float)):
        return None
    v = float(raw)
    if v < 0.0:
        return None
    return round(v * mult, 2)


def parse_osworld_v2_payload(
    raw_obj: Mapping[str, Any],
    *,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse OSWorld-V2 ``official-results.json`` dynamically picking the latest release version."""
    as_of = today_iso(snapshot_date)
    results = raw_obj.get("results") if isinstance(raw_obj.get("results"), list) else []
    release_versions = [
        str(v).strip()
        for v in (raw_obj.get("releaseVersions") or [])
        if str(v).strip()
    ]
    default_rel = str(raw_obj.get("defaultResultReleaseVersion") or "").strip()
    default_scope = str(raw_obj.get("defaultResultDatasetScope") or "full").strip().lower()
    updated_at = parse_iso_date(raw_obj.get("updatedAt"))
    dataset_size = int(raw_obj.get("datasetSize") or 0) or None

    # Dynamically choose the latest rolling release version (never hardcoded)
    latest_version = release_versions[-1] if release_versions else (default_rel or "latest")

    def _row_version(r: Mapping[str, Any]) -> str:
        return str(r.get("releaseVersion") or default_rel or "").strip()

    def _row_scope(r: Mapping[str, Any]) -> str:
        return str(r.get("datasetScope") or default_scope or "full").strip().lower()

    full_latest = [
        r
        for r in results
        if isinstance(r, Mapping)
        and _row_scope(r) == "full"
        and _row_version(r) == latest_version
    ]
    # Graceful fallback if a newly appended releaseVersion has no full-scope rows yet
    if not full_latest:
        for cand_ver in reversed(release_versions):
            cand_rows = [
                r
                for r in results
                if isinstance(r, Mapping)
                and _row_scope(r) == "full"
                and _row_version(r) == cand_ver
            ]
            if cand_rows:
                latest_version = cand_ver
                full_latest = cand_rows
                break
    if not full_latest:
        full_latest = [r for r in results if isinstance(r, Mapping) and _row_scope(r) == "full"]

    # Determine table-wide percentage scale (0..1 vs 0..100) so weak 0.9% entries are never scaled x100
    all_raw_acc = [
        float(r["binaryAccuracy"])
        for r in results
        if isinstance(r, Mapping) and isinstance(r.get("binaryAccuracy"), (int, float))
    ]
    acc_mult = 100.0 if (all_raw_acc and max(all_raw_acc) <= 1.05) else 1.0
    all_raw_part = [
        float(r["partialScore"])
        for r in results
        if isinstance(r, Mapping) and isinstance(r.get("partialScore"), (int, float))
    ]
    part_mult = 100.0 if (all_raw_part and max(all_raw_part) <= 1.05) else 1.0

    full_scores: list[float] = []
    partial_scores: list[float] = []
    e2e_scores: list[float] = []
    agent_scores: list[float] = []
    costs: list[float] = []

    for r in full_latest:
        b_acc = _scale_pct(r.get("binaryAccuracy"), acc_mult)
        p_sc = _scale_pct(r.get("partialScore"), part_mult)
        mtype = str(r.get("modelType") or "").strip().lower()
        c_raw = r.get("estimatedCostUsd")
        if b_acc is not None:
            full_scores.append(b_acc)
            if mtype == "e2e":
                e2e_scores.append(b_acc)
            elif mtype == "agent":
                agent_scores.append(b_acc)
        if p_sc is not None:
            partial_scores.append(p_sc)
        if isinstance(c_raw, (int, float)) and float(c_raw) > 0.0:
            costs.append(float(c_raw))

    # Also summarize per-release progression (anonymized max full binaryAccuracy per release)
    release_progression: list[dict[str, Any]] = []
    for rv in release_versions:
        rv_scores = [
            s
            for r in results
            if isinstance(r, Mapping)
            and _row_scope(r) == "full"
            and _row_version(r) == rv
            for s in (_scale_pct(r.get("binaryAccuracy"), acc_mult),)
            if s is not None
        ]
        if rv_scores:
            release_progression.append(
                {
                    "release_version": rv,
                    "n_full_entries": len(rv_scores),
                    "peak_binary_sota": round(max(rv_scores), 2),
                }
            )

    peak_sota = round(max(full_scores), 2) if full_scores else None
    peak_partial = round(max(partial_scores), 2) if partial_scores else None
    e2e_sota = round(max(e2e_scores), 2) if e2e_scores else None
    agent_sota = round(max(agent_scores), 2) if agent_scores else None
    quadrant = classify_saturation_quadrant(peak_sota)

    cost_summary: Optional[dict[str, Any]] = None
    if costs:
        cost_summary = {
            "unit": "per_eval_run",
            "sample_count": len(costs),
            "min_usd": round(min(costs), 2),
            "median_usd": round(statistics.median(costs), 2),
            "max_usd": round(max(costs), 2),
        }

    display_name = f"OSWorld-V2 {latest_version}" if latest_version else "OSWorld-V2"
    size_str = f"{dataset_size} 题" if dataset_size else "全量"
    size_str_en = f"{dataset_size} tasks" if dataset_size else "full"
    note_zh = (
        f"官网滚动最新版（{size_str}全量二值；部分分 {peak_partial:.1f}%）"
        if peak_partial is not None
        else f"官网滚动最新版（{size_str}全量二值）"
    )
    note_en = (
        f"Official rolling latest ({size_str_en} binary; partial {peak_partial:.1f}%)"
        if peak_partial is not None
        else f"Official rolling latest ({size_str_en} binary)"
    )

    payload = {
        "status": "ok" if peak_sota is not None else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "osworld_v2",
        "source_attribution": OSW2_ATTRIBUTION,
        "license": OSW2_LICENSE,
        "source_url": OSW2_PUBLIC_URL,
        "json_url": DEFAULT_OSW2_JSON_URL,
        "latest_version": latest_version,
        "release_versions": release_versions,
        "display_name": display_name,
        "dataset_size": dataset_size,
        "latest_eval_date": updated_at or as_of,
        "n_total_entries": len(results),
        "n_full_latest_entries": len(full_latest),
        "peak_sota": peak_sota,
        "peak_partial_score": peak_partial,
        "e2e_single_model_sota": e2e_sota,
        "agent_system_sota": agent_sota,
        "quadrant": quadrant,
        "cost_summary": cost_summary,
        "release_progression": release_progression,
        "note_zh": note_zh,
        "note_en": note_en,
    }
    assert_payload_sanitized(payload, context="osworld_v2 summary")
    return payload


class OSWorldV2Scraper:
    """Async collector for OSWorld-V2 official static JSON with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        osw_cfg = cfg.get("osworld_v2", {}) or {}
        self.url = str(osw_cfg.get("url") or DEFAULT_OSW2_JSON_URL)
        self.user_agent = str(osw_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "osworld_v2_last_ok.json"
        )

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="peak_sota",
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
            "source_id": "osworld_v2",
            "source_attribution": OSW2_ATTRIBUTION,
            "license": OSW2_LICENSE,
            "source_url": OSW2_PUBLIC_URL,
            "json_url": self.url,
            "latest_version": "",
            "display_name": "OSWorld-V2",
            "latest_eval_date": None,
            "peak_sota": None,
            "quadrant": "unknown",
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            raw_obj = await client.get_json(self.url, headers=headers)
            if not isinstance(raw_obj, Mapping) or not isinstance(raw_obj.get("results"), list):
                logger.warning("OSWorld-V2 JSON fetch failed; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)
            parsed = parse_osworld_v2_payload(raw_obj, snapshot_date=as_of)
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("OSWorld-V2 fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
