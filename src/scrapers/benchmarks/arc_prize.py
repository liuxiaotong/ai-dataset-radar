"""ARC Prize official JSON collector (ARC-AGI-1 / ARC-AGI-2 / ARC-AGI-3).

Fetches pure-static JSON files from ``https://arcprize.org/media/data/``:
  - ``evaluations.json``
  - ``models.json``
  - ``datasets.json``

Strictly applies comparable non-adapter filtering (excluding ``Human`` baselines and
``provider-adapter`` entries) so generational saturation compression across ARC-AGI-1,
ARC-AGI-2, and ARC-AGI-3 is measured on an apples-to-apples standard harness basis.
All external outputs are strictly anonymized (zero model or provider names).
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    lookup_model_release_date,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.arc_prize")

ARC_PRIZE_ATTRIBUTION = "ARC Prize Foundation (Public JSON)"
ARC_PRIZE_LICENSE = "MIT (toolchain; leaderboard data terms unverified)"
ARC_PRIZE_LICENSE_ZH = "工具链 MIT（排行榜数据条款待核实）"
ARC_PRIZE_LICENSE_STATUS = "partial_unverified"
ARC_PRIZE_PUBLIC_URL = "https://arcprize.org/leaderboard"
DEFAULT_ARC_EVALUATIONS_URL = "https://arcprize.org/media/data/evaluations.json"
DEFAULT_ARC_MODELS_URL = "https://arcprize.org/media/data/models.json"
DEFAULT_ARC_DATASETS_URL = "https://arcprize.org/media/data/datasets.json"

GENERATION_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "arc_agi_1",
        "generation": "v1",
        "dataset_id": "v1_Semi_Private",
        "name": "ARC-AGI-1",
        "label_zh": "ARC-AGI-1（半私有集）",
        "label_en": "ARC-AGI-1 (Semi-Private)",
        "release_year": "2019",
    },
    {
        "id": "arc_agi_2",
        "generation": "v2",
        "dataset_id": "v2_Semi_Private",
        "name": "ARC-AGI-2",
        "label_zh": "ARC-AGI-2（半私有集）",
        "label_en": "ARC-AGI-2 (Semi-Private)",
        "release_year": "2025",
    },
    {
        "id": "arc_agi_3",
        "generation": "v3",
        "dataset_id": "v3_Semi_Private",
        "name": "ARC-AGI-3",
        "label_zh": "ARC-AGI-3（标准 Harness）",
        "label_en": "ARC-AGI-3 (Standard Harness)",
        "release_year": "2026",
    },
)


def _is_human_entry(model_id: str, model_meta: Mapping[str, Any]) -> bool:
    provider = str(model_meta.get("providerId") or "").strip().lower()
    display = str(model_meta.get("displayName") or "").strip().lower()
    mid = str(model_id or "").strip().lower()
    return provider == "human" or "human" in mid or "human" in display


def _is_provider_adapter_entry(model_id: str, model_meta: Mapping[str, Any]) -> bool:
    mid = str(model_id or "").strip().lower()
    display = str(model_meta.get("displayName") or "").strip().lower()
    return (
        "provider-adapter" in mid
        or "provider_adapter" in mid
        or "provider adapter" in display
    )


def parse_arc_prize_data(
    evaluations: Sequence[Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
    datasets: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    model_release_dates: Optional[Mapping[str, str]] = None,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse ARC Prize JSONs under strict non-adapter comparable standard-harness rules."""
    as_of = today_iso(snapshot_date)
    model_map: dict[str, Mapping[str, Any]] = {
        str(m.get("id") or ""): m for m in models if isinstance(m, Mapping) and m.get("id")
    }

    generations: list[dict[str, Any]] = []
    excluded_adapter_total = 0
    excluded_human_total = 0

    for spec in GENERATION_SPECS:
        ds_id = spec["dataset_id"]
        pts: list[tuple[Optional[str], float]] = []
        cost_pairs: list[tuple[float, float]] = []
        excluded_adapter_gen = 0
        excluded_human_gen = 0

        for ev in evaluations:
            if not isinstance(ev, Mapping):
                continue
            if ev.get("datasetId") != ds_id or ev.get("score") is None:
                continue
            mid = str(ev.get("modelId") or "")
            m_meta = model_map.get(mid, {})
            if _is_human_entry(mid, m_meta):
                excluded_human_gen += 1
                continue
            if _is_provider_adapter_entry(mid, m_meta):
                excluded_adapter_gen += 1
                continue
            try:
                raw_score = float(ev["score"])
            except (TypeError, ValueError):
                continue
            score_pct = raw_score * 100.0 if raw_score <= 1.05 else raw_score
            if not (0.0 <= score_pct <= 100.05):
                continue
            rd = parse_iso_date(m_meta.get("modelReleaseDate")) or lookup_model_release_date(
                mid, model_release_dates
            )
            pts.append((rd, score_pct))
            raw_cost = ev.get("costPerTask")
            if raw_cost is not None:
                try:
                    c_usd = float(raw_cost)
                    if c_usd > 0.0:
                        cost_pairs.append((score_pct, c_usd))
                except (TypeError, ValueError):
                    pass

        excluded_adapter_total += excluded_adapter_gen
        excluded_human_total += excluded_human_gen

        traj = compute_frontier_trajectory(
            pts, snapshot_date=as_of, window_days=91, is_percentage=True
        )
        cost_summary: Optional[dict[str, Any]] = None
        if cost_pairs:
            costs = [c for _, c in cost_pairs]
            ge70_costs = [c for s, c in cost_pairs if s >= 70.0]
            top_costed_score = max(s for s, _ in cost_pairs)
            peak_costs = [c for s, c in cost_pairs if abs(s - top_costed_score) < 1e-6]
            cost_summary = {
                "unit": "per_task",
                "sample_count": len(costs),
                "min_usd": round(min(costs), 4),
                "median_usd": round(statistics.median(costs), 2),
                "max_usd": round(max(costs), 2),
                "ge70_count": len(ge70_costs),
                "ge70_median_usd": round(statistics.median(ge70_costs), 2) if ge70_costs else None,
                "ge70_max_usd": round(max(ge70_costs), 2) if ge70_costs else None,
                "peak_sota_cost_min_usd": round(min(peak_costs), 2) if peak_costs else None,
                "peak_sota_cost_max_usd": round(max(peak_costs), 2) if peak_costs else None,
            }
        generations.append(
            {
                "id": spec["id"],
                "generation": spec["generation"],
                "dataset_id": ds_id,
                "name": spec["name"],
                "label_zh": spec["label_zh"],
                "label_en": spec["label_en"],
                "release_year": int(spec["release_year"]),
                "harness_policy": "standard_non_adapter",
                "excluded_provider_adapter_count": excluded_adapter_gen,
                "n_ai_evaluations": len(pts),
                "n_dated_points": traj["n_dated_points"],
                "earliest_date": traj["earliest_date"],
                "latest_date": traj["latest_date"],
                "peak_sota": traj["peak_sota"],
                "peak_date": traj["peak_date"],
                "cross_50_date": traj["cross_50_date"],
                "cross_70_date": traj["cross_70_date"],
                "days_50_to_70": traj["days_50_to_70"],
                "months_50_to_70": traj["months_50_to_70"],
                "sota_3m_ago": traj["sota_3m_ago"],
                "slope_3m_pp": traj["slope_3m"],
                "quadrant": classify_saturation_quadrant(traj["peak_sota"]),
                "cost_summary": cost_summary,
                "frontier_points": traj["frontier_points"],
            }
        )

    by_gen = {g["generation"]: g for g in generations}
    v1_d = by_gen.get("v1", {}).get("days_50_to_70")
    v2_d = by_gen.get("v2", {}).get("days_50_to_70")
    v3_d = by_gen.get("v3", {}).get("days_50_to_70")

    v1_to_v2_pct = round((1.0 - v2_d / v1_d) * 100.0, 1) if (v1_d and v2_d and v1_d > 0) else None
    v1_to_v3_pct = round((1.0 - v3_d / v1_d) * 100.0, 1) if (v1_d and v3_d and v1_d > 0) else None

    latest_dates = [g["latest_date"] for g in generations if g.get("latest_date")]
    payload = {
        "status": "ok" if any(g["n_ai_evaluations"] > 0 for g in generations) else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "arc_prize",
        "source_attribution": ARC_PRIZE_ATTRIBUTION,
        "license": ARC_PRIZE_LICENSE,
        "license_zh": ARC_PRIZE_LICENSE_ZH,
        "license_status": ARC_PRIZE_LICENSE_STATUS,
        "source_url": ARC_PRIZE_PUBLIC_URL,
        "latest_eval_date": max(latest_dates) if latest_dates else as_of,
        "total_evaluations": len(evaluations),
        "total_models": len(models),
        "datasets_count": len(datasets) if datasets else 0,
        "comparable_filter": "non_adapter_non_human",
        "excluded_provider_adapter_total": excluded_adapter_total,
        "excluded_human_total": excluded_human_total,
        "generations": generations,
        "generational_summary": {
            "metric_window": "50_to_70",
            "saturation_threshold_pct": 70.0,
            "v1_days_50_to_70": v1_d,
            "v2_days_50_to_70": v2_d,
            "v3_days_50_to_70": v3_d,
            "v1_months_50_to_70": by_gen.get("v1", {}).get("months_50_to_70"),
            "v2_months_50_to_70": by_gen.get("v2", {}).get("months_50_to_70"),
            "v3_months_50_to_70": by_gen.get("v3", {}).get("months_50_to_70"),
            "v1_to_v2_compression_pct": v1_to_v2_pct,
            "v1_to_v3_compression_pct": v1_to_v3_pct,
            "v3_slope_3m_pp": by_gen.get("v3", {}).get("slope_3m_pp"),
        },
    }
    assert_payload_sanitized(payload, context="arc_prize summary")
    return payload


class ARCPrizeScraper:
    """Async collector for ARC Prize official static JSONs with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        arc_cfg = cfg.get("arc_prize", {}) or {}
        self.evaluations_url = str(arc_cfg.get("evaluations_url") or DEFAULT_ARC_EVALUATIONS_URL)
        self.models_url = str(arc_cfg.get("models_url") or DEFAULT_ARC_MODELS_URL)
        self.datasets_url = str(arc_cfg.get("datasets_url") or DEFAULT_ARC_DATASETS_URL)
        self.user_agent = str(arc_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = Path(cache_path) if cache_path else out_dir / "cache" / "arc_prize_last_ok.json"

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="generations",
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
            "source_id": "arc_prize",
            "source_attribution": ARC_PRIZE_ATTRIBUTION,
            "license": ARC_PRIZE_LICENSE,
            "license_zh": ARC_PRIZE_LICENSE_ZH,
            "license_status": ARC_PRIZE_LICENSE_STATUS,
            "source_url": ARC_PRIZE_PUBLIC_URL,
            "latest_eval_date": None,
            "total_evaluations": 0,
            "total_models": 0,
            "datasets_count": 0,
            "comparable_filter": "non_adapter_non_human",
            "excluded_provider_adapter_total": 0,
            "excluded_human_total": 0,
            "generations": [],
            "generational_summary": {},
        }

    async def fetch(
        self,
        snapshot_date: Optional[str] = None,
        *,
        model_release_dates: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            evals = await client.get_json(self.evaluations_url, headers=headers)
            models = await client.get_json(self.models_url, headers=headers)
            datasets = await client.get_json(self.datasets_url, headers=headers)
            if not isinstance(evals, list) or not isinstance(models, list):
                logger.warning("ARC Prize JSON fetch returned invalid payload; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)
            parsed = parse_arc_prize_data(
                evals,
                models,
                datasets if isinstance(datasets, list) else [],
                model_release_dates=model_release_dates,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("ARC Prize fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
