"""METR Time Horizons official static YAML collector (CC BY 4.0).

Fetches METR's published time-horizon benchmark results (zero Playwright, zero LLM, zero auth):
  1. Dynamic version discovery: ``https://metr.org/time-horizons/`` extracting the highest
     semantic ``/assets/benchmark_results_<major>_<minor>.yaml`` release (e.g. ``1_1``).
  2. Static YAML fetch: ``https://metr.org/assets/benchmark_results_1_1.yaml`` (source code &
     reproducibility pipeline at ``https://github.com/METR/eval-analysis-public``).

Compliance & metric-isolation red lines:
  - License: CC BY 4.0 explicitly stated on ``https://metr.org/time-horizons/`` (attribute METR).
  - Non-percentage dimension (minutes / hours of human-equivalent autonomous task completion at
    50% and 80% success thresholds, plus exponential doubling time in days):
      * ``metric_unit = "minutes"``
      * ``mix_into_pct_saturation = False``
      * ``mix_into_km = False``
    MUST NEVER be merged into 0–100% saturation bands or 70% Kaplan-Meier survival pools.
  - Strictly anonymized: all raw model identifiers and scaffold names are stripped prior to
    output; external payloads emit only anonymized frontier trajectories and era summaries.
"""

from __future__ import annotations

import math
import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urljoin

import yaml

from halflife_sanitizer import assert_payload_external_clean
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    LARGE_DOWNLOAD_TIMEOUT,
    compute_frontier_trajectory,
    load_json_cache,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.metr_horizons")

METR_ATTRIBUTION = "METR Time Horizons (CC BY 4.0)"
METR_LICENSE = "CC BY 4.0"
METR_LICENSE_ZH = "CC BY 4.0"
METR_LICENSE_STATUS = "stated"
METR_PUBLIC_URL = "https://metr.org/time-horizons/"
METR_REPO_URL = "https://github.com/METR/eval-analysis-public"
DEFAULT_METR_YAML_URL = "https://metr.org/assets/benchmark_results_1_1.yaml"

MIN_VALID_DATE = "2018-01-01"
MAX_SANE_HORIZON_MINUTES = 100000.0  # ~69 days sanity upper bound
MAX_SANE_DOUBLING_DAYS = 5000.0
_YAML_LINK_RE = re.compile(r'(/assets/benchmark_results_(\d+)_(\d+)\.yaml)')

_ERA_RANGES: tuple[tuple[str, str, str, int, int], ...] = (
    ("2019-2022", "2019–2022", "2019–2022", 2019, 2022),
    ("2023-2024", "2023–2024", "2023–2024", 2023, 2024),
    ("2025-2026", "2025–2026", "2025–2026", 2025, 2026),
)


def discover_metr_latest_yaml_url(
    html_text: Optional[str],
    *,
    base_url: str = "https://metr.org",
    fallback_url: str = DEFAULT_METR_YAML_URL,
) -> str:
    """Dynamically discover the highest-version ``benchmark_results_X_Y.yaml`` on metr.org."""
    raw = str(html_text or "")
    candidates: list[tuple[tuple[int, int], str]] = []
    for m in _YAML_LINK_RE.finditer(raw):
        rel_path = m.group(1)
        ver = (int(m.group(2)), int(m.group(3)))
        candidates.append((ver, urljoin(base_url.rstrip("/") + "/", rel_path)))
    if not candidates:
        return fallback_url
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def validate_metr_date(
    raw_date: Any,
    *,
    max_date: str,
    min_date: str = MIN_VALID_DATE,
) -> tuple[Optional[str], str]:
    """Validate a METR model release date against dirty-date hygiene rules."""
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


def _validate_positive_float(
    raw_val: Any, *, max_value: float
) -> tuple[Optional[float], str]:
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return None, "non_numeric"
    val = float(raw_val)
    if not math.isfinite(val):
        return None, "non_finite"
    if val <= 0.0 or val > max_value:
        return None, "out_of_range"
    return val, ""


def _extract_horizon_metric(
    block: Any, hygiene: dict[str, int]
) -> Optional[dict[str, Optional[float]]]:
    if not isinstance(block, Mapping):
        return None
    est, reason = _validate_positive_float(
        block.get("estimate"), max_value=MAX_SANE_HORIZON_MINUTES
    )
    if est is None:
        if reason == "out_of_range":
            hygiene["rejected_out_of_range_horizon_count"] += 1
        elif reason == "non_finite":
            hygiene["rejected_non_finite_horizon_count"] += 1
        return None

    ci_low, _ = _validate_positive_float(
        block.get("ci_low"), max_value=MAX_SANE_HORIZON_MINUTES
    )
    ci_high, _ = _validate_positive_float(
        block.get("ci_high"), max_value=MAX_SANE_HORIZON_MINUTES * 5.0
    )
    if ci_low is not None and ci_high is not None:
        if ci_low > est + 1e-6 or ci_high < est - 1e-6 or ci_low > ci_high:
            hygiene["dropped_inverted_ci_count"] += 1
            ci_low = None
            ci_high = None

    return {
        "estimate": round(est, 2),
        "ci_low": round(ci_low, 2) if ci_low is not None else None,
        "ci_high": round(ci_high, 2) if ci_high is not None else None,
    }


def _extract_doubling_block(raw_doubling: Any) -> dict[str, Any]:
    if not isinstance(raw_doubling, Mapping):
        return {}
    out: dict[str, Any] = {}
    recent = raw_doubling.get("from_2023_on")
    if isinstance(recent, Mapping):
        pt, _ = _validate_positive_float(
            recent.get("point_estimate"), max_value=MAX_SANE_DOUBLING_DAYS
        )
        lo, _ = _validate_positive_float(
            recent.get("ci_low"), max_value=MAX_SANE_DOUBLING_DAYS
        )
        hi, _ = _validate_positive_float(
            recent.get("ci_high"), max_value=MAX_SANE_DOUBLING_DAYS
        )
        if pt is not None:
            out["from_2023_days"] = round(pt, 1)
            out["from_2023_months"] = round(pt / 30.44, 2)
            out["from_2023_ci_low_days"] = round(lo, 1) if lo is not None else None
            out["from_2023_ci_high_days"] = round(hi, 1) if hi is not None else None

    all_time = raw_doubling.get("all_time_stitched") or raw_doubling.get("all_time")
    if isinstance(all_time, Mapping):
        pt_all, _ = _validate_positive_float(
            all_time.get("point_estimate"), max_value=MAX_SANE_DOUBLING_DAYS
        )
        if pt_all is not None:
            out["all_time_days"] = round(pt_all, 1)
            out["all_time_months"] = round(pt_all / 30.44, 2)
    return out


def parse_metr_horizons_yaml(
    raw_obj: Any,
    *,
    yaml_url: str = DEFAULT_METR_YAML_URL,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse METR ``benchmark_results_*.yaml`` into a strictly anonymized, non-percentage summary."""
    as_of = today_iso(snapshot_date)
    hygiene: dict[str, int] = {
        "rejected_future_date_count": 0,
        "rejected_pre_2018_count": 0,
        "rejected_placeholder_jan1_count": 0,
        "rejected_unparseable_date_count": 0,
        "rejected_out_of_range_horizon_count": 0,
        "rejected_non_finite_horizon_count": 0,
        "dropped_inverted_ci_count": 0,
    }

    if not isinstance(raw_obj, Mapping) or not isinstance(raw_obj.get("results"), Mapping):
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": "invalid_yaml_structure",
            "snapshot_date": as_of,
            "source_id": "metr_time_horizons",
            "source_attribution": METR_ATTRIBUTION,
            "license": METR_LICENSE,
            "license_zh": METR_LICENSE_ZH,
            "license_status": METR_LICENSE_STATUS,
            "source_url": METR_PUBLIC_URL,
            "repo_url": METR_REPO_URL,
            "yaml_url": yaml_url,
            "metric_unit": "minutes",
            "mix_into_pct_saturation": False,
            "mix_into_km": False,
            "latest_eval_date": None,
            "models_evaluated_count": 0,
            "p50_frontier_points": [],
            "p80_frontier_points": [],
        }

    benchmark_version = str(raw_obj.get("benchmark_name") or "METR-Horizon").strip()
    doubling = _extract_doubling_block(raw_obj.get("doubling_time_in_days"))

    p50_records: list[tuple[str, dict[str, Optional[float]]]] = []
    p80_records: list[tuple[str, dict[str, Optional[float]]]] = []
    valid_models_count = 0

    for entry in raw_obj["results"].values():
        if not isinstance(entry, Mapping):
            continue
        clean_dt, dt_reason = validate_metr_date(entry.get("release_date"), max_date=as_of)
        if not clean_dt:
            if dt_reason == "future_date":
                hygiene["rejected_future_date_count"] += 1
            elif dt_reason == "pre_2018_date":
                hygiene["rejected_pre_2018_count"] += 1
            elif dt_reason == "placeholder_jan1":
                hygiene["rejected_placeholder_jan1_count"] += 1
            else:
                hygiene["rejected_unparseable_date_count"] += 1
            continue

        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
        p50 = _extract_horizon_metric(metrics.get("p50_horizon_length"), hygiene)
        p80 = _extract_horizon_metric(metrics.get("p80_horizon_length"), hygiene)
        if p50 is None and p80 is None:
            continue
        valid_models_count += 1
        if p50 is not None:
            p50_records.append((clean_dt, p50))
        if p80 is not None:
            p80_records.append((clean_dt, p80))

    p50_traj = compute_frontier_trajectory(
        [(d, float(m["estimate"])) for d, m in p50_records if m.get("estimate") is not None],
        snapshot_date=as_of,
        window_days=91,
        is_percentage=False,
    )
    p80_traj = compute_frontier_trajectory(
        [(d, float(m["estimate"])) for d, m in p80_records if m.get("estimate") is not None],
        snapshot_date=as_of,
        window_days=91,
        is_percentage=False,
    )

    def _peak_detail(
        records: list[tuple[str, dict[str, Optional[float]]]],
    ) -> Optional[dict[str, Any]]:
        if not records:
            return None
        best_dt, best_m = max(
            records, key=lambda x: (float(x[1]["estimate"] or 0.0), x[0])
        )
        est = float(best_m["estimate"] or 0.0)
        lo = best_m.get("ci_low")
        hi = best_m.get("ci_high")
        return {
            "minutes": round(est, 1),
            "hours": round(est / 60.0, 2),
            "ci_low_minutes": round(float(lo), 1) if lo is not None else None,
            "ci_high_minutes": round(float(hi), 1) if hi is not None else None,
            "ci_low_hours": round(float(lo) / 60.0, 2) if lo is not None else None,
            "ci_high_hours": round(float(hi) / 60.0, 2) if hi is not None else None,
            "release_date": best_dt,
        }

    peak_p50 = _peak_detail(p50_records)
    peak_p80 = _peak_detail(p80_records)

    era_horizons: list[dict[str, Any]] = []
    for era, l_zh, l_en, y0, y1 in _ERA_RANGES:
        e_p50 = [
            float(m["estimate"])
            for d, m in p50_records
            if y0 <= int(d[:4]) <= y1 and m.get("estimate") is not None
        ]
        e_p80 = [
            float(m["estimate"])
            for d, m in p80_records
            if y0 <= int(d[:4]) <= y1 and m.get("estimate") is not None
        ]
        if not e_p50 and not e_p80:
            continue
        era_horizons.append(
            {
                "era": era,
                "label_zh": l_zh,
                "label_en": l_en,
                "models_count": max(len(e_p50), len(e_p80)),
                "peak_p50_minutes": round(max(e_p50), 1) if e_p50 else None,
                "peak_p50_hours": round(max(e_p50) / 60.0, 2) if e_p50 else None,
                "peak_p80_minutes": round(max(e_p80), 1) if e_p80 else None,
                "peak_p80_hours": round(max(e_p80) / 60.0, 2) if e_p80 else None,
            }
        )

    latest_candidates = [d for d in (p50_traj.get("latest_date"), p80_traj.get("latest_date")) if d]
    latest_eval = max(latest_candidates) if latest_candidates else None

    payload: dict[str, Any] = {
        "status": "ok" if peak_p50 is not None else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "metr_time_horizons",
        "source_attribution": METR_ATTRIBUTION,
        "license": METR_LICENSE,
        "license_zh": METR_LICENSE_ZH,
        "license_status": METR_LICENSE_STATUS,
        "source_url": METR_PUBLIC_URL,
        "repo_url": METR_REPO_URL,
        "yaml_url": yaml_url,
        "benchmark_version": benchmark_version,
        "metric_unit": "minutes",
        "mix_into_pct_saturation": False,
        "mix_into_km": False,
        "earliest_eval_date": p50_traj.get("earliest_date"),
        "latest_eval_date": latest_eval,
        "models_evaluated_count": valid_models_count,
        "peak_p50_horizon": peak_p50,
        "peak_p80_horizon": peak_p80,
        "doubling_time": doubling,
        "era_horizons": era_horizons,
        "p50_frontier_points": p50_traj["frontier_points"],
        "p80_frontier_points": p80_traj["frontier_points"],
        "hygiene_stats": hygiene,
        "isolation_note_zh": (
            "METR 时间视界以人类等效自主任务时长（分钟/小时，50% 与 80% 成功率阈值）度量，"
            "独立展示于非百分比副面板，不混入 0–100% 饱和分层表或 70% KM 生存分析。"
        ),
        "isolation_note_en": (
            "METR Time Horizons measures autonomous human-equivalent task duration (minutes/hours "
            "at 50% and 80% success thresholds) in a dedicated non-percentage panel, strictly "
            "isolated from 0–100% saturation bands and 70% Kaplan-Meier survival curves."
        ),
    }
    assert_payload_external_clean(payload, context="metr_time_horizons summary")
    return payload


class METRHorizonsScraper:
    """Async collector for METR Time Horizons static YAML with dynamic version discovery."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        metr_cfg = cfg.get("metr_time_horizons", {}) or {}
        self.page_url = str(metr_cfg.get("page_url") or METR_PUBLIC_URL)
        self.fallback_yaml_url = str(metr_cfg.get("fallback_yaml_url") or DEFAULT_METR_YAML_URL)
        self.user_agent = str(metr_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path)
            if cache_path
            else out_dir / "cache" / "metr_time_horizons_last_ok.json"
        )

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="peak_p50_horizon",  # gitleaks:allow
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
            "source_id": "metr_time_horizons",
            "source_attribution": METR_ATTRIBUTION,
            "license": METR_LICENSE,
            "license_zh": METR_LICENSE_ZH,
            "license_status": METR_LICENSE_STATUS,
            "source_url": METR_PUBLIC_URL,
            "repo_url": METR_REPO_URL,
            "yaml_url": self.fallback_yaml_url,
            "metric_unit": "minutes",
            "mix_into_pct_saturation": False,
            "mix_into_km": False,
            "latest_eval_date": None,
            "models_evaluated_count": 0,
            "peak_p50_horizon": None,
            "peak_p80_horizon": None,
            "p50_frontier_points": [],
            "p80_frontier_points": [],
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent}
        try:
            page_html = await client.get_text(self.page_url, headers=headers)
            yaml_url = discover_metr_latest_yaml_url(
                page_html,
                base_url="https://metr.org",
                fallback_url=self.fallback_yaml_url,
            )
            yaml_text = await client.get_text(yaml_url, headers=headers)
            if not yaml_text:
                logger.warning("METR YAML fetch failed (%s); using fallback", yaml_url)
                return self._fallback("empty_response_or_http_error", as_of)
            raw_obj = yaml.safe_load(yaml_text)
            parsed = parse_metr_horizons_yaml(raw_obj, yaml_url=yaml_url, snapshot_date=as_of)
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("METR Time Horizons fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
