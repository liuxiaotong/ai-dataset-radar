"""LMArena Hugging Face Parquet collector (frontier Agent & WebDev arenas).

Fetches official static Parquet splits from ``lmarena-ai/leaderboard-dataset`` for
selected frontier arenas only (``agent`` and ``webdev``):
  - ``agent``: real-world multi-step agent task success rate (percentage, climbing slope reference)
  - ``webdev``: pairwise human-preference Elo rating (strictly isolated as human-preference
    corroboration — NEVER mixed into percentage saturation calculations or quadrants).

Strictly anonymized (zero model or organization names in external outputs).
"""

from __future__ import annotations

import io
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    LARGE_DOWNLOAD_TIMEOUT,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.lmarena")

LMARENA_ATTRIBUTION = "LMArena Public Leaderboard Dataset (CC BY 4.0)"
LMARENA_LICENSE = "CC BY 4.0"
LMARENA_PUBLIC_URL = "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset"
DEFAULT_LMARENA_PARQUET_INDEX_URL = (
    "https://datasets-server.huggingface.co/parquet?dataset=lmarena-ai/leaderboard-dataset"
)
DEFAULT_LMARENA_DIRECT_TEMPLATE = (
    "https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset/resolve/"
    "refs%2Fconvert%2Fparquet/{arena}/full/0000.parquet"
)

ARENA_SPECS: dict[str, dict[str, Any]] = {
    "agent": {
        "id": "lmarena_agent",
        "name": "LMArena Agent",
        "label_zh": "LMArena 真实 Agent 赛道",
        "label_en": "LMArena Agent Track",
        "metric_unit": "pct_task_success",
        "role": "agent_slope_reference",
        "mix_into_pct_saturation": False,
        "is_percentage_metric": True,
        "score_field": "score",
    },
    "webdev": {
        "id": "lmarena_webdev",
        "name": "LMArena WebDev",
        "label_zh": "LMArena WebDev 人类偏好",
        "label_en": "LMArena WebDev Preference",
        "metric_unit": "elo",
        "role": "human_preference_corroboration",
        "mix_into_pct_saturation": False,
        "is_percentage_metric": False,
        "score_field": "rating",
    },
}


def _read_parquet_rows(raw_bytes: bytes) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(io.BytesIO(raw_bytes))
    return tbl.to_pylist()


def parse_lmarena_arena_rows(
    arena_key: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    snapshot_date: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Parse a single LMArena arena full-history table into an anonymized track summary."""
    spec = ARENA_SPECS.get(arena_key)
    if not spec or not rows:
        return None
    as_of = today_iso(snapshot_date)
    score_field = str(spec["score_field"])
    is_pct = bool(spec["is_percentage_metric"])

    by_pub_date: dict[str, list[float]] = defaultdict(list)
    latest_date_str: Optional[str] = None
    latest_rows_by_date: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for r in rows:
        if not isinstance(r, Mapping):
            continue
        cat = r.get("category")
        if cat not in ("overall", "full", None, ""):
            continue
        val = r.get(score_field)
        if not isinstance(val, (int, float)):
            continue
        pub_d = parse_iso_date(r.get("leaderboard_publish_date"))
        if not pub_d:
            continue
        num = float(val)
        if is_pct and num <= 1.05:
            num *= 100.0
        by_pub_date[pub_d].append(num)
        latest_rows_by_date[pub_d].append(r)
        if latest_date_str is None or pub_d > latest_date_str:
            latest_date_str = pub_d

    if not by_pub_date or latest_date_str is None:
        return None

    # Build daily top-score series across publish snapshots (preserves actual publish-date trend)
    sorted_dates = sorted(by_pub_date.keys())
    daily_top_pts = [(d, max(by_pub_date[d])) for d in sorted_dates]
    traj = compute_frontier_trajectory(
        daily_top_pts, snapshot_date=as_of, window_days=91, is_percentage=is_pct
    )

    latest_top = round(max(by_pub_date[latest_date_str]), 2)
    cutoff = traj["sota_3m_cutoff"]
    dates_before = [d for d in sorted_dates if d <= cutoff]
    top_3m_ago = round(max(by_pub_date[dates_before[-1]]), 2) if dates_before else None
    delta_3m = round(latest_top - top_3m_ago, 2) if top_3m_ago is not None else None

    # Optional anonymized median task cost on latest publish date (for Agent track)
    latest_costs = [
        float(r["cost_per_task_p50"])
        for r in latest_rows_by_date[latest_date_str]
        if isinstance(r.get("cost_per_task_p50"), (int, float))
    ]
    median_cost_p50 = round(statistics.median(latest_costs), 2) if latest_costs else None

    entry: dict[str, Any] = {
        "id": spec["id"],
        "arena": arena_key,
        "name": spec["name"],
        "label_zh": spec["label_zh"],
        "label_en": spec["label_en"],
        "role": spec["role"],
        "metric_unit": spec["metric_unit"],
        "mix_into_pct_saturation": False,
        "publish_dates_count": len(sorted_dates),
        "earliest_date": sorted_dates[0],
        "latest_date": latest_date_str,
        "latest_top_score": latest_top,
        "peak_sota": traj["peak_sota"],
        "score_3m_ago": top_3m_ago,
        "delta_3m": delta_3m,
        "median_cost_per_task_usd": median_cost_p50,
        "frontier_points": [[d, round(s, 2)] for d, s in daily_top_pts[-24:]],
    }
    if is_pct:
        entry["slope_3m_pp"] = delta_3m
        entry["quadrant"] = classify_saturation_quadrant(latest_top)
    else:
        entry["delta_3m_elo"] = delta_3m
        entry["quadrant"] = "elo_preference_only"

    assert_payload_sanitized(entry, context=f"lmarena.{arena_key}")
    return entry


def parse_lmarena_tables(
    arena_rows_map: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble anonymized LMArena frontier summary separating percentage vs Elo tracks."""
    as_of = today_iso(snapshot_date)
    tracks: list[dict[str, Any]] = []
    for arena_key in ("agent", "webdev"):
        rows = arena_rows_map.get(arena_key)
        if not rows:
            continue
        parsed = parse_lmarena_arena_rows(arena_key, rows, snapshot_date=as_of)
        if parsed is not None:
            tracks.append(parsed)

    latest_dates = [t["latest_date"] for t in tracks if t.get("latest_date")]
    payload = {
        "status": "ok" if tracks else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "lmarena",
        "source_attribution": LMARENA_ATTRIBUTION,
        "license": LMARENA_LICENSE,
        "source_url": LMARENA_PUBLIC_URL,
        "latest_eval_date": max(latest_dates) if latest_dates else as_of,
        "mix_into_pct_saturation": False,
        "tracks": tracks,
    }
    assert_payload_sanitized(payload, context="lmarena summary")
    return payload


class LMArenaScraper:
    """Async collector for LMArena HF Parquet frontier tracks with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        lma_cfg = cfg.get("lmarena", {}) or {}
        self.parquet_index_url = str(lma_cfg.get("parquet_index_url") or DEFAULT_LMARENA_PARQUET_INDEX_URL)
        self.direct_template = str(lma_cfg.get("direct_parquet_template") or DEFAULT_LMARENA_DIRECT_TEMPLATE)
        raw_arenas = lma_cfg.get("arenas")
        self.arenas: list[str] = (
            [str(a) for a in raw_arenas if str(a) in ARENA_SPECS]
            if isinstance(raw_arenas, list) and raw_arenas
            else ["agent", "webdev"]
        )
        self.user_agent = str(lma_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = Path(cache_path) if cache_path else out_dir / "cache" / "lmarena_last_ok.json"

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="tracks",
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
            "source_id": "lmarena",
            "source_attribution": LMARENA_ATTRIBUTION,
            "license": LMARENA_LICENSE,
            "source_url": LMARENA_PUBLIC_URL,
            "latest_eval_date": None,
            "mix_into_pct_saturation": False,
            "tracks": [],
        }

    async def _resolve_parquet_urls(
        self, client: AsyncHTTPClient, headers: dict[str, str]
    ) -> dict[str, str]:
        urls: dict[str, str] = {}
        try:
            index_obj = await client.get_json(self.parquet_index_url, headers=headers)
            if isinstance(index_obj, Mapping):
                for pf in index_obj.get("parquet_files") or []:
                    if not isinstance(pf, Mapping):
                        continue
                    cfg_name = str(pf.get("config") or "")
                    split = str(pf.get("split") or "")
                    u = str(pf.get("url") or "")
                    if cfg_name in self.arenas and split == "full" and u:
                        urls[cfg_name] = u
        except Exception as exc:
            logger.debug("LMArena parquet index lookup fell back to direct URLs: %s", exc)

        for arena in self.arenas:
            urls.setdefault(arena, self.direct_template.format(arena=arena))
        return urls

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent}
        try:
            url_map = await self._resolve_parquet_urls(client, headers)
            arena_rows_map: dict[str, list[dict[str, Any]]] = {}
            for arena in self.arenas:
                raw = await client.get(url_map[arena], headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
                if not raw:
                    continue
                arena_rows_map[arena] = _read_parquet_rows(raw)

            if not arena_rows_map:
                logger.warning("LMArena parquet fetch returned no valid arenas; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            parsed = parse_lmarena_tables(arena_rows_map, snapshot_date=as_of)
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("LMArena fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
