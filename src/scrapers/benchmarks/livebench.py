"""LiveBench 2.0 direct static CSV/JSON collector (https://livebench.ai/).

Connects directly to livebench.ai's v2.0 static data directory (never the stale GitHub v1
mirror), dynamically discovering the active release snapshots from the site bundle with a
configured fallback list. Parses weighted global SOTA, all 7 capability suites, cross-release
refresh deltas, and (when joined with ``model_release_dates``) model-release-date frontier
trajectories. Strictly anonymized (zero model or vendor names in external outputs).
"""

from __future__ import annotations

import csv
import io
import re
import statistics
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urljoin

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

logger = get_logger("benchmarks.livebench")

LIVEBENCH_ATTRIBUTION = "LiveBench 2.0 (livebench.ai · CC BY 4.0)"
LIVEBENCH_LICENSE = "CC BY 4.0"
LIVEBENCH_PUBLIC_URL = "https://livebench.ai/"
DEFAULT_LIVEBENCH_BASE_URL = "https://livebench.ai"
DEFAULT_KNOWN_V2_RELEASES: tuple[str, ...] = ("20261014", "20261025", "20261106", "20261216")

_SCRIPT_SRC_RE = re.compile(r'<script[^>]+src=["\']([^"\']+\.js(?:\?[^"\']*)?)["\']', re.IGNORECASE)
_RELEASE_ARRAY_RE = re.compile(r'\[(?:\s*"202[6-9]\d{4}"\s*,?)+\]')
_RELEASE_TOKEN_RE = re.compile(r'"(202[6-9]\d{4})"')

SUITE_LABELS: dict[str, tuple[str, str]] = {
    "long_agentic": ("长程 Agent 交付", "Long Agentic"),
    "reasoning": ("深度推理", "Reasoning"),
    "coding": ("软件工程编程", "Coding"),
    "browser": ("浏览器交互", "Browser"),
    "data_analysis": ("数据分析", "Data Analysis"),
    "research": ("深度研究", "Research"),
    "design": ("文档与视觉设计", "Design"),
}


def discover_livebench_v2_releases_from_js(js_text: str) -> list[str]:
    """Extract sorted LiveBench 2.0 ``YYYYMMDD`` release IDs from the livebench.ai JS bundle."""
    if not js_text:
        return []
    candidates: list[str] = []
    for arr_match in _RELEASE_ARRAY_RE.finditer(js_text):
        tokens = _RELEASE_TOKEN_RE.findall(arr_match.group(0))
        if len(tokens) >= 2:
            candidates = sorted(set(tokens))
            break
    return candidates


def extract_script_urls_from_html(html_text: str, base_url: str = DEFAULT_LIVEBENCH_BASE_URL) -> list[str]:
    if not html_text:
        return []
    urls: list[str] = []
    for m in _SCRIPT_SRC_RE.finditer(html_text):
        src = m.group(1).strip()
        if src:
            urls.append(urljoin(base_url.rstrip("/") + "/", src))
    return urls


def _build_column_weights(categories: Optional[Mapping[str, Any]]) -> dict[str, float]:
    if not isinstance(categories, Mapping):
        return {}
    weights_by_cat = categories.get("_overall_weights")
    if not isinstance(weights_by_cat, Mapping):
        weights_by_cat = {}
    col_weights: dict[str, float] = {}
    for cat_name, tasks in categories.items():
        if str(cat_name).startswith("_") or not isinstance(tasks, list):
            continue
        w = float(weights_by_cat.get(cat_name, 1.0))
        for task in tasks:
            col_weights[str(task)] = w
    return col_weights


def parse_livebench_v2_releases(
    release_tables: Mapping[str, str],
    *,
    categories: Optional[Mapping[str, Any]] = None,
    cost_csv: Optional[str] = None,
    time_csv: Optional[str] = None,
    model_release_dates: Optional[Mapping[str, str]] = None,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse one or more LiveBench 2.0 CSV releases into an anonymized multi-suite summary."""
    as_of = today_iso(snapshot_date)
    col_weights = _build_column_weights(categories)

    releases_summary: list[dict[str, Any]] = []
    latest_suite_sota: dict[str, float] = {}
    latest_dated_overall: list[tuple[Optional[str], float]] = []
    latest_dated_by_suite: dict[str, list[tuple[Optional[str], float]]] = {}
    prev_suite_sota: dict[str, float] = {}

    sorted_rels = sorted(release_tables.keys())
    for idx, rel_id in enumerate(sorted_rels):
        csv_text = release_tables[rel_id]
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        if not rows:
            continue
        task_cols = [c for c in rows[0].keys() if c and c != "model"]
        if not task_cols:
            continue

        weighted_scores: list[tuple[str, float]] = []
        suite_best: dict[str, float] = {}
        dated_overall: list[tuple[Optional[str], float]] = []
        dated_suite: dict[str, list[tuple[Optional[str], float]]] = {c: [] for c in task_cols}

        for r in rows:
            model_name = str(r.get("model") or "").strip()
            rd = lookup_model_release_date(model_name, model_release_dates)
            num = 0.0
            den = 0.0
            for c in task_cols:
                raw_v = (r.get(c) or "").strip()
                if not raw_v or raw_v.lower() == "nan":
                    continue
                try:
                    val = float(raw_v)
                except ValueError:
                    continue
                if suite_best.get(c) is None or val > suite_best[c]:
                    suite_best[c] = val
                dated_suite[c].append((rd, val))
                w = col_weights.get(c, 1.0)
                num += val * w
                den += w
            if den > 0:
                overall = num / den
                weighted_scores.append((model_name, overall))
                dated_overall.append((rd, overall))

        if not weighted_scores:
            continue
        weighted_scores.sort(key=lambda x: x[1], reverse=True)
        rel_iso = parse_iso_date(rel_id) or rel_id
        releases_summary.append(
            {
                "release_id": rel_id,
                "release_date": rel_iso,
                "models_count": len(rows),
                "suites_count": len(task_cols),
                "overall_weighted_sota": round(weighted_scores[0][1], 2),
                "suite_sota": {k: round(v, 2) for k, v in sorted(suite_best.items())},
            }
        )
        if idx == len(sorted_rels) - 1:
            latest_suite_sota = suite_best
            latest_dated_overall = dated_overall
            latest_dated_by_suite = dated_suite
        if idx == len(sorted_rels) - 2:
            prev_suite_sota = suite_best

    if not releases_summary:
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": "no_valid_livebench_v2_releases",
            "snapshot_date": as_of,
            "source_id": "livebench_v2",
            "source_attribution": LIVEBENCH_ATTRIBUTION,
            "license": LIVEBENCH_LICENSE,
            "source_url": LIVEBENCH_PUBLIC_URL,
            "latest_release_id": None,
            "latest_eval_date": None,
            "overall_weighted_sota": None,
            "quadrant": "unknown",
            "suites": [],
            "releases": [],
        }

    latest_rel = releases_summary[-1]
    earliest_rel = releases_summary[0]
    overall_traj = compute_frontier_trajectory(
        latest_dated_overall, snapshot_date=as_of, window_days=91, is_percentage=True
    )
    cutoff_3m = overall_traj["sota_3m_cutoff"]
    pre_cutoff_models = sum(1 for d, _ in latest_dated_overall if d and d <= cutoff_3m)
    overall_slope_3m = overall_traj["slope_3m"] if pre_cutoff_models >= 5 else None

    suites_out: list[dict[str, Any]] = []
    for suite_key, sota_val in sorted(latest_suite_sota.items(), key=lambda kv: kv[1]):
        zh_lbl, en_lbl = SUITE_LABELS.get(suite_key, (suite_key.replace("_", " ").title(), suite_key.replace("_", " ").title()))
        suite_pts = latest_dated_by_suite.get(suite_key, [])
        s_traj = compute_frontier_trajectory(
            suite_pts,
            snapshot_date=as_of,
            window_days=91,
            is_percentage=True,
        )
        suite_pre_cutoff = sum(1 for d, _ in suite_pts if d and d <= cutoff_3m)
        prev_v = prev_suite_sota.get(suite_key)
        delta_prev = round(sota_val - prev_v, 2) if prev_v is not None else None
        suites_out.append(
            {
                "id": f"livebench_v2_{suite_key}",
                "suite_key": suite_key,
                "name": f"LiveBench 2.0 · {en_lbl}",
                "label_zh": zh_lbl,
                "label_en": en_lbl,
                "weight": col_weights.get(suite_key, 1.0),
                "peak_sota": round(sota_val, 2),
                "quadrant": classify_saturation_quadrant(sota_val),
                "delta_vs_prev_release_pp": delta_prev,
                "slope_3m_pp": s_traj["slope_3m"] if suite_pre_cutoff >= 5 else None,
                "n_dated_points": s_traj["n_dated_points"],
            }
        )

    # Optional anonymized cost & latency medians from cost.csv / llm_time.csv
    efficiency_meta: dict[str, Any] = {}
    if cost_csv:
        cost_vals: list[float] = []
        for r in csv.DictReader(io.StringIO(cost_csv)):
            vals = [
                float(v)
                for k, v in r.items()
                if k and k != "model" and v not in (None, "", "NaN")
            ]
            if vals:
                cost_vals.append(sum(vals))
        if cost_vals:
            efficiency_meta["median_total_cost_usd"] = round(statistics.median(cost_vals), 2)
            efficiency_meta["cost_models_count"] = len(cost_vals)
    if time_csv:
        time_vals: list[float] = []
        for r in csv.DictReader(io.StringIO(time_csv)):
            vals = [
                float(v)
                for k, v in r.items()
                if k and k != "model" and v not in (None, "", "NaN")
            ]
            if vals:
                time_vals.append(sum(vals) / len(vals))
        if time_vals:
            efficiency_meta["median_avg_llm_seconds"] = round(statistics.median(time_vals), 1)
            efficiency_meta["time_models_count"] = len(time_vals)

    cross_release_delta = (
        round(latest_rel["overall_weighted_sota"] - earliest_rel["overall_weighted_sota"], 2)
        if len(releases_summary) >= 2
        else None
    )

    payload = {
        "status": "ok",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "livebench_v2",
        "source_attribution": LIVEBENCH_ATTRIBUTION,
        "license": LIVEBENCH_LICENSE,
        "source_url": LIVEBENCH_PUBLIC_URL,
        "latest_release_id": latest_rel["release_id"],
        "latest_eval_date": latest_rel["release_date"],
        "releases_count": len(releases_summary),
        "models_count_latest": latest_rel["models_count"],
        "overall_weighted_sota": latest_rel["overall_weighted_sota"],
        "cross_release_delta_pp": cross_release_delta,
        "slope_3m_pp": overall_slope_3m,
        "dated_models_joined": overall_traj["n_dated_points"],
        "quadrant": classify_saturation_quadrant(latest_rel["overall_weighted_sota"]),
        "suites": suites_out,
        "releases": releases_summary,
        "efficiency_meta": efficiency_meta,
    }
    assert_payload_sanitized(payload, context="livebench_v2 summary")
    return payload


class LiveBenchScraper:
    """Async collector for LiveBench 2.0 static CSVs on livebench.ai with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        lb_cfg = cfg.get("livebench_v2", {}) or {}
        self.base_url = str(lb_cfg.get("base_url") or DEFAULT_LIVEBENCH_BASE_URL).rstrip("/")
        raw_known = lb_cfg.get("known_releases")
        self.known_releases: list[str] = (
            [str(x) for x in raw_known if x] if isinstance(raw_known, list) and raw_known else list(DEFAULT_KNOWN_V2_RELEASES)
        )
        self.max_releases = int(lb_cfg.get("max_releases") or 4)
        self.user_agent = str(lb_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = Path(cache_path) if cache_path else out_dir / "cache" / "livebench_v2_last_ok.json"

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="suites",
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
            "source_id": "livebench_v2",
            "source_attribution": LIVEBENCH_ATTRIBUTION,
            "license": LIVEBENCH_LICENSE,
            "source_url": LIVEBENCH_PUBLIC_URL,
            "latest_release_id": None,
            "latest_eval_date": None,
            "releases_count": 0,
            "models_count_latest": 0,
            "overall_weighted_sota": None,
            "cross_release_delta_pp": None,
            "slope_3m_pp": None,
            "dated_models_joined": 0,
            "quadrant": "unknown",
            "suites": [],
            "releases": [],
            "efficiency_meta": {},
        }

    async def _discover_releases(self, client: AsyncHTTPClient, headers: dict[str, str]) -> list[str]:
        try:
            home_html = await client.get_text(f"{self.base_url}/", headers=headers)
            if home_html:
                for js_url in extract_script_urls_from_html(home_html, self.base_url)[:4]:
                    js_body = await client.get_text(js_url, headers=headers)
                    found = discover_livebench_v2_releases_from_js(js_body or "")
                    if found:
                        return found[-self.max_releases :]
        except Exception as exc:
            logger.debug("LiveBench 2.0 JS release discovery fell back to known list: %s", exc)
        return self.known_releases[-self.max_releases :]

    async def fetch(
        self,
        snapshot_date: Optional[str] = None,
        *,
        model_release_dates: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent}
        try:
            rel_ids = await self._discover_releases(client, headers)
            release_tables: dict[str, str] = {}
            for rel_id in rel_ids:
                csv_text = await client.get_text(
                    f"{self.base_url}/data/{rel_id}/table.csv", headers=headers
                )
                if csv_text and "," in csv_text:
                    release_tables[rel_id] = csv_text

            if not release_tables:
                logger.warning("LiveBench 2.0 table.csv fetch returned no valid releases; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            latest_id = sorted(release_tables.keys())[-1]
            cats = await client.get_json(
                f"{self.base_url}/data/{latest_id}/categories.json", headers=headers
            )
            cost_csv = await client.get_text(
                f"{self.base_url}/data/{latest_id}/cost.csv", headers=headers
            )
            time_csv = await client.get_text(
                f"{self.base_url}/data/{latest_id}/llm_time.csv", headers=headers
            )

            parsed = parse_livebench_v2_releases(
                release_tables,
                categories=cats if isinstance(cats, Mapping) else None,
                cost_csv=cost_csv,
                time_csv=time_csv,
                model_release_dates=model_release_dates,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("LiveBench 2.0 fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
