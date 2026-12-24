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
from collections import defaultdict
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

# Curated, non-vendor, commercial-safe headline benchmarks in EEE spanning all 3 quadrants
# (intentionally excludes ARC-AGI / LiveBench / tau-bench / SWE-bench to avoid overlap
# with dedicated first-party P0/P1 scrapers).
CURATED_EEE_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "evaluation_id": "vals-ai%2Fhlab",
        "id": "eee_hlab_legal",
        "name": "HLAB Legal",
        "source_label": "Vals AI",
        "track_id": "legal",
        "track_zh": "执业法律推理",
        "track_en": "Legal Reasoning & Practice",
    },
    {
        "evaluation_id": "vals-ai%2Fmedcode",
        "id": "eee_medcode",
        "name": "MedCode",
        "source_label": "Vals AI",
        "track_id": "medical",
        "track_zh": "医疗临床编码",
        "track_en": "Medical Coding",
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
    },
    {
        "evaluation_id": "vals-ai%2Ffinance-agent",
        "id": "eee_finance_agent",
        "name": "Finance Agent",
        "source_label": "Vals AI",
        "track_id": "finance",
        "track_zh": "金融分析 Agent",
        "track_en": "Finance Agent",
    },
    {
        "evaluation_id": "vals-ai%2Fterminal-bench-4",
        "id": "eee_terminal_bench_4",
        "name": "Terminal-Bench 4.0",
        "source_label": "Vals AI",
        "track_id": "terminal_agent",
        "track_zh": "终端运维 Agent",
        "track_en": "Terminal Agent",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Fhle",
        "id": "eee_hle",
        "name": "Humanity's Last Exam",
        "source_label": "CAIS / Every Eval Ever",
        "track_id": "frontier_research",
        "track_zh": "前沿综合科研",
        "track_en": "Frontier Research",
    },
    {
        "evaluation_id": "llm-stats%2Fosworld-verified",
        "id": "eee_osworld_verified",
        "name": "OSWorld Verified",
        "source_label": "OSWorld",
        "track_id": "desktop_agent",
        "track_zh": "单机桌面 Agent",
        "track_en": "Desktop OS Agent",
    },
    {
        "evaluation_id": "vals-ai%2Fmmmu",
        "id": "eee_mmmu",
        "name": "MMMU",
        "source_label": "Vals AI",
        "track_id": "multimodal",
        "track_zh": "多模态图文 QA",
        "track_en": "Multimodal QA",
    },
    {
        "evaluation_id": "paperswithcode%2Fbrowsecomp",
        "id": "eee_browsecomp",
        "name": "BrowseComp",
        "source_label": "Every Eval Ever",
        "track_id": "web_search_agent",
        "track_zh": "深度网页检索 Agent",
        "track_en": "Web Search Agent",
    },
    {
        "evaluation_id": "artificial-analysis-llms%2Fgpqa",
        "id": "eee_gpqa_diamond",
        "name": "GPQA Diamond",
        "source_label": "Every Eval Ever",
        "track_id": "science_qa",
        "track_zh": "博士科学 QA",
        "track_en": "PhD Science QA",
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


def build_model_release_dates_table(
    models_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build global ``model_release_dates`` lookup map (internal) + sanitized aggregate stats.

    Returns ``(release_dates_map, sanitized_meta)``. The ``release_dates_map`` contains
    raw model keys and MUST stay in internal cache/memory — never embed it in external JSON.
    """
    release_map: dict[str, str] = {}
    dated_models = 0
    valid_dates: list[str] = []

    for row in models_rows:
        if not isinstance(row, Mapping):
            continue
        rd = parse_iso_date(row.get("release_date"))
        if not rd:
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

    meta = {
        "total_models_count": len(models_rows),
        "dated_models_count": dated_models,
        "lookup_keys_count": len(release_map),
        "earliest_release_date": min(valid_dates) if valid_dates else None,
        "latest_release_date": max(valid_dates) if valid_dates else None,
    }
    return release_map, meta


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
    release_map, dates_meta = build_model_release_dates_table(models_rows)

    ev_by_id: dict[str, Mapping[str, Any]] = {}
    for row in evals_view_rows:
        if not isinstance(row, Mapping):
            continue
        eid = str(row.get("evaluation_id") or "").strip()
        if eid:
            ev_by_id[eid] = row

    wanted_ids = {spec["evaluation_id"] for spec in CURATED_EEE_BENCHMARKS}
    results_by_eid: dict[str, list[tuple[Optional[str], float]]] = defaultdict(list)

    for row in eval_results_rows:
        if not isinstance(row, Mapping):
            continue
        eid = str(row.get("evaluation_id") or "").strip()
        if eid not in wanted_ids:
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
        rd = (
            release_map.get(str(row.get("model_key") or ""))
            or release_map.get(str(row.get("model_id") or ""))
            or parse_iso_date(row.get("evaluation_timestamp"))
        )
        results_by_eid[eid].append((rd, float(sc)))

    benchmarks: list[dict[str, Any]] = []
    for spec in CURATED_EEE_BENCHMARKS:
        eid = spec["evaluation_id"]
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
                continue
            peak_sota = round(float(top_raw) * (100.0 if float(top_raw) <= 1.05 else 1.0), 2)
            traj = {
                "n_total_points": int(ev_meta.get("scored_models_count") or 0),
                "n_dated_points": 0,
                "earliest_date": None,
                "latest_date": None,
                "peak_sota": peak_sota,
                "peak_date": None,
                "days_50_to_70": None,
                "months_50_to_70": None,
                "sota_3m_ago": None,
                "slope_3m": None,
                "frontier_points": [],
            }

        if peak_sota is None:
            continue

        sat_obj = ev_meta.get("saturation") if isinstance(ev_meta.get("saturation"), Mapping) else {}
        native_sat_index = (
            round(float(sat_obj["index"]), 3)
            if isinstance(sat_obj.get("index"), (int, float))
            else None
        )

        benchmarks.append(
            {
                "id": spec["id"],
                "name": sanitize_benchmark_label(spec["name"]),
                "source_id": "every_eval_ever",
                "source_label": str(spec.get("source_label") or "Every Eval Ever"),
                "is_legacy": bool(spec.get("is_legacy", False)),
                "track_id": spec["track_id"],
                "track_zh": spec["track_zh"],
                "track_en": spec["track_en"],
                "metric_unit": "pct",
                "peak_sota": peak_sota,
                "peak_date": traj["peak_date"],
                "earliest_date": traj["earliest_date"],
                "latest_date": traj["latest_date"],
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
        )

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
        },
        "model_release_dates_meta": dates_meta,
        "benchmarks": benchmarks,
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
            "catalog_stats": {"total_evaluations": 0, "total_eval_results": 0, "curated_benchmarks_count": 0},
            "model_release_dates_meta": {
                "total_models_count": 0,
                "dated_models_count": 0,
                "lookup_keys_count": 0,
                "earliest_release_date": None,
                "latest_release_date": None,
            },
            "benchmarks": [],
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
