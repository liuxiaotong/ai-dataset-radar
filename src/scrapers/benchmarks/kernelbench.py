"""KernelBench GPU Hardware Roofline collector (kernelbench.com/data/models.json, MIT).

CRITICAL METRIC DISCIPLINE:
  ``models.json`` reports two very different scores per benchmark suite:
    1. ``perf``: relative board-normalized score (``cell_score / board_best``, ~83%–91%).
       NEVER use this as an absolute saturation percentage!
    2. ``cells[*].score``: absolute hardware GPU Roofline utilization fraction (0..1) on
       the flagship ``hard`` kernel suite (6 problems). Only audited-clean passing cells
       (``correct == true``, ``valid == true``, ``verdict == "clean"``) are counted over
       the full ``total_problems`` deck (failed/unclean cells count as 0).

Under the strict hardware Roofline metric, frontier models sit at ~23.4% (<40% blue ocean).
Strictly anonymized: zero model or lab names in external outputs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Optional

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

logger = get_logger("benchmarks.kernelbench")

KB_ATTRIBUTION = "KernelBench (GPU Roofline · MIT)"
KB_LICENSE = "MIT"
KB_PUBLIC_URL = "https://kernelbench.com/"
DEFAULT_KB_JSON_URL = "https://kernelbench.com/data/models.json"
_RUN_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})_")


def _extract_run_date(cell: Mapping[str, Any]) -> Optional[str]:
    rid = str(cell.get("run_id") or "").strip()
    m = _RUN_DATE_RE.match(rid)
    if m:
        return parse_iso_date(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    return None


def parse_kernelbench_models(
    raw_obj: Mapping[str, Any],
    *,
    suite_key: str = "hard",
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse ``kernelbench.com/data/models.json`` extracting absolute GPU Roofline utilization."""
    as_of = today_iso(snapshot_date)
    models = raw_obj.get("models") if isinstance(raw_obj.get("models"), list) else []
    benches_meta = raw_obj.get("benches") if isinstance(raw_obj.get("benches"), Mapping) else {}
    generated_date = parse_iso_date(raw_obj.get("generated"))

    suite_meta = benches_meta.get(suite_key) if isinstance(benches_meta.get(suite_key), Mapping) else {}
    n_problems_meta = len(suite_meta.get("problems") or []) if isinstance(suite_meta.get("problems"), list) else 0

    roofline_points: list[tuple[Optional[str], float]] = []
    all_run_dates: list[str] = []
    hard_norm_perfs: list[float] = []
    cuda_norm_perfs: list[float] = []

    best_clean_roofline: Optional[float] = None
    best_clean_passed: int = 0
    best_clean_total: int = n_problems_meta
    best_clean_date: Optional[str] = None
    n_hard_models = 0

    for m in models:
        if not isinstance(m, Mapping):
            continue
        bmap = m.get("benches")
        if not isinstance(bmap, Mapping):
            continue

        # Track latest run date across all suites for liveness
        for bobj in bmap.values():
            if not isinstance(bobj, Mapping):
                continue
            for cell in (bobj.get("cells") or {}).values():
                if isinstance(cell, Mapping):
                    rd = _extract_run_date(cell)
                    if rd:
                        all_run_dates.append(rd)

        cuda_b = bmap.get("cuda")
        if isinstance(cuda_b, Mapping) and isinstance(cuda_b.get("perf"), (int, float)):
            p = float(cuda_b["perf"])
            cuda_norm_perfs.append(round(p * 100.0 if p <= 1.05 else p, 2))

        hard_b = bmap.get(suite_key)
        if not isinstance(hard_b, Mapping):
            continue
        n_hard_models += 1
        if isinstance(hard_b.get("perf"), (int, float)):
            p = float(hard_b["perf"])
            hard_norm_perfs.append(round(p * 100.0 if p <= 1.05 else p, 2))

        cells = hard_b.get("cells") if isinstance(hard_b.get("cells"), Mapping) else {}
        total_p = int(hard_b.get("total_problems") or n_problems_meta or len(cells))
        if total_p <= 0:
            continue

        clean_scores: list[float] = []
        cell_dates: list[str] = []
        for cell in cells.values():
            if not isinstance(cell, Mapping):
                continue
            rd = _extract_run_date(cell)
            if rd:
                cell_dates.append(rd)
            # Strictly require audited-clean valid passing GPU kernel cells
            if (
                cell.get("correct") is True
                and cell.get("valid") is True
                and str(cell.get("verdict") or "").strip().lower() == "clean"
                and isinstance(cell.get("score"), (int, float))
            ):
                sc = float(cell["score"])
                if 0.0 <= sc <= 1.05:
                    clean_scores.append(sc * 100.0)

        mean_roofline_pct = round(sum(clean_scores) / float(total_p), 2)
        m_date = max(cell_dates) if cell_dates else generated_date
        if mean_roofline_pct > 0.0:
            roofline_points.append((m_date, mean_roofline_pct))

        if best_clean_roofline is None or mean_roofline_pct > best_clean_roofline:
            best_clean_roofline = mean_roofline_pct
            best_clean_passed = len(clean_scores)
            best_clean_total = total_p
            best_clean_date = m_date

    traj = compute_frontier_trajectory(
        roofline_points, snapshot_date=as_of, window_days=91, is_percentage=True
    )
    peak_sota = best_clean_roofline if best_clean_roofline is not None else traj["peak_sota"]
    quadrant = classify_saturation_quadrant(peak_sota)
    latest_eval_date = max(all_run_dates) if all_run_dates else (generated_date or as_of)

    norm_hard_max = max(hard_norm_perfs) if hard_norm_perfs else None
    norm_cuda_max = max(cuda_norm_perfs) if cuda_norm_perfs else None

    payload = {
        "status": "ok" if peak_sota is not None else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "kernelbench",
        "source_attribution": KB_ATTRIBUTION,
        "license": KB_LICENSE,
        "source_url": KB_PUBLIC_URL,
        "json_url": DEFAULT_KB_JSON_URL,
        "suite_key": suite_key,
        "metric_kind": "absolute_gpu_roofline_pct",
        "display_name": "KernelBench (Roofline)",
        "generated_date": generated_date,
        "latest_eval_date": latest_eval_date,
        "n_models_total": len(models),
        "n_suite_models": n_hard_models,
        "n_problems": best_clean_total,
        "best_clean_passed": best_clean_passed,
        "peak_sota": peak_sota,
        "peak_date": best_clean_date or traj["peak_date"],
        "quadrant": quadrant,
        "slope_3m_pp": traj["slope_3m"],
        # Recorded strictly as audit metadata so normalized perf is never confused with Roofline %
        "normalized_perf_warning": {
            "hard_max_normalized_pct": norm_hard_max,
            "cuda_max_normalized_pct": norm_cuda_max,
            "note": "Board-normalized relative perf (not absolute hardware utilization); excluded from saturation metric.",
        },
        "note_zh": f"绝对硬件 Roofline 利用率（{best_clean_passed}/{best_clean_total} clean；非归一化相对分）",
        "note_en": f"Absolute GPU Roofline % ({best_clean_passed}/{best_clean_total} clean; not normalized perf)",
        "frontier_points": traj["frontier_points"],
    }
    assert_payload_sanitized(payload, context="kernelbench summary")
    return payload


class KernelBenchScraper:
    """Async collector for KernelBench absolute GPU Roofline utilization."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        kb_cfg = cfg.get("kernelbench", {}) or {}
        self.url = str(kb_cfg.get("url") or DEFAULT_KB_JSON_URL)
        self.suite_key = str(kb_cfg.get("suite_key") or "hard")
        self.user_agent = str(kb_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "kernelbench_last_ok.json"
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
            "source_id": "kernelbench",
            "source_attribution": KB_ATTRIBUTION,
            "license": KB_LICENSE,
            "source_url": KB_PUBLIC_URL,
            "json_url": self.url,
            "display_name": "KernelBench (Roofline)",
            "latest_eval_date": None,
            "peak_sota": None,
            "quadrant": "unknown",
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            raw_bytes = await client.get(self.url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            if not raw_bytes:
                logger.warning("KernelBench models.json fetch failed; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)
            import json

            raw_obj = json.loads(raw_bytes)
            if not isinstance(raw_obj, Mapping) or not isinstance(raw_obj.get("models"), list):
                return self._fallback("invalid_json_structure", as_of)
            parsed = parse_kernelbench_models(raw_obj, suite_key=self.suite_key, snapshot_date=as_of)
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("KernelBench fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
