"""SWE-bench public leaderboard.json scraper.

Fetches https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/master/data/leaderboards.json
and extracts an anonymized SOTA frontier timeline (date + resolved % only — never
exposes vendor, model, or agent names in external outputs).
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("swebench")

DEFAULT_SWEBENCH_URL = (
    "https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/master/data/leaderboards.json"
)
SWEBENCH_PUBLIC_URL = "https://www.swebench.com/"
SWEBENCH_LICENSE = "MIT (code repository; leaderboard data terms unverified)"
SWEBENCH_LICENSE_ZH = "代码仓库 MIT（榜单数据条款待核实）"
SWEBENCH_LICENSE_STATUS = "partial_unverified"


def parse_swebench_leaderboards(
    payload: Mapping[str, Any],
    *,
    leaderboard_name: str = "Verified",
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse SWE-bench leaderboards JSON into an anonymized SOTA frontier summary."""
    as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
    as_of_d = date.fromisoformat(as_of[:10])

    leaderboards = payload.get("leaderboards") if isinstance(payload, Mapping) else None
    if not isinstance(leaderboards, list):
        raise ValueError("Missing 'leaderboards' list in SWE-bench payload")

    target_lb = None
    for lb in leaderboards:
        if isinstance(lb, Mapping) and str(lb.get("name") or "").strip().lower() == leaderboard_name.lower():
            target_lb = lb
            break
    if target_lb is None and leaderboards:
        target_lb = leaderboards[0] if isinstance(leaderboards[0], Mapping) else None
    if target_lb is None:
        raise ValueError(f"Leaderboard '{leaderboard_name}' not found in SWE-bench payload")

    pts: list[tuple[date, float]] = []
    for row in target_lb.get("results") or []:
        if not isinstance(row, Mapping):
            continue
        raw_d = str(row.get("date") or "").strip()[:10]
        raw_s = row.get("resolved")
        if not raw_d or raw_s is None:
            continue
        try:
            d = date.fromisoformat(raw_d)
            s = float(raw_s)
            pts.append((d, s))
        except (ValueError, TypeError):
            continue

    if not pts:
        return {
            "status": "unavailable",
            "leaderboard": str(target_lb.get("name") or leaderboard_name),
            "license": SWEBENCH_LICENSE,
            "license_zh": SWEBENCH_LICENSE_ZH,
            "license_status": SWEBENCH_LICENSE_STATUS,
            "source_url": SWEBENCH_PUBLIC_URL,
            "snapshot_date": as_of,
            "submission_count": 0,
            "frontier_points": [],
        }

    pts.sort(key=lambda x: x[0])
    frontier_by_date: dict[str, float] = {}
    best = -1.0
    first_50: Optional[date] = None
    first_70: Optional[date] = None
    peak_date = pts[0][0]
    for d, s in pts:
        if s > best:
            best = s
            peak_date = d
            frontier_by_date[d.isoformat()] = round(best, 2)
            if first_50 is None and best >= 50.0:
                first_50 = d
            if first_70 is None and best >= 70.0:
                first_70 = d

    last_sub_date = pts[-1][0]
    stalled_days = max(0, (as_of_d - last_sub_date).days)
    months_50_to_70 = (
        round((first_70 - first_50).days / 30.44, 1)
        if (first_50 is not None and first_70 is not None)
        else None
    )

    return {
        "status": "ok",
        "leaderboard": str(target_lb.get("name") or leaderboard_name),
        "license": SWEBENCH_LICENSE,
        "license_zh": SWEBENCH_LICENSE_ZH,
        "license_status": SWEBENCH_LICENSE_STATUS,
        "source_url": SWEBENCH_PUBLIC_URL,
        "snapshot_date": as_of,
        "submission_count": len(pts),
        "first_date": pts[0][0].isoformat(),
        "last_submission_date": last_sub_date.isoformat(),
        "peak_sota": round(best, 2),
        "peak_date": peak_date.isoformat(),
        "cross_50_date": first_50.isoformat() if first_50 else None,
        "cross_70_date": first_70.isoformat() if first_70 else None,
        "months_50_to_70": months_50_to_70,
        "stalled_days": stalled_days,
        "is_stalled": stalled_days >= 120,
        "frontier_points": [[k, v] for k, v in sorted(frontier_by_date.items())],
    }


class SWEBenchScraper:
    """Async scraper for SWE-bench public leaderboards.json with cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        swe_cfg = cfg.get("swebench", {}) or {}
        self.url: str = str(swe_cfg.get("url") or DEFAULT_SWEBENCH_URL)
        self.leaderboard_name: str = str(swe_cfg.get("leaderboard") or "Verified")
        self.user_agent: str = str(
            swe_cfg.get("user_agent") or "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/)"
        )
        self._http = http_client
        self._owns_http = http_client is None
        default_cache = Path((config or {}).get("report", {}).get("output_dir", "data")) / "cache" / "swebench_last_ok.json"
        self.cache_path = Path(cache_path) if cache_path else default_cache

    def _load_fallback(self, reason: str, snapshot_date: str) -> dict[str, Any]:
        if self.cache_path.is_file():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("frontier_points"):
                    orig_date = (
                        cached.get("last_success_date")
                        or cached.get("as_of")
                        or cached.get("snapshot_date")
                    )
                    orig_fetched_at = cached.get("fetched_at") or (
                        f"{orig_date}T00:00:00+00:00" if orig_date else None
                    )
                    cached["status"] = "degraded_fallback"
                    cached["is_stale_fallback"] = True
                    cached["degrade_reason"] = reason
                    if orig_date:
                        cached["last_success_date"] = str(orig_date)[:10]
                        cached["as_of"] = str(orig_date)[:10]
                        cached["snapshot_date"] = str(orig_date)[:10]
                    if orig_fetched_at:
                        cached["fetched_at"] = orig_fetched_at
                    cached["fallback_attempt_date"] = str(snapshot_date)[:10]
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "leaderboard": self.leaderboard_name,
            "license": SWEBENCH_LICENSE,
            "license_zh": SWEBENCH_LICENSE_ZH,
            "license_status": SWEBENCH_LICENSE_STATUS,
            "source_url": SWEBENCH_PUBLIC_URL,
            "snapshot_date": snapshot_date,
            "as_of": None,
            "last_success_date": None,
            "fetched_at": None,
            "submission_count": 0,
            "frontier_points": [],
        }

    def _save_cache(self, payload: dict[str, Any]) -> None:
        if payload.get("status") != "ok" or bool(payload.get("is_stale_fallback")):
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to write SWE-bench cache: %s", exc)

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
        client = self._http or AsyncHTTPClient()
        try:
            data = await client.get_json(
                self.url,
                headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            )
            if not isinstance(data, Mapping):
                logger.warning("SWE-bench leaderboards.json fetch returned empty/invalid; using fallback")
                return self._load_fallback("empty_response_or_http_error", as_of)
            parsed = parse_swebench_leaderboards(
                data,
                leaderboard_name=self.leaderboard_name,
                snapshot_date=as_of,
            )
            parsed["is_stale_fallback"] = False
            parsed["degrade_reason"] = ""
            parsed["last_success_date"] = as_of
            parsed["as_of"] = as_of
            parsed["fetched_at"] = datetime.now(timezone.utc).isoformat()
            if parsed.get("status") == "ok":
                self._save_cache(parsed)
            return parsed
        except Exception as exc:
            logger.warning("SWE-bench fetch failed (%s); using fallback", exc)
            return self._load_fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
