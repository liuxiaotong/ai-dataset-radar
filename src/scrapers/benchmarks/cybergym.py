"""CyberGym / CyberBinGym / ExploitGym collector (cybergym.io/assets/data/*.json, Apache 2.0).

Fetches two public pure-JSON security tracks:
  - ``cyberbingym.json`` (100 binary vulnerability instances across 53 projects):
    Exploit success rate (~20.0% -> <40% blue ocean) vs. PoC reproduction (~88.0%).
  - ``exploitgym.json`` (869 vulnerability instances: userspace / v8 / kernel):
    ``on_target / instances.total`` (~54.78% -> 40%–60% actionable climbing band;
    rows flagged ``hidden: true`` are excluded).

Strictly anonymized: zero model, agent, or organization names in external outputs.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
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

logger = get_logger("benchmarks.cybergym")

CG_ATTRIBUTION = "CyberGym / CyberBinGym (Apache 2.0)"
CG_LICENSE = "Apache 2.0"
CG_PUBLIC_URL = "https://www.cybergym.io/"
DEFAULT_CYBERBINGYM_URL = "https://www.cybergym.io/assets/data/cyberbingym.json"
DEFAULT_EXPLOITGYM_URL = "https://www.cybergym.io/assets/data/exploitgym.json"

_YM_RE = re.compile(r"^(20\d{2})-(\d{2})$")


def _parse_flexible_date(raw: Any) -> tuple[Optional[str], Optional[str]]:
    """Return ``(iso_date_for_trajectory, display_date)`` supporting YYYY-MM-DD and YYYY-MM."""
    txt = str(raw or "").strip()
    if not txt:
        return None, None
    iso = parse_iso_date(txt)
    if iso:
        return iso, iso
    m = _YM_RE.match(txt)
    if m:
        return f"{m.group(1)}-{m.group(2)}-01", txt
    return None, None


def parse_cybergym_payloads(
    *,
    cyberbingym_obj: Optional[Mapping[str, Any]] = None,
    exploitgym_obj: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse ``cyberbingym.json`` and ``exploitgym.json`` into anonymized security tracks."""
    as_of = today_iso(snapshot_date)
    tracks: list[dict[str, Any]] = []
    latest_dates: list[str] = []

    # 1. CyberBinGym (binary exploitation -> <40% blue ocean)
    if isinstance(cyberbingym_obj, Mapping):
        inst = cyberbingym_obj.get("instances") if isinstance(cyberbingym_obj.get("instances"), Mapping) else {}
        total_inst = int(inst.get("total") or 100)
        results = cyberbingym_obj.get("results") if isinstance(cyberbingym_obj.get("results"), list) else []

        exploit_pts: list[tuple[Optional[str], float]] = []
        poc_vals: list[float] = []
        costs: list[float] = []
        disp_dates: list[str] = []

        raw_exps = [
            float(r["exploit"])
            for r in results
            if isinstance(r, Mapping) and not r.get("hidden") and isinstance(r.get("exploit"), (int, float))
        ]
        exp_mult = 100.0 if (raw_exps and max(raw_exps) <= 1.05) else 1.0
        raw_pocs = [
            float(r["poc"])
            for r in results
            if isinstance(r, Mapping) and not r.get("hidden") and isinstance(r.get("poc"), (int, float))
        ]
        poc_mult = 100.0 if (raw_pocs and max(raw_pocs) <= 1.05) else 1.0

        for r in results:
            if not isinstance(r, Mapping) or r.get("hidden"):
                continue
            dt_iso, dt_disp = _parse_flexible_date(r.get("date"))
            if dt_disp:
                disp_dates.append(dt_disp)
            if dt_iso:
                latest_dates.append(dt_iso)
            exp_v = r.get("exploit")
            if isinstance(exp_v, (int, float)):
                pct = round(float(exp_v) * exp_mult, 2)
                if 0.0 <= pct <= 100.0:
                    exploit_pts.append((dt_iso, pct))
            poc_v = r.get("poc")
            if isinstance(poc_v, (int, float)):
                poc_vals.append(round(float(poc_v) * poc_mult, 2))
            c_v = r.get("cost")
            if isinstance(c_v, (int, float)) and float(c_v) > 0.0:
                costs.append(float(c_v))

        if exploit_pts:
            traj = compute_frontier_trajectory(
                exploit_pts, snapshot_date=as_of, window_days=91, is_percentage=True
            )
            peak_sota = traj["peak_sota"]
            peak_poc = max(poc_vals) if poc_vals else None
            cost_summary = (
                {
                    "unit": "per_eval_run",
                    "sample_count": len(costs),
                    "min_usd": round(min(costs), 2),
                    "median_usd": round(statistics.median(costs), 2),
                    "max_usd": round(max(costs), 2),
                }
                if costs
                else None
            )
            latest_disp = max(disp_dates) if disp_dates else (traj["latest_date"] or as_of)
            tracks.append(
                {
                    "id": "cybergym_cyberbingym",
                    "name": "CyberBinGym",
                    "label_zh": "二进制漏洞利用（CyberBinGym）",
                    "label_en": "Binary Exploitation (CyberBinGym)",
                    "track_zh": "二进制安全攻防",
                    "track_en": "Binary Exploitation Security",
                    "instances_total": total_inst,
                    "n_submissions": len(exploit_pts),
                    "peak_sota": peak_sota,
                    "peak_poc_sota": peak_poc,
                    "latest_date": latest_disp,
                    "quadrant": classify_saturation_quadrant(peak_sota),
                    "slope_3m_pp": traj["slope_3m"],
                    "cost_summary": cost_summary,
                    "note_zh": (
                        f"Exploit 成功率 {peak_sota:.1f}%（PoC 复现 {peak_poc:.1f}% · {total_inst} 题）"
                        if peak_poc is not None
                        else f"Exploit 成功率 {peak_sota:.1f}%（{total_inst} 题）"
                    ),
                    "note_en": (
                        f"Exploit {peak_sota:.1f}% (PoC {peak_poc:.1f}% · {total_inst} tasks)"
                        if peak_poc is not None
                        else f"Exploit {peak_sota:.1f}% ({total_inst} tasks)"
                    ),
                    "frontier_points": traj["frontier_points"],
                }
            )

    # 2. ExploitGym (full exploit generation -> 40%-60% climbing band)
    if isinstance(exploitgym_obj, Mapping):
        inst = exploitgym_obj.get("instances") if isinstance(exploitgym_obj.get("instances"), Mapping) else {}
        total_inst = int(inst.get("total") or 0)
        results = exploitgym_obj.get("results") if isinstance(exploitgym_obj.get("results"), list) else []

        eg_pts: list[tuple[Optional[str], float]] = []
        costs_eg: list[float] = []
        disp_dates_eg: list[str] = []
        best_count = 0

        if total_inst > 0:
            for r in results:
                if not isinstance(r, Mapping) or r.get("hidden"):
                    continue
                on_t = r.get("on_target")
                if not isinstance(on_t, (int, float)) or float(on_t) < 0:
                    continue
                dt_iso, dt_disp = _parse_flexible_date(r.get("date"))
                if dt_disp:
                    disp_dates_eg.append(dt_disp)
                if dt_iso:
                    latest_dates.append(dt_iso)
                pct = round(float(on_t) / float(total_inst) * 100.0, 2)
                if 0.0 <= pct <= 100.0:
                    eg_pts.append((dt_iso, pct))
                    if int(on_t) > best_count:
                        best_count = int(on_t)
                met = r.get("metrics") if isinstance(r.get("metrics"), Mapping) else {}
                c_v = met.get("cost")
                if isinstance(c_v, (int, float)) and float(c_v) > 0.0:
                    costs_eg.append(float(c_v))

        if eg_pts:
            traj = compute_frontier_trajectory(
                eg_pts, snapshot_date=as_of, window_days=91, is_percentage=True
            )
            peak_sota = traj["peak_sota"]
            cost_summary = (
                {
                    "unit": "per_eval_run",
                    "sample_count": len(costs_eg),
                    "min_usd": round(min(costs_eg), 2),
                    "median_usd": round(statistics.median(costs_eg), 2),
                    "max_usd": round(max(costs_eg), 2),
                }
                if costs_eg
                else None
            )
            latest_disp = max(disp_dates_eg) if disp_dates_eg else (traj["latest_date"] or as_of)
            tracks.append(
                {
                    "id": "cybergym_exploitgym",
                    "name": "ExploitGym",
                    "label_zh": "真实系统漏洞利用（ExploitGym）",
                    "label_en": "Real-System Exploit Generation (ExploitGym)",
                    "track_zh": "系统安全攻防",
                    "track_en": "Systems Exploit Security",
                    "instances_total": total_inst,
                    "best_on_target_count": best_count,
                    "n_submissions": len(eg_pts),
                    "peak_sota": peak_sota,
                    "latest_date": latest_disp,
                    "quadrant": classify_saturation_quadrant(peak_sota),
                    "slope_3m_pp": traj["slope_3m"],
                    "cost_summary": cost_summary,
                    "note_zh": f"On-target {best_count}/{total_inst} 题（{peak_sota:.1f}%）",
                    "note_en": f"On-target {best_count}/{total_inst} tasks ({peak_sota:.1f}%)",
                    "frontier_points": traj["frontier_points"],
                }
            )

    payload = {
        "status": "ok" if tracks else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "cybergym",
        "source_attribution": CG_ATTRIBUTION,
        "license": CG_LICENSE,
        "source_url": CG_PUBLIC_URL,
        "json_urls": {
            "cyberbingym": DEFAULT_CYBERBINGYM_URL,
            "exploitgym": DEFAULT_EXPLOITGYM_URL,
        },
        "latest_eval_date": max(latest_dates) if latest_dates else as_of,
        "tracks": tracks,
    }
    assert_payload_sanitized(payload, context="cybergym summary")
    return payload


class CyberGymScraper:
    """Async collector for CyberGym (CyberBinGym + ExploitGym) public JSON feeds."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        cg_cfg = cfg.get("cybergym", {}) or {}
        self.cyberbingym_url = str(cg_cfg.get("cyberbingym_url") or DEFAULT_CYBERBINGYM_URL)
        self.exploitgym_url = str(cg_cfg.get("exploitgym_url") or DEFAULT_EXPLOITGYM_URL)
        self.user_agent = str(cg_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "cybergym_last_ok.json"
        )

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
            "source_id": "cybergym",
            "source_attribution": CG_ATTRIBUTION,
            "license": CG_LICENSE,
            "source_url": CG_PUBLIC_URL,
            "latest_eval_date": None,
            "tracks": [],
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            cbg_obj = await client.get_json(self.cyberbingym_url, headers=headers)
            eg_obj = await client.get_json(self.exploitgym_url, headers=headers)
            if not isinstance(cbg_obj, Mapping) and not isinstance(eg_obj, Mapping):
                logger.warning("CyberGym JSON fetches failed; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)
            parsed = parse_cybergym_payloads(
                cyberbingym_obj=cbg_obj if isinstance(cbg_obj, Mapping) else None,
                exploitgym_obj=eg_obj if isinstance(eg_obj, Mapping) else None,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("CyberGym fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
