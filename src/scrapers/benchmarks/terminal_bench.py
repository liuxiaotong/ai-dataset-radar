"""Terminal-Bench rolling latest official collector (tbench.ai + Harbor API, Apache 2.0).

Dynamically discovers the active rolling version slug from ``https://www.tbench.ai/``
(zero hardcoded version numbers — automatically tracks 4.1 -> 4.2 -> 5.0+) and queries
the public unauthenticated Harbor REST API:
  ``POST https://api.harborframework.com/functions/v1/leaderboard-read``

Separates single-model submissions (``is_router != true``) from multi-model routing
systems (``is_router == true``) so the Observatory can flag single-model pre-saturation
(60%–70%) vs. router systems already crossing the 70% threshold.

Strictly anonymized: zero model, agent, or organization names in external outputs.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    parse_iso_date,
    sanitize_benchmark_label,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.terminal_bench")

TB_ATTRIBUTION = "Terminal-Bench / Harbor (Apache 2.0)"
TB_LICENSE = "Apache 2.0"
DEFAULT_TB_HOME_URL = "https://www.tbench.ai/"
DEFAULT_TB_API_URL = "https://api.harborframework.com/functions/v1/leaderboard-read"
DEFAULT_TB_PACKAGE = "terminal-bench/terminal-bench"

_RSC_ESCAPED_PKG_NAME_RE = re.compile(
    r'\\"package\\":\\"([^"\\]+)\\"[^}]{0,300}?\\"name\\":\\"([^"\\]+)\\"'
)
_RSC_PLAIN_PKG_NAME_RE = re.compile(
    r'"package"\s*:\s*"([^"]+)"[^}]{0,300}?"name"\s*:\s*"([^"]+)"'
)
_VERSION_SLUG_RE = re.compile(r"^\d+-\d+(?:-\d+)?$")


def diagnose_terminal_bench_html_contract(
    html_text: str,
) -> tuple[Optional[tuple[str, str]], str]:
    """Validate and extract rolling ``(package, name)`` from ``https://www.tbench.ai/`` HTML.

    Returns ``((package, version_slug), "")`` on success or ``(None, reason_code)``
    with a precise contract-mismatch diagnostic on failure.
    """
    text = str(html_text or "")
    if not text.strip():
        return None, "contract_mismatch:terminal_bench_empty_html"
    found_any_pkg = False
    found_tb_pkg = False
    for pat in (_RSC_ESCAPED_PKG_NAME_RE, _RSC_PLAIN_PKG_NAME_RE):
        matches = pat.findall(text)
        if matches:
            found_any_pkg = True
        for pkg, name in matches:
            if "terminal-bench" in pkg.lower():
                found_tb_pkg = True
                if _VERSION_SLUG_RE.match(name.strip()):
                    return (pkg.strip(), name.strip()), ""
        for pkg, name in matches:
            if "terminal-bench" in pkg.lower() and name.strip():
                return (pkg.strip(), name.strip()), ""
    if not found_any_pkg:
        if "terminal-bench" in text.lower():
            return None, "contract_mismatch:terminal_bench_package_name_schema_changed"
        return None, "contract_mismatch:terminal_bench_missing_rsc_package_payload"
    if not found_tb_pkg:
        return None, "contract_mismatch:terminal_bench_package_not_found"
    return None, "contract_mismatch:terminal_bench_missing_version_slug"


def discover_terminal_bench_latest_from_html(html_text: str) -> Optional[tuple[str, str]]:
    """Extract the rolling ``(package, name)`` tuple from ``https://www.tbench.ai/`` RSC HTML.

    Returns e.g. ``("terminal-bench/terminal-bench", "4-1-0")`` without hardcoding any version.
    """
    discovered, reason = diagnose_terminal_bench_html_contract(html_text)
    if discovered is None and reason:
        logger.warning(
            "Terminal-Bench HTML contract mismatch (%s); expected RSC package/name slug for %s",
            reason,
            DEFAULT_TB_PACKAGE,
        )
    return discovered


def _format_version_display(leaderboard_meta: Mapping[str, Any], version_slug: str) -> tuple[str, str]:
    """Derive human-readable ``(title, version_label)`` from Harbor API leaderboard metadata."""
    raw_title = str(leaderboard_meta.get("title") or "").strip()
    raw_slug = str(leaderboard_meta.get("name") or version_slug or "").strip()

    ver_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", raw_title)
    if ver_match:
        ver_label = ver_match.group(1)
    elif raw_slug:
        parts = raw_slug.split("-")
        if len(parts) >= 2 and all(p.isdigit() for p in parts):
            ver_label = f"{parts[0]}.{parts[1]}" if (len(parts) == 2 or parts[2] == "0") else ".".join(parts)
        else:
            ver_label = raw_slug
    else:
        ver_label = "Latest"

    title = sanitize_benchmark_label(raw_title or f"Terminal-Bench {ver_label}", fallback=f"Terminal-Bench {ver_label}")
    return title, ver_label


def parse_terminal_bench_payload(
    leaderboard_meta: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    version_slug: str = "",
    package_name: str = DEFAULT_TB_PACKAGE,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse Harbor API ``leaderboard-read`` response into anonymized single-model vs. router metrics."""
    as_of = today_iso(snapshot_date)
    title, version_label = _format_version_display(leaderboard_meta, version_slug)
    lb_updated = parse_iso_date(leaderboard_meta.get("updated_at"))

    single_points: list[tuple[Optional[str], float]] = []
    router_points: list[tuple[Optional[str], float]] = []
    all_points: list[tuple[Optional[str], float]] = []

    best_single: Optional[dict[str, Any]] = None
    best_router: Optional[dict[str, Any]] = None
    single_costs: list[float] = []
    all_eval_dates: list[str] = []

    # Determine accuracy scale from Harbor metrics_schema or table-wide max (NEVER per-row,
    # because a weak model scoring 0.91% on a 0..100 leaderboard must NOT be multiplied by 100!).
    acc_schema = (
        ((leaderboard_meta.get("metrics_schema") or {}).get("properties") or {}).get("accuracy")
        if isinstance(leaderboard_meta, Mapping)
        else None
    )
    schema_max = (
        float(acc_schema["maximum"])
        if isinstance(acc_schema, Mapping) and isinstance(acc_schema.get("maximum"), (int, float))
        else None
    )
    raw_accs = [
        float((row.get("metrics") or {}).get("accuracy"))
        for row in (rows or [])
        if isinstance(row, Mapping)
        and isinstance((row.get("metrics") or {}).get("accuracy"), (int, float))
    ]
    is_unit_scale = (
        (schema_max is not None and schema_max <= 1.05)
        or (schema_max is None and bool(raw_accs) and max(raw_accs) <= 1.05)
    )
    scale_mult = 100.0 if is_unit_scale else 1.0

    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        status = str(row.get("status") or "display").lower()
        if status not in ("display", "published", "active", ""):
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}

        acc_raw = metrics.get("accuracy")
        if not isinstance(acc_raw, (int, float)):
            continue
        acc = round(float(acc_raw) * scale_mult, 2)
        if not (0.0 <= acc <= 100.05):
            continue

        ci_raw = metrics.get("accuracy_ci95_half_width")
        ci95 = (
            round(float(ci_raw) * scale_mult, 2)
            if isinstance(ci_raw, (int, float)) and float(ci_raw) >= 0.0
            else None
        )
        cost_raw = metrics.get("total_cost_usd")
        cost_usd = round(float(cost_raw), 2) if isinstance(cost_raw, (int, float)) and float(cost_raw) > 0.0 else None

        dt = (
            parse_iso_date(meta.get("date"))
            or parse_iso_date(meta.get("release_date"))
            or parse_iso_date(row.get("updated_at"))
            or parse_iso_date(row.get("created_at"))
        )
        if dt:
            all_eval_dates.append(dt)

        is_router = bool(meta.get("is_router", False))
        all_points.append((dt, acc))

        entry = {
            "accuracy": acc,
            "ci95_half_width": ci95,
            "date": dt,
            "cost_usd": cost_usd,
            "n_trials": int(metrics.get("n_trials") or row.get("n_trials") or 0) or None,
        }
        if is_router:
            router_points.append((dt, acc))
            if best_router is None or acc > best_router["accuracy"]:
                best_router = entry
        else:
            single_points.append((dt, acc))
            if cost_usd is not None:
                single_costs.append(cost_usd)
            if best_single is None or acc > best_single["accuracy"]:
                best_single = entry

    single_traj = compute_frontier_trajectory(
        single_points, snapshot_date=as_of, window_days=91, is_percentage=True
    )
    router_traj = compute_frontier_trajectory(
        router_points, snapshot_date=as_of, window_days=91, is_percentage=True
    )

    single_peak = best_single["accuracy"] if best_single else single_traj["peak_sota"]
    router_peak = best_router["accuracy"] if best_router else router_traj["peak_sota"]
    primary_sota = single_peak if single_peak is not None else router_peak
    quadrant = classify_saturation_quadrant(primary_sota)

    cost_summary: Optional[dict[str, Any]] = None
    if single_costs:
        cost_summary = {
            "unit": "per_eval_run",
            "sample_count": len(single_costs),
            "min_usd": round(min(single_costs), 2),
            "median_usd": round(statistics.median(single_costs), 2),
            "max_usd": round(max(single_costs), 2),
            "peak_sota_cost_usd": best_single["cost_usd"] if best_single else None,
        }

    # Explicit bilingual single-model vs. router callout (including ±95% CI when available)
    single_ci = best_single["ci95_half_width"] if best_single else None
    router_ci = best_router["ci95_half_width"] if best_router else None
    s_txt = (
        f"{single_peak:.1f}% ± {float(single_ci):.1f}%"
        if (single_peak is not None and single_ci is not None)
        else (f"{single_peak:.1f}%" if single_peak is not None else "")
    )
    r_txt = (
        f"{router_peak:.1f}% ± {float(router_ci):.1f}%"
        if (router_peak is not None and router_ci is not None)
        else (f"{router_peak:.1f}%" if router_peak is not None else "")
    )
    note_zh = ""
    note_en = ""
    if single_peak is not None and router_peak is not None:
        if router_peak >= 70.0:
            note_zh = f"单模型 {s_txt} · 路由系统 {r_txt}（已过 70%）"
            note_en = f"Single-model {s_txt} · Router {r_txt} (>70%)"
        else:
            note_zh = f"单模型 {s_txt} · 路由系统 {r_txt}"
            note_en = f"Single-model {s_txt} · Router {r_txt}"
    elif single_peak is not None:
        note_zh = f"单模型最高 {s_txt}（滚动最新版）"
        note_en = f"Single-model SOTA {s_txt} (rolling latest)"

    latest_date_candidates = [d for d in (lb_updated, max(all_eval_dates) if all_eval_dates else None) if d]
    latest_eval_date = max(latest_date_candidates) if latest_date_candidates else as_of

    payload = {
        "status": "ok" if primary_sota is not None else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "terminal_bench",
        "source_attribution": TB_ATTRIBUTION,
        "license": TB_LICENSE,
        "source_url": DEFAULT_TB_HOME_URL,
        "api_url": DEFAULT_TB_API_URL,
        "package": package_name,
        "version_slug": str(leaderboard_meta.get("name") or version_slug or ""),
        "version_label": version_label,
        "display_name": title,
        "latest_eval_date": latest_eval_date,
        "leaderboard_updated_at": lb_updated,
        "n_total_rows": len(all_points),
        "n_single_model_rows": len(single_points),
        "n_router_rows": len(router_points),
        "peak_sota": primary_sota,
        "single_model_peak_sota": single_peak,
        "single_model_ci95_half_width": best_single["ci95_half_width"] if best_single else None,
        "single_model_peak_date": best_single["date"] if best_single else single_traj["peak_date"],
        "router_peak_sota": router_peak,
        "router_ci95_half_width": best_router["ci95_half_width"] if best_router else None,
        "router_peak_date": best_router["date"] if best_router else router_traj["peak_date"],
        "router_crossed_70": bool(router_peak is not None and router_peak >= 70.0),
        "quadrant": quadrant,
        "slope_3m_pp": single_traj["slope_3m"],
        "months_50_to_70": single_traj["months_50_to_70"],
        "cost_summary": cost_summary,
        "note_zh": note_zh,
        "note_en": note_en,
        "frontier_points": single_traj["frontier_points"],
    }
    assert_payload_sanitized(payload, context="terminal_bench summary")
    return payload


class TerminalBenchScraper:
    """Async collector for Terminal-Bench rolling latest official Harbor API."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        tb_cfg = cfg.get("terminal_bench", {}) or {}
        self.home_url = str(tb_cfg.get("home_url") or DEFAULT_TB_HOME_URL)
        self.api_url = str(tb_cfg.get("api_url") or DEFAULT_TB_API_URL)
        self.page_size = int(tb_cfg.get("page_size") or 100)
        self.user_agent = str(tb_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "terminal_bench_last_ok.json"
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
            "source_id": "terminal_bench",
            "source_attribution": TB_ATTRIBUTION,
            "license": TB_LICENSE,
            "source_url": self.home_url,
            "api_url": self.api_url,
            "version_slug": "",
            "version_label": "",
            "display_name": "Terminal-Bench",
            "latest_eval_date": None,
            "peak_sota": None,
            "single_model_peak_sota": None,
            "router_peak_sota": None,
            "quadrant": "unknown",
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent}
        try:
            home_html = await client.get_text(self.home_url, headers=headers)
            if not home_html:
                logger.warning(
                    "Terminal-Bench home page fetch failed (%s returned empty/HTTP error); using fallback",
                    self.home_url,
                )
                return self._fallback("home_http_fetch_failed", as_of)
            discovered, contract_err = diagnose_terminal_bench_html_contract(home_html)
            if not discovered:
                logger.warning(
                    "Terminal-Bench HTML contract check failed for %s (%s); using fallback",
                    self.home_url,
                    contract_err,
                )
                return self._fallback(contract_err or "version_discovery_failed", as_of)

            pkg_name, ver_slug = discovered
            api_headers = {
                "User-Agent": self.user_agent,
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            first_page = await client.post_json(
                self.api_url,
                json_body={"package": pkg_name, "name": ver_slug, "page": 1, "page_size": self.page_size},
                headers=api_headers,
            )
            if not isinstance(first_page, Mapping) or not isinstance(first_page.get("rows"), list):
                logger.warning(
                    "Terminal-Bench Harbor API contract failure (%s for %s@%s returned non-list rows); using fallback",
                    self.api_url,
                    pkg_name,
                    ver_slug,
                )
                return self._fallback("contract_mismatch:harbor_api_invalid_rows", as_of)

            all_rows: list[Mapping[str, Any]] = list(first_page.get("rows") or [])
            lb_meta = first_page.get("leaderboard") if isinstance(first_page.get("leaderboard"), Mapping) else {}
            pagination = first_page.get("pagination") if isinstance(first_page.get("pagination"), Mapping) else {}
            total_pages = min(int(pagination.get("total_pages") or 1), 10)
            for pg in range(2, total_pages + 1):
                nxt = await client.post_json(
                    self.api_url,
                    json_body={"package": pkg_name, "name": ver_slug, "page": pg, "page_size": self.page_size},
                    headers=api_headers,
                )
                if isinstance(nxt, Mapping) and isinstance(nxt.get("rows"), list):
                    all_rows.extend(nxt["rows"])

            parsed = parse_terminal_bench_payload(
                lb_meta,
                all_rows,
                version_slug=ver_slug,
                package_name=pkg_name,
                snapshot_date=as_of,
            )
            if parsed.get("status") != "ok":
                logger.warning(
                    "Terminal-Bench parsed 0 valid accuracy rows for %s@%s; using fallback",
                    pkg_name,
                    ver_slug,
                )
                return self._fallback("contract_mismatch:harbor_api_zero_valid_scores", as_of)
            stamp_source_fetch_success(parsed, as_of)
            save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("Terminal-Bench fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
