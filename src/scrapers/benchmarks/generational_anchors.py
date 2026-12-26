"""Live saturated anchor collectors for Core-Track Generational Baton-Pass Swimlanes.

Fetches three commercial-safe (CC BY 4.0 / MIT / Apache 2.0) public saturated anchor feeds
so every legacy benchmark in the Generational Swimlanes carries real live SOTA & dates:
  1. ``SWE-rebench V2`` (https://swe-rebench.com/, CC BY 4.0 / MIT):
     Parses Next.js RSC ``items[*].rangeStats.all`` for the latest ~4-month rolling window.
  2. ``AndroidWorld`` (official Google Sheet CSV, Apache 2.0):
     Detects the official archival notice ("Leaderboard Archived (Nov 2026)") & 100.0% ceiling.
  3. ``MCPMark Verified`` (https://mcpmark.ai/leaderboard/verified, Apache 2.0):
     Parses Next.js RSC verified leaderboard JSON (pass@1.avg).

Strictly anonymized: zero model, agent, or vendor names in external outputs.
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    LARGE_DOWNLOAD_TIMEOUT,
    classify_saturation_quadrant,
    load_json_cache,
    now_utc_iso,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.generational_anchors")

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_SWE_REBENCH_URL = "https://swe-rebench.com/"
DEFAULT_ANDROIDWORLD_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/1cchzP9dlTZ3WXQTfYNhh3avxoLipqHN75v1Tb86uhHo/export?format=csv&gid=0"
)
DEFAULT_MCPMARK_VERIFIED_URL = "https://mcpmark.ai/leaderboard/verified"

_NEXT_RSC_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', flags=re.S)
_MM_YYYY_RE = re.compile(r"^(\d{1,2})/(20\d{2})$")
_ARCHIVED_MONTH_RE = re.compile(r"Archived\s*\((?:[A-Za-z]{3,9})\s+(20\d{2})\)", re.IGNORECASE)
_MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
    "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


def diagnose_swe_rebench_html(
    html_text: str, *, snapshot_date: Optional[str] = None
) -> tuple[Optional[dict[str, Any]], str]:
    """Parse ``https://swe-rebench.com/`` RSC and return ``(payload, contract_error_reason)``."""
    as_of = today_iso(snapshot_date)
    text = str(html_text or "")
    if not text.strip():
        return None, "contract_mismatch:swe_rebench_empty_html"

    chunks = _NEXT_RSC_CHUNK_RE.findall(text)
    if not chunks:
        return None, "contract_mismatch:swe_rebench_missing_rsc_chunks"

    joined_rsc = ""
    for ch in chunks:
        if "rangeStats" in ch or "resolvedRate" in ch:
            try:
                joined_rsc += json.loads('"' + ch + '"')
            except Exception:
                continue

    if not joined_rsc:
        return None, "contract_mismatch:swe_rebench_missing_range_stats_chunks"

    m_items = re.search(r'"items"\s*:\s*\[', joined_rsc)
    if not m_items:
        return None, "contract_mismatch:swe_rebench_missing_items_array"
    try:
        items, _ = json.JSONDecoder().raw_decode(joined_rsc, m_items.end() - 1)
    except json.JSONDecodeError:
        return None, "contract_mismatch:swe_rebench_invalid_items_json"
    if not isinstance(items, list) or not items:
        return None, "contract_mismatch:swe_rebench_empty_items_array"

    win_scores: dict[str, list[float]] = {}
    lang_best: dict[str, float] = {}
    release_dates: list[str] = []

    for it in items:
        if not isinstance(it, Mapping):
            continue
        rel = it.get("release") if isinstance(it.get("release"), Mapping) else {}
        rd = parse_iso_date(rel.get("date"))
        if rd:
            release_dates.append(rd)
        rs = it.get("rangeStats") if isinstance(it.get("rangeStats"), Mapping) else {}
        all_map = rs.get("all") if isinstance(rs.get("all"), Mapping) else {}
        for wk, wv in all_map.items():
            if ":" not in str(wk) or not isinstance(wv, Mapping):
                continue
            rr = wv.get("resolvedRate")
            if isinstance(rr, (int, float)) and float(rr) > 0.0:
                win_scores.setdefault(str(wk), []).append(float(rr))

    if not win_scores:
        return None, "contract_mismatch:swe_rebench_missing_resolved_rates"

    # Dynamically choose the latest rolling window ending at max_end with span ~120d (4 months),
    # matching swe-rebench.com's default rolling evaluation window.
    parsed_wins: list[tuple[int, int, float, str]] = []
    for wk in win_scores:
        try:
            a_ms, b_ms = map(int, wk.split(":", 1))
        except ValueError:
            continue
        days = (b_ms - a_ms) / 86_400_000.0
        if days >= 60.0:
            parsed_wins.append((b_ms, a_ms, days, wk))
    if not parsed_wins:
        return None, "contract_mismatch:swe_rebench_missing_60d_window"

    max_end = max(w[0] for w in parsed_wins)
    latest_end_wins = [w for w in parsed_wins if w[0] == max_end]
    # Prefer the ~120-day rolling window (closest to 123d) among windows ending at max_end
    chosen = min(latest_end_wins, key=lambda w: abs(w[2] - 123.0))
    chosen_wk = chosen[3]
    win_start_iso = datetime.fromtimestamp(chosen[1] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    win_end_iso = datetime.fromtimestamp(chosen[0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    peak_sota = round(max(win_scores[chosen_wk]), 2)

    # Also capture per-language peaks on the chosen rolling window
    for it in items:
        if not isinstance(it, Mapping):
            continue
        rs = it.get("rangeStats") if isinstance(it.get("rangeStats"), Mapping) else {}
        for lang_k, lang_map in rs.items():
            if lang_k == "all" or not isinstance(lang_map, Mapping):
                continue
            wv = lang_map.get(chosen_wk)
            if isinstance(wv, Mapping) and isinstance(wv.get("resolvedRate"), (int, float)):
                val = round(float(wv["resolvedRate"]), 2)
                if val > lang_best.get(str(lang_k), 0.0):
                    lang_best[str(lang_k)] = val

    latest_date = max(release_dates) if release_dates else win_end_iso
    payload = {
        "id": "swe_rebench_v2",
        "name": "SWE-rebench V2",
        "source_id": "swe_rebench_v2",
        "source_attribution": "SWE-rebench V2 (CC BY 4.0 / MIT)",
        "license": "CC BY 4.0 / MIT",
        "source_url": DEFAULT_SWE_REBENCH_URL,
        "rolling_window": f"{win_start_iso}..{win_end_iso}",
        "n_models": len(items),
        "n_window_models": len(win_scores[chosen_wk]),
        "peak_sota": peak_sota,
        "per_language_peak_sota": lang_best,
        "latest_date": latest_date,
        "quadrant": classify_saturation_quadrant(peak_sota),
        "retreat_reason": "static_ceiling",
        "note_zh": f"全语言动态去污染已破 70%（窗口 {win_start_iso}..{win_end_iso}）",
        "note_en": f"All languages ≥70% even decontaminated ({win_start_iso}..{win_end_iso})",
        "snapshot_date": as_of,
    }
    assert_payload_sanitized(payload, context="swe_rebench_v2 anchor")
    return payload, ""


def parse_swe_rebench_html(html_text: str, *, snapshot_date: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Extract latest rolling ~4-month all-language SOTA from ``https://swe-rebench.com/`` RSC."""
    parsed, reason = diagnose_swe_rebench_html(html_text, snapshot_date=snapshot_date)
    if parsed is None and reason:
        logger.warning("SWE-rebench V2 HTML contract check failed: %s", reason)
    return parsed


def parse_androidworld_csv(csv_text: str, *, snapshot_date: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Parse official AndroidWorld Google Sheet CSV, detecting archival status & 100% ceiling."""
    as_of = today_iso(snapshot_date)
    text = str(csv_text or "")
    if not text.strip():
        return None
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return None

    banner = " ".join(rows[0]).strip()
    is_archived = "archived" in banner.lower() or "saturated" in banner.lower()
    archived_date: Optional[str] = None
    m_arch = re.search(r"Archived\s*\(([A-Za-z]{3,9})\s+(20\d{2})\)", banner, flags=re.IGNORECASE)
    if m_arch:
        mon = _MONTH_MAP.get(m_arch.group(1)[:3].lower())
        archived_date = f"{m_arch.group(2)}-{mon}" if mon else m_arch.group(2)

    header_idx = next((i for i, r in enumerate(rows) if r and r[0].strip().lower() == "rank"), None)
    if header_idx is None:
        return None
    headers = [h.strip().lower().replace("\n", " ") for h in rows[header_idx]]
    date_col = next((i for i, h in enumerate(headers) if "release date" in h or h == "date"), 1)
    sr_col = next((i for i, h in enumerate(headers) if "pass@1" in h or "success rate" in h), 8)

    scores: list[float] = []
    ym_dates: list[str] = []
    count_100 = 0
    for r in rows[header_idx + 1 :]:
        if len(r) <= max(date_col, sr_col):
            continue
        raw_sr = r[sr_col].strip().replace("%", "")
        try:
            sv = float(raw_sr)
        except ValueError:
            continue
        if 0.0 <= sv <= 100.0:
            scores.append(sv)
            if sv >= 99.99:
                count_100 += 1
        raw_d = r[date_col].strip()
        m_ym = _MM_YYYY_RE.match(raw_d)
        if m_ym:
            ym_dates.append(f"{m_ym.group(2)}-{int(m_ym.group(1)):02d}")
        else:
            iso = parse_iso_date(raw_d)
            if iso:
                ym_dates.append(iso[:7])

    if not scores:
        return None

    peak_sota = round(max(scores), 2)
    latest_date = archived_date or (max(ym_dates) if ym_dates else as_of)
    payload = {
        "id": "androidworld",
        "name": "AndroidWorld",
        "source_id": "androidworld",
        "source_attribution": "AndroidWorld Official (Apache 2.0)",
        "license": "Apache 2.0",
        "source_url": "https://github.com/google-research/android_world",
        "is_archived": is_archived,
        "archived_date": archived_date,
        "count_100_pct": count_100,
        "n_submissions": len(scores),
        "peak_sota": peak_sota,
        "latest_date": latest_date,
        "quadrant": classify_saturation_quadrant(peak_sota),
        "retreat_reason": "static_ceiling",
        "note_zh": f"官方 {archived_date or '2026-11'} 封榜归档（{count_100} 组达 100%）" if is_archived else "移动端 OS 饱和",
        "note_en": f"Officially archived {archived_date or 'Nov 2026'} ({count_100} at 100%)" if is_archived else "Mobile OS saturated",
        "snapshot_date": as_of,
    }
    assert_payload_sanitized(payload, context="androidworld anchor")
    return payload


def diagnose_mcpmark_verified_html(
    html_text: str, *, snapshot_date: Optional[str] = None
) -> tuple[Optional[dict[str, Any]], str]:
    """Parse ``https://mcpmark.ai/leaderboard/verified`` RSC and return ``(payload, contract_error)``."""
    as_of = today_iso(snapshot_date)
    text = str(html_text or "")
    if not text.strip():
        return None, "contract_mismatch:mcpmark_empty_html"

    chunks = _NEXT_RSC_CHUNK_RE.findall(text)
    if not chunks:
        return None, "contract_mismatch:mcpmark_missing_rsc_chunks"

    overall_scores: list[float] = []
    generated_date: Optional[str] = None
    total_tasks: Optional[int] = None
    saw_candidate_chunk = False
    saw_json_decode_error = False

    for ch in chunks:
        try:
            dec = json.loads('"' + ch + '"')
        except Exception:
            dec = ch
        if '"overall"' not in dec or '"pass@1"' not in dec:
            continue
        saw_candidate_chunk = True
        try:
            obj = json.loads(dec)
        except json.JSONDecodeError:
            saw_json_decode_error = True
            continue
        if not isinstance(obj, Mapping) or not isinstance(obj.get("overall"), Mapping):
            continue
        generated_date = parse_iso_date(obj.get("generated_at"))
        for mv in obj["overall"].values():
            if not isinstance(mv, Mapping):
                continue
            if total_tasks is None and isinstance(mv.get("total_tasks"), int):
                total_tasks = mv["total_tasks"]
            p1 = mv.get("pass@1")
            if isinstance(p1, Mapping) and isinstance(p1.get("avg"), (int, float)):
                val = float(p1["avg"])
                overall_scores.append(round(val * 100.0 if val <= 1.05 else val, 2))
        if overall_scores:
            break

    if not overall_scores:
        if not saw_candidate_chunk:
            return None, "contract_mismatch:mcpmark_missing_overall_pass1"
        if saw_json_decode_error:
            return None, "contract_mismatch:mcpmark_invalid_rsc_json"
        return None, "contract_mismatch:mcpmark_missing_pass1_avg_scores"

    page_dates = sorted(set(re.findall(r"20\d{2}-\d{2}-\d{2}", text)))
    latest_date = max(page_dates) if page_dates else (generated_date or as_of)
    peak_sota = round(max(overall_scores), 2)
    min_sota = round(min(overall_scores), 2)

    payload = {
        "id": "mcpmark_verified",
        "name": "MCPMark Verified",
        "source_id": "mcpmark_verified",
        "source_attribution": "MCPMark Verified (Apache 2.0)",
        "license": "Apache 2.0",
        "source_url": DEFAULT_MCPMARK_VERIFIED_URL,
        "total_tasks": total_tasks or 127,
        "n_models": len(overall_scores),
        "peak_sota": peak_sota,
        "min_board_sota": min_sota,
        "generated_date": generated_date,
        "latest_date": latest_date,
        "quadrant": classify_saturation_quadrant(peak_sota),
        "retreat_reason": "static_ceiling",
        "note_zh": f"Verified {total_tasks or 127} 题主榜全员 ≥{min_sota:.1f}%，已彻底饱和",
        "note_en": f"Verified {total_tasks or 127}-task board all ≥{min_sota:.1f}% (saturated)",
        "snapshot_date": as_of,
    }
    assert_payload_sanitized(payload, context="mcpmark_verified anchor")
    return payload, ""


def parse_mcpmark_verified_html(html_text: str, *, snapshot_date: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Parse ``https://mcpmark.ai/leaderboard/verified`` Next.js RSC for Verified pass@1 SOTA."""
    parsed, reason = diagnose_mcpmark_verified_html(html_text, snapshot_date=snapshot_date)
    if parsed is None and reason:
        logger.warning("MCPMark Verified HTML contract check failed: %s", reason)
    return parsed


class GenerationalAnchorsScraper:
    """Async collector for live saturated swimlane anchors (SWE-rebench V2, AndroidWorld, MCPMark Verified)."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        ga_cfg = cfg.get("generational_anchors", {}) or {}
        self.swe_rebench_url = str(ga_cfg.get("swe_rebench_url") or DEFAULT_SWE_REBENCH_URL)
        self.androidworld_url = str(ga_cfg.get("androidworld_url") or DEFAULT_ANDROIDWORLD_CSV_URL)
        self.mcpmark_url = str(ga_cfg.get("mcpmark_url") or DEFAULT_MCPMARK_VERIFIED_URL)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = (
            Path(cache_path) if cache_path else out_dir / "cache" / "generational_anchors_last_ok.json"
        )

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="anchors",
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
            "source_id": "generational_anchors",
            "latest_eval_date": None,
            "anchors": {},
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient(timeout=LARGE_DOWNLOAD_TIMEOUT)
        headers = {"User-Agent": BROWSER_UA}
        try:
            anchors: dict[str, dict[str, Any]] = {}
            sub_errors: dict[str, str] = {}
            fetched_now = now_utc_iso()

            swe_bytes = await client.get(self.swe_rebench_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            if swe_bytes:
                swe_parsed, swe_err = diagnose_swe_rebench_html(
                    swe_bytes.decode("utf-8", errors="replace"), snapshot_date=as_of
                )
                if swe_parsed:
                    stamp_source_fetch_success(swe_parsed, as_of, fetched_at=fetched_now)
                    anchors["swe_rebench_v2"] = swe_parsed
                else:
                    sub_errors["swe_rebench_v2"] = swe_err or "parse_failed"
                    logger.warning(
                        "SWE-rebench V2 degraded (%s) from %s",
                        sub_errors["swe_rebench_v2"],
                        self.swe_rebench_url,
                    )
            else:
                sub_errors["swe_rebench_v2"] = "http_fetch_failed"
                logger.warning("SWE-rebench V2 HTTP fetch returned empty from %s", self.swe_rebench_url)

            aw_bytes = await client.get(self.androidworld_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            if aw_bytes:
                aw_parsed = parse_androidworld_csv(
                    aw_bytes.decode("utf-8", errors="replace"), snapshot_date=as_of
                )
                if aw_parsed:
                    stamp_source_fetch_success(aw_parsed, as_of, fetched_at=fetched_now)
                    anchors["androidworld"] = aw_parsed
                else:
                    sub_errors["androidworld"] = "contract_mismatch:androidworld_csv_parse_failed"
                    logger.warning("AndroidWorld CSV contract check failed from %s", self.androidworld_url)
            else:
                sub_errors["androidworld"] = "http_fetch_failed"
                logger.warning("AndroidWorld CSV HTTP fetch returned empty from %s", self.androidworld_url)

            mcp_bytes = await client.get(self.mcpmark_url, headers=headers, timeout=LARGE_DOWNLOAD_TIMEOUT)
            if mcp_bytes:
                mcp_parsed, mcp_err = diagnose_mcpmark_verified_html(
                    mcp_bytes.decode("utf-8", errors="replace"), snapshot_date=as_of
                )
                if mcp_parsed:
                    stamp_source_fetch_success(mcp_parsed, as_of, fetched_at=fetched_now)
                    anchors["mcpmark_verified"] = mcp_parsed
                else:
                    sub_errors["mcpmark_verified"] = mcp_err or "parse_failed"
                    logger.warning(
                        "MCPMark Verified degraded (%s) from %s",
                        sub_errors["mcpmark_verified"],
                        self.mcpmark_url,
                    )
            else:
                sub_errors["mcpmark_verified"] = "http_fetch_failed"
                logger.warning("MCPMark Verified HTTP fetch returned empty from %s", self.mcpmark_url)

            if not anchors:
                reason = "; ".join(f"{k}:{v}" for k, v in sorted(sub_errors.items())) or "all_anchor_fetches_failed"
                return self._fallback(reason, as_of)

            # Merge any missing individual anchor from prior cache without overwriting its real timestamp
            stale_sub_anchors: list[str] = []
            if len(anchors) < 3 and self.cache_path.is_file():
                try:
                    prev = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    prev_anchors = prev.get("anchors") if isinstance(prev, Mapping) else {}
                    prev_parent_date = (
                        parse_iso_date(prev.get("last_success_date"))
                        or parse_iso_date(prev.get("as_of"))
                        or parse_iso_date(prev.get("snapshot_date"))
                        if isinstance(prev, Mapping)
                        else None
                    )
                    if isinstance(prev_anchors, Mapping):
                        for k, v in prev_anchors.items():
                            if k not in anchors and isinstance(v, Mapping):
                                merged = dict(v)
                                orig_d = (
                                    parse_iso_date(merged.get("last_success_date"))
                                    or parse_iso_date(merged.get("as_of"))
                                    or parse_iso_date(merged.get("snapshot_date"))
                                    or prev_parent_date
                                )
                                if orig_d:
                                    merged["last_success_date"] = orig_d
                                    merged["as_of"] = orig_d
                                    merged["snapshot_date"] = orig_d
                                merged["is_stale_fallback"] = True
                                merged["degrade_reason"] = sub_errors.get(k, "fallback_from_cache")
                                anchors[k] = merged
                                stale_sub_anchors.append(str(k))
                except (OSError, json.JSONDecodeError):
                    pass

            dates = [
                d for a in anchors.values()
                for d in (parse_iso_date(a.get("latest_date")),)
                if d
            ]
            degrade_note = "; ".join(f"{k}:{v}" for k, v in sorted(sub_errors.items()))
            stale_sub_anchors_sorted = sorted(set(stale_sub_anchors))
            has_stale_fallback = bool(stale_sub_anchors_sorted)
            payload = {
                "status": "degraded_fallback" if has_stale_fallback else "ok",
                "is_stale_fallback": has_stale_fallback,
                "stale_sub_anchors": stale_sub_anchors_sorted,
                "degrade_reason": degrade_note,
                "snapshot_date": as_of,
                "as_of": as_of,
                "last_success_date": as_of,
                "fetched_at": fetched_now,
                "source_id": "generational_anchors",
                "latest_eval_date": max(dates) if dates else as_of,
                "anchors": anchors,
            }
            if has_stale_fallback:
                stale_dates = [
                    d
                    for k in stale_sub_anchors_sorted
                    for d in (parse_iso_date((anchors.get(k) or {}).get("last_success_date")),)
                    if d
                ]
                if stale_dates:
                    oldest_stale = min(stale_dates)
                    payload["last_success_date"] = oldest_stale
                    payload["as_of"] = oldest_stale
                    payload["fallback_attempt_date"] = as_of
            assert_payload_sanitized(payload, context="generational_anchors summary")
            if not has_stale_fallback and not sub_errors:
                save_json_cache(self.cache_path, payload)
            return payload
        except Exception as exc:
            logger.warning("Generational anchors fetch failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
