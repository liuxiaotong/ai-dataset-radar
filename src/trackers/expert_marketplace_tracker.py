"""Public overseas expert annotation marketplace snapshot tracker.

Fetches the configured public sitemap XML once per run, diffs listing IDs against
the previous snapshot in ``radar.db``, politely fetches ``schema.org/JobPosting``
JSON-LD only for newly discovered listings (low rate limit, bounded cap), and
exports ONLY strictly anonymized domain counts, hourly-rate ranges, and project
lifespan statistics — NEVER exposes the platform name or raw project URLs.

Graceful degradation (Hard Constraint #4):
  - Uses a polite User-Agent and explicit per-request timeout.
  - If ``sitemap.xml`` returns HTTP 403, 429, 5xx, timeout, or invalid XML,
    retains the latest successful snapshot (from ``radar.db`` or local cache)
    without marking previously active projects as disappeared, records a clear
    ``degraded_fallback`` / ``unavailable`` status, and NEVER fails the workflow.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import aiohttp

from halflife_sanitizer import assert_payload_sanitized
from utils.async_http import AsyncHTTPClient, AsyncRateLimiter
from utils.logging_config import get_logger

logger = get_logger("expert_marketplace_tracker")

SOURCE_LABEL_ZH = "海外公开专家标注平台"
SOURCE_LABEL_EN = "Public expert annotation marketplace"

# Anonymized domain classification rules applied to public listing slugs/titles
MARKETPLACE_DOMAIN_RULES: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "agent_eval_env",
        "AI Agent 环境与评测审核",
        "AI Agent Environments & Eval Auditing",
        re.compile(r"agent|eval|environment|rubric|auditor|quality-lead|benchmark", re.IGNORECASE),
    ),
    (
        "coding_swe_ml",
        "代码工程与机器学习",
        "Software Engineering & ML",
        re.compile(
            r"software|engineer|coding|developer|python|rust|frontend|backend|\bml\b|machine-learning|data-scien|cyber",
            re.IGNORECASE,
        ),
    ),
    (
        "finance_consulting",
        "金融、财税与战略咨询",
        "Finance, Tax & Consulting",
        re.compile(r"financ|account|invest|bank|tax|audit|consult|econom|quant|analyst|actuar", re.IGNORECASE),
    ),
    (
        "legal_compliance",
        "细分法律与合规审查",
        "Specialized Legal & Compliance",
        re.compile(r"law|legal|attorney|counsel|patent|paralegal|compliance|policy", re.IGNORECASE),
    ),
    (
        "medical_science",
        "医疗临床与自然科学",
        "Medical, Life Sciences & STEM",
        re.compile(r"medic|doctor|physician|nurs|clinic|health|bio|chem|physic|pharm|stem|science|research|math", re.IGNORECASE),
    ),
    (
        "multimodal_creative",
        "多模态、音视频与小语种",
        "Multimodal, Audio/Video & Languages",
        re.compile(r"audio|video|voice|image|3d|design|writ|editor|content|creative|music|film|art|translat|linguist|language", re.IGNORECASE),
    ),
    (
        "enterprise_ops",
        "企业运营与行业专才",
        "Enterprise Operations & Specialists",
        re.compile(r"manager|sales|market|hr|supply|real-estate|insurance|retail|hospitality|salon|teacher|educat|tutor", re.IGNORECASE),
    ),
)

_LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.IGNORECASE)
_JSONLD_SCRIPT_RE = re.compile(
    r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.DOTALL | re.IGNORECASE)
_H1_TAG_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.DOTALL | re.IGNORECASE)
_META_DESC_RE = re.compile(
    r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']',
    re.DOTALL | re.IGNORECASE,
)


def _strip_html(raw: Any) -> str:
    text = _HTML_TAG_RE.sub(" ", str(raw or ""))
    return re.sub(r"\s+", " ", text).strip()


def classify_marketplace_domain(slug_or_title: str, body_text: str = "") -> str:
    """Map a listing slug/title (and optional detail body text) into an anonymized domain bucket."""
    primary = str(slug_or_title or "").strip()
    for domain_id, _, _, pat in MARKETPLACE_DOMAIN_RULES:
        if pat.search(primary):
            return domain_id
    secondary = _strip_html(body_text)
    if secondary:
        # Weight keyword matches across the detail body to classify vague slugs accurately
        best_domain = "other_specialist"
        best_hits = 0
        for domain_id, _, _, pat in MARKETPLACE_DOMAIN_RULES:
            hits = len(pat.findall(secondary[:4000]))
            if hits > best_hits:
                best_hits = hits
                best_domain = domain_id
        if best_hits > 0:
            return best_domain
    return "other_specialist"


def parse_sitemap_listings(xml_text: str, job_url_prefix: str = "/jobs/list_") -> list[dict[str, str]]:
    """Extract listing URLs, stable IDs, and slugs from a public sitemap XML string."""
    if not xml_text or "<loc>" not in xml_text.lower():
        return []
    listings: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_url in _LOC_RE.findall(xml_text):
        url = raw_url.strip()
        if job_url_prefix and job_url_prefix not in url:
            continue
        slug = url.rstrip("/").split("/")[-1]
        if not slug or slug in seen:
            continue
        seen.add(slug)
        listings.append(
            {
                "project_id": slug,
                "url": url,
                "domain_id": classify_marketplace_domain(slug),
            }
        )
    return listings


def _extract_hourly_rate_usd(base_salary: Any) -> tuple[Optional[float], Optional[float]]:
    """Parse USD hourly min/max from schema.org JobPosting ``baseSalary``."""
    if not isinstance(base_salary, Mapping):
        return None, None
    currency = str(base_salary.get("currency") or "USD").upper()
    if currency and currency != "USD":
        return None, None
    val = base_salary.get("value")
    if not isinstance(val, Mapping):
        return None, None
    unit = str(val.get("unitText") or "").upper()
    if unit and unit not in ("HOUR", "HOURLY", "HR"):
        return None, None

    def _to_float(x: Any) -> Optional[float]:
        if x is None or x == "":
            return None
        try:
            f = float(x)
            return f if 5.0 <= f <= 2000.0 else None
        except (ValueError, TypeError):
            return None

    min_v = _to_float(val.get("minValue"))
    max_v = _to_float(val.get("maxValue"))
    exact_v = _to_float(val.get("value"))
    if min_v is None and max_v is None and exact_v is not None:
        return exact_v, exact_v
    if min_v is not None and max_v is None:
        return min_v, min_v
    if max_v is not None and min_v is None:
        return max_v, max_v
    return min_v, max_v


def parse_jobposting_jsonld(html_text: str) -> Optional[dict[str, Any]]:
    """Extract normalized ``datePosted``, ``validThrough``, domain, and USD hourly rate from JobPosting JSON-LD."""
    if not html_text:
        return None
    for block in _JSONLD_SCRIPT_RE.findall(html_text):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        candidates = parsed if isinstance(parsed, list) else [parsed]
        for obj in candidates:
            if not isinstance(obj, Mapping):
                continue
            if obj.get("@type") != "JobPosting":
                continue
            rate_min, rate_max = _extract_hourly_rate_usd(obj.get("baseSalary"))
            title = str(obj.get("title") or "").strip()
            cat_parts = [
                str(obj.get("occupationalCategory") or "").strip(),
                str(obj.get("industry") or "").strip(),
                _strip_html(obj.get("description") or ""),
            ]
            body_text = " ".join(p for p in cat_parts if p)
            domain_id = classify_marketplace_domain(title, body_text=body_text) if (title or body_text) else ""
            return {
                "domain_id": domain_id,
                "date_posted": str(obj.get("datePosted") or "")[:10],
                "valid_through": str(obj.get("validThrough") or "")[:10],
                "rate_min_usd": rate_min,
                "rate_max_usd": rate_max,
            }
    # Fallback: classify from HTML title/h1/meta description even when JobPosting JSON-LD is absent
    fallback_parts: list[str] = []
    for pat in (_H1_TAG_RE, _TITLE_TAG_RE, _META_DESC_RE):
        m = pat.search(html_text)
        if m:
            txt = _strip_html(m.group(1))
            if txt:
                fallback_parts.append(txt)
    if fallback_parts:
        dom = classify_marketplace_domain(fallback_parts[0], body_text=" ".join(fallback_parts[1:]))
        if dom != "other_specialist":
            return {
                "domain_id": dom,
                "date_posted": "",
                "valid_through": "",
                "rate_min_usd": None,
                "rate_max_usd": None,
            }
    return None


class ExpertMarketplaceTracker:
    """Polite, gracefully-degrading snapshot tracker for the public overseas expert platform."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        db: Any = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("expert_marketplace_tracker", {}) or {}
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.sitemap_url: str = str(cfg.get("sitemap_url") or "")
        self.job_url_prefix: str = str(cfg.get("job_url_prefix") or "/jobs/list_")
        self.user_agent: str = str(
            cfg.get("user_agent")
            or "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/; research-snapshot)"
        )
        self.timeout_seconds: float = float(cfg.get("timeout_seconds") or 15.0)
        self.rate_limit_rps: float = float(cfg.get("rate_limit_rps") or 2.0)
        self.max_new_detail_fetches: int = int(cfg.get("max_new_detail_fetches") or 50)
        self.detail_concurrency: int = max(1, int(cfg.get("detail_concurrency") or 5))
        self._http = http_client
        self._owns_http = http_client is None
        self._db = db
        default_cache = (
            Path((config or {}).get("report", {}).get("output_dir", "data"))
            / "cache"
            / "expert_marketplace_last_ok.json"
        )
        self.cache_path = Path(cache_path) if cache_path else default_cache

    def _polite_headers(self, accept: str) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept": accept,
            "Accept-Language": "en-US,en;q=0.9",
        }

    async def _fetch_text_with_status(
        self,
        client: AsyncHTTPClient,
        url: str,
        *,
        accept: str,
    ) -> tuple[Optional[int], Optional[str], str]:
        """Fetch URL returning ``(http_status, text_body, error_reason)`` without raising."""
        headers = self._polite_headers(accept)
        try:
            # Prefer direct aiohttp session call so we preserve exact HTTP status (e.g. 403)
            # and apply per-request timeout cleanly; fall back to client.get() for mocked clients.
            if hasattr(client, "_get_session") and isinstance(client, AsyncHTTPClient):
                session = await client._get_session()
                req_timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
                async with session.get(url, headers=headers, timeout=req_timeout) as resp:
                    status = resp.status
                    if status != 200:
                        return status, None, f"HTTP {status}"
                    raw = await resp.read()
                    if raw[:2] == b"\x1f\x8b":
                        try:
                            raw = gzip.decompress(raw)
                        except OSError:
                            pass
                    return 200, raw.decode("utf-8", errors="replace"), ""
            else:
                raw = await asyncio.wait_for(
                    client.get(url, headers=headers),
                    timeout=self.timeout_seconds,
                )
                if raw is None:
                    return None, None, "HTTP error or 403 Forbidden"
                if isinstance(raw, bytes):
                    if raw[:2] == b"\x1f\x8b":
                        try:
                            raw = gzip.decompress(raw)
                        except OSError:
                            pass
                    return 200, raw.decode("utf-8", errors="replace"), ""
                return 200, str(raw), ""
        except asyncio.TimeoutError:
            return None, None, f"timeout after {self.timeout_seconds:.0f}s"
        except aiohttp.ClientError as exc:
            return None, None, f"network_error: {exc}"
        except Exception as exc:
            return None, None, f"unexpected_error: {exc}"

    def _load_fallback(self, reason: str, snapshot_date: str) -> dict[str, Any]:
        """Return latest successful anonymized snapshot from DB or cache on 403/timeout."""
        cached: Optional[dict[str, Any]] = None
        if self._db is not None and hasattr(self._db, "get_latest_marketplace_summary"):
            try:
                db_snap = self._db.get_latest_marketplace_summary()
                if isinstance(db_snap, dict) and db_snap.get("active_projects_total"):
                    cached = dict(db_snap)
            except Exception as exc:
                logger.warning("Failed reading DB marketplace fallback: %s", exc)

        if cached is None and self.cache_path.is_file():
            try:
                file_snap = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(file_snap, dict) and file_snap.get("active_projects_total"):
                    cached = dict(file_snap)
            except (OSError, json.JSONDecodeError):
                pass

        if cached is not None:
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
            cached["new_projects_this_week"] = 0
            cached["closed_projects_this_week"] = 0
            cached["net_change_this_week"] = 0
            cached["source_label_zh"] = SOURCE_LABEL_ZH
            cached["source_label_en"] = SOURCE_LABEL_EN
            assert_payload_sanitized(cached, context="expert marketplace fallback summary")
            return cached

        empty = {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "snapshot_date": snapshot_date,
            "as_of": None,
            "last_success_date": None,
            "fetched_at": None,
            "source_label_zh": SOURCE_LABEL_ZH,
            "source_label_en": SOURCE_LABEL_EN,
            "active_projects_total": 0,
            "new_projects_this_week": 0,
            "closed_projects_this_week": 0,
            "net_change_this_week": 0,
            "is_baseline_snapshot": True,
            "hourly_rate_usd": {
                "min": None,
                "p25": None,
                "median": None,
                "p75": None,
                "max": None,
                "sampled_count": 0,
            },
            "high_barrier_premium": {
                "band_low_usd": None,
                "band_high_usd": None,
                "general_baseline_usd": None,
                "premium_multiple_low": None,
                "premium_multiple_high": None,
                "top_premium_domains": [],
                "top_volume_domains": [],
            },
            "by_domain": [],
            "lifespan_weeks": {
                "median": None,
                "closed_sample_count": 0,
            },
        }
        assert_payload_sanitized(empty, context="expert marketplace unavailable summary")
        return empty

    def _save_cache(self, summary: dict[str, Any]) -> None:
        if summary.get("status") != "ok" or bool(summary.get("is_stale_fallback")):
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to write expert marketplace cache: %s", exc)

    def _build_anonymized_summary(
        self,
        *,
        snapshot_date: str,
        listings: list[dict[str, Any]],
        diff_info: Mapping[str, Any],
        detail_fetch_errors: int = 0,
    ) -> dict[str, Any]:
        total = len(listings)
        domain_counts: Counter[str] = Counter()
        domain_rates: dict[str, list[float]] = {}
        all_mins: list[float] = []
        all_maxs: list[float] = []
        all_mids: list[float] = []

        for item in listings:
            did = str(item.get("domain_id") or "other_specialist")
            domain_counts[did] += 1
            rmin = item.get("rate_min_usd")
            rmax = item.get("rate_max_usd")
            if rmin is not None and rmax is not None:
                all_mins.append(float(rmin))
                all_maxs.append(float(rmax))
                mid = (float(rmin) + float(rmax)) / 2.0
                all_mids.append(mid)
                domain_rates.setdefault(did, []).append(mid)

        domain_new = diff_info.get("domain_new") or {}
        domain_closed = diff_info.get("domain_closed") or {}

        label_lookup = {
            did: (l_zh, l_en) for did, l_zh, l_en, _ in MARKETPLACE_DOMAIN_RULES
        }
        label_lookup["other_specialist"] = ("其他垂直专业领域", "Other Specialized Domains")

        by_domain: list[dict[str, Any]] = []
        for did, count in domain_counts.most_common():
            l_zh, l_en = label_lookup.get(did, ("其他垂直专业领域", "Other Specialized Domains"))
            rates = domain_rates.get(did) or []
            by_domain.append(
                {
                    "domain_id": did,
                    "label_zh": l_zh,
                    "label_en": l_en,
                    "active_count": count,
                    "share_pct": round(count / total * 100.0, 1) if total else 0.0,
                    "new_count": int(domain_new.get(did, 0)),
                    "closed_count": int(domain_closed.get(did, 0)),
                    "rate_median_usd": round(statistics.median(rates), 0) if rates else None,
                }
            )

        new_count = int(diff_info.get("new_count", 0))
        closed_count = int(diff_info.get("closed_count", 0))
        lifespan_median = diff_info.get("lifespan_median_weeks")
        closed_sample_count = int(diff_info.get("closed_sample_count", 0))

        def _percentile(sorted_vals: list[float], q: float) -> Optional[int]:
            if not sorted_vals:
                return None
            if len(sorted_vals) == 1:
                return int(round(sorted_vals[0]))
            pos = q * (len(sorted_vals) - 1)
            lo = int(pos)
            hi = min(len(sorted_vals) - 1, lo + 1)
            frac = pos - lo
            return int(round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac))

        sorted_mids = sorted(all_mids)
        p25_usd = _percentile(sorted_mids, 0.25)
        med_usd = int(round(statistics.median(sorted_mids))) if sorted_mids else None
        p75_usd = _percentile(sorted_mids, 0.75)
        min_usd = int(round(min(all_mins))) if all_mins else None
        max_usd = int(round(max(all_maxs))) if all_maxs else None

        # High-barrier specialist premium band: nonparametric upper quartile (P75–Max)
        # compared against overall marketplace median (immune to single low-rate outliers).
        high_barrier_ids = {
            "finance_consulting",
            "agent_eval_env",
            "medical_science",
            "legal_compliance",
            "coding_swe_ml",
        }
        hb_domains_rated = [
            d for d in by_domain
            if d["domain_id"] in high_barrier_ids and d.get("rate_median_usd") is not None
        ]
        hb_domains_rated.sort(key=lambda d: (-float(d["rate_median_usd"]), -d["active_count"]))
        all_rated_domains = [d for d in by_domain if d.get("rate_median_usd") is not None]
        all_rated_domains.sort(key=lambda d: (-float(d["rate_median_usd"]), -d["active_count"]))
        top_prem_src = hb_domains_rated if hb_domains_rated else all_rated_domains

        band_low = p75_usd if p75_usd is not None else med_usd
        band_high = max_usd
        baseline_usd = med_usd if (med_usd and med_usd > 0) else min_usd
        mult_low = (
            round(band_low / baseline_usd, 1)
            if (band_low and baseline_usd and baseline_usd > 0)
            else None
        )
        mult_high = (
            round(band_high / baseline_usd, 1)
            if (band_high and baseline_usd and baseline_usd > 0)
            else None
        )
        top_vol_domains = [
            {
                "domain_id": d["domain_id"],
                "label_zh": d["label_zh"],
                "label_en": d["label_en"],
                "active_count": d["active_count"],
                "share_pct": d["share_pct"],
                "rate_median_usd": d.get("rate_median_usd"),
            }
            for d in by_domain
            if d["domain_id"] != "other_specialist"
        ][:2]

        summary = {
            "status": "ok",
            "is_stale_fallback": False,
            "degrade_reason": (
                f"{detail_fetch_errors} detail fetch(es) skipped" if detail_fetch_errors else ""
            ),
            "snapshot_date": snapshot_date,
            "as_of": snapshot_date,
            "last_success_date": snapshot_date,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "source_label_zh": SOURCE_LABEL_ZH,
            "source_label_en": SOURCE_LABEL_EN,
            "active_projects_total": total,
            "new_projects_this_week": new_count,
            "closed_projects_this_week": closed_count,
            "net_change_this_week": new_count - closed_count,
            "is_baseline_snapshot": bool(diff_info.get("is_baseline", True)),
            "hourly_rate_usd": {
                "min": min_usd,
                "p25": p25_usd,
                "median": med_usd,
                "p75": p75_usd,
                "max": max_usd,
                "sampled_count": len(all_mids),
            },
            "high_barrier_premium": {
                "band_low_usd": band_low,
                "band_high_usd": band_high,
                "general_baseline_usd": baseline_usd,
                "premium_multiple_low": mult_low,
                "premium_multiple_high": mult_high,
                "top_premium_domains": [
                    {
                        "domain_id": d["domain_id"],
                        "label_zh": d["label_zh"],
                        "label_en": d["label_en"],
                        "rate_median_usd": d["rate_median_usd"],
                        "active_count": d["active_count"],
                        "share_pct": d["share_pct"],
                    }
                    for d in top_prem_src[:2]
                ],
                "top_volume_domains": top_vol_domains,
            },
            "by_domain": by_domain,
            "lifespan_weeks": {
                "median": round(float(lifespan_median), 1) if lifespan_median is not None else None,
                "closed_sample_count": closed_sample_count,
            },
        }
        assert_payload_sanitized(summary, context="expert marketplace anonymized summary")
        return summary

    async def fetch(
        self,
        *,
        snapshot_date: Optional[str] = None,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        """Fetch sitemap + diff JSON-LD metadata and return anonymized snapshot summary."""
        as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
        if not self.enabled or not self.sitemap_url:
            return self._load_fallback("marketplace_disabled_or_unconfigured", as_of)

        client = self._http or AsyncHTTPClient()
        limiter = AsyncRateLimiter(calls_per_second=max(0.1, self.rate_limit_rps))
        try:
            status, xml_text, err_reason = await self._fetch_text_with_status(
                client,
                self.sitemap_url,
                accept="application/xml, text/xml, */*",
            )
            if status != 200 or not xml_text:
                reason = f"sitemap_fetch_failed ({err_reason or 'empty'})"
                logger.warning(
                    "Expert marketplace sitemap failed (%s); preserving last successful snapshot",
                    reason,
                )
                return self._load_fallback(reason, as_of)

            listings = parse_sitemap_listings(xml_text, job_url_prefix=self.job_url_prefix)
            if not listings:
                reason = "sitemap_parsed_zero_listings"
                logger.warning(
                    "Expert marketplace sitemap yielded 0 listings; preserving last successful snapshot"
                )
                return self._load_fallback(reason, as_of)

            # Reuse already-known project metadata from DB, but keep backfilling listings
            # that have never had their detail page fetched (rate_min_usd is None and detail_fetched_at is None).
            known_meta: dict[str, dict[str, Any]] = {}
            if self._db is not None and hasattr(self._db, "get_marketplace_projects_map"):
                known_meta = self._db.get_marketplace_projects_map()

            def _needs_detail_fetch(project_id: str) -> bool:
                prev = known_meta.get(project_id)
                if not prev:
                    return True
                return prev.get("rate_min_usd") is None and not prev.get("detail_fetched_at")

            brand_new = [item for item in listings if item["project_id"] not in known_meta]
            pending_backfill = [
                item
                for item in listings
                if item["project_id"] in known_meta and _needs_detail_fetch(item["project_id"])
            ]
            to_fetch = brand_new + pending_backfill
            # Sample across domains evenly when capping detail fetches per run
            if len(to_fetch) > self.max_new_detail_fetches and self.max_new_detail_fetches > 0:
                step = max(1, len(to_fetch) // self.max_new_detail_fetches)
                to_fetch = to_fetch[::step][: self.max_new_detail_fetches]
            elif self.max_new_detail_fetches <= 0:
                to_fetch = []

            fetched_details: dict[str, dict[str, Any]] = {}
            fetched_ok_ids: set[str] = set()
            detail_errors = 0
            sem = asyncio.Semaphore(self.detail_concurrency)

            async def _fetch_one_detail(item: dict[str, str]) -> tuple[str, bool, Optional[dict[str, Any]]]:
                async with sem:
                    await limiter.acquire()
                    d_status, html_text, _ = await self._fetch_text_with_status(
                        client,
                        item["url"],
                        accept="text/html,application/xhtml+xml,*/*;q=0.8",
                    )
                    if d_status != 200 or not html_text:
                        return item["project_id"], False, None
                    return item["project_id"], True, parse_jobposting_jsonld(html_text)

            if to_fetch:
                detail_results = await asyncio.gather(
                    *(_fetch_one_detail(item) for item in to_fetch),
                    return_exceptions=False,
                )
                for pid, ok, parsed_ld in detail_results:
                    if not ok:
                        detail_errors += 1
                        continue
                    fetched_ok_ids.add(pid)
                    if parsed_ld:
                        fetched_details[pid] = parsed_ld

            # Merge known DB metadata + freshly fetched JSON-LD into listing records
            enriched: list[dict[str, Any]] = []
            for item in listings:
                pid = item["project_id"]
                prev_m = known_meta.get(pid) or {}
                new_m = fetched_details.get(pid) or {}
                new_dom = new_m.get("domain_id") or ""
                prev_dom = prev_m.get("domain_id") or ""
                # Prefer detail-derived specific domain over vague slug/other_specialist classification
                if new_dom and new_dom != "other_specialist":
                    domain_id = new_dom
                elif prev_dom and prev_dom != "other_specialist":
                    domain_id = prev_dom
                else:
                    domain_id = new_dom or prev_dom or item["domain_id"]
                detail_fetched_at = (
                    as_of
                    if pid in fetched_ok_ids
                    else (prev_m.get("detail_fetched_at") or "")
                )
                enriched.append(
                    {
                        "project_id": pid,
                        "domain_id": domain_id,
                        "date_posted": new_m.get("date_posted") or prev_m.get("date_posted") or "",
                        "valid_through": new_m.get("valid_through") or prev_m.get("valid_through") or "",
                        "rate_min_usd": (
                            new_m["rate_min_usd"]
                            if new_m.get("rate_min_usd") is not None
                            else prev_m.get("rate_min_usd")
                        ),
                        "rate_max_usd": (
                            new_m["rate_max_usd"]
                            if new_m.get("rate_max_usd") is not None
                            else prev_m.get("rate_max_usd")
                        ),
                        "detail_fetched_at": detail_fetched_at,
                    }
                )

            diff_info: dict[str, Any] = {
                "is_baseline": True,
                "new_count": 0,
                "closed_count": 0,
                "domain_new": {},
                "domain_closed": {},
                "lifespan_median_weeks": None,
                "closed_sample_count": 0,
            }
            if self._db is not None and persist_db and hasattr(self._db, "record_marketplace_snapshot"):
                diff_info = self._db.record_marketplace_snapshot(
                    snapshot_date=as_of,
                    projects=enriched,
                )

            summary = self._build_anonymized_summary(
                snapshot_date=as_of,
                listings=enriched,
                diff_info=diff_info,
                detail_fetch_errors=detail_errors,
            )
            if self._db is not None and persist_db and hasattr(self._db, "save_marketplace_summary"):
                self._db.save_marketplace_summary(as_of, summary)
            self._save_cache(summary)
            return summary
        except Exception as exc:
            logger.warning("Expert marketplace tracker failed (%s); using fallback", exc)
            return self._load_fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
