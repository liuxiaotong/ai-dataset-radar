"""Public ATS job board tracker (Greenhouse & Ashby) with strict external anonymization.

Queries configured public Greenhouse / Ashby JSON endpoints (zero API keys required),
matches Post-Training / Human Data / Evaluation / Red Team / Annotation roles, persists
internal job-level snapshot rows into ``radar.db`` for weekly churn tracking, and exports
ONLY aggregated, anonymized statistics (never exposes company names or job board URLs).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized
from utils.async_http import AsyncHTTPClient, AsyncRateLimiter
from utils.logging_config import get_logger

logger = get_logger("ats_jobs_tracker")

# Role title/department regex targeting AI training data, post-training, and evaluation roles
DATA_EVAL_ROLE_RE = re.compile(
    r"(post[- ]?train|rlhf|human\s*data|training\s*data|data\s*curat|data\s*annotat|"
    r"annotat|eval(?:uation)?s?|benchmark|rubric|preference|reward\s*model|"
    r"synthetic\s*data|alignment\s*data|pre[- ]?train(?:ing)?\s*data|frontier\s*data|"
    r"ai\s*trainer|ai\s*tutor|domain\s*expert|coding\s*expert|stem\s*expert|"
    r"data\s*quality|data\s*ops|data\s*operations|data\s*foundry|human\s*feedback|"
    r"red\s*team|environment\s*engineer|environments?,?\s*data)",
    re.IGNORECASE,
)

# Anonymized domain taxonomy for matched data/eval roles (ordered most-specific first)
ATS_DOMAIN_RULES: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "safety_red_team",
        "安全对齐与红队攻防",
        "Safety Alignment & Red Teaming",
        re.compile(r"red\s*team|cyber|safeguard|safety|adversarial|alignment|trust", re.IGNORECASE),
    ),
    (
        "agent_eval_env",
        "Agent 环境与计算机操作",
        "Agent Environments & Computer Use",
        re.compile(r"agent|computer\s*use|environment|sandbox|browser|gui|coding\s*eval|swe\b", re.IGNORECASE),
    ),
    (
        "eval_benchmark",
        "前沿评测与基准研发",
        "Frontier Evals & Benchmarks",
        re.compile(r"eval|benchmark|rubric|metric|grader|verifier|apex", re.IGNORECASE),
    ),
    (
        "post_training_rlhf",
        "后训练、RLHF 与长期记忆",
        "Post-Training, RLHF & Memory",
        re.compile(r"post[- ]?train|rlhf|reward|preference|memory|proactiv|reasoning", re.IGNORECASE),
    ),
    (
        "synthetic_pretrain_data",
        "合成数据与预训练策展",
        "Synthetic & Pre-Training Data",
        re.compile(r"synthetic|pre[- ]?train|curat|foundry|pipeline|video\s*pretrain", re.IGNORECASE),
    ),
    (
        "domain_expert_tutor",
        "垂直专业专家与多语种判断",
        "Domain Experts & Multilingual Judgment",
        re.compile(r"tutor|trainer|domain\s*expert|specialist|economist|crashworthiness|linguist|icelandic|irish|maltese|stem", re.IGNORECASE),
    ),
    (
        "human_data_ops",
        "人类数据运营与质量管理",
        "Human Data Operations & Quality",
        re.compile(r"human\s*data|annotat|sourcing|quality|operations|ops|portfolio|strategist|architect", re.IGNORECASE),
    ),
)

ORG_GROUP_META: dict[str, tuple[str, str]] = {
    "frontier_labs": ("前沿基础模型实验室", "Frontier Model Labs"),
    "emerging_and_robotics_labs": ("新兴与具身智能实验室", "Emerging & Embodied Labs"),
    "data_organizations": ("专业数据与评测机构", "Data & Evaluation Organizations"),
}


def classify_ats_role_domain(title: str, department: str = "") -> str:
    """Map a matched role title/department to a canonical anonymized domain ID."""
    combined = f"{title} {department}".strip()
    for domain_id, _, _, pat in ATS_DOMAIN_RULES:
        if pat.search(combined):
            return domain_id
    return "human_data_ops"


def is_data_eval_role(
    title: str,
    department: str = "",
    *,
    required_filter: Optional[str] = None,
) -> bool:
    """Return True if a role matches AI training data / post-training / evaluation criteria."""
    t = str(title or "").strip()
    if not t:
        return False
    if required_filter:
        if not re.search(required_filter, f"{t} {department}", re.IGNORECASE):
            return False
    return bool(DATA_EVAL_ROLE_RE.search(t))


def _build_board_url(provider: str, slug: str) -> str:
    prov = provider.strip().lower()
    if prov == "greenhouse":
        return f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
    if prov == "ashby":
        return f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    raise ValueError(f"Unsupported ATS provider: {provider!r}")


def _extract_board_jobs(provider: str, payload: Any) -> list[dict[str, str]]:
    """Normalize Greenhouse or Ashby JSON response into uniform internal job dicts."""
    if not isinstance(payload, Mapping):
        return []
    raw_jobs = payload.get("jobs")
    if not isinstance(raw_jobs, list):
        return []

    prov = provider.strip().lower()
    normalized: list[dict[str, str]] = []
    for j in raw_jobs:
        if not isinstance(j, Mapping):
            continue
        title = str(j.get("title") or "").strip()
        if not title:
            continue
        job_id = str(j.get("id") or "").strip()
        if not job_id:
            continue
        if prov == "greenhouse":
            depts = j.get("departments") or []
            dept_names = [
                str(d.get("name") or "").strip()
                for d in depts
                if isinstance(d, Mapping) and d.get("name")
            ]
            department = ", ".join(dept_names)
            published_at = str(j.get("updated_at") or j.get("first_published") or "")[:10]
        else:
            dept = str(j.get("department") or "").strip()
            team = str(j.get("team") or "").strip()
            department = " / ".join(p for p in (dept, team) if p)
            published_at = str(j.get("publishedAt") or "")[:10]

        normalized.append(
            {
                "job_id": job_id,
                "title": title,
                "department": department,
                "published_at": published_at,
            }
        )
    return normalized


class ATSJobsTracker:
    """Unified public ATS job board tracker outputting strictly anonymized demand aggregates."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        db: Any = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("ats_jobs_tracker", {}) or {}
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.boards: list[dict[str, Any]] = [
            dict(b) for b in (cfg.get("boards") or []) if isinstance(b, Mapping)
        ]
        self.user_agent: str = str(
            cfg.get("user_agent") or "AI-Dataset-Radar/6.0 (+https://knowlyr.com/insights/)"
        )
        self.rate_limit_rps: float = float(cfg.get("rate_limit_rps") or 4.0)
        self._http = http_client
        self._owns_http = http_client is None
        self._db = db
        default_cache = (
            Path((config or {}).get("report", {}).get("output_dir", "data"))
            / "cache"
            / "ats_jobs_last_ok.json"
        )
        self.cache_path = Path(cache_path) if cache_path else default_cache

    def _source_labels(self, board_count: int) -> tuple[str, str]:
        n = board_count or len(self.boards) or 20
        return (
            f"{n} 家前沿 AI 实验室与数据机构公开招聘板",
            f"{n} public job boards of frontier AI labs & data organizations",
        )

    def _load_fallback(self, reason: str, snapshot_date: str) -> dict[str, Any]:
        src_zh, src_en = self._source_labels(len(self.boards))
        if self.cache_path.is_file():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("tracked_boards_count"):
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
                    cached["new_roles_this_week"] = 0
                    cached["closed_roles_this_week"] = 0
                    cached["net_change_this_week"] = 0
                    return cached
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "snapshot_date": snapshot_date,
            "as_of": None,
            "last_success_date": None,
            "fetched_at": None,
            "source_label_zh": src_zh,
            "source_label_en": src_en,
            "tracked_boards_count": len(self.boards),
            "boards_succeeded": 0,
            "boards_failed": len(self.boards),
            "total_open_roles": 0,
            "data_eval_roles_total": 0,
            "new_roles_this_week": 0,
            "closed_roles_this_week": 0,
            "net_change_this_week": 0,
            "is_baseline_snapshot": True,
            "by_org_group": [],
            "by_domain": [],
            "top_hiring_tracks": [],
        }

    def _save_cache(self, summary: dict[str, Any]) -> None:
        if summary.get("status") not in ("ok", "partial") or bool(summary.get("is_stale_fallback")):
            return
        tracked = int(summary.get("tracked_boards_count") or 0)
        succeeded = int(summary.get("boards_succeeded") or 0)
        if summary.get("status") == "partial" and tracked > 0 and succeeded < max(1, tracked // 2):
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to write ATS cache: %s", exc)

    def summarize_board_results(
        self,
        board_results: Sequence[Mapping[str, Any]],
        *,
        snapshot_date: str,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        """Aggregate fetched per-board job lists into strictly anonymized summary + DB diff."""
        tracked_count = len(self.boards) or len(board_results)
        src_zh, src_en = self._source_labels(tracked_count)

        succeeded_boards: list[Mapping[str, Any]] = [b for b in board_results if b.get("ok")]
        failed_count = len(board_results) - len(succeeded_boards)

        if not succeeded_boards:
            return self._load_fallback("all_ats_boards_failed", snapshot_date)

        total_open_roles = 0
        matched_rows: list[dict[str, str]] = []
        group_board_counts: Counter[str] = Counter()
        group_role_counts: Counter[str] = Counter()
        domain_role_counts: Counter[str] = Counter()

        for b in succeeded_boards:
            org_group = str(b.get("org_group") or "data_organizations")
            if org_group not in ORG_GROUP_META:
                org_group = "data_organizations"
            group_board_counts[org_group] += 1
            jobs = b.get("jobs") or []
            total_open_roles += len(jobs)
            req_filter = b.get("required_filter")
            board_key = str(b.get("board_key") or "")

            for job in jobs:
                title = job.get("title", "")
                dept = job.get("department", "")
                if not is_data_eval_role(title, dept, required_filter=req_filter):
                    continue
                domain_id = classify_ats_role_domain(title, dept)
                group_role_counts[org_group] += 1
                domain_role_counts[domain_id] += 1
                matched_rows.append(
                    {
                        "board_key": board_key,
                        "org_group": org_group,
                        "job_id": job["job_id"],
                        "domain_id": domain_id,
                        "published_at": job.get("published_at", ""),
                    }
                )

        # Compute weekly churn against radar.db when available
        new_roles = 0
        closed_roles = 0
        is_baseline = True
        group_net: Counter[str] = Counter()
        domain_new: Counter[str] = Counter()
        domain_closed: Counter[str] = Counter()

        if self._db is not None and persist_db and hasattr(self._db, "record_ats_snapshot"):
            succeeded_keys = [str(b.get("board_key") or "") for b in succeeded_boards if b.get("board_key")]
            diff = self._db.record_ats_snapshot(
                snapshot_date=snapshot_date,
                matched_jobs=matched_rows,
                succeeded_board_keys=succeeded_keys,
            )
            is_baseline = bool(diff.get("is_baseline", True))
            new_roles = int(diff.get("new_count", 0))
            closed_roles = int(diff.get("closed_count", 0))
            for g, delta in (diff.get("group_net") or {}).items():
                group_net[g] = int(delta)
            for d, cnt in (diff.get("domain_new") or {}).items():
                domain_new[d] = int(cnt)
            for d, cnt in (diff.get("domain_closed") or {}).items():
                domain_closed[d] = int(cnt)

        by_org_group = []
        for group_id, (l_zh, l_en) in ORG_GROUP_META.items():
            boards_in_group = group_board_counts.get(group_id, 0)
            if boards_in_group == 0 and group_role_counts.get(group_id, 0) == 0:
                continue
            by_org_group.append(
                {
                    "group_id": group_id,
                    "label_zh": l_zh,
                    "label_en": l_en,
                    "boards_count": boards_in_group,
                    "data_eval_roles": group_role_counts.get(group_id, 0),
                    "net_change": group_net.get(group_id, 0),
                }
            )

        by_domain = []
        for domain_id, l_zh, l_en, _ in ATS_DOMAIN_RULES:
            active = domain_role_counts.get(domain_id, 0)
            n_cnt = domain_new.get(domain_id, 0)
            c_cnt = domain_closed.get(domain_id, 0)
            if active == 0 and n_cnt == 0 and c_cnt == 0:
                continue
            by_domain.append(
                {
                    "domain_id": domain_id,
                    "label_zh": l_zh,
                    "label_en": l_en,
                    "active_count": active,
                    "new_count": n_cnt,
                    "closed_count": c_cnt,
                    "net_change": n_cnt - c_cnt,
                }
            )
        by_domain.sort(key=lambda item: (-item["active_count"], item["domain_id"]))

        total_matched = len(matched_rows)
        specialized_domains = [d for d in by_domain if d["domain_id"] != "human_data_ops" and d["active_count"] > 0]
        top_src = specialized_domains if len(specialized_domains) >= 2 else [d for d in by_domain if d["active_count"] > 0]
        top_hiring_tracks = [
            {
                "domain_id": d["domain_id"],
                "label_zh": d["label_zh"],
                "label_en": d["label_en"],
                "active_count": d["active_count"],
                "share_pct": round(d["active_count"] / total_matched * 100.0, 1) if total_matched else 0.0,
                "net_change": d["net_change"],
            }
            for d in top_src[:2]
        ]

        status = "ok" if failed_count == 0 else "partial"
        summary = {
            "status": status,
            "is_stale_fallback": False,
            "degrade_reason": f"{failed_count} board(s) unavailable" if failed_count else "",
            "snapshot_date": snapshot_date,
            "as_of": snapshot_date,
            "last_success_date": snapshot_date,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "source_label_zh": src_zh,
            "source_label_en": src_en,
            "tracked_boards_count": tracked_count,
            "boards_succeeded": len(succeeded_boards),
            "boards_failed": failed_count,
            "total_open_roles": total_open_roles,
            "data_eval_roles_total": total_matched,
            "new_roles_this_week": new_roles,
            "closed_roles_this_week": closed_roles,
            "net_change_this_week": new_roles - closed_roles,
            "is_baseline_snapshot": is_baseline,
            "by_org_group": by_org_group,
            "by_domain": by_domain,
            "top_hiring_tracks": top_hiring_tracks,
        }
        assert_payload_sanitized(summary, context="ATS anonymized summary")
        self._save_cache(summary)
        return summary

    async def fetch_all(
        self,
        *,
        snapshot_date: Optional[str] = None,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        """Fetch all configured ATS boards concurrently and return anonymized summary."""
        as_of = snapshot_date or datetime.now(timezone.utc).date().isoformat()
        if not self.enabled or not self.boards:
            return self._load_fallback("ats_disabled_or_unconfigured", as_of)

        client = self._http or AsyncHTTPClient()
        limiter = AsyncRateLimiter(calls_per_second=max(0.5, self.rate_limit_rps))
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

        async def _fetch_one(board: Mapping[str, Any]) -> dict[str, Any]:
            provider = str(board.get("provider") or "").strip().lower()
            slug = str(board.get("slug") or "").strip()
            org_group = str(board.get("org_group") or "data_organizations").strip()
            req_filter = board.get("required_filter")
            board_key = f"{provider}:{slug}"
            try:
                url = _build_board_url(provider, slug)
                await limiter.acquire()
                payload = await client.get_json(url, headers=headers)
                if payload is None:
                    return {
                        "ok": False,
                        "board_key": board_key,
                        "org_group": org_group,
                        "jobs": [],
                    }
                jobs = _extract_board_jobs(provider, payload)
                return {
                    "ok": True,
                    "board_key": board_key,
                    "org_group": org_group,
                    "required_filter": req_filter,
                    "jobs": jobs,
                }
            except Exception as exc:
                logger.warning("ATS board fetch failed (%s): %s", board_key, exc)
                return {
                    "ok": False,
                    "board_key": board_key,
                    "org_group": org_group,
                    "jobs": [],
                }

        try:
            results = await asyncio.gather(*(_fetch_one(b) for b in self.boards))
            return self.summarize_board_results(
                results,
                snapshot_date=as_of,
                persist_db=persist_db,
            )
        except Exception as exc:
            logger.warning("ATS tracker failed (%s); falling back to cached snapshot", exc)
            return self._load_fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
