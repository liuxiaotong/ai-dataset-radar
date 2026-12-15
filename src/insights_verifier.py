"""Deterministic post-generation quality gate for weekly Frontier Insights drafts.

Verifies generated `intel_report_DATE_insights.md` against `intel_report_DATE.json`
before any website page is built or PR is opened:
  1. Grounding: cited dataset/model/repo identifiers (`org/name`) and paper
     identifiers (`arXiv:YYMM.NNNNN`) must exist in the current scan JSON.
  2. 30-day download semantics: HuggingFace items created >30 days ago must not
     be described as cumulative/total downloads (HF reports rolling 30-day counts).
  3. Updated vs. new release semantics: historical items (`activity_type=updated`
     or `created_at < window_start`) must not be presented as newly released this week.
  4. Public editorial tone: internal BD/sales/management memo phrasing and scan
     self-references must not leak into published prose.
  5. Required structural sections (Key Findings + Demand Signals table).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    excerpt: str = ""

    def format(self) -> str:
        if self.excerpt:
            return f"[{self.code}] {self.message}（摘录：{self.excerpt}）"
        return f"[{self.code}] {self.message}"


# Technical slash tokens that are NOT dataset/model/repo identifiers
_NON_IDENTIFIER_SLASHTERMS = frozenset(
    {
        "ai/ml",
        "ml/ai",
        "ci/cd",
        "i/o",
        "q/a",
        "a/b",
        "ui/ux",
        "ux/ui",
        "zh/en",
        "en/zh",
        "http/1.1",
        "http/2",
        "http/3",
        "tcp/ip",
        "rl/sft",
        "sft/rl",
        "sft/dpo",
        "dpo/sft",
        "rlhf/dpo",
        "dpo/rlhf",
        "dpo/grpo",
        "rlhf/rlaif",
        "llm/vlm",
        "vlm/llm",
        "nlp/cv",
        "cv/nlp",
        "2d/3d",
        "3d/2d",
        "3d/4d",
        "p0/p1",
        "p1/p2",
        "p0/p2",
        "true/false",
        "yes/no",
        "pass/fail",
        "input/output",
        "train/test",
        "train/val",
        "read/write",
        "client/server",
        "text/image",
        "image/text",
        "audio/video",
        "video/audio",
        "vision/language",
        "rgb/depth",
        "sim/real",
        "n/a",
    }
)

# Common local path prefixes that are not HF/GitHub orgs
_NON_ORG_PREFIXES = frozenset(
    {
        "src",
        "scripts",
        "tests",
        "data",
        "docs",
        "assets",
        "insights",
        "content",
        "templates",
        "api",
        "v1",
        "v2",
        "http",
        "https",
        "tmp",
        "var",
        "usr",
        "etc",
        "opt",
        "home",
        "users",
    }
)

# Well-known HF/GitHub org prefixes used to detect unbackticked bare org/name mentions
_SEED_KNOWN_ORGS = frozenset(
    {
        "openai",
        "anthropic",
        "anthropics",
        "google",
        "deepmind",
        "google-deepmind",
        "meta",
        "meta-llama",
        "facebook",
        "facebookresearch",
        "allenai",
        "nvidia",
        "baai",
        "internlm",
        "shanghai_ai_laboratory",
        "qwen",
        "qwenlm",
        "deepseek-ai",
        "thudm",
        "zai-org",
        "scaleai",
        "scaleapi",
        "surgeai",
        "surge-ai",
        "mercor",
        "tencent",
        "baidu",
        "moonshotai",
        "bytedance",
        "bytedance-seed",
        "microsoft",
        "apple",
        "amazon",
        "amazon-science",
        "mistralai",
        "eleutherai",
        "nousresearch",
        "laion",
        "laion-ai",
        "lerobot",
        "huggingface",
        "huggingfaceh4",
        "huggingfacem4",
        "huggingfacetb",
        "stepfun-ai",
        "tiiuae",
        "togethercomputer",
        "toloka",
        "databricks",
        "snowflake",
        "inclusionai",
        "opencompass",
        "opengvlab",
        "primeintellect",
        "servicenow",
        "argilla",
        "argilla-io",
        "snorkel-ai",
        "labelbox",
        "openbmb",
        "opendrivelab",
        "physical-intelligence",
        "unitreerobotics",
        "agibot",
        "agibotworld",
        "fourierintelligence",
        "opengalaxea",
        "lmarena-ai",
        "lmsys",
        "cohereforai",
        "cohere",
        "ai21labs",
        "stabilityai",
        "sakanaai",
        "minimaxai",
        "01-ai",
        "baichuan-inc",
    }
)

_BACKTICK_IDENT_RE = re.compile(
    r"`([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)`"
)
_BARE_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)(?![A-Za-z0-9_/-])"
)
_ARXIV_ID_RE = re.compile(
    r"(?:arXiv:|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"')）\]】]+")

_CUMULATIVE_DOWNLOAD_RE = re.compile(
    r"(?:累计下载|总下载量?|总计下载|总共下载|历史总下载|cumulative\s+downloads?|total\s+downloads?)",
    re.IGNORECASE,
)
_NEGATED_CUMULATIVE_RE = re.compile(
    r"(?:非|并非|不是|不等同于|不要写成|勿写成)\s*(?:累计下载|总下载量?|总计下载|总共下载|历史总下载|cumulative\s+downloads?|total\s+downloads?)",
    re.IGNORECASE,
)
_NUM_TOKEN = r"\d[\d,]*(?:\.\d+)?(?:\s*(?:万|亿|千|百|余|[kKmMbB](?![A-Za-z])))?\+?"
_NUM_BOUNDARY = (
    r"(?!(?:\d|[.,]\d|\s*(?:万|亿|千|百|余|[kKmMbB](?![A-Za-z]))))"
    r"(?!\s*(?:%|[-/]\d|年|月|日|天|小时|分钟|秒|位|个|条|种|项|份|套|组|批|页|篇|款|版|步|轮|层|倍|"
    r"[KMGTPE]i?B\b|B\b|bits?\b|bytes?\b|bps\b|MB/s|GB/s|KB/s|ms\b))"
)
_DOWNLOAD_COUNT_RE = re.compile(
    rf"(?:"
    rf"下载(?:量|次数|数)?"
    rf"(?:（[^）]{{0,24}}）|\([^)]{{0,24}}\))?"
    rf"(?:\s*[:：=]\s*|\s*(?:分别)?(?:约为|约达|约有|约|已达|达到|达|高达|超过约|超过|超|逾|突破|仅为|仅|为|是|有|不足|低于|在)\s*|\s*)"
    rf"{_NUM_TOKEN}{_NUM_BOUNDARY}(?:\s*次)?"
    rf"|"
    rf"被下载\s*{_NUM_TOKEN}{_NUM_BOUNDARY}\s*次"
    rf"|"
    rf"(?<![\d./-]){_NUM_TOKEN}\s*次下载"
    rf"|"
    rf"\bdownloads?(?:\s*\([^)]{{0,24}}\))?(?:\s*[:：=]\s*|\s+(?:of|at|is|are|reached|reaches|over|about|around)\s+){_NUM_TOKEN}{_NUM_BOUNDARY}"
    rf"|"
    rf"\bdownloaded\s+(?:over\s+|about\s+|around\s+)?{_NUM_TOKEN}\s*times?\b"
    rf"|"
    rf"(?<![\d./-]){_NUM_TOKEN}\s+downloads?\b"
    rf")",
    re.IGNORECASE,
)
_QUALIFIED_30D_RE = re.compile(
    r"(?:(?:近|最近|过去|前|滚动|滑动)\s*(?:30|三十)\s*(?:天|日)|"
    r"(?:30|三十)\s*(?:天|日)(?:滚动|滑动|内|以来|的)?|"
    r"(?:last|past|rolling|trailing)\s+30[\s-]*days?|"
    r"30[\s-]*days?)",
    re.IGNORECASE,
)
_DOWNLOAD_ANAPHORA_RE = re.compile(r"(?:该数据集|该模型|该条目|该仓库|该项目|该基准|其)")
_COMMA_SEP_RE = re.compile(r"[，,、；;。|\n]")

_FALSE_NEW_RELEASE_RE = re.compile(
    r"(?:(?:本周|本期|近日|刚刚|首次|全新)\s*(?:新)?(?:发布|推出|开源|上线|首发)"
    r"|新发布(?:了|的)?"
    r"|首次(?:发布|公开|开源)"
    r"|本周新(?:增|发布|推出|开源))"
)
_UPDATE_CONTEXT_RE = re.compile(
    r"(?:更新|补充|修正|修订|刷新|历史条目|原发布|最初发布|首次发布于|发布于\s*\d{4}-\d{2}-\d{2}|于\s*\d{4}-\d{2}-\d{2}\s*发布)"
)
_CLAIMED_RELEASE_DATE_RE = re.compile(
    r"(?:于\s*(\d{4}-\d{2}-\d{2})\s*(?:发布|首发|开源|推出)|(\d{4}-\d{2}-\d{2})\s*(?:首次)?(?:发布|首发|开源|推出))"
)
_CLAIMED_MONTH_DAY_RELEASE_RE = re.compile(
    r"(?:于\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:发布|首发|开源|推出)|(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:首次)?(?:发布|首发|开源|推出))"
)

FORBIDDEN_TONE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("内部公司行动指令口吻", re.compile(r"集识光年(?:应|应当|可优先|可先|建议|需优先|宜优先|暂无必要|暂不宜)")),
    ("内部公司行动建议口吻", re.compile(r"建议集识光年")),
    ("内部战略备忘录口吻", re.compile(r"对集识光年的(?:启示|意义|建议|机会|影响)")),
    ("内部第一人称公司口吻", re.compile(r"(?:我司|本公司)")),
    ("内部客户访谈/销售口吻", re.compile(r"(?:仍需客户访谈|客户访谈验证|尚未形成(?:明确)?采购需求|销售线索|报价策略)")),
    ("内部招募/试点备忘录口吻", re.compile(r"(?:不宜大规模招募|先从.{0,14}试点)")),
    ("内部 BD 切入口吻", re.compile(r"(?:BD\s*切入|BD\s*团队|商务切入)")),
    ("内部采集/扫描过程自述", re.compile(r"(?:扫描材料|本次扫描|当期扫描|本期扫描|扫描结果中|雷达扫描(?:结果|数据|显示))")),
    ("内部输入材料自述", re.compile(r"(?:所给(?:数据卡|材料|摘要)|数据卡摘要不足以确认|给定(?:材料|数据)中)")),
    ("内部窗口/下载扫描自述", re.compile(r"(?:窗口外.{0,8}扫描|扫描下载量)")),
)


def _parse_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    if len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _extract_period_bounds(report: dict[str, Any]) -> tuple[date | None, date | None]:
    period = report.get("period") or {}
    if not isinstance(period, dict):
        return None, None
    start_d = _parse_date(period.get("start"))
    end_d = _parse_date(period.get("end"))
    if start_d is None and end_d is not None and period.get("days"):
        try:
            start_d = end_d - timedelta(days=int(period["days"]))
        except (TypeError, ValueError):
            pass
    return start_d, end_d


def _iter_hf_items(report: dict[str, Any]):
    """Yield all dataset and model dicts recorded in a scan report JSON."""
    for ds in report.get("datasets") or []:
        if isinstance(ds, dict):
            yield ds
    for ds in report.get("huggingface_general") or []:
        if isinstance(ds, dict):
            yield ds
    for ds in report.get("modelscope_datasets") or []:
        if isinstance(ds, dict):
            yield ds
    for ds in report.get("kaggle_datasets") or []:
        if isinstance(ds, dict):
            yield ds

    labs = (report.get("labs_activity") or {}).get("labs") or {}
    if isinstance(labs, dict):
        for cat in labs.values():
            if not isinstance(cat, dict):
                continue
            for org_data in cat.values():
                if not isinstance(org_data, dict):
                    continue
                for ds in org_data.get("datasets") or []:
                    if isinstance(ds, dict):
                        yield ds
                for model in org_data.get("models") or []:
                    if isinstance(model, dict):
                        yield model

    vendors = (report.get("vendor_activity") or {}).get("vendors") or {}
    if isinstance(vendors, dict):
        for tier in vendors.values():
            if not isinstance(tier, dict):
                continue
            for v_data in tier.values():
                if not isinstance(v_data, dict):
                    continue
                for ds in v_data.get("datasets") or []:
                    if isinstance(ds, dict):
                        yield ds
                for model in v_data.get("models") or []:
                    if isinstance(model, dict):
                        yield model


def _build_scan_index(report: dict[str, Any]) -> dict[str, Any]:
    """Index all verified identifiers, arXiv IDs, >30d items, and updated historical items."""
    window_start, window_end = _extract_period_bounds(report)
    ref_date = window_end or datetime.utcnow().date()

    known_ids: dict[str, str] = {}
    known_orgs: set[str] = set(_SEED_KNOWN_ORGS)
    known_arxiv: set[str] = set()
    older_than_30d: dict[str, dict[str, Any]] = {}
    historical_updated: dict[str, dict[str, Any]] = {}

    def _add_ident(ident: str) -> None:
        cleaned = str(ident or "").strip().strip("`")
        if "/" not in cleaned:
            return
        known_ids.setdefault(cleaned.lower(), cleaned)
        org = cleaned.split("/", 1)[0].lower()
        if org:
            known_orgs.add(org)

    def _scan_text_for_refs(text: Any) -> None:
        if not isinstance(text, str) or not text:
            return
        for m in _ARXIV_ID_RE.finditer(text):
            known_arxiv.add(m.group(1))
        for m in re.finditer(
            r"huggingface\.co/(?:datasets/)?([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)",
            text,
        ):
            _add_ident(m.group(1).rstrip(".,;:"))
        for m in re.finditer(
            r"github\.com/([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)",
            text,
        ):
            _add_ident(m.group(1).rstrip(".,;:"))
        for m in re.finditer(
            r"modelscope\.cn/datasets/([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)",
            text,
        ):
            _add_ident(m.group(1).rstrip(".,;:"))

    # 1. Datasets & models
    for item in _iter_hf_items(report):
        ident = str(item.get("id") or "").strip()
        if not ident and item.get("author") and item.get("name"):
            ident = f"{item['author']}/{item['name']}"
        if ident:
            _add_ident(ident)
            ident_low = ident.lower()

            source = str(item.get("source") or "huggingface").lower()
            created_d = _parse_date(item.get("created_at") or item.get("createdAt"))
            modified_d = _parse_date(item.get("last_modified") or item.get("lastModified"))

            # >30d download semantics apply to HuggingFace items
            if source == "huggingface":
                age_days = item.get("age_days")
                if age_days is None and created_d is not None:
                    age_days = (ref_date - created_d).days
                is_old = bool(item.get("older_than_30d")) or (
                    isinstance(age_days, int) and age_days > 30
                )
                if is_old:
                    older_than_30d[ident_low] = {
                        "id": ident,
                        "created_at": created_d.isoformat() if created_d else "",
                        "age_days": age_days,
                    }

            # Historical update detection
            activity_type = str(item.get("activity_type") or "").lower()
            is_hist = (
                (window_start is not None and created_d is not None and created_d < window_start)
                or (
                    activity_type == "updated"
                    and created_d is not None
                    and (modified_d is None or created_d != modified_d)
                )
            )
            if is_hist:
                historical_updated[ident_low] = {
                    "id": ident,
                    "created_at": created_d.isoformat() if created_d else "",
                    "last_modified": modified_d.isoformat() if modified_d else "",
                }

        for tag in item.get("tags") or []:
            if isinstance(tag, str) and tag.lower().startswith("arxiv:"):
                val = tag.split(":", 1)[1].strip().split("v")[0]
                if re.fullmatch(r"\d{4}\.\d{4,5}", val):
                    known_arxiv.add(val)
        _scan_text_for_refs(item.get("description"))
        _scan_text_for_refs(item.get("readme"))

    # 2. GitHub repos & GitHub Trending
    for org_entry in report.get("github_activity") or []:
        if not isinstance(org_entry, dict):
            continue
        org = str(org_entry.get("org") or "").strip()
        for repo in org_entry.get("repos_updated") or []:
            if not isinstance(repo, dict):
                continue
            full_name = str(repo.get("full_name") or "").strip()
            if not full_name and org and repo.get("name"):
                full_name = f"{org}/{repo['name']}"
            if full_name:
                _add_ident(full_name)
            _scan_text_for_refs(repo.get("description"))
            _scan_text_for_refs(repo.get("url"))

    for repo in (report.get("gh_trending") or {}).get("repos") or []:
        if not isinstance(repo, dict):
            continue
        author = str(repo.get("author") or "").strip()
        name = str(repo.get("name") or "").strip()
        if author and name:
            _add_ident(f"{author}/{name}")
        _scan_text_for_refs(repo.get("url"))

    # 3. Papers (arXiv + HF Papers + Semantic Scholar)
    for paper in (report.get("papers") or []) + (report.get("semantic_scholar_papers") or []):
        if not isinstance(paper, dict):
            continue
        for key in ("arxiv_id", "id"):
            raw = str(paper.get(key) or "").strip()
            m = re.match(r"^(?:arXiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", raw, re.IGNORECASE)
            if m:
                known_arxiv.add(m.group(1))
        for key in ("url", "arxiv_url", "pdf_url", "abstract", "summary", "title"):
            _scan_text_for_refs(paper.get(key))

    # 4. Blogs / X / Reddit / HN / ProductHunt
    for blog in report.get("blog_posts") or []:
        if not isinstance(blog, dict):
            continue
        for art in blog.get("articles") or []:
            if isinstance(art, dict):
                _scan_text_for_refs(art.get("url"))
                _scan_text_for_refs(art.get("title"))
                _scan_text_for_refs(art.get("summary"))

    for acct in (report.get("x_activity") or {}).get("accounts") or []:
        if isinstance(acct, dict):
            for tw in acct.get("relevant_tweets") or []:
                if isinstance(tw, dict):
                    _scan_text_for_refs(tw.get("text"))
                    _scan_text_for_refs(tw.get("url"))

    for post in (report.get("reddit_activity") or {}).get("posts") or []:
        if isinstance(post, dict):
            _scan_text_for_refs(post.get("title"))
            _scan_text_for_refs(post.get("url"))

    for story in (report.get("hn_activity") or {}).get("stories") or []:
        if isinstance(story, dict):
            _scan_text_for_refs(story.get("title"))
            _scan_text_for_refs(story.get("url"))

    return {
        "window_start": window_start,
        "window_end": window_end,
        "known_ids": known_ids,
        "known_orgs": known_orgs,
        "known_arxiv": known_arxiv,
        "older_than_30d": older_than_30d,
        "historical_updated": historical_updated,
    }


def _strip_urls(text: str) -> str:
    """Replace markdown links with their anchor text and remove bare URLs."""
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _BARE_URL_RE.sub(" ", text)
    return text


def _is_candidate_identifier(ident: str, known_orgs: set[str], backticked: bool) -> bool:
    low = ident.lower()
    if low in _NON_IDENTIFIER_SLASHTERMS:
        return False
    org, repo = low.split("/", 1)
    if org in _NON_ORG_PREFIXES:
        return False
    # Exclude pure numeric fractions/dates like 2026/12 or 3/5
    if org.isdigit() and repo.isdigit():
        return False
    # Exclude file-like extensions on single-word paths unless org is known
    if not backticked:
        return org in known_orgs
    # For backticked `a/b`, ignore short 1-char segments or pure version strings
    if len(org) < 2 or len(repo) < 2:
        return False
    # Ignore CLI flags or short ALL-CAPS pairs like `A/B`, `RL/SFT`
    if ident.isupper() and len(org) <= 5 and len(repo) <= 5 and org not in known_orgs:
        return False
    return True


def _extract_cited_identifiers(insights_text: str, known_orgs: set[str]) -> list[str]:
    """Extract dataset/model/repo org/name identifiers cited in insights markdown."""
    cleaned = _strip_urls(insights_text)
    found: list[str] = []
    seen: set[str] = set()

    for m in _BACKTICK_IDENT_RE.finditer(cleaned):
        ident = m.group(1).rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=True):
            if ident.lower() not in seen:
                seen.add(ident.lower())
                found.append(ident)

    # Remove backtick spans before scanning bare org/name tokens
    no_backticks = re.sub(r"`[^`]+`", " ", cleaned)
    for m in _BARE_IDENT_RE.finditer(no_backticks):
        ident = m.group(1).rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=False):
            if ident.lower() not in seen:
                seen.add(ident.lower())
                found.append(ident)

    return found


def _iter_line_clauses(text: str) -> list[list[str]]:
    """Split markdown into lines, each divided into sentence/clause units."""
    grouped: list[list[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [
            part.strip()
            for part in re.split(r"[。；]|(?<=[a-z0-9])\.\s+", line)
            if part.strip()
        ]
        if parts:
            grouped.append(parts)
    return grouped


def _split_clauses(text: str) -> list[str]:
    """Split markdown into sentence/clause-level units for local metric & date checks."""
    return [clause for line_clauses in _iter_line_clauses(text) for clause in line_clauses]


def _find_identifier_mentions(cleaned_clause: str, known_orgs: set[str]) -> list[tuple[int, int, str]]:
    """Return sorted ``(start, end, ident_lower)`` spans for identifiers in a URL-stripped clause."""
    spans: list[tuple[int, int, str]] = []
    backtick_ranges: list[tuple[int, int]] = []
    for m in _BACKTICK_IDENT_RE.finditer(cleaned_clause):
        backtick_ranges.append((m.start(), m.end()))
        ident = m.group(1).rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=True):
            spans.append((m.start(), m.end(), ident.lower()))

    for m in _BARE_IDENT_RE.finditer(cleaned_clause):
        if any(bs <= m.start() and m.end() <= be for bs, be in backtick_ranges):
            continue
        ident = m.group(1).rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=False):
            spans.append((m.start(), m.end(), ident.lower()))

    spans.sort(key=lambda item: item[0])
    return spans


def _has_local_30d_qualifier(cleaned_clause: str, start: int, end: int) -> bool:
    """Return True if a download-count span carries an explicit 30-day window qualifier."""
    match_text = cleaned_clause[start:end]
    if _QUALIFIED_30D_RE.search(match_text):
        return True

    prefix_window = cleaned_clause[max(0, start - 28) : start]
    last_sep = None
    for sep in _COMMA_SEP_RE.finditer(prefix_window):
        last_sep = sep
    if last_sep is not None:
        prefix_window = prefix_window[last_sep.end() :]
    if _QUALIFIED_30D_RE.search(prefix_window):
        return True

    after = cleaned_clause[end:]
    paren = re.match(r"\s*[（(]([^）)]{1,32})[）)]", after)
    if paren and _QUALIFIED_30D_RE.search(paren.group(1)):
        return True

    suffix_window = after[:28]
    first_sep = _COMMA_SEP_RE.search(suffix_window)
    if first_sep is not None:
        suffix_window = suffix_window[: first_sep.start()]
    return bool(_QUALIFIED_30D_RE.search(suffix_window))


def _overlaps_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(rs < end and start < re_ for rs, re_ in ranges)


def verify_insights_text(insights_text: str, report: dict[str, Any]) -> list[Violation]:
    """Run all deterministic quality checks on insights markdown against scan report JSON."""
    violations: list[Violation] = []
    text = str(insights_text or "")
    if not text.strip():
        return [Violation("EMPTY_INSIGHTS", "生成的洞察正文为空")]

    # 1. Structure check
    has_findings_section = bool(re.search(r"(?:#{1,4}\s*)?1\.\s*关键发现", text))
    finding_headings = re.findall(r"(?:####|###)\s+1\.(\d+)\s+(.+)", text)
    if not has_findings_section or not finding_headings:
        violations.append(
            Violation(
                "MISSING_STRUCTURE",
                "缺少「1. 关键发现」章节或 `#### 1.N` 发现条目",
            )
        )
    has_demands = bool(re.search(r"#{2,4}\s*(?:3\.1|.*需求信号)", text)) and ("|" in text)
    if not has_demands:
        violations.append(
            Violation(
                "MISSING_STRUCTURE",
                "缺少「3.1 数据需求信号」Markdown 表格",
            )
        )

    index = _build_scan_index(report)
    known_ids: dict[str, str] = index["known_ids"]
    known_orgs: set[str] = index["known_orgs"]
    known_arxiv: set[str] = index["known_arxiv"]
    older_than_30d: dict[str, dict[str, Any]] = index["older_than_30d"]
    historical_updated: dict[str, dict[str, Any]] = index["historical_updated"]
    window_start: date | None = index["window_start"]
    window_end: date | None = index["window_end"]

    # 2. Grounding: dataset / model / repo identifiers
    if known_ids:
        for ident in _extract_cited_identifiers(text, known_orgs):
            if ident.lower() not in known_ids:
                violations.append(
                    Violation(
                        "UNVERIFIED_IDENTIFIER",
                        f"正文引用的标识 `{ident}` 未出现在当期扫描结果中，请核实或删除",
                        excerpt=ident,
                    )
                )

    # 3. Grounding: paper arXiv IDs
    cited_arxiv: list[str] = []
    seen_arxiv: set[str] = set()
    for m in _ARXIV_ID_RE.finditer(text):
        aid = m.group(1)
        if aid not in seen_arxiv:
            seen_arxiv.add(aid)
            cited_arxiv.append(aid)
    for aid in cited_arxiv:
        if aid not in known_arxiv:
            violations.append(
                Violation(
                    "UNVERIFIED_ARXIV_ID",
                    f"正文引用的论文编号 `arXiv:{aid}` 未出现在当期扫描结果中，请核实或删除",
                    excerpt=f"arXiv:{aid}",
                )
            )

    # 4. >30-day downloads must not be described as cumulative/total or left unqualified
    line_clauses = _iter_line_clauses(text)
    clauses = [clause for group in line_clauses for clause in group]
    for group in line_clauses:
        last_single_ident: str | None = None
        for clause in group:
            cleaned = _strip_urls(clause)
            cleaned_low = cleaned.lower()
            clause_low = clause.lower()
            mentions = _find_identifier_mentions(cleaned, known_orgs)
            unique_idents = list(dict.fromkeys(ident_low for _, _, ident_low in mentions))

            cum_ranges = [(m.start(), m.end()) for m in _CUMULATIVE_DOWNLOAD_RE.finditer(cleaned)]
            neg_cum_ranges = [(m.start(), m.end()) for m in _NEGATED_CUMULATIVE_RE.finditer(cleaned)]
            active_cum_ranges = [
                (cs, ce) for cs, ce in cum_ranges if not _overlaps_any(cs, ce, neg_cum_ranges)
            ]

            if active_cum_ranges:
                for ident_low, meta in older_than_30d.items():
                    if ident_low in clause_low:
                        violations.append(
                            Violation(
                                "OLDER_30D_CUMULATIVE_DOWNLOAD",
                                (
                                    f"`{meta['id']}` 创建于 {meta['created_at'] or '30天前'}（已超 30 天），"
                                    "HuggingFace downloads 为近 30 天口径，禁止写成「累计下载/总下载」，请改为「近 30 天下载」"
                                ),
                                excerpt=clause[:140],
                            )
                        )

            reported_unqualified: set[str] = set()
            for m in _DOWNLOAD_COUNT_RE.finditer(cleaned):
                ms, me = m.start(), m.end()
                if _overlaps_any(ms, me, cum_ranges) or _overlaps_any(ms, me, neg_cum_ranges):
                    continue
                if _has_local_30d_qualifier(cleaned, ms, me):
                    continue

                target_ident: str | None = None
                preceding = [item for item in mentions if item[1] <= ms]
                if preceding:
                    target_ident = preceding[-1][2]
                else:
                    following = [item for item in mentions if item[0] >= me]
                    if following and not _COMMA_SEP_RE.search(cleaned[me : following[0][0]]):
                        target_ident = following[0][2]
                    elif (
                        not mentions
                        and "|" not in cleaned
                        and last_single_ident in older_than_30d
                        and _DOWNLOAD_ANAPHORA_RE.search(cleaned_low[:ms])
                    ):
                        target_ident = last_single_ident

                if target_ident and target_ident in older_than_30d and target_ident not in reported_unqualified:
                    meta = older_than_30d[target_ident]
                    reported_unqualified.add(target_ident)
                    violations.append(
                        Violation(
                            "OLDER_30D_UNQUALIFIED_DOWNLOAD",
                            (
                                f"`{meta['id']}` 创建于 {meta['created_at'] or '30天前'}（已超 30 天），"
                                "HuggingFace downloads 为近 30 天口径，禁止写成不带限定的「下载 N / 下载量 N」，"
                                "请明确写为「近 30 天下载 N」"
                            ),
                            excerpt=clause[:140],
                        )
                    )

            if len(unique_idents) == 1:
                last_single_ident = unique_idents[0]
            elif len(unique_idents) > 1 or not _DOWNLOAD_ANAPHORA_RE.search(cleaned_low):
                last_single_ident = None

    # 5. Historical updated items must not be described as newly released this week
    ref_year = (window_end or datetime.utcnow().date()).year
    for clause in clauses:
        clause_low = clause.lower()
        for ident_low, meta in historical_updated.items():
            if ident_low not in clause_low:
                continue
            created_str = meta.get("created_at") or ""
            created_d = _parse_date(created_str)

            # 5a. Explicit false release date inside current window (different from created_at)
            date_error = False
            for m in _CLAIMED_RELEASE_DATE_RE.finditer(clause):
                claimed = m.group(1) or m.group(2)
                claimed_d = _parse_date(claimed)
                if (
                    claimed_d is not None
                    and created_d is not None
                    and claimed_d != created_d
                    and (window_start is None or claimed_d >= window_start)
                ):
                    violations.append(
                        Violation(
                            "UPDATED_AS_NEW_RELEASE",
                            (
                                f"`{meta['id']}` 原创建于 {created_str}（本期仅为仓库更新），"
                                f"正文将其写成于 {claimed} 发布，请改为说明原发布日期与本期更新内容"
                            ),
                            excerpt=clause[:140],
                        )
                    )
                    date_error = True
                    break
            if date_error:
                continue

            for m in _CLAIMED_MONTH_DAY_RELEASE_RE.finditer(clause):
                month = int(m.group(1) or m.group(3))
                day = int(m.group(2) or m.group(4))
                try:
                    claimed_d = date(ref_year, month, day)
                except ValueError:
                    continue
                if (
                    created_d is not None
                    and claimed_d != created_d
                    and (window_start is None or claimed_d >= window_start)
                ):
                    violations.append(
                        Violation(
                            "UPDATED_AS_NEW_RELEASE",
                            (
                                f"`{meta['id']}` 原创建于 {created_str}（本期仅为仓库更新），"
                                f"正文将其写成 {month}月{day}日 发布，请改为说明原发布日期与本期更新内容"
                            ),
                            excerpt=clause[:140],
                        )
                    )
                    date_error = True
                    break
            if date_error:
                continue

            # 5b. Generic "本周发布 / 新发布 / 首次发布" without update/original-date qualifier
            if _FALSE_NEW_RELEASE_RE.search(clause) and not _UPDATE_CONTEXT_RE.search(clause):
                # Avoid false positive if the clause also cites a genuinely new item from this window
                other_idents = [
                    ident.lower()
                    for ident in _extract_cited_identifiers(clause, known_orgs)
                    if ident.lower() != ident_low and ident.lower() not in historical_updated
                ]
                if not other_idents:
                    violations.append(
                        Violation(
                            "UPDATED_AS_NEW_RELEASE",
                            (
                                f"`{meta['id']}` 为历史条目更新（原创建于 {created_str or '窗口前'}，"
                                f"更新于 {meta.get('last_modified') or '本期'}），不得写成「本周发布/新发布」"
                            ),
                            excerpt=clause[:140],
                        )
                    )

    # 6. Internal tone & pipeline self-reference forbidden phrases
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        for label, pattern in FORBIDDEN_TONE_PATTERNS:
            m = pattern.search(stripped)
            if m:
                violations.append(
                    Violation(
                        "FORBIDDEN_INTERNAL_TONE",
                        f"第 {lineno} 行命中禁用表达（{label}：「{m.group(0)}」），请改为面向公开读者的客观行业表述",
                        excerpt=stripped[:140],
                    )
                )

    return violations


def verify_insights_files(insights_path: Path, report_json_path: Path) -> list[Violation]:
    """Load insights markdown and report JSON from disk and run deterministic verification."""
    insights_text = insights_path.read_text(encoding="utf-8")
    report = json.loads(report_json_path.read_text(encoding="utf-8"))
    return verify_insights_text(insights_text, report)


def format_feedback_prompt(violations: list[Violation]) -> str:
    """Format violations into actionable repair instructions for the retry LLM call."""
    lines = [
        "上一版草稿未通过确定性质量核对，请逐条修正以下全部问题并重新输出完整报告（保持所有必需章节与格式不变）：",
        "",
    ]
    for idx, v in enumerate(violations, 1):
        lines.append(f"{idx}. {v.format()}")
    return "\n".join(lines)
