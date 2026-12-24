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
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from halflife_sanitizer import find_forbidden_company_mentions


# Hard-blocking red lines vs. soft warnings (Decision 3):
# - Hard red lines: empty draft, missing required sections, sanitization/internal-copy
#   leaks, or hallucinated identifiers -> ALWAYS hard-block PR creation.
# - Soft warnings: date attribution ambiguity, 30-day download phrasing ambiguity,
#   stage-tag formatting, series abbreviations, duplicate recent topics -> retried once,
#   and if ONLY soft warnings remain after retry, open a Draft PR + `needs-human`.
HARD_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "EMPTY_INSIGHTS",
        "MISSING_STRUCTURE",
        "FORBIDDEN_COMPANY_IN_DEMAND_SECTION",
        "OVERCLAIM_COMMERCIAL_WINDOW",
        "FORBIDDEN_INTERNAL_TONE",
        "UNVERIFIED_IDENTIFIER",
        "UNVERIFIED_ARXIV_ID",
    }
)
SOFT_VIOLATION_CODES: frozenset[str] = frozenset(
    {
        "UPDATED_AS_NEW_RELEASE",
        "OLDER_30D_CUMULATIVE_DOWNLOAD",
        "OLDER_30D_UNQUALIFIED_DOWNLOAD",
        "INVALID_SIGNAL_STAGE",
        "SERIES_ABBREVIATION_IDENTIFIER",
        "DUPLICATE_RECENT_IDENTIFIER",
    }
)


def classify_violation_severity(code: str) -> str:
    """Return ``'soft'`` for soft-warning rules or ``'hard'`` for hard red lines (fail-safe)."""
    if str(code or "") in SOFT_VIOLATION_CODES:
        return "soft"
    return "hard"


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    excerpt: str = ""

    @property
    def severity(self) -> str:
        return classify_violation_severity(self.code)

    def format(self) -> str:
        if self.excerpt:
            return f"[{self.code}] {self.message}（摘录：{self.excerpt}）"
        return f"[{self.code}] {self.message}"


def split_violations_by_severity(
    violations: Sequence[Violation],
) -> tuple[list[Violation], list[Violation]]:
    """Partition violations into ``(hard_blocking, soft_warnings)`` preserving order."""
    hard: list[Violation] = []
    soft: list[Violation] = []
    for v in violations:
        if v.severity == "soft":
            soft.append(v)
        else:
            hard.append(v)
    return hard, soft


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
_URL_IDENT_RE = re.compile(
    r"(?:huggingface\.co/(?:datasets/)?|github\.com/|modelscope\.cn/datasets/)"
    r"([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)",
    re.IGNORECASE,
)
_URL_NON_ORG_SEGMENTS = frozenset(
    {
        "papers",
        "blog",
        "posts",
        "collections",
        "spaces",
        "models",
        "datasets",
        "docs",
        "topics",
        "search",
        "explore",
        "trending",
        "orgs",
        "users",
        "settings",
        "issues",
        "pulls",
    }
)
_URL_NON_REPO_SEGMENTS = frozenset(
    {"blob", "tree", "issues", "pull", "releases", "commit", "actions", "wiki", "discussions"}
)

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

_IDENT_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_.-])"
_IDENT_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])"
_SERIES_PREFIX_SEPARATORS = ("-", "/", "_", ".", " ")
_SUBCLAUSE_COMMA_RE = re.compile(r"[，；;]|,(?!\d{3}(?!\d))")
_SUBCLAUSE_PREDICATE_RE = re.compile(
    r"(?:发布|首发|开源|推出|上线|创建|更新|补充|修正|修订|刷新|新增|提供|包含|收录|覆盖|公开|披露)"
)
_IDENT_COORD_RE = re.compile(r"^(?:[\s、]|和|与|及|以及|跟|同|and|&)+$", re.IGNORECASE)
_CONTINUATION_PREFIX_RE = re.compile(
    r"^(?:[\s（）()【】\[\]“”\"'‘’]|并|且|并且|同时|已|也|亦|均|都|仍|刚|刚刚|同样|正式|"
    r"该数据集|该模型|该条目|该仓库|该项目|该基准|该系列|前者|后者|其|它)*$"
)
_CONTRAST_OR_UPDATE_RE = re.compile(r"(?:更新|补充|修订|修正|刷新|而非|不是|并非|但|而)")

_FALSE_NEW_RELEASE_RE = re.compile(
    r"(?:(?:本周|本期|近日|刚刚|首次|全新)\s*(?:新)?(?:发布|推出|开源|上线|首发)"
    r"|新发布(?:了|的)?"
    r"|首次(?:发布|公开|开源)"
    r"|本周新(?:增|发布|推出|开源))"
)
_UPDATE_CONTEXT_RE = re.compile(
    r"(?:更新|补充|修正|修订|刷新|历史条目|原发布|最初发布|首次发布于|发布于\s*\d{4}-\d{2}-\d{2}|于\s*\d{4}-\d{2}-\d{2}\s*(?:首次)?发布)"
)
_CLAIMED_RELEASE_DATE_RE = re.compile(
    r"(?:于\s*(\d{4}-\d{2}-\d{2})\s*(?:首次)?(?:发布|首发|开源|推出)|(\d{4}-\d{2}-\d{2})\s*(?:首次)?(?:发布|首发|开源|推出))"
)
_CLAIMED_MONTH_DAY_RELEASE_RE = re.compile(
    r"(?:于\s*(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:首次)?(?:发布|首发|开源|推出)"
    r"|(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(?:首次)?(?:发布|首发|开源|推出))"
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

_HALFLIFE_SECTION_HEADER_RE = re.compile(
    r"^#{2,4}\s*(?:1\.5\s*)?.*?(?:半衰期|先行预警).*$",
    re.MULTILINE,
)
_DEMAND_SIDE_CONTEXT_RE = re.compile(
    r"(?:公开招聘板|招聘板|专家标注平台|海外公开专家|时薪|\$\d+[\s–-]+\$?\d+\s*/\s*hr|"
    r"美元\s*/\s*小时|ATS|饱和中位时长|50%\s*(?:→|->)\s*(?:70|80|85)%|半衰期观测)",
    re.IGNORECASE,
)
_OVERCLAIM_COMMERCIAL_WINDOW_RE = re.compile(
    r"(?:(?:直接|已经|实证)?(?:测出|证明|证实).{0,16}(?:1\s*个月|一个月).{0,8}(?:商业)?售卖窗口|"
    r"公开(?:评测|数据).{0,12}(?:等同于|直接反映).{0,12}(?:内部|商业)售卖窗口|"
    r"1\s*个月商业售卖窗口)",
    re.IGNORECASE,
)
_VALID_STAGE_TAG_RE = re.compile(r"\bL[0-3]\b")


def _extract_halflife_section(text: str) -> str:
    m = _HALFLIFE_SECTION_HEADER_RE.search(text)
    if not m:
        return ""
    rest = text[m.end() :]
    end = re.search(r"\n#{1,3}\s+", rest)
    return rest[: end.start()] if end else rest


def _check_demand_side_sanitization_and_wording(text: str) -> list[Violation]:
    """Enforce Hard Constraints #1 & #2 on demand-side & half-life prose."""
    violations: list[Violation] = []
    seen: set[tuple[str, str]] = set()

    # 1. Whole half-life / leading warning section must be 100% free of forbidden company/platform names
    hl_section = _extract_halflife_section(text)
    if hl_section:
        for hit in find_forbidden_company_mentions(hl_section, include_hosts=True):
            key = ("hl", hit["entity"])
            if key in seen:
                continue
            seen.add(key)
            violations.append(
                Violation(
                    "FORBIDDEN_COMPANY_IN_DEMAND_SECTION",
                    (
                        f"「半衰期与先行预警」板块禁止出现具体公司或平台名称「{hit['entity']}」（命中 `{hit['match']}`），"
                        "请改为「20 家前沿 AI 实验室与数据机构公开招聘板」「海外公开专家标注平台」等聚合脱敏表述"
                    ),
                    excerpt=hit["excerpt"][:140],
                )
            )

    # 2. Any line anywhere discussing ATS / expert marketplace / hourly rates / saturation cohorts
    #    must also remain strictly anonymized, and never overclaim private commercial selling windows.
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if _DEMAND_SIDE_CONTEXT_RE.search(stripped):
            for hit in find_forbidden_company_mentions(stripped, include_hosts=True):
                key = ("line", f"{lineno}:{hit['entity']}")
                if key in seen:
                    continue
                seen.add(key)
                violations.append(
                    Violation(
                        "FORBIDDEN_COMPANY_IN_DEMAND_SECTION",
                        (
                            f"第 {lineno} 行需求侧/半衰期表述禁止出现具体公司或平台名称「{hit['entity']}」"
                            f"（命中 `{hit['match']}`），请使用聚合脱敏口径"
                        ),
                        excerpt=stripped[:140],
                    )
                )
        m_over = _OVERCLAIM_COMMERCIAL_WINDOW_RE.search(stripped)
        if m_over:
            violations.append(
                Violation(
                    "OVERCLAIM_COMMERCIAL_WINDOW",
                    (
                        f"第 {lineno} 行越界表述「{m_over.group(0)}」：P0 纯公开数据仅衡量评测能力饱和半衰期与公开需求侧信号，"
                        "不得表述为直接测出内部商业售卖窗口"
                    ),
                    excerpt=stripped[:140],
                )
            )

    # 3. Validate L0-L3 stage column in Section 3.1 when present
    m_dem = re.search(r"#{2,4}\s*(?:3\.1|.*需求信号).*?\n", text)
    if m_dem:
        rest = text[m_dem.end() :]
        tbl = re.search(r"(\|.+\|[\s\S]*?)(?:\n\n|\n#{2,4}\s|\Z)", rest)
        if tbl:
            rows = [ln.strip() for ln in tbl.group(1).splitlines() if ln.strip().startswith("|")]
            if len(rows) >= 3:
                headers = [c.strip().strip("*") for c in rows[0].split("|")[1:-1]]
                stage_idx = next(
                    (i for i, h in enumerate(headers) if "信号阶段" in h or "阶段" == h),
                    None,
                )
                if stage_idx is not None:
                    for row_ln in rows[2:]:
                        cells = [c.strip() for c in row_ln.split("|")[1:-1]]
                        if stage_idx < len(cells) and not _VALID_STAGE_TAG_RE.search(cells[stage_idx]):
                            violations.append(
                                Violation(
                                    "INVALID_SIGNAL_STAGE",
                                    (
                                        f"3.1 需求信号表「信号阶段」列取值 `{cells[stage_idx]}` 不合法，"
                                        "必须包含 L0 / L1 / L2 / L3 分层标记"
                                    ),
                                    excerpt=row_ln[:140],
                                )
                            )

    return violations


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


@lru_cache(maxsize=2048)
def _compile_identifier_pattern(ident_low: str) -> re.Pattern[str]:
    return re.compile(
        rf"{_IDENT_LEFT_BOUNDARY}{re.escape(ident_low)}{_IDENT_RIGHT_BOUNDARY}",
        re.IGNORECASE,
    )


def _contains_identifier(text: str, ident: str) -> bool:
    """Return True if ``ident`` appears in ``text`` with full identifier boundaries."""
    ident_low = str(ident or "").strip().lower()
    if not ident_low or ident_low not in text.lower():
        return False
    return bool(_compile_identifier_pattern(ident_low).search(text))


def _find_identifier_boundary_spans(text: str, ident: str) -> list[tuple[int, int]]:
    """Return all ``(start, end)`` spans of ``ident`` in ``text`` matching full boundaries."""
    ident_low = str(ident or "").strip().lower()
    if not ident_low or ident_low not in text.lower():
        return []
    return [(m.start(), m.end()) for m in _compile_identifier_pattern(ident_low).finditer(text)]


def _extract_url_identifier(
    url: str,
    known_orgs: set[str],
    known_ids: Mapping[str, str] | None = None,
) -> str | None:
    """Extract a dataset/model/repo ``org/name`` from a supported platform URL, if valid."""
    m = _URL_IDENT_RE.search(url)
    if not m:
        return None
    ident = m.group(1).rstrip(".,;:!?）)]】")
    if "/" not in ident:
        return None
    org, repo = ident.split("/", 1)
    if org.lower() in _URL_NON_ORG_SEGMENTS or repo.lower() in _URL_NON_REPO_SEGMENTS:
        return None
    if known_ids and ident.lower() in known_ids:
        return ident
    if _is_candidate_identifier(ident, known_orgs, backticked=False):
        return ident
    return None


def _normalize_clause_for_mentions(
    clause: str,
    known_orgs: set[str],
    known_ids: Mapping[str, str] | None = None,
) -> str:
    """Strip URLs while preserving any repo/dataset identifiers carried only in link URLs."""

    def _replace_md_link(match: re.Match[str]) -> str:
        anchor = match.group(1)
        url = match.group(2)
        url_ident = _extract_url_identifier(url, known_orgs, known_ids)
        if url_ident and not _contains_identifier(anchor, url_ident):
            return f"{anchor} {url_ident}"
        return anchor

    def _replace_bare_url(match: re.Match[str]) -> str:
        url_ident = _extract_url_identifier(match.group(0), known_orgs, known_ids)
        return f" {url_ident} " if url_ident else " "

    normalized = _MD_LINK_RE.sub(_replace_md_link, clause)
    normalized = _BARE_URL_RE.sub(_replace_bare_url, normalized)
    return normalized


def _find_series_prefix_variants(ident: str, known_ids: Mapping[str, str]) -> list[str]:
    """Return sorted scan identifiers that use ``ident`` as a separated series prefix."""
    cleaned = str(ident or "").strip().strip("`")
    if "/" not in cleaned:
        return []
    if cleaned.endswith(_SERIES_PREFIX_SEPARATORS):
        return []
    _, repo = cleaned.split("/", 1)
    if len(repo) < 2:
        return []
    ident_low = cleaned.lower()
    prefix_len = len(ident_low)
    variants: list[str] = []
    for kid_low, canonical in known_ids.items():
        if (
            kid_low.startswith(ident_low)
            and len(kid_low) > prefix_len + 1
            and kid_low[prefix_len] in _SERIES_PREFIX_SEPARATORS
        ):
            variants.append(canonical)
    variants.sort(key=str.lower)
    return variants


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
            for part in re.split(r"[。；;]|(?<=[A-Za-z0-9])\.\s+", line)
            if part.strip()
        ]
        if parts:
            grouped.append(parts)
    return grouped


def _split_clauses(text: str) -> list[str]:
    """Split markdown into sentence/clause-level units for local metric & date checks."""
    return [clause for line_clauses in _iter_line_clauses(text) for clause in line_clauses]


def _find_identifier_mentions(
    cleaned_clause: str,
    known_orgs: set[str],
    extra_known_ids: Mapping[str, Any] | None = None,
) -> list[tuple[int, int, str]]:
    """Return sorted ``(start, end, ident_lower)`` spans for identifiers in a URL-stripped clause."""
    spans: list[tuple[int, int, str]] = []
    occupied_ranges: list[tuple[int, int]] = []
    for m in _BACKTICK_IDENT_RE.finditer(cleaned_clause):
        occupied_ranges.append((m.start(), m.end()))
        raw = m.group(1)
        ident = raw.rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=True) or (
            extra_known_ids and ident.lower() in extra_known_ids
        ):
            spans.append((m.start(), m.end(), ident.lower()))

    for m in _BARE_IDENT_RE.finditer(cleaned_clause):
        if _overlaps_any(m.start(), m.end(), occupied_ranges):
            continue
        raw = m.group(1)
        ident = raw.rstrip(".,;:!?")
        if _is_candidate_identifier(ident, known_orgs, backticked=False) or (
            extra_known_ids and ident.lower() in extra_known_ids
        ):
            trim = len(raw) - len(ident)
            span_end = m.end() - trim
            occupied_ranges.append((m.start(), span_end))
            spans.append((m.start(), span_end, ident.lower()))

    if extra_known_ids:
        clause_low = cleaned_clause.lower()
        for ident_low in extra_known_ids:
            if ident_low not in clause_low:
                continue
            for start, end in _find_identifier_boundary_spans(cleaned_clause, ident_low):
                if not _overlaps_any(start, end, occupied_ranges):
                    occupied_ranges.append((start, end))
                    spans.append((start, end, ident_low))

    spans.sort(key=lambda item: item[0])
    return spans


def _collect_coordinated_preceding(
    text: str,
    preceding: Sequence[tuple[int, int, str]],
) -> list[str]:
    """Return the nearest preceding identifier plus any immediately coordinated siblings."""
    if not preceding:
        return []
    selected: list[str] = [preceding[-1][2]]
    for idx in range(len(preceding) - 2, -1, -1):
        gap = text[preceding[idx][1] : preceding[idx + 1][0]]
        if _IDENT_COORD_RE.match(gap):
            selected.append(preceding[idx][2])
        else:
            break
    selected.reverse()
    return list(dict.fromkeys(selected))


def _collect_coordinated_following(
    text: str,
    following: Sequence[tuple[int, int, str]],
) -> list[str]:
    """Return the nearest following identifier plus any immediately coordinated siblings."""
    if not following:
        return []
    selected: list[str] = [following[0][2]]
    for idx in range(1, len(following)):
        gap = text[following[idx - 1][1] : following[idx][0]]
        if _IDENT_COORD_RE.match(gap):
            selected.append(following[idx][2])
        else:
            break
    return list(dict.fromkeys(selected))


def _split_release_subclauses(
    norm_cell: str,
    known_orgs: set[str],
    known_ids: Mapping[str, str],
) -> list[str]:
    """Split a sentence/cell into sub-clauses without breaking numeric commas or noun lists."""
    subclauses: list[str] = []
    for chunk in _SUBCLAUSE_COMMA_RE.split(norm_cell):
        piece = chunk.strip()
        if not piece:
            continue
        # Only split on Chinese enumeration comma `、` when it separates distinct predicate
        # clauses (left has a release/update verb and right introduces another identifier),
        # so noun lists like "`A`、`B` 于 12 月 15 日发布" stay in one sub-clause.
        while "、" in piece:
            split_idx = -1
            search_from = 0
            while True:
                idx = piece.find("、", search_from)
                if idx == -1:
                    break
                left = piece[:idx].strip()
                right = piece[idx + 1 :].strip()
                if (
                    left
                    and right
                    and _SUBCLAUSE_PREDICATE_RE.search(left)
                    and _find_identifier_mentions(right, known_orgs, extra_known_ids=known_ids)
                ):
                    split_idx = idx
                    break
                search_from = idx + 1
            if split_idx == -1:
                break
            subclauses.append(piece[:split_idx].strip())
            piece = piece[split_idx + 1 :].strip()
        if piece:
            subclauses.append(piece)
    return subclauses


def _attribute_release_claim(
    sub: str,
    ms: int,
    me: int,
    spans: Sequence[tuple[int, int, str]],
    prev_active_idents: Sequence[str],
) -> list[str]:
    """Resolve which identifier(s) a release-date or new-release claim at ``(ms, me)`` applies to."""
    if spans:
        preceding = [item for item in spans if item[1] <= ms]
        if preceding:
            return _collect_coordinated_preceding(sub, preceding)
        following = [item for item in spans if item[0] >= me]
        if following:
            gap = sub[me : following[0][0]]
            if not _CONTRAST_OR_UPDATE_RE.search(gap):
                return _collect_coordinated_following(sub, following)
        return []

    if prev_active_idents:
        prefix = sub[:ms].strip()
        if _CONTINUATION_PREFIX_RE.match(prefix):
            return list(prev_active_idents)
    return []


def _resolve_download_targets(
    cleaned: str,
    cleaned_low: str,
    ms: int,
    me: int,
    mentions: Sequence[tuple[int, int, str]],
    last_single_ident: str | None,
    older_than_30d: Mapping[str, Any],
) -> list[str]:
    """Resolve identifier(s) targeted by a download expression at ``(ms, me)``."""
    preceding = [item for item in mentions if item[1] <= ms]
    if preceding:
        return _collect_coordinated_preceding(cleaned, preceding)
    following = [item for item in mentions if item[0] >= me]
    if following and not _COMMA_SEP_RE.search(cleaned[me : following[0][0]]):
        return _collect_coordinated_following(cleaned, following)
    if (
        not mentions
        and "|" not in cleaned
        and last_single_ident in older_than_30d
        and _DOWNLOAD_ANAPHORA_RE.search(cleaned_low[:ms])
    ):
        return [last_single_ident]
    return []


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
                if len(_find_series_prefix_variants(ident, known_ids)) >= 2:
                    continue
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
            cleaned = _normalize_clause_for_mentions(clause, known_orgs, known_ids)
            cleaned_low = cleaned.lower()
            mentions = _find_identifier_mentions(cleaned, known_orgs, extra_known_ids=known_ids)
            unique_idents = list(dict.fromkeys(ident_low for _, _, ident_low in mentions))

            cum_ranges = [(m.start(), m.end()) for m in _CUMULATIVE_DOWNLOAD_RE.finditer(cleaned)]
            neg_cum_ranges = [(m.start(), m.end()) for m in _NEGATED_CUMULATIVE_RE.finditer(cleaned)]
            active_cum_ranges = [
                (cs, ce) for cs, ce in cum_ranges if not _overlaps_any(cs, ce, neg_cum_ranges)
            ]

            reported_cumulative: set[str] = set()
            for cs, ce in active_cum_ranges:
                targets = _resolve_download_targets(
                    cleaned,
                    cleaned_low,
                    cs,
                    ce,
                    mentions,
                    last_single_ident,
                    older_than_30d,
                )
                for target_ident in targets:
                    if target_ident in older_than_30d and target_ident not in reported_cumulative:
                        meta = older_than_30d[target_ident]
                        reported_cumulative.add(target_ident)
                        violations.append(
                            Violation(
                                "OLDER_30D_CUMULATIVE_DOWNLOAD",
                                (
                                    f"`{meta['id']}` 创建于 {meta['created_at'] or '30天前'}（已超 30 天），"
                                    "HuggingFace downloads 为近 30 天口径，"
                                    "禁止写成「累计下载/总下载」，请改为「近 30 天下载」"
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

                targets = _resolve_download_targets(
                    cleaned,
                    cleaned_low,
                    ms,
                    me,
                    mentions,
                    last_single_ident,
                    older_than_30d,
                )
                for target_ident in targets:
                    if target_ident in older_than_30d and target_ident not in reported_unqualified:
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
        cells = [cell.strip() for cell in clause.split("|") if cell.strip()]
        for cell in cells:
            norm_cell = _normalize_clause_for_mentions(cell, known_orgs, known_ids)
            subclauses = _split_release_subclauses(norm_cell, known_orgs, known_ids)
            if not subclauses:
                continue

            sub_entries: list[tuple[str, list[tuple[int, int, str]], list[str]]] = []
            prev_active_idents: list[str] = []
            idents_with_update_context: set[str] = set()

            for sub in subclauses:
                spans = _find_identifier_mentions(sub, known_orgs, extra_known_ids=known_ids)
                sub_entries.append((sub, spans, list(prev_active_idents)))

                for um in _UPDATE_CONTEXT_RE.finditer(sub):
                    if spans:
                        u_targets = _attribute_release_claim(
                            sub, um.start(), um.end(), spans, prev_active_idents
                        )
                        if not u_targets:
                            following = [item for item in spans if item[0] >= um.end()]
                            if following:
                                u_targets = _collect_coordinated_following(sub, following)
                        idents_with_update_context.update(u_targets)
                    elif prev_active_idents:
                        idents_with_update_context.update(prev_active_idents)

                if spans:
                    prev_active_idents = _collect_coordinated_preceding(sub, spans)

            reported_in_cell: set[str] = set()
            for sub, spans, carry_idents in sub_entries:
                # 5a-1. Explicit ISO false release date inside current window
                for m in _CLAIMED_RELEASE_DATE_RE.finditer(sub):
                    claimed = m.group(1) or m.group(2)
                    claimed_d = _parse_date(claimed)
                    if claimed_d is None:
                        continue
                    targets = _attribute_release_claim(
                        sub, m.start(), m.end(), spans, carry_idents
                    )
                    for ident_low in targets:
                        if ident_low not in historical_updated or ident_low in reported_in_cell:
                            continue
                        meta = historical_updated[ident_low]
                        created_str = meta.get("created_at") or ""
                        created_d = _parse_date(created_str)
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
                                        f"正文将其写成于 {claimed} 发布，请改为说明原发布日期与本期更新内容"
                                    ),
                                    excerpt=cell[:140],
                                )
                            )
                            reported_in_cell.add(ident_low)

                # 5a-2. Explicit Chinese month/day (with optional year) false release date
                for m in _CLAIMED_MONTH_DAY_RELEASE_RE.finditer(sub):
                    year_raw = m.group(1) or m.group(4)
                    month = int(m.group(2) or m.group(5))
                    day = int(m.group(3) or m.group(6))
                    if year_raw:
                        claimed_year = int(year_raw)
                    elif (
                        window_start is not None
                        and window_end is not None
                        and window_start.year < window_end.year
                        and month == 12
                    ):
                        claimed_year = window_start.year
                    else:
                        claimed_year = ref_year
                    try:
                        claimed_d = date(claimed_year, month, day)
                    except ValueError:
                        continue
                    targets = _attribute_release_claim(
                        sub, m.start(), m.end(), spans, carry_idents
                    )
                    for ident_low in targets:
                        if ident_low not in historical_updated or ident_low in reported_in_cell:
                            continue
                        meta = historical_updated[ident_low]
                        created_str = meta.get("created_at") or ""
                        created_d = _parse_date(created_str)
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
                                    excerpt=cell[:140],
                                )
                            )
                            reported_in_cell.add(ident_low)

                # 5b. Generic "本周发布 / 新发布 / 首次发布" without update/original-date qualifier
                for m in _FALSE_NEW_RELEASE_RE.finditer(sub):
                    targets = _attribute_release_claim(
                        sub, m.start(), m.end(), spans, carry_idents
                    )
                    for ident_low in targets:
                        if ident_low not in historical_updated or ident_low in reported_in_cell:
                            continue
                        if ident_low in idents_with_update_context:
                            continue
                        meta = historical_updated[ident_low]
                        created_str = meta.get("created_at") or ""
                        violations.append(
                            Violation(
                                "UPDATED_AS_NEW_RELEASE",
                                (
                                    f"`{meta['id']}` 为历史条目更新（原创建于 {created_str or '窗口前'}，"
                                    f"更新于 {meta.get('last_modified') or '本期'}），不得写成「本周发布/新发布」"
                                ),
                                excerpt=cell[:140],
                            )
                        )
                        reported_in_cell.add(ident_low)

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

    # 7. External demand-side sanitization, rigorous scope wording, and L0-L3 stage validation
    violations.extend(_check_demand_side_sanitization_and_wording(text))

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


_ISSUE_WEEK_RE = re.compile(r"^W(\d+)$", re.IGNORECASE)


def find_series_abbreviation_warnings(
    insights_text: str,
    report: Mapping[str, Any],
) -> list[Violation]:
    """Return non-blocking warnings for cited series prefixes matched against >=2 variants."""
    text = str(insights_text or "")
    if not text.strip() or not isinstance(report, Mapping):
        return []
    index = _build_scan_index(dict(report))
    known_ids: dict[str, str] = index["known_ids"]
    known_orgs: set[str] = index["known_orgs"]
    if not known_ids:
        return []

    warnings: list[Violation] = []
    for ident in _extract_cited_identifiers(text, known_orgs):
        if ident.lower() in known_ids:
            continue
        variants = _find_series_prefix_variants(ident, known_ids)
        if len(variants) < 2:
            continue
        shown = "、".join(f"`{v}`" for v in variants[:3])
        suffix = f" 等 {len(variants)} 个完整条目" if len(variants) > 3 else f" 共 {len(variants)} 个完整条目"
        warnings.append(
            Violation(
                "SERIES_ABBREVIATION_IDENTIFIER",
                (
                    f"正文引用了系列简称 `{ident}`（匹配当期 {shown}{suffix}），"
                    "已作为系列合称放行；建议在正文或首次提及时优先写出完整标识"
                ),
                excerpt=ident,
            )
        )
    return warnings


def _extract_all_identifiers_from_text(text: str, known_orgs: set[str]) -> list[str]:
    """Extract deduplicated ``org/name`` and ``arXiv:YYMM.NNNNN`` identifiers from text."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = str(raw or "").strip().strip("`").rstrip(".,;:!?）)]】")
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            found.append(cleaned)

    for ident in _extract_cited_identifiers(text, known_orgs):
        _add(ident)

    for m in _URL_IDENT_RE.finditer(text):
        ident = m.group(1).rstrip(".,;:!?）)]】")
        parts = ident.split("/", 1)
        if (
            len(parts) == 2
            and parts[0].lower() not in _URL_NON_ORG_SEGMENTS
            and parts[1].lower() not in _URL_NON_REPO_SEGMENTS
        ):
            if _is_candidate_identifier(ident, known_orgs, backticked=True):
                _add(ident)

    for m in _ARXIV_ID_RE.finditer(text):
        _add(f"arXiv:{m.group(1)}")

    return found


def _collect_known_orgs(report: Mapping[str, Any] | None, extra_known_orgs: Iterable[str] = ()) -> set[str]:
    orgs = set(_SEED_KNOWN_ORGS)
    for org in extra_known_orgs:
        if org:
            orgs.add(str(org).strip().lower())
    if isinstance(report, Mapping) and report:
        try:
            index = _build_scan_index(dict(report))
            orgs.update(index.get("known_orgs") or ())
        except Exception:
            pass
    return orgs


def load_recent_issues(
    website_dir: Path,
    *,
    limit: int = 3,
    before_date: str = "",
    report: Mapping[str, Any] | None = None,
    extra_known_orgs: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Load the most recent published issues and their context files from ``website_dir``.

    When ``before_date`` (``YYYY-MM-DD``) is provided, only issues with
    ``date_end < before_date`` are included so a rerun or backfill does not
    compare against itself or later issues.
    """
    if limit <= 0:
        return []
    website_dir = Path(website_dir)
    issues_path = website_dir / "insights" / ".issues.json"
    if not issues_path.is_file():
        return []
    try:
        raw_issues = json.loads(issues_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw_issues, list):
        return []

    cutoff = _parse_date(before_date) if before_date else None
    sortable: list[tuple[date, int, int, Mapping[str, Any]]] = []
    for item in raw_issues:
        if not isinstance(item, Mapping):
            continue
        end_d = _parse_date(item.get("date_end"))
        if end_d is None:
            continue
        if cutoff is not None and end_d >= cutoff:
            continue
        week_str = str(item.get("week") or "").strip()
        m_w = _ISSUE_WEEK_RE.match(week_str)
        week_num = int(m_w.group(1)) if m_w else -1
        try:
            year_num = int(str(item.get("year") or end_d.year))
        except ValueError:
            year_num = end_d.year
        sortable.append((end_d, year_num, week_num, item))

    sortable.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    known_orgs = _collect_known_orgs(report, extra_known_orgs)
    contexts_dir = website_dir / "insights" / ".contexts"

    results: list[dict[str, Any]] = []
    for end_d, year_num, _, item in sortable[:limit]:
        week = str(item.get("week") or "").strip()
        year = str(item.get("year") or year_num).strip()
        ctx: Mapping[str, Any] = {}
        if year and week:
            ctx_path = contexts_dir / f"{year}-{week}.json"
            if ctx_path.is_file():
                try:
                    loaded = json.loads(ctx_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, Mapping):
                        ctx = loaded
                except (OSError, json.JSONDecodeError):
                    ctx = {}

        title = str(ctx.get("title") or item.get("title") or "").strip()
        date_start = str(ctx.get("date_start") or item.get("date_start") or "").strip()
        date_end = str(ctx.get("date_end") or item.get("date_end") or end_d.isoformat()).strip()
        tldr = str(ctx.get("tldr") or item.get("tldr") or "").strip()

        findings_out: list[dict[str, str]] = []
        text_chunks: list[str] = [title, tldr]
        raw_findings = ctx.get("findings")
        if isinstance(raw_findings, list) and raw_findings:
            for f in raw_findings:
                if not isinstance(f, Mapping):
                    continue
                f_title = str(f.get("title") or "").strip()
                f_prio = str(f.get("priority") or "").strip()
                if f_title:
                    findings_out.append({"priority": f_prio, "title": f_title})
                for key in ("title", "detail", "business_implication", "impact", "significance", "summary"):
                    val = f.get(key)
                    if isinstance(val, str) and val.strip():
                        text_chunks.append(val)
        else:
            for fp in item.get("findings_p0") or []:
                fp_str = str(fp or "").strip()
                if fp_str:
                    findings_out.append({"priority": "P0", "title": fp_str})
                    text_chunks.append(fp_str)

        for demand in ctx.get("demands") or []:
            if isinstance(demand, Mapping):
                for key in ("type", "signals"):
                    val = demand.get(key)
                    if isinstance(val, str) and val.strip():
                        text_chunks.append(val)
        for mover in ctx.get("movers") or []:
            if isinstance(mover, Mapping):
                for key in ("id", "name", "dataset"):
                    val = mover.get(key)
                    if isinstance(val, str) and val.strip():
                        text_chunks.append(f"`{val.strip()}`" if "/" in val else val)
        for recipe in ctx.get("recipes") or []:
            if isinstance(recipe, Mapping):
                for key in ("id", "name", "dataset_id", "title"):
                    val = recipe.get(key)
                    if isinstance(val, str) and val.strip():
                        text_chunks.append(f"`{val.strip()}`" if "/" in val else val)

        identifiers = _extract_all_identifiers_from_text("\n".join(text_chunks), known_orgs)
        results.append(
            {
                "year": year,
                "week": week,
                "date_start": date_start,
                "date_end": date_end,
                "title": title,
                "tldr": tldr,
                "findings": findings_out,
                "identifiers": identifiers,
            }
        )
    return results


def format_recent_issues_prompt(
    recent_issues: Sequence[Mapping[str, Any]],
    *,
    max_identifiers: int = 40,
    max_tldr_chars: int = 260,
) -> str:
    """Format recent published issues as a compact Markdown section for the writing prompt."""
    if not recent_issues:
        return ""
    lines = [
        f"## 近 {len(recent_issues)} 期已报道内容（避免重复参考，非本期新发现素材）",
        "",
        "以下为最近已发布周刊的标题、要点与主要标识。重复条目只有在有新版本或新数据时才进重点，"
        "并注明延续自哪一期（例如「延续自 W41」）；若无实质性新进展，不要重复作为标题或主要发现。"
        "不要仅凭本节内容引用未出现在本期扫描数据中的标识。",
    ]
    for issue in recent_issues:
        year = str(issue.get("year") or "").strip()
        week = str(issue.get("week") or "").strip()
        label = f"{year}-{week}" if year and week else (week or year or "往期")
        ds = str(issue.get("date_start") or "").strip()
        de = str(issue.get("date_end") or "").strip()
        span = f"（{ds} 至 {de}）" if ds and de else (f"（截至 {de}）" if de else "")
        title = str(issue.get("title") or "").strip()
        lines.append("")
        lines.append(f"### {label}{span}：{title}" if title else f"### {label}{span}")
        tldr = str(issue.get("tldr") or "").strip()
        if tldr:
            if len(tldr) > max_tldr_chars:
                tldr = tldr[: max_tldr_chars - 1].rstrip() + "…"
            lines.append(f"- 摘要：{tldr}")
        findings = issue.get("findings") or []
        if findings:
            lines.append("- 关键要点：")
            for f in findings:
                if isinstance(f, Mapping):
                    prio = f"[{f['priority']}] " if f.get("priority") else ""
                    ft = str(f.get("title") or "").strip()
                    if ft:
                        lines.append(f"  - {prio}{ft}")
        idents = [str(i).strip() for i in (issue.get("identifiers") or []) if str(i).strip()]
        if idents:
            shown = idents[:max_identifiers]
            suffix = f" 等共 {len(idents)} 个" if len(idents) > max_identifiers else ""
            lines.append(f"- 已报道标识：{', '.join(f'`{i}`' for i in shown)}{suffix}")
    return "\n".join(lines) + "\n"


def find_duplicate_identifier_warnings(
    insights_text: str,
    recent_issues: Sequence[Mapping[str, Any]],
    *,
    report: Mapping[str, Any] | None = None,
) -> list[Violation]:
    """Return non-blocking warnings for identifiers already covered in recent issues."""
    text = str(insights_text or "")
    if not text.strip() or not recent_issues:
        return []

    seen_by_issue: dict[str, list[str]] = {}
    for issue in recent_issues:
        if not isinstance(issue, Mapping):
            continue
        week = str(issue.get("week") or "").strip() or "往期"
        for ident in issue.get("identifiers") or []:
            key = str(ident or "").strip().lower()
            if not key:
                continue
            weeks = seen_by_issue.setdefault(key, [])
            if week not in weeks:
                weeks.append(week)
    if not seen_by_issue:
        return []

    known_orgs = _collect_known_orgs(report)
    cited = _extract_all_identifiers_from_text(text, known_orgs)
    warnings: list[Violation] = []
    for ident in cited:
        weeks = seen_by_issue.get(ident.lower())
        if not weeks:
            continue
        week_label = "、".join(weeks)
        warnings.append(
            Violation(
                "DUPLICATE_RECENT_IDENTIFIER",
                (
                    f"标识 `{ident}` 已在近期周刊（{week_label}）报道过，"
                    "请确认本期有新版本或新数据，并在正文注明延续自哪一期"
                ),
                excerpt=ident,
            )
        )
    return warnings
