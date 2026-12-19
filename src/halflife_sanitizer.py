"""External sanitization guardrails for Half-Life Observatory & demand-side outputs.

Any external-facing output (benchmark saturation snapshots, anonymized ATS / expert
marketplace summaries, half-life observatory JSON/HTML/SVG, and new demand-side prompt
sections) must NEVER expose specific company or peer-platform names.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

# Canonical list of forbidden company / peer-platform names for external demand-side
# and half-life observatory outputs. Uses case-insensitive ASCII word boundaries so
# compound forms like "ScaleAI", "Surge AI", "OpenAI", "xAI" are caught reliably
# without accidental partial matches inside unrelated words.
FORBIDDEN_COMPANY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Mercor", re.compile(r"(?<![A-Za-z0-9])mercor(?![A-Za-z0-9])", re.IGNORECASE)),
    ("OpenAI", re.compile(r"(?<![A-Za-z0-9])open[\s_-]?ai(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Anthropic", re.compile(r"(?<![A-Za-z0-9])anthropics?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("DeepMind", re.compile(r"(?<![A-Za-z0-9])(?:google[\s_-]?)?deep[\s_-]?mind(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Mistral", re.compile(r"(?<![A-Za-z0-9])mistral(?:\s*ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("xAI", re.compile(r"(?<![A-Za-z0-9])xai(?![A-Za-z0-9])", re.IGNORECASE)),
    ("SpaceX", re.compile(r"(?<![A-Za-z0-9])space[\s_-]?x(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Outlier", re.compile(r"(?<![A-Za-z0-9])outlier(?:\.ai|\s*ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Scale", re.compile(r"(?<![A-Za-z0-9])scale(?:\s*ai|ai|api)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Surge AI", re.compile(r"(?<![A-Za-z0-9])surge(?:[\s_-]?ai|hq)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Turing", re.compile(r"(?<![A-Za-z0-9])turing(?:\.com|\s*ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Alignerr", re.compile(r"(?<![A-Za-z0-9])alignerr(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Cohere", re.compile(r"(?<![A-Za-z0-9])cohere(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Snorkel", re.compile(r"(?<![A-Za-z0-9])snorkel(?:\s*ai|ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Labelbox", re.compile(r"(?<![A-Za-z0-9])labelbox(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Prolific", re.compile(r"(?<![A-Za-z0-9])prolific(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Handshake", re.compile(r"(?<![A-Za-z0-9])handshake(?:\s*ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Figure AI", re.compile(r"(?<![A-Za-z0-9])figure[\s_-]?ai(?![A-Za-z0-9])", re.IGNORECASE)),
    (
        "Physical Intelligence",
        re.compile(r"(?<![A-Za-z0-9])physical[\s_-]?intelligence(?![A-Za-z0-9])", re.IGNORECASE),
    ),
    (
        "Thinking Machines",
        re.compile(r"(?<![A-Za-z0-9])thinking[\s_-]?machines(?![A-Za-z0-9])", re.IGNORECASE),
    ),
    ("Prime Intellect", re.compile(r"(?<![A-Za-z0-9])prime[\s_-]?intellect(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Together AI", re.compile(r"(?<![A-Za-z0-9])together[\s_-]?ai(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Perplexity", re.compile(r"(?<![A-Za-z0-9])perplexity(?![A-Za-z0-9])", re.IGNORECASE)),
    ("DatologyAI", re.compile(r"(?<![A-Za-z0-9])datology[\s_-]?ai(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Allen AI", re.compile(r"(?<![A-Za-z0-9])allen[\s_-]?ai(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Toloka", re.compile(r"(?<![A-Za-z0-9])toloka(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Appen", re.compile(r"(?<![A-Za-z0-9])appen(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Micro1", re.compile(r"(?<![A-Za-z0-9])micro1(?![A-Za-z0-9])", re.IGNORECASE)),
    ("Datacurve", re.compile(r"(?<![A-Za-z0-9])datacurve(?:\.ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    (
        "Invisible Technologies",
        re.compile(r"(?<![A-Za-z0-9])invisible[\s_-]?tech(?:nologies)?(?![A-Za-z0-9])", re.IGNORECASE),
    ),
)

# Extra technical ATS / marketplace domains that must never leak into external outputs
FORBIDDEN_TECHNICAL_HOST_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("work.mercor.com", re.compile(r"mercor\.com", re.IGNORECASE)),
    ("boards-api.greenhouse.io", re.compile(r"boards(?:-api)?\.greenhouse\.io", re.IGNORECASE)),
    ("api.ashbyhq.com", re.compile(r"(?:api|jobs)\.ashbyhq\.com", re.IGNORECASE)),
    ("outlier.ai", re.compile(r"outlier\.ai", re.IGNORECASE)),
    ("surgehq.ai", re.compile(r"surgehq\.ai", re.IGNORECASE)),
    ("alignerr.com", re.compile(r"alignerr\.com", re.IGNORECASE)),
    ("datacurve.ai", re.compile(r"datacurve\.ai", re.IGNORECASE)),
)

# Forbidden non-commercial benchmark aggregators / licenses (CC BY-NC) that must NEVER
# enter commercial outputs or snapshot payloads.
FORBIDDEN_NONCOMMERCIAL_SOURCE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BenchLM", re.compile(r"(?<![A-Za-z0-9])benchlm(?:\.ai)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("BenchGap", re.compile(r"(?<![A-Za-z0-9])benchgap(?:\.net)?(?![A-Za-z0-9])", re.IGNORECASE)),
    ("CC BY-NC", re.compile(r"(?<![A-Za-z0-9])cc[\s_-]?by[\s_-]?nc(?![A-Za-z0-9])", re.IGNORECASE)),
)


def find_forbidden_noncommercial_mentions(text: str) -> list[dict[str, str]]:
    """Return any forbidden non-commercial source/license mentions found in ``text``."""
    raw = str(text or "")
    if not raw:
        return []
    hits: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for label, pattern in FORBIDDEN_NONCOMMERCIAL_SOURCE_RULES:
        for m in pattern.finditer(raw):
            matched = m.group(0)
            key = (label, matched.lower())
            if key in seen:
                continue
            seen.add(key)
            start = max(0, m.start() - 24)
            end = min(len(raw), m.end() + 24)
            hits.append(
                {
                    "entity": label,
                    "match": matched,
                    "excerpt": raw[start:end].replace("\n", " ").strip(),
                }
            )
    return hits


def find_forbidden_company_mentions(
    text: str,
    *,
    include_hosts: bool = True,
    include_noncommercial: bool = True,
) -> list[dict[str, str]]:
    """Return list of forbidden company/platform/non-commercial mentions found in ``text``."""
    raw = str(text or "")
    if not raw:
        return []
    hits: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    rules: list[tuple[str, re.Pattern[str]]] = list(FORBIDDEN_COMPANY_RULES)
    if include_hosts:
        rules.extend(FORBIDDEN_TECHNICAL_HOST_RULES)
    if include_noncommercial:
        rules.extend(FORBIDDEN_NONCOMMERCIAL_SOURCE_RULES)
    for label, pattern in rules:
        for m in pattern.finditer(raw):
            matched = m.group(0)
            key = (label, matched.lower())
            if key in seen:
                continue
            seen.add(key)
            start = max(0, m.start() - 24)
            end = min(len(raw), m.end() + 24)
            hits.append(
                {
                    "entity": label,
                    "match": matched,
                    "excerpt": raw[start:end].replace("\n", " ").strip(),
                }
            )
    return hits


def audit_payload_sanitization(
    payload: Any,
    *,
    path: str = "$",
    include_hosts: bool = True,
) -> list[dict[str, str]]:
    """Recursively audit a JSON-serializable object for forbidden company/platform mentions."""
    findings: list[dict[str, str]] = []
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            key_hits = find_forbidden_company_mentions(str(k), include_hosts=include_hosts)
            for h in key_hits:
                findings.append({"path": f"{path}.<key:{k}>", **h})
            findings.extend(
                audit_payload_sanitization(v, path=f"{path}.{k}", include_hosts=include_hosts)
            )
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            findings.extend(
                audit_payload_sanitization(item, path=f"{path}[{idx}]", include_hosts=include_hosts)
            )
    elif isinstance(payload, str):
        for h in find_forbidden_company_mentions(payload, include_hosts=include_hosts):
            findings.append({"path": path, **h})
    return findings


def assert_payload_sanitized(payload: Any, *, context: str = "external output") -> None:
    """Raise ``ValueError`` if ``payload`` contains any forbidden company/platform name."""
    findings = audit_payload_sanitization(payload)
    if findings:
        details = "; ".join(
            f"{f['path']} matched {f['entity']} ({f['match']!r})" for f in findings[:8]
        )
        raise ValueError(
            f"Sanitization check failed for {context}: found {len(findings)} forbidden mention(s): {details}"
        )
