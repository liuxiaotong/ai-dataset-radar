#!/usr/bin/env python3
"""
前沿洞察分析脚本 — 通过配置的主/备用 LLM 通道生成竞争情报分析
替代 `claude -p` 调用，避免与 Claude Code CLI 的 OAuth session 冲突。

用法:
    python3 analyze_insights.py --date 2026-03-04
    python3 analyze_insights.py --date 2026-03-04 --feedback-file data/reports/2026-03-04/verify_feedback.txt

模型配置优先走 SSOT（organization.yaml），再按序尝试 Codex / 显式 Anthropic 兼容路由 /
Anthropic 直连；任一通道失败时自动切换至已配置的下一个备用通道，绝不打印密钥。
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 加载 .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

# SSOT 模型配置（knowlyr-crew）
try:
    from crew.organization import resolve_model_config, get_default_model
    HAS_CREW = True
except ImportError:
    HAS_CREW = False


DEFAULT_SENTINEL_BASE_URL = "https://sentinel.knowlyr.com"
DEFAULT_SENTINEL_OPENAI_BASE_URL = f"{DEFAULT_SENTINEL_BASE_URL}/v1"
# Used only when INSIGHTS_OPENAI_MODEL / OPENAI_MODEL are unset.
# The Codex ChatGPT account rejects both gpt-5.5 and gpt-5.4.
DEFAULT_CODEX_MODEL = "gpt-6.1-sol"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-20250514"


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _is_sentinel_key(api_key: str) -> bool:
    return str(api_key or "").startswith("kly-proxy-")


def _normalize_openai_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                text = item.get("text")
                if text:
                    parts.append(text)
        return "".join(parts)
    return str(content or "")


def _append_stream_text(parts: list, content) -> None:
    if content is None or content == "":
        return
    if isinstance(content, str):
        parts.append(content)
    else:
        parts.append(_normalize_openai_content(content))


def _consume_chat_sse(lines) -> str:
    """Assemble assistant text from an OpenAI-compatible SSE stream."""
    parts: list[str] = []
    saw_choice = False
    for line in lines:
        text = (line or "").strip()
        if not text or text.startswith(":"):
            continue
        if not text.startswith("data:"):
            continue
        data = text[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        error = event.get("error")
        if error:
            detail = json.dumps(error, ensure_ascii=False)[:500]
            print(f"  ⚠ stream error: {detail}", file=sys.stderr)
            raise RuntimeError(f"OpenAI-compatible stream error: {detail}")
        choices = event.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            continue
        saw_choice = True
        choice = choices[0]
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        if delta.get("content") not in (None, ""):
            _append_stream_text(parts, delta.get("content"))
        elif message.get("content") not in (None, ""):
            _append_stream_text(parts, message.get("content"))
    if not parts:
        if not saw_choice:
            raise RuntimeError("OpenAI-compatible stream returned no choices")
        raise RuntimeError("OpenAI-compatible stream returned no content")
    return "".join(parts)


def _openai_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_message: str,
    max_tokens: int,
) -> str:
    import httpx

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_completion_tokens": max_tokens,
        # Sentinel's non-stream path times out at 60s. Streaming stays under that cap.
        "stream": True,
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.stream("POST", url, headers=headers, json=payload, timeout=300.0) as response:
        if response.status_code >= 400:
            # Body only. Do not log request headers or the bearer token.
            raw = response.read()
            body = raw.decode("utf-8", errors="replace")
            print(f"  ⚠ HTTP {response.status_code} body: {body[:500]}", file=sys.stderr)
            response.raise_for_status()
        return _consume_chat_sse(response.iter_lines())


def _anthropic_completion(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_message: str,
    max_tokens: int,
) -> str:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("缺少 anthropic 包: pip install anthropic") from exc

    client = anthropic.Anthropic(
        base_url=base_url,
        api_key=api_key,
        timeout=300.0,
    )
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text


def _sanitize_error_message(exc: BaseException, secrets: list[str]) -> str:
    """Ensure API keys never leak into error logs."""
    msg = str(exc)
    for secret in secrets:
        if secret and len(secret) >= 6 and secret in msg:
            msg = msg.replace(secret, "***")
    return msg


def detect_api_configs(tier: str = "strong") -> list[dict]:
    """返回按优先级排序的全部已配置 API 通道（去重，用于失败自动回退）。"""
    configs: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(entry: dict) -> None:
        provider = entry.get("provider") or "anthropic"
        base_url = str(entry.get("base_url") or "").rstrip("/")
        api_key = str(entry.get("api_key") or "")
        if not api_key:
            return
        dedup_key = (provider, base_url, api_key)
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        entry["provider"] = provider
        entry["base_url"] = base_url
        configs.append(entry)

    # 1. 优先走 SSOT
    if HAS_CREW:
        try:
            cfg = resolve_model_config(tier)
            if cfg and cfg.model and cfg.api_key:
                _add(
                    {
                        "provider": "anthropic",
                        "base_url": cfg.base_url or "https://api.anthropic.com",
                        "api_key": cfg.api_key,
                        "model": cfg.model,
                        "source": f"SSOT ({tier})",
                    }
                )
        except Exception as e:
            print(f"  ⚠ SSOT 配置读取失败（{e}），回退到备用方案", file=sys.stderr)

    # 2. Sentinel Codex / OpenAI-compatible
    codex_api_key = _first_env(
        "INSIGHTS_OPENAI_API_KEY",
        "SENTINEL_CODEX_API_KEY",
    )
    openai_base_url = _first_env(
        "INSIGHTS_OPENAI_BASE_URL",
        "OPENAI_BASE_URL",
        "LLM_BASE_URL",
    ).rstrip("/")
    openai_model = _first_env(
        "INSIGHTS_OPENAI_MODEL",
        "OPENAI_MODEL",
        "LLM_MODEL",
        "INSIGHTS_MODEL",
    )
    if codex_api_key:
        base_url = openai_base_url or DEFAULT_SENTINEL_OPENAI_BASE_URL
        _add(
            {
                "provider": "openai_compatible",
                "base_url": base_url,
                "api_key": codex_api_key,
                "model": openai_model or DEFAULT_CODEX_MODEL,
                "source": f"Codex route ({base_url})",
            }
        )

    # 3. 显式 Anthropic 兼容路由（或 Sentinel Anthropic tunnel）
    anthropic_base_url = _first_env(
        "INSIGHTS_BASE_URL",
        "SENTINEL_ANTHROPIC_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "SENTINEL_BASE_URL",
    ).rstrip("/")
    anthropic_model = _first_env("INSIGHTS_ANTHROPIC_MODEL", "INSIGHTS_MODEL") or None

    configured_anthropic_key = _first_env(
        "INSIGHTS_API_KEY",
        "SENTINEL_ANTHROPIC_KEY",
        "ANTHROPIC_API_KEY",
        "LLM_API_KEY",
    )
    if anthropic_base_url and configured_anthropic_key:
        _add(
            {
                "provider": "anthropic",
                "base_url": anthropic_base_url,
                "api_key": configured_anthropic_key,
                "model": anthropic_model,
                "source": f"Configured route ({anthropic_base_url})",
            }
        )

    sentinel_anthropic_key = _first_env("SENTINEL_ANTHROPIC_KEY", "INSIGHTS_API_KEY")
    if sentinel_anthropic_key and _is_sentinel_key(sentinel_anthropic_key):
        _add(
            {
                "provider": "anthropic",
                "base_url": DEFAULT_SENTINEL_BASE_URL,
                "api_key": sentinel_anthropic_key,
                "model": anthropic_model,
                "source": f"Sentinel tunnel ({DEFAULT_SENTINEL_BASE_URL})",
            }
        )

    # 4. Direct Anthropic API (独立备用通道：例如 Codex 挂了自动切到 ANTHROPIC_API_KEY)
    direct_key = _first_env("ANTHROPIC_API_KEY", "INSIGHTS_API_KEY", "LLM_API_KEY")
    if direct_key:
        if _is_sentinel_key(direct_key):
            _add(
                {
                    "provider": "anthropic",
                    "base_url": DEFAULT_SENTINEL_BASE_URL,
                    "api_key": direct_key,
                    "model": anthropic_model,
                    "source": f"Sentinel tunnel ({DEFAULT_SENTINEL_BASE_URL})",
                }
            )
        else:
            _add(
                {
                    "provider": "anthropic",
                    "base_url": "https://api.anthropic.com",
                    "api_key": direct_key,
                    "model": anthropic_model,
                    "source": "Anthropic API (direct)",
                }
            )

    return configs


def detect_api_config(tier: str = "strong"):
    """检测首选 API 配置（兼容既有调用方）。"""
    configs = detect_api_configs(tier=tier)
    return configs[0] if configs else None


_OVERLOAD_STATUSES = {429, 502, 503, 504}
_NON_RETRYABLE_STATUSES = {400, 401, 403, 404}


def _insight_retry_wait(exc: BaseException, attempt: int, max_attempts: int) -> float | None:
    """Seconds to wait before another insight call, or None when retries are exhausted."""
    if attempt >= max_attempts - 1:
        return None
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in _NON_RETRYABLE_STATUSES:
        return None
    text = str(exc).lower()
    overloaded = status in _OVERLOAD_STATUSES or any(
        token in text for token in ("overloaded", "bad gateway", "502", "503", "504", "429")
    )
    if overloaded:
        return float(20 * (attempt + 1))
    if attempt == 0:
        return 0.0
    return None


def _resolve_model_for_route(
    route: dict,
    requested_model: str,
    default_model: str,
) -> str:
    """Pick the appropriate model for each provider route without leaking cross-provider names."""
    if requested_model != default_model:
        # User passed explicit --model; keep it if compatible with provider
        provider = route.get("provider")
        if provider == "anthropic" and not requested_model.startswith("gpt-"):
            return requested_model
        if provider == "openai_compatible" and not requested_model.startswith("claude-"):
            return requested_model
    if route.get("model"):
        return route["model"]
    if route.get("provider") == "openai_compatible":
        return DEFAULT_CODEX_MODEL
    return default_model or DEFAULT_ANTHROPIC_MODEL


def invoke_with_fallback(
    configs: list[dict],
    *,
    system_prompt: str,
    user_message: str,
    requested_model: str,
    default_model: str,
    max_tokens: int,
    max_attempts: int = 4,
) -> tuple[str, dict, str]:
    """Try configured routes in order; automatically fall back on route failure."""
    if not configs:
        raise RuntimeError("无可用 API：未配置可用的 Anthropic/Sentinel 路由或 key")

    secrets = [str(c.get("api_key") or "") for c in configs]
    last_exc: BaseException | None = None

    for idx, config in enumerate(configs):
        route_model = _resolve_model_for_route(config, requested_model, default_model)
        if idx == 0:
            print(f"  → API: {config['source']}")
        else:
            print(
                f"  ↪ 自动切换至备用通道 ({idx + 1}/{len(configs)}): {config['source']}",
                file=sys.stderr,
                flush=True,
            )
        print(f"  → Model: {route_model}")
        print(f"  → Input: {len(user_message):,} chars")
        print(f"  → 正在分析（{route_model}，预计 1-3 分钟）...", flush=True)

        route_attempts = max_attempts
        for attempt in range(route_attempts):
            try:
                if config.get("provider") == "openai_compatible":
                    result = _openai_chat_completion(
                        base_url=config["base_url"],
                        api_key=config["api_key"],
                        model=route_model,
                        system_prompt=system_prompt,
                        user_message=user_message,
                        max_tokens=max_tokens,
                    )
                else:
                    result = _anthropic_completion(
                        base_url=config["base_url"],
                        api_key=config["api_key"],
                        model=route_model,
                        system_prompt=system_prompt,
                        user_message=user_message,
                        max_tokens=max_tokens,
                    )
                if not str(result or "").strip():
                    raise RuntimeError(f"Empty response from {config['source']}")
                return result, config, route_model
            except Exception as e:
                last_exc = e
                safe_err = _sanitize_error_message(e, secrets)
                wait = _insight_retry_wait(e, attempt, route_attempts)
                if wait is None:
                    print(
                        f"  ⚠ 通道失败（{config['source']} / {route_model}）：{safe_err}",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                if wait:
                    print(
                        f"  ⚠ 接口过载或网关错误，{wait:.0f}s 后重试 ({attempt + 1}/{route_attempts - 1})...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait)
                else:
                    print(f"  ⚠ 第一次调用失败（{safe_err}），重试中...", flush=True)
                continue

    assert last_exc is not None
    raise last_exc


def main():
    parser = argparse.ArgumentParser(description="前沿洞察分析")
    parser.add_argument("--date", required=True, help="报告日期 YYYY-MM-DD")
    parser.add_argument("--radar-dir", default=str(Path(__file__).parent),
                        help="ai-dataset-radar 目录")
    default_model = get_default_model("strong") if HAS_CREW else DEFAULT_ANTHROPIC_MODEL
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--feedback-file",
        default=None,
        help="确定性核对失败后的报错反馈文件；提供时将附上上一版草稿与错误列表重试修正",
    )
    args = parser.parse_args()

    radar_dir = Path(args.radar_dir)
    reports_dir = radar_dir / "data" / "reports" / args.date

    # ── 1. 检查文件 ──
    prompt_file = reports_dir / f"intel_report_{args.date}_insights_prompt.md"
    changes_file = reports_dir / f"intel_report_{args.date}_changes.md"
    recipe_file = reports_dir / "recipe" / "aggregate_summary.json"
    output_file = reports_dir / f"intel_report_{args.date}_insights.md"
    pipeline_md = radar_dir / "pipeline-CLAUDE.md"

    if not prompt_file.exists():
        print(f"✗ 缺少扫描数据: {prompt_file}", file=sys.stderr)
        sys.exit(1)

    # ── 2. 构建 system prompt ──
    system_prompt = "你是 AI 训练数据行业的资深竞争情报分析师。"
    if pipeline_md.exists():
        system_prompt = pipeline_md.read_text(encoding="utf-8")

    # ── 3. 构建 user message ──
    user_parts = []
    report_json = reports_dir / f"intel_report_{args.date}.json"
    if report_json.exists():
        try:
            period = json.loads(report_json.read_text(encoding="utf-8")).get("period") or {}
        except (OSError, json.JSONDecodeError):
            period = {}
        if period.get("start") and period.get("end"):
            if period.get("backfill"):
                user_parts.append(
                    f"## 扫描窗口\n\n{period['start']} 至 {period['end']}（左闭右开）。"
                    "这是按历史窗口补扫的数据，不是运行当天的实时周刊。"
                    "标题与 P0 头条须以窗口内发生的新发布或新进展为准。\n\n"
                )
            else:
                user_parts.append(
                    f"## 扫描窗口\n\n{str(period['start'])[:10]} 至 {str(period['end'])[:10]}。"
                    "标题与 P0 头条须以本期窗口内发生的新发布或新进展为准，"
                    "不要把创建日期早于窗口的历史条目首发日期写成头条。\n\n"
                )
    user_parts.append(f"## 扫描数据（{args.date}）\n\n")
    user_parts.append(prompt_file.read_text(encoding="utf-8"))

    if changes_file.exists():
        user_parts.append(f"\n\n## 变化数据\n\n{changes_file.read_text(encoding='utf-8')}")

    if recipe_file.exists():
        user_parts.append(f"\n\n## DataRecipe 汇总\n\n{recipe_file.read_text(encoding='utf-8')}")

    if args.feedback_file:
        fb_path = Path(args.feedback_file)
        if fb_path.exists():
            if output_file.exists():
                user_parts.append(
                    f"\n\n## 上一版待修正草稿\n\n{output_file.read_text(encoding='utf-8')}"
                )
            user_parts.append(
                f"\n\n## 确定性核对报错（必须逐条修正）\n\n{fb_path.read_text(encoding='utf-8')}"
            )

    user_parts.append("\n\n---\n请基于以上数据撰写竞争情报分析报告，严格按照你的系统指令中的格式要求输出。")

    user_message = "".join(user_parts)

    # ── 4. 调用 API（支持已配置备用通道自动切换） ──
    configs = detect_api_configs()
    if not configs:
        print("✗ 无可用 API：未配置可用的 Anthropic/Sentinel 路由或 key", file=sys.stderr)
        sys.exit(1)

    result, used_cfg, used_model = invoke_with_fallback(
        configs,
        system_prompt=system_prompt,
        user_message=user_message,
        requested_model=args.model,
        default_model=default_model,
        max_tokens=args.max_tokens,
    )

    # ── 5. 写入文件 ──
    output_file.write_text(result, encoding="utf-8")
    print(
        f"  ✓ 洞察分析完成（{used_cfg['source']} / {used_model}）→ "
        f"{output_file} ({len(result):,} chars)"
    )


if __name__ == "__main__":
    main()
