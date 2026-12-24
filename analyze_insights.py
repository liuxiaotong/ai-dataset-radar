#!/usr/bin/env python3
"""
前沿洞察分析脚本 — 通过 Sentinel Codex（OpenAI 兼容接口）生成竞争情报分析
替代 `claude -p` 调用，避免与 Claude Code CLI 的 OAuth session 冲突。

用法:
    python3 analyze_insights.py --date 2026-03-04
    python3 analyze_insights.py --date 2026-03-04 --feedback-file data/reports/2026-03-04/verify_feedback.txt

只走 Sentinel Codex 一条通道（INSIGHTS_OPENAI_API_KEY / SENTINEL_CODEX_API_KEY），
不探测、不调用、也不回退到 Anthropic 接口；过载/网关错误按退避重试，绝不打印密钥。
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

DEFAULT_SENTINEL_BASE_URL = "https://sentinel.knowlyr.com"
DEFAULT_SENTINEL_OPENAI_BASE_URL = f"{DEFAULT_SENTINEL_BASE_URL}/v1"
# Used only when INSIGHTS_OPENAI_MODEL / OPENAI_MODEL are unset.
# The Codex ChatGPT account rejects both gpt-5.5 and gpt-5.4.
DEFAULT_CODEX_MODEL = "gpt-6.1-sol"


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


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
    timeout: float = 300.0,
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
    req_timeout = httpx.Timeout(timeout, connect=min(float(timeout), 3.0))
    with httpx.stream("POST", url, headers=headers, json=payload, timeout=req_timeout) as response:
        if response.status_code >= 400:
            # Body only. Do not log request headers or the bearer token.
            raw = response.read()
            body = raw.decode("utf-8", errors="replace")
            print(f"  ⚠ HTTP {response.status_code} body: {body[:500]}", file=sys.stderr)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                exc.response_body = body
                raise
        return _consume_chat_sse(response.iter_lines())


def probe_sentinel_codex(
    configs: list[dict],
    *,
    requested_model: str | None = None,
    timeout: float = 5.0,
    max_tokens: int = 10,
) -> tuple[bool, str]:
    """Run a lightweight 10-token Sentinel Codex liveness probe failing fast within <=5s."""
    if not configs:
        return False, "无可用 API：未配置 SENTINEL_CODEX_API_KEY / INSIGHTS_OPENAI_API_KEY"
    secrets = [str(c.get("api_key") or "") for c in configs]
    config = configs[0]
    if config.get("provider") != "openai_compatible":
        return False, f"不支持的写稿通道: {config.get('provider')}（只走 Sentinel Codex）"
    route_model = _resolve_model_for_route(config, requested_model)
    started = time.monotonic()
    try:
        text = _openai_chat_completion(
            base_url=config["base_url"],
            api_key=config["api_key"],
            model=route_model,
            system_prompt="Reply with OK only.",
            user_message="Health check. Reply OK.",
            max_tokens=max(1, int(max_tokens)),
            timeout=float(timeout),
        )
        elapsed = time.monotonic() - started
        if not str(text or "").strip():
            return False, f"Sentinel Codex 探针返回空内容（{route_model}, {elapsed:.2f}s）"
        return True, f"{config['source']} / {route_model} ({elapsed:.2f}s)"
    except Exception as exc:
        elapsed = time.monotonic() - started
        safe_err = _sanitize_error_message(exc, secrets)
        return False, f"{config['source']} / {route_model} 失败（{elapsed:.2f}s）：{safe_err}"


def _sanitize_error_message(exc: BaseException, secrets: list[str]) -> str:
    """Ensure API keys never leak into error logs."""
    msg = str(exc)
    for secret in secrets:
        if secret and len(secret) >= 6 and secret in msg:
            msg = msg.replace(secret, "***")
    return msg


def detect_api_configs() -> list[dict]:
    """返回写稿通道。只走 Sentinel Codex（OpenAI 兼容接口），不探测、不回退到 Anthropic。"""
    codex_api_key = _first_env(
        "INSIGHTS_OPENAI_API_KEY",
        "SENTINEL_CODEX_API_KEY",
    )
    if not codex_api_key:
        return []
    base_url = (
        _first_env(
            "INSIGHTS_OPENAI_BASE_URL",
            "OPENAI_BASE_URL",
            "LLM_BASE_URL",
        )
        or DEFAULT_SENTINEL_OPENAI_BASE_URL
    ).rstrip("/")
    model = _first_env(
        "INSIGHTS_OPENAI_MODEL",
        "OPENAI_MODEL",
        "LLM_MODEL",
        "INSIGHTS_MODEL",
    )
    return [
        {
            "provider": "openai_compatible",
            "base_url": base_url,
            "api_key": codex_api_key,
            "model": model or DEFAULT_CODEX_MODEL,
            "source": f"Codex route ({base_url})",
        }
    ]


def detect_api_config():
    """检测首选 API 配置（兼容既有调用方）。"""
    configs = detect_api_configs()
    return configs[0] if configs else None


_OVERLOAD_STATUSES = {429, 502, 503, 504}
_NON_RETRYABLE_STATUSES = {400, 401, 404}
_TRANSIENT_BACKOFF_SECONDS = (30.0, 60.0, 120.0)
_TIMEOUT_EXC_NAMES = frozenset(
    {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException"}
)
_CONNECTION_EXC_NAMES = frozenset(
    {
        "ConnectError",
        "NetworkError",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "ProxyError",
        "CloseError",
    }
)
_RETRY_REASON_LABELS = {
    "overload": "接口过载或网关错误",
    "empty_stream": "暂时性错误（空流）",
    "timeout": "暂时性错误（读超时）",
    "connection": "暂时性错误（连接错误）",
    "empty_403": "暂时性错误（空响应 403）",
}


def _response_body_text(exc: BaseException) -> str | None:
    """Best-effort decode of an HTTP error response body, or None if unavailable."""
    attached = getattr(exc, "response_body", None)
    if isinstance(attached, str):
        return attached
    if isinstance(attached, bytes):
        return attached.decode("utf-8", errors="replace")
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    for attr in ("text", "content"):
        try:
            val = getattr(resp, attr, None)
        except Exception:
            continue
        if isinstance(val, str):
            return val
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
    reader = getattr(resp, "read", None)
    if callable(reader):
        try:
            val = reader()
        except Exception:
            return None
        if isinstance(val, str):
            return val
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
    return None


def _classify_insight_error(exc: BaseException) -> str:
    """Classify an insight-model error into retry behavior categories."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in _NON_RETRYABLE_STATUSES:
        return "non_retryable"
    if status == 403:
        body = _response_body_text(exc)
        if body is not None and not body.strip():
            return "empty_403"
        return "non_retryable"

    text = str(exc).lower()
    if status is None and any(
        token in text
        for token in (
            "invalid_api_key",
            "authentication_error",
            "authentication failed",
            "model_not_found",
            "permission_denied",
            "unauthorized",
        )
    ):
        return "non_retryable"

    if status in _OVERLOAD_STATUSES or any(
        token in text
        for token in ("overloaded", "bad gateway", "rate limit", "too many requests", "502", "503", "504", "429")
    ):
        return "overload"

    if any(
        token in text
        for token in ("returned no content", "returned no choices", "empty response")
    ):
        return "empty_stream"

    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if isinstance(exc, TimeoutError) or (mro_names & _TIMEOUT_EXC_NAMES) or any(
        token in text for token in ("timed out", "read timeout", "connect timeout", "readtimeout")
    ):
        return "timeout"

    if isinstance(exc, ConnectionError) or (mro_names & _CONNECTION_EXC_NAMES) or any(
        token in text
        for token in (
            "connection reset",
            "connection refused",
            "connection aborted",
            "connection error",
            "server disconnected",
            "remote protocol error",
        )
    ):
        return "connection"

    return "other"


def _insight_retry_wait(exc: BaseException, attempt: int, max_attempts: int) -> float | None:
    """Seconds to wait before another insight call, or None when retries are exhausted."""
    if attempt >= max_attempts - 1:
        return None
    kind = _classify_insight_error(exc)
    if kind == "non_retryable":
        return None
    if kind == "overload":
        return float(20 * (attempt + 1))
    if kind in {"empty_stream", "timeout", "connection", "empty_403"}:
        return _TRANSIENT_BACKOFF_SECONDS[min(attempt, len(_TRANSIENT_BACKOFF_SECONDS) - 1)]
    if attempt == 0:
        return 0.0
    return None


def _resolve_model_for_route(route: dict, requested_model: str | None) -> str:
    """显式 --model 优先；Claude 模型名不发给 Codex，回落到通道配置的模型。"""
    if requested_model and not requested_model.startswith("claude-"):
        return requested_model
    if requested_model:
        print(
            f"  ⚠ 忽略 --model {requested_model}：写稿只走 Sentinel Codex",
            file=sys.stderr,
            flush=True,
        )
    return route.get("model") or DEFAULT_CODEX_MODEL


def invoke_insights_model(
    configs: list[dict],
    *,
    system_prompt: str,
    user_message: str,
    requested_model: str | None,
    max_tokens: int,
    max_attempts: int = 4,
) -> tuple[str, dict, str]:
    """调用 Sentinel Codex 写稿；过载/网关错误退避重试，不切换到其他通道。"""
    if not configs:
        raise RuntimeError("无可用 API：未配置 SENTINEL_CODEX_API_KEY / INSIGHTS_OPENAI_API_KEY")

    secrets = [str(c.get("api_key") or "") for c in configs]
    last_exc: BaseException | None = None

    for config in configs:
        if config.get("provider") != "openai_compatible":
            last_exc = RuntimeError(
                f"不支持的写稿通道: {config.get('provider')}（只走 Sentinel Codex）"
            )
            print(f"  ⚠ {last_exc}", file=sys.stderr, flush=True)
            continue

        route_model = _resolve_model_for_route(config, requested_model)
        print(f"  → API: {config['source']}")
        print(f"  → Model: {route_model}")
        print(f"  → Input: {len(user_message):,} chars")
        print(f"  → 正在分析（{route_model}，预计 1-3 分钟）...", flush=True)

        route_attempts = max_attempts
        for attempt in range(route_attempts):
            try:
                result = _openai_chat_completion(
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
                    kind = _classify_insight_error(e)
                    label = _RETRY_REASON_LABELS.get(kind, "暂时性错误")
                    print(
                        f"  ⚠ {label}（{safe_err}），{wait:.0f}s 后重试 ({attempt + 1}/{route_attempts - 1})...",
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
    parser.add_argument("--date", required=False, default=None, help="报告日期 YYYY-MM-DD（--probe 模式可省略）")
    parser.add_argument("--radar-dir", default=str(Path(__file__).parent),
                        help="ai-dataset-radar 目录")
    parser.add_argument(
        "--model",
        default=None,
        help=f"覆盖 Codex 模型（默认取 INSIGHTS_OPENAI_MODEL / OPENAI_MODEL，否则 {DEFAULT_CODEX_MODEL}）",
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="执行 Sentinel Codex 10-token 轻探针（默认 5 秒超时，失败快返，不写稿）",
    )
    parser.add_argument(
        "--probe-timeout",
        type=float,
        default=5.0,
        help="轻探针超时秒数（默认 5.0）",
    )
    parser.add_argument(
        "--feedback-file",
        default=None,
        help="确定性核对失败后的报错反馈文件；提供时将附上上一版草稿与错误列表重试修正",
    )
    parser.add_argument(
        "--website-dir",
        default=None,
        help="官网目录（可选）；提供时读取 .issues.json 与近 3 期 contexts 作为避免重复参考",
    )
    parser.add_argument(
        "--recent-issues-limit",
        type=int,
        default=3,
        help="注入写稿提示的最近已发布期数（默认 3）",
    )
    args = parser.parse_args()

    if args.probe:
        configs = detect_api_configs()
        ok, detail = probe_sentinel_codex(
            configs,
            requested_model=args.model,
            timeout=args.probe_timeout,
            max_tokens=10,
        )
        if ok:
            print(f"  ✓ Sentinel Codex 轻探针通过：{detail}")
            sys.exit(0)
        print(f"✗ Sentinel Codex 轻探针失败：{detail}", file=sys.stderr)
        sys.exit(1)

    if not args.date:
        parser.error("the following arguments are required: --date (unless --probe is set)")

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
    report_data = {}
    if report_json.exists():
        try:
            loaded_report = json.loads(report_json.read_text(encoding="utf-8"))
            if isinstance(loaded_report, dict):
                report_data = loaded_report
        except (OSError, json.JSONDecodeError):
            report_data = {}
        period = report_data.get("period") or {}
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

    if args.website_dir and args.recent_issues_limit > 0:
        src_dir = Path(__file__).resolve().parent / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from insights_verifier import format_recent_issues_prompt, load_recent_issues

        recent_issues = load_recent_issues(
            Path(args.website_dir),
            limit=args.recent_issues_limit,
            before_date=args.date,
            report=report_data or None,
        )
        recent_md = format_recent_issues_prompt(recent_issues)
        if recent_md:
            user_parts.append(recent_md + "\n")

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

    # ── 4. 调用 API（只走 Sentinel Codex） ──
    configs = detect_api_configs()
    if not configs:
        print(
            "✗ 无可用 API：未配置 SENTINEL_CODEX_API_KEY / INSIGHTS_OPENAI_API_KEY",
            file=sys.stderr,
        )
        sys.exit(1)

    result, used_cfg, used_model = invoke_insights_model(
        configs,
        system_prompt=system_prompt,
        user_message=user_message,
        requested_model=args.model,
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
