"""Client-side assembly of streamed chat completions."""

import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_insights  # noqa: E402


def _sse(*events: str) -> list[str]:
    lines = []
    for event in events:
        lines.append(f"data: {event}")
        lines.append("")
    lines.append("data: [DONE]")
    return lines


def test_consume_sse_joins_delta_text():
    lines = _sse(
        json.dumps({"choices": [{"delta": {"role": "assistant"}}]}),
        json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
        json.dumps({"choices": [{"delta": {"content": " week"}}]}),
    )
    assert analyze_insights._consume_chat_sse(lines) == "Hello week"


def test_consume_sse_raises_on_stream_error_and_logs_it(capsys):
    lines = ["data: " + json.dumps({"error": {"code": "server_error", "message": "boom"}})]
    with pytest.raises(RuntimeError, match="server_error"):
        analyze_insights._consume_chat_sse(lines)
    err = capsys.readouterr().err
    assert "server_error" in err
    assert "Authorization" not in err


def test_chat_completion_streams_and_logs_error_body(monkeypatch, capsys):
    captured = {}

    class Response:
        def __init__(self, status, body=b"", lines=None):
            self.status_code = status
            self._body = body
            self._lines = lines or []
            self.request = httpx.Request("POST", "https://sentinel.knowlyr.com/v1/chat/completions")

        def read(self):
            return self._body

        def iter_lines(self):
            yield from self._lines

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("bad", request=self.request, response=self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_stream(method, url, headers=None, json=None, timeout=None):
        captured["method"] = method
        captured["json"] = json
        captured["auth"] = (headers or {}).get("Authorization")
        if json and json.get("model") == "fail":
            return Response(502, b'{"error":{"code":"server_is_overloaded"}}')
        return Response(
            200,
            lines=_sse(json_dumps_chunk("ok")),
        )

    def json_dumps_chunk(text):
        return json.dumps({"choices": [{"delta": {"content": text}}]})

    monkeypatch.setattr(httpx, "stream", fake_stream)

    assert (
        analyze_insights._openai_chat_completion(
            "https://sentinel.knowlyr.com/v1",
            "kly-proxy-SECRET",
            "gpt-6.1-sol",
            "sys",
            "user",
            128,
        )
        == "ok"
    )
    assert captured["method"] == "POST"
    assert captured["json"]["stream"] is True
    assert captured["auth"] == "Bearer kly-proxy-SECRET"
    assert "kly-proxy-SECRET" not in capsys.readouterr().err

    with pytest.raises(httpx.HTTPStatusError):
        analyze_insights._openai_chat_completion(
            "https://sentinel.knowlyr.com/v1",
            "kly-proxy-SECRET",
            "fail",
            "sys",
            "user",
            128,
        )
    err = capsys.readouterr().err
    assert "HTTP 502" in err
    assert "server_is_overloaded" in err
    assert "kly-proxy-SECRET" not in err
    assert "Authorization" not in err


def test_transient_retry_classification_and_backoff(monkeypatch):
    req = httpx.Request("POST", "https://sentinel.knowlyr.com/v1/chat/completions")

    transient_cases = [
        ("empty_stream", RuntimeError("OpenAI-compatible stream returned no content")),
        ("empty_stream", RuntimeError("OpenAI-compatible stream returned no choices")),
        ("empty_stream", RuntimeError("Empty response from Codex route")),
        ("timeout", httpx.ReadTimeout("timed out", request=req)),
        ("timeout", TimeoutError("read timeout")),
        ("connection", httpx.ConnectError("connection refused", request=req)),
        ("connection", httpx.RemoteProtocolError("peer closed connection", request=req)),
        ("connection", ConnectionResetError("connection reset by peer")),
        (
            "empty_403",
            httpx.HTTPStatusError("403 Forbidden", request=req, response=httpx.Response(403, request=req, content=b"")),
        ),
        (
            "empty_403",
            httpx.HTTPStatusError("403 Forbidden", request=req, response=httpx.Response(403, request=req, text="   \n")),
        ),
    ]
    for expected_kind, exc in transient_cases:
        assert analyze_insights._classify_insight_error(exc) == expected_kind, exc
        assert [analyze_insights._insight_retry_wait(exc, i, 4) for i in range(4)] == [30.0, 60.0, 120.0, None], exc

    non_retryable_cases = [
        httpx.HTTPStatusError("400", request=req, response=httpx.Response(400, request=req, text="bad request")),
        httpx.HTTPStatusError("401", request=req, response=httpx.Response(401, request=req, text="unauthorized")),
        httpx.HTTPStatusError("403", request=req, response=httpx.Response(403, request=req, text="model rejected")),
        httpx.HTTPStatusError("404", request=req, response=httpx.Response(404, request=req, text="not found")),
        RuntimeError('OpenAI-compatible stream error: {"code": "model_not_found"}'),
        RuntimeError('OpenAI-compatible stream error: {"code": "invalid_api_key"}'),
    ]
    for exc in non_retryable_cases:
        assert analyze_insights._classify_insight_error(exc) == "non_retryable", exc
        assert analyze_insights._insight_retry_wait(exc, 0, 4) is None, exc

    # invoke_insights_model waits 30, 60, 120 across transient retries and stays on Codex route.
    sleeps = []
    attempts = {"n": 0}

    def fake_sleep(sec):
        sleeps.append(sec)

    def fake_call(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("OpenAI-compatible stream returned no content")
        if attempts["n"] == 2:
            raise httpx.ReadTimeout("read timed out", request=req)
        if attempts["n"] == 3:
            raise httpx.HTTPStatusError("403", request=req, response=httpx.Response(403, request=req, content=b""))
        return "### 1. 关键发现\n成功"

    monkeypatch.setattr(analyze_insights.time, "sleep", fake_sleep)
    monkeypatch.setattr(analyze_insights, "_openai_chat_completion", fake_call)
    route = {
        "provider": "openai_compatible",
        "base_url": "https://sentinel.knowlyr.com/v1",
        "api_key": "kly-proxy-test",
        "model": "gpt-6.1-sol",
        "source": "Codex route",
    }
    result, _, _ = analyze_insights.invoke_insights_model(
        [route], system_prompt="sys", user_message="msg", requested_model=None, max_tokens=64, max_attempts=4
    )
    assert "成功" in result
    assert sleeps == [30.0, 60.0, 120.0]


def test_analyze_insights_main_injects_recent_three_issues(tmp_path, monkeypatch):
    radar_dir = tmp_path / "radar"
    reports_dir = radar_dir / "data" / "reports" / "2026-12-19"
    reports_dir.mkdir(parents=True)
    (radar_dir / "pipeline-CLAUDE.md").write_text("# sys\n", encoding="utf-8")
    (reports_dir / "intel_report_2026-12-19.json").write_text(
        json.dumps({"period": {"start": "2026-12-12", "end": "2026-12-19"}}), encoding="utf-8"
    )
    (reports_dir / "intel_report_2026-12-19_insights_prompt.md").write_text("本期原始数据", encoding="utf-8")

    website_dir = tmp_path / "website"
    (website_dir / "insights" / ".contexts").mkdir(parents=True)
    issues = [
        {"week": "W42", "year": "2026", "date_start": "2026-12-12", "date_end": "2026-12-19", "title": "同日应排除"},
        {"week": "W41", "year": "2026", "date_start": "2026-12-05", "date_end": "2026-12-12", "title": "W41 标题"},
        {"week": "W40", "year": "2026", "date_start": "2026-11-28", "date_end": "2026-12-05", "title": "W40 标题"},
        {"week": "W39", "year": "2026", "date_start": "2026-11-21", "date_end": "2026-11-28", "title": "W39 标题"},
        {"week": "W38", "year": "2026", "date_start": "2026-11-14", "date_end": "2026-11-21", "title": "W38 太旧应排除"},
    ]
    (website_dir / "insights" / ".issues.json").write_text(json.dumps(issues), encoding="utf-8")
    (website_dir / "insights" / ".contexts" / "2026-W41.json").write_text(
        json.dumps(
            {
                "title": "W41 标题",
                "tldr": "W41 摘要",
                "findings": [
                    {
                        "priority": "P0",
                        "title": "Sage-Med 评估档案公开",
                        "detail": "`internlm/Sage-Med-Preview-Eval-Data` 发布。",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    captured = {}

    def fake_invoke(configs, *, system_prompt, user_message, requested_model, max_tokens):
        captured["user_message"] = user_message
        return "### 1. 关键发现\nok", configs[0], "gpt-6.1-sol"

    monkeypatch.setenv("SENTINEL_CODEX_API_KEY", "kly-proxy-test")
    monkeypatch.setattr(analyze_insights, "invoke_insights_model", fake_invoke)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_insights.py",
            "--date",
            "2026-12-19",
            "--radar-dir",
            str(radar_dir),
            "--website-dir",
            str(website_dir),
        ],
    )
    analyze_insights.main()
    msg = captured["user_message"]
    assert "W41 标题" in msg
    assert "W40 标题" in msg
    assert "W39 标题" in msg
    assert "internlm/Sage-Med-Preview-Eval-Data" in msg
    assert "Sage-Med 评估档案公开" in msg
    assert "W38 太旧应排除" not in msg
    assert "同日应排除" not in msg
