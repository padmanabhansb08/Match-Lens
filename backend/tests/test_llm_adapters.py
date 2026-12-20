"""Adapters tested against httpx.MockTransport that mimics each vendor's documented request/response shape.
NOT exercised against the live services (no API keys / no local Ollama were available)."""
import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.adapters import GeminiProvider, OllamaProvider, OpenAICompatibleProvider
from app.llm.base import CircuitBreaker, LLMRequest, LLMResponse, ResilientProvider
from app.llm.errors import (
    ProviderAuthError,
    ProviderBadRequest,
    ProviderBadResponse,
    ProviderNotConfigured,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.llm.factory import build_provider
from app.llm.http import validate_base_url

KEY = "sk-test-SECRET-123456"
REQ = LLMRequest(prompt="PRIVATE-PROMPT-TEXT", json_mode=True, system="sys")


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok_openai(body="{\"a\":1}", finish="stop"):
    return {"choices": [{"message": {"content": body}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


# ---------------- request shapes ----------------
def test_openai_request_and_response_shape():
    seen = {}

    def h(r: httpx.Request):
        seen.update(url=str(r.url), auth=r.headers.get("authorization"), body=json.loads(r.content))
        return httpx.Response(200, json=ok_openai())
    p = OpenAICompatibleProvider("gpt-x", SecretStr(KEY), "https://api.example.com/v1", client(h))
    out = p._call(REQ)
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {KEY}"
    b = seen["body"]
    assert b["model"] == "gpt-x" and b["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in b["messages"]] == ["system", "user"] and b["temperature"] == 0.0
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ('{"a":1}', 11, 7)


def test_gemini_request_key_in_header_not_url_and_response_shape():
    seen = {}

    def h(r: httpx.Request):
        seen.update(url=str(r.url), key=r.headers.get("x-goog-api-key"), body=json.loads(r.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{\"a\":"}, {"text": "1}"}]},
                                                         "finishReason": "STOP"}],
                                         "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3}})
    p = GeminiProvider("gemini-x", SecretStr(KEY), client(h))
    out = p._call(REQ)
    assert seen["url"].endswith("/models/gemini-x:generateContent") and KEY not in seen["url"]
    assert seen["key"] == KEY
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ('{"a":1}', 5, 3)


def test_ollama_request_and_response_shape():
    seen = {}

    def h(r: httpx.Request):
        seen.update(url=str(r.url), body=json.loads(r.content), auth=r.headers.get("authorization"))
        return httpx.Response(200, json={"message": {"content": "{\"a\":1}"}, "prompt_eval_count": 4,
                                         "eval_count": 2, "done_reason": "stop"})
    out = OllamaProvider("llama-x", client=client(h))._call(REQ)
    assert seen["url"] == "http://localhost:11434/api/chat" and seen["auth"] is None
    assert seen["body"]["stream"] is False and seen["body"]["format"] == "json"
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ('{"a":1}', 4, 2)


# ---------------- bad responses ----------------
@pytest.mark.parametrize("make,body", [
    (lambda c: OpenAICompatibleProvider("m", None, "http://localhost:1234/v1", c), {"choices": []}),
    (lambda c: OpenAICompatibleProvider("m", None, "http://localhost:1234/v1", c), ok_openai("{}", "length")),
    (lambda c: OpenAICompatibleProvider("m", None, "http://localhost:1234/v1", c), ok_openai("")),
    (lambda c: GeminiProvider("m", SecretStr(KEY), c), {"candidates": []}),
    (lambda c: GeminiProvider("m", SecretStr(KEY), c), {"promptFeedback": {"blockReason": "SAFETY"}}),
    (lambda c: GeminiProvider("m", SecretStr(KEY), c),
     {"candidates": [{"content": {"parts": [{"text": "x"}]}, "finishReason": "SAFETY"}]}),
    (lambda c: GeminiProvider("m", SecretStr(KEY), c),
     {"candidates": [{"content": {"parts": [{"text": "{"}]}, "finishReason": "MAX_TOKENS"}]}),
    (lambda c: OllamaProvider("m", client=c), {"nope": 1}),
    (lambda c: OllamaProvider("m", client=c), {"message": {"content": "{"}, "done_reason": "length"}),
])
def test_unusable_200_responses_raise_bad_response(make, body):
    p = make(client(lambda r: httpx.Response(200, json=body)))
    with pytest.raises(ProviderBadResponse):
        p._call(REQ)


def test_non_json_body_is_bad_response():
    p = OllamaProvider("m", client=client(lambda r: httpx.Response(200, text="<html>oops</html>")))
    with pytest.raises(ProviderBadResponse):
        p._call(REQ)


@pytest.mark.parametrize("status,exc", [(401, ProviderAuthError), (403, ProviderAuthError),
                                        (400, ProviderBadRequest), (404, ProviderBadRequest),
                                        (429, ProviderRateLimited), (500, ProviderUnavailable),
                                        (503, ProviderUnavailable)])
def test_http_status_mapping(status, exc):
    p = OllamaProvider("m", client=client(lambda r: httpx.Response(status, json={"error": "SECRET-BODY"})))
    with pytest.raises(exc) as ei:
        p._call(REQ)
    assert "SECRET-BODY" not in str(ei.value)             # provider bodies are never echoed


def test_transport_failures_are_typed():
    def boom(r):
        raise httpx.ConnectError("refused")

    def slow(r):
        raise httpx.ReadTimeout("slow")
    with pytest.raises(ProviderUnavailable):
        OllamaProvider("m", client=client(boom))._call(REQ)
    with pytest.raises(ProviderTimeout):
        OllamaProvider("m", client=client(slow))._call(REQ)


def test_retry_after_header_is_parsed():
    p = OllamaProvider("m", client=client(lambda r: httpx.Response(429, headers={"retry-after": "7"})))
    with pytest.raises(ProviderRateLimited) as ei:
        p._call(REQ)
    assert ei.value.retry_after == 7.0


# ---------------- reliability wrapper ----------------
class Scripted:
    name, model = "scripted", "m"

    def __init__(self, *steps):
        self.steps, self.calls = list(steps), 0

    def _call(self, req):
        self.calls += 1
        s = self.steps.pop(0)
        if isinstance(s, Exception):
            raise s
        return LLMResponse(text=s, provider="scripted", model="m", prompt_tokens=10, completion_tokens=5)


def resilient(*steps, attempts=3, **kw):
    sleeps = []
    inner = Scripted(*steps)
    return ResilientProvider(inner, max_attempts=attempts, sleeper=sleeps.append, **kw), inner, sleeps


def test_retries_transient_errors_then_succeeds_with_exponential_backoff():
    r, inner, sleeps = resilient(ProviderUnavailable("x"), ProviderTimeout("y"), "{}")
    out = r.complete(LLMRequest("p"))
    assert out.text == "{}" and out.attempts == 3 and inner.calls == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] * 1.0 and r.stats.retries == 2


def test_retry_is_bounded():
    r, inner, sleeps = resilient(*[ProviderUnavailable("x")] * 5, attempts=3)
    with pytest.raises(ProviderUnavailable):
        r.complete(LLMRequest("p"))
    assert inner.calls == 3 and len(sleeps) == 2


@pytest.mark.parametrize("err", [ProviderAuthError("a"), ProviderBadRequest("b"), ProviderBadResponse("c")])
def test_non_retryable_errors_fail_immediately(err):
    r, inner, sleeps = resilient(err, "{}")
    with pytest.raises(type(err)):
        r.complete(LLMRequest("p"))
    assert inner.calls == 1 and sleeps == []


def test_rate_limit_honours_retry_after_up_to_the_cap():
    sleeps = []
    inner = Scripted(ProviderRateLimited(retry_after=3.0), ProviderRateLimited(retry_after=999), "{}")
    ResilientProvider(inner, max_attempts=3, max_delay_s=8.0, sleeper=sleeps.append).complete(LLMRequest("p"))
    assert sleeps == [3.0, 8.0]


def test_circuit_breaker_opens_then_recovers_after_cooldown():
    t = {"now": 0.0}
    br = CircuitBreaker(failure_threshold=2, cooldown_s=30, clock=lambda: t["now"])
    r, inner, _ = resilient(ProviderUnavailable("1"), ProviderUnavailable("2"), "{}", attempts=1, breaker=br)
    for _ in range(2):
        with pytest.raises(ProviderUnavailable):
            r.complete(LLMRequest("p"))
    calls = inner.calls
    with pytest.raises(ProviderUnavailable, match="circuit open"):
        r.complete(LLMRequest("p"))
    assert inner.calls == calls and r.stats.circuit_rejections == 1     # no call made while open
    t["now"] = 31.0
    assert r.complete(LLMRequest("p")).text == "{}"                      # half-open probe succeeds
    assert br.opened_at is None


def test_usage_accounting_and_optional_cost():
    r, _, _ = resilient("{}", "{}", price_per_mtok=(1.0, 2.0))
    a = r.complete(LLMRequest("p"))
    r.complete(LLMRequest("p"))
    assert a.estimated_cost_usd == pytest.approx((10 * 1.0 + 5 * 2.0) / 1e6)
    assert r.stats.prompt_tokens == 20 and r.stats.completion_tokens == 10 and len(r.stats.latencies_ms) == 2
    r2, _, _ = resilient("{}")
    assert r2.complete(LLMRequest("p")).estimated_cost_usd is None       # no pricing configured -> unknown


# ---------------- secrets and privacy ----------------
def test_secrets_and_prompts_never_leak_via_repr_errors_or_logs(caplog):
    caplog.set_level(logging.DEBUG)
    p = OpenAICompatibleProvider("m", SecretStr(KEY), "https://api.example.com/v1",
                                 client(lambda r: httpx.Response(401, json={"error": KEY})))
    g = GeminiProvider("m", SecretStr(KEY), client(lambda r: httpx.Response(500)))
    for prov in (p, g):
        assert KEY not in repr(prov) and KEY not in str(prov)
        with pytest.raises(Exception) as ei:
            ResilientProvider(prov, max_attempts=2, sleeper=lambda s: None).complete(REQ)
        assert KEY not in str(ei.value) and "PRIVATE-PROMPT-TEXT" not in str(ei.value)
    assert KEY not in caplog.text and "PRIVATE-PROMPT-TEXT" not in caplog.text
    assert KEY not in repr(Settings(llm_api_key=SecretStr(KEY)))


# ---------------- url safety + factory ----------------
@pytest.mark.parametrize("url", ["http://api.example.com/v1", "https://user:pw@api.example.com", "ftp://x",
                                 "http://169.254.169.254/latest", "https://", "https://0.0.0.0/v1"])
def test_unsafe_base_urls_rejected(url):
    with pytest.raises(ValueError):
        validate_base_url(url)


@pytest.mark.parametrize("url", ["https://api.example.com/v1/", "http://localhost:11434", "http://127.0.0.1:1234/v1"])
def test_safe_base_urls_accepted(url):
    assert not validate_base_url(url).endswith("/")


def test_factory_disabled_by_default_and_validates_config():
    assert build_provider(Settings()) is None
    assert isinstance(build_provider(Settings(llm_provider="ollama", llm_model="m")).inner, OllamaProvider)
    g = build_provider(Settings(llm_provider="gemini", llm_model="m", llm_api_key=SecretStr(KEY)))
    assert isinstance(g.inner, GeminiProvider)
    for bad in (Settings(llm_provider="gemini", llm_model="m"),
                Settings(llm_provider="openai_compatible", llm_model="m"),
                Settings(llm_provider="nonsense")):
        with pytest.raises(ProviderNotConfigured):
            build_provider(bad)
