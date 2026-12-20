"""Concrete providers. Each does exactly one HTTP attempt (`_call`); reliability lives in ResilientProvider.
Request/response shapes follow each vendor's public chat/generate endpoints; they are verified here only
against mock transports, NOT against the live services."""
import httpx
from pydantic import SecretStr

from app.llm.base import LLMRequest, LLMResponse
from app.llm.errors import ProviderBadResponse
from app.llm.http import post_json, validate_base_url


def _client(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client()


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions (OpenAI-style; also LM Studio, vLLM, many hosted gateways)."""
    name = "openai_compatible"

    def __init__(self, model: str, api_key: SecretStr | None, base_url: str = "https://api.openai.com/v1",
                 client: httpx.Client | None = None) -> None:
        self.model, self._key, self.base_url = model, api_key, validate_base_url(base_url)
        self._client = _client(client)

    def __repr__(self) -> str:                      # never includes the key
        return f"OpenAICompatibleProvider(model={self.model!r}, base_url={self.base_url!r})"

    def _call(self, req: LLMRequest) -> LLMResponse:
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + [
            {"role": "user", "content": req.prompt}]
        payload: dict = {"model": self.model, "messages": msgs, "temperature": req.temperature,
                         "max_tokens": req.max_tokens}
        if req.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        data = post_json(self._client, f"{self.base_url}/chat/completions", headers, payload, req.timeout_s)
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderBadResponse("unexpected response shape") from e
        if not isinstance(text, str) or not text:
            raise ProviderBadResponse("empty completion")
        if req.json_mode and finish == "length":
            raise ProviderBadResponse("completion truncated (max_tokens); JSON would be incomplete")
        u = data.get("usage") or {}
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"))


class GeminiProvider:
    """POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent.
    The API key is sent in the x-goog-api-key header, never in the URL (URLs end up in logs)."""
    name = "gemini"

    def __init__(self, model: str, api_key: SecretStr, client: httpx.Client | None = None,
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta") -> None:
        self.model, self._key, self.base_url = model, api_key, validate_base_url(base_url)
        self._client = _client(client)

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model!r})"

    def _call(self, req: LLMRequest) -> LLMResponse:
        gen: dict = {"temperature": req.temperature, "maxOutputTokens": req.max_tokens}
        if req.json_mode:
            gen["responseMimeType"] = "application/json"
        payload: dict = {"contents": [{"role": "user", "parts": [{"text": req.prompt}]}],
                         "generationConfig": gen}
        if req.system:
            payload["systemInstruction"] = {"parts": [{"text": req.system}]}
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key.get_secret_value()}
        data = post_json(self._client, f"{self.base_url}/models/{self.model}:generateContent", headers,
                         payload, req.timeout_s)
        if (data.get("promptFeedback") or {}).get("blockReason"):
            raise ProviderBadResponse("prompt blocked by the provider's safety filter")
        try:
            cand = data["candidates"][0]
            finish = cand.get("finishReason")
            text = "".join(p.get("text", "") for p in cand["content"]["parts"])
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderBadResponse("unexpected response shape (no candidates)") from e
        if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
            raise ProviderBadResponse(f"response blocked ({finish})")
        if not text:
            raise ProviderBadResponse("empty completion")
        if req.json_mode and finish == "MAX_TOKENS":
            raise ProviderBadResponse("completion truncated (MAX_TOKENS); JSON would be incomplete")
        u = data.get("usageMetadata") or {}
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=u.get("promptTokenCount"), completion_tokens=u.get("candidatesTokenCount"))


class OllamaProvider:
    """POST {base_url}/api/chat with stream=false (local inference; no key)."""
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434",
                 client: httpx.Client | None = None) -> None:
        self.model, self.base_url = model, validate_base_url(base_url)
        self._client = _client(client)

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self.model!r}, base_url={self.base_url!r})"

    def _call(self, req: LLMRequest) -> LLMResponse:
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + [
            {"role": "user", "content": req.prompt}]
        payload: dict = {"model": self.model, "messages": msgs, "stream": False,
                         "options": {"temperature": req.temperature, "num_predict": req.max_tokens}}
        if req.json_mode:
            payload["format"] = "json"
        data = post_json(self._client, f"{self.base_url}/api/chat", {"Content-Type": "application/json"},
                         payload, req.timeout_s)
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise ProviderBadResponse("unexpected response shape") from e
        if not isinstance(text, str) or not text:
            raise ProviderBadResponse("empty completion")
        if req.json_mode and data.get("done_reason") == "length":
            raise ProviderBadResponse("completion truncated (num_predict); JSON would be incomplete")
        return LLMResponse(text=text, provider=self.name, model=self.model,
                           prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"))
