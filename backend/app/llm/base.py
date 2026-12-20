"""Provider-independent LLM interface plus the reliability wrapper.

Adapters implement `_call` (ONE attempt, no retries). `ResilientProvider` adds bounded retries with
exponential backoff + jitter, a circuit breaker and usage/latency accounting. Nothing here logs prompts
or responses (they may contain a user's private data)."""
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from app.llm.errors import LLMError, ProviderRateLimited, ProviderUnavailable


@dataclass
class LLMRequest:
    prompt: str
    system: str | None = None
    json_mode: bool = False
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 20.0


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    attempts: int = 1
    estimated_cost_usd: float | None = None


class RawProvider(Protocol):
    name: str
    model: str

    def _call(self, req: LLMRequest) -> LLMResponse: ...


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5
    cooldown_s: float = 30.0
    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if self.clock() - self.opened_at >= self.cooldown_s:
            return True            # half-open: let one attempt through
        return False

    def success(self) -> None:
        self.failures, self.opened_at = 0, None

    def failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = self.clock()


@dataclass
class Stats:
    calls: int = 0
    successes: int = 0
    failures: int = 0
    retries: int = 0
    circuit_rejections: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ResilientProvider:
    """Bounded retries (only for retryable errors), exponential backoff with jitter, circuit breaker."""

    def __init__(self, inner: RawProvider, max_attempts: int = 3, base_delay_s: float = 0.5,
                 max_delay_s: float = 8.0, breaker: CircuitBreaker | None = None,
                 sleeper: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None,
                 price_per_mtok: tuple[float, float] | None = None) -> None:
        self.inner, self.max_attempts = inner, max(1, max_attempts)
        self.base, self.cap = base_delay_s, max_delay_s
        self.breaker = breaker or CircuitBreaker()
        self.sleep, self.rng = sleeper, rng or random.Random(0)
        self.price = price_per_mtok                    # (input, output) USD per million tokens, or None
        self.stats = Stats()

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return self.inner.model

    def _delay(self, attempt: int, err: LLMError) -> float:
        if isinstance(err, ProviderRateLimited) and err.retry_after is not None:
            return min(err.retry_after, self.cap)
        return min(self.cap, self.base * 2 ** (attempt - 1)) * (0.5 + self.rng.random() / 2)

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.stats.calls += 1
        if not self.breaker.allow():
            self.stats.circuit_rejections += 1
            self.stats.failures += 1
            raise ProviderUnavailable("circuit open: provider recently failed repeatedly")
        last: LLMError | None = None
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = self.inner._call(req)
            except LLMError as e:
                last = e
                if not e.retryable:
                    self.stats.failures += 1
                    raise
                self.breaker.failure()
                if attempt == self.max_attempts or not self.breaker.allow():
                    break
                self.stats.retries += 1
                self.sleep(self._delay(attempt, e))
                continue
            resp.latency_ms = (time.perf_counter() - t0) * 1000
            resp.attempts = attempt
            if self.price and resp.prompt_tokens is not None and resp.completion_tokens is not None:
                resp.estimated_cost_usd = (resp.prompt_tokens * self.price[0]
                                           + resp.completion_tokens * self.price[1]) / 1e6
            self.breaker.success()
            self.stats.successes += 1
            self.stats.latencies_ms.append(resp.latency_ms)
            self.stats.prompt_tokens += resp.prompt_tokens or 0
            self.stats.completion_tokens += resp.completion_tokens or 0
            return resp
        self.stats.failures += 1
        assert last is not None
        raise last

    # Compatibility with explanations.service.LLMProvider (generate(prompt) -> JSON text)
    def generate(self, prompt: str) -> str:
        return self.complete(LLMRequest(prompt=prompt, json_mode=True)).text
