"""In-process sliding-window rate limiter. Correct for ONE server process only; behind several workers
use a shared store (Redis). Keys are never logged."""
import time
from collections import defaultdict, deque
from collections.abc import Callable


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_s: float) -> float | None:
        """Record a hit. Returns None if allowed, else seconds until the oldest hit expires."""
        now = self.clock()
        q = self.hits[key]
        while q and now - q[0] >= window_s:
            q.popleft()
        if len(q) >= limit:
            return max(window_s - (now - q[0]), 0.001)
        q.append(now)
        if len(self.hits) > 50_000:               # bound memory under key-spraying
            for k in [k for k, v in self.hits.items() if not v][:10_000]:
                self.hits.pop(k, None)
        return None

    def reset(self) -> None:
        self.hits.clear()


limiter = RateLimiter()
