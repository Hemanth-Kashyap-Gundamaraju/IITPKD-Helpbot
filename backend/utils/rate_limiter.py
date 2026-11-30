import time
import threading
from collections import deque
from typing import Dict, Tuple


class SlidingWindowRateLimiter:
    """Thread-safe per-user sliding window rate limiter to protect LLM/embedding quotas."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 3600):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, user_key: str) -> Tuple[bool, int, int]:
        """
        Records a request if under quota.
        Returns (allowed, remaining_quota, retry_after_seconds).
        """
        now = time.time()
        cutoff = now - self.window_seconds

        with self._lock:
            dq = self._hits.setdefault(user_key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                retry_after = max(1, int(dq[0] + self.window_seconds - now))
                return False, 0, retry_after

            dq.append(now)
            remaining = self.max_requests - len(dq)
            return True, remaining, 0

    def reset(self, user_key: str = None):
        with self._lock:
            if user_key is None:
                self._hits.clear()
            else:
                self._hits.pop(user_key, None)
