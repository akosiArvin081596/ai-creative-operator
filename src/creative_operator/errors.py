"""Error types and the retry helper. The split that matters: would trying again, unchanged, help?"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class PipelineError(Exception):
    kind = "error"
    retryable = False

    def __init__(self, message: str, kind: str | None = None):
        super().__init__(message)
        if kind:
            self.kind = kind


class TransientError(PipelineError):
    """Network blips, 5xx responses, anti-bot pages. Retried with backoff."""

    kind = "transient"
    retryable = True


class PermanentError(PipelineError):
    """Refused prompts, sign-in problems, spent budgets. Retrying unchanged would fail again."""

    kind = "permanent"


class PollTimeout(PipelineError):
    """We stopped waiting, but the provider job may still finish, so the job stays resumable."""

    kind = "timeout"
    retryable = True


def with_retries(
    call: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    for number in range(1, attempts + 1):
        try:
            return call()
        except TransientError:
            if number == attempts:
                raise
            sleep(base_delay * 2 ** (number - 1))
    raise AssertionError("attempts must be at least 1")
