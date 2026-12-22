"""A provider that renders an ffmpeg test clip. The dry run and the tests use it."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..errors import PermanentError, TransientError
from .base import GenerationRequest, ProviderState, ProviderStatus

REFUSALS = {"nsfw", "ip_detected"}


def render_test_clip(dest: Path, seconds: float, size: tuple[int, int] = (720, 1280)) -> Path:
    width, height = size
    command = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=30:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(dest),
    ]  # fmt: skip
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise PermanentError("ffmpeg was not found; install ffmpeg", kind="environment") from exc
    except subprocess.CalledProcessError as exc:
        raise PermanentError(
            f"ffmpeg could not render the test clip: {exc.stderr.strip()}"
        ) from exc
    return dest


class MockProvider:
    """Scripted failures: `outcomes` gives the final provider status of each successive job."""

    name = "mock"

    def __init__(
        self,
        *,
        outcomes: list[str] | None = None,
        submit_failures: int = 0,
        polls_until_done: int = 1,
        never_finishes: bool = False,
        cost: float = 0.0,
        size: tuple[int, int] = (720, 1280),
    ):
        self.cost = cost
        self.outcomes = list(outcomes or [])
        self.submit_failures = submit_failures
        self.polls_until_done = polls_until_done
        self.never_finishes = never_finishes
        self.size = size
        self.generate_calls = 0
        self._requests: dict[str, GenerationRequest] = {}
        self._outcome: dict[str, str] = {}
        self._polls: dict[str, int] = {}

    def estimate_cost(self, request: GenerationRequest) -> float | None:
        return self.cost

    def generate(self, request: GenerationRequest) -> str:
        self.generate_calls += 1
        if self.generate_calls <= self.submit_failures:
            raise TransientError("mock: connection reset before the job was accepted")
        job_id = f"mock-{self.generate_calls}"
        self._requests[job_id] = request
        self._outcome[job_id] = self.outcomes.pop(0) if self.outcomes else "completed"
        return job_id

    def get_status(self, job_id: str) -> ProviderStatus:
        if self.never_finishes:
            return ProviderStatus(state=ProviderState.RUNNING, detail="in_progress")
        self._polls[job_id] = self._polls.get(job_id, 0) + 1
        if self._polls[job_id] < self.polls_until_done:
            return ProviderStatus(state=ProviderState.RUNNING, detail="in_progress")
        # A job id from an earlier process is unknown here; treat it as finished meanwhile.
        outcome = self._outcome.get(job_id, "completed")
        state = ProviderState.SUCCEEDED if outcome == "completed" else ProviderState.FAILED
        return ProviderStatus(state=state, detail=outcome, permanent=outcome in REFUSALS)

    def get_result(self, job_id: str, dest: Path) -> Path:
        request = self._requests.get(job_id)
        return render_test_clip(dest, request.duration if request else 12, self.size)
