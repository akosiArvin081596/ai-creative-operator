"""The video provider contract. The pipeline depends only on this file, never on a vendor."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class GenerationRequest(BaseModel):
    model: str
    prompt: str
    duration: int
    aspect_ratio: str = "9:16"


class ProviderState(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ProviderStatus(BaseModel):
    state: ProviderState
    detail: str = ""
    # True when the same prompt would fail again (a content-policy refusal, for example).
    permanent: bool = False


class VideoProvider(Protocol):
    """Raise TransientError when a retry may help and PermanentError when it will not."""

    name: str

    def estimate_cost(self, request: GenerationRequest) -> float:
        """Credits the request would cost. Raise if unknown: the ceiling needs a number."""

    def generate(self, request: GenerationRequest) -> str:
        """Submit the job and return the provider's job id without waiting for the video."""

    def get_status(self, job_id: str) -> ProviderStatus: ...

    def get_result(self, job_id: str, dest: Path) -> Path:
        """Download the finished video to dest."""
