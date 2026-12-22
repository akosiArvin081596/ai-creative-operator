"""Data contracts. Every model output and every saved record is one of these types."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


def now() -> datetime:
    return datetime.now(UTC)


class Brief(BaseModel):
    brand: str
    product: str
    audience: str
    problems: list[str]
    core_message: str
    brand_feel: list[str]
    platforms: list[str] = ["Instagram Reels", "TikTok"]
    # Only vertical is supported: the size checks and the finishing step assume it.
    aspect_ratio: Literal["9:16"] = "9:16"
    min_seconds: int = 10
    max_seconds: int = 15


class Angle(BaseModel):
    name: str
    target_emotion: str
    hook: str
    concept: str
    cta: str


class AngleScore(BaseModel):
    name: str
    hook_strength: int
    clarity: int
    brand_fit: int
    producibility: int
    note: str


class Selection(BaseModel):
    selected: str
    why_selected: str
    audience_insight: str
    why_it_may_perform: str
    scores: list[AngleScore]


class Strategy(BaseModel):
    angles: list[Angle]
    selection: Selection


class Look(BaseModel):
    """One fixed description repeated in every shot, so the cast and the grade stay the same."""

    protagonist: str
    setting: str
    lighting: str
    camera_style: str


class Scene(BaseModel):
    duration: int = Field(description="Whole seconds; video models take integer durations.")
    description: str
    camera: str
    video_prompt: str
    caption: str = Field(description="On-screen text added in post; empty when there is none.")


class EndCard(BaseModel):
    headline: str
    cta: str


class Storyboard(BaseModel):
    title: str
    look: Look
    scenes: list[Scene]
    audio: str
    end_card: EndCard

    @property
    def total_seconds(self) -> int:
        return sum(scene.duration for scene in self.scenes)


class TechnicalQA(BaseModel):
    exists: bool = False
    playable: bool = False
    duration: float | None = None
    resolution: str | None = None
    aspect_ratio: str | None = None
    video_codec: str | None = None
    pixel_format: str | None = None
    fps: float | None = None
    has_audio: bool = False
    valid: bool = False
    problems: list[str] = []


class Score(BaseModel):
    score: int = Field(description="1 to 10.")
    evidence: str = Field(description="One sentence that cites frame timestamps.")


class CreativeQA(BaseModel):
    """A vision model's review of frames from the finished ad. Defects come before scores."""

    defects: list[str]
    realism: Score
    visual_consistency: Score
    brief_adherence: Score
    hook_strength: Score
    advertising_quality: Score
    summary: str
    prompt_changes: str = Field(
        description="What to change in the video prompt if it were generated again, or empty."
    )


class JobState(StrEnum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    GENERATING = "GENERATING"
    EVALUATING = "EVALUATING"
    FINALIZED = "FINALIZED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class Attempt(BaseModel):
    """One paid generation. `passed` stays None while the attempt is still in flight."""

    number: int
    model: str
    prompt: str
    duration: int
    estimated_credits: float | None = None
    provider_job_id: str | None = None
    provider_status: str | None = None
    raw_video: str | None = None
    final_video: str | None = None
    technical: TechnicalQA | None = None
    creative: CreativeQA | None = None
    qa_problems: list[str] = []
    passed: bool | None = None
    error: str | None = None
    started_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None


class Event(BaseModel):
    at: datetime = Field(default_factory=now)
    state: JobState
    message: str


class JobError(BaseModel):
    stage: JobState
    kind: str
    message: str
    retryable: bool


class Job(BaseModel):
    id: str
    state: JobState = JobState.CREATED
    brief: Brief
    provider: str
    video_model: str
    video_params: dict[str, str] = {}
    llm: str = "claude"
    strategy: Strategy | None = None
    storyboard: Storyboard | None = None
    attempts: list[Attempt] = []
    final_video: str | None = None
    error: JobError | None = None
    events: list[Event] = []
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)
