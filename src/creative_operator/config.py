"""Runtime settings. Each field can be set with an ACO_<FIELD> environment variable."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    runs_dir: Path = Path("runs")
    fixtures_dir: Path = Path("fixtures/nomadguard")
    llm_model: str = "claude-opus-5-6"
    llm_effort: str = "high"
    video_model: str = "kling3_0"
    max_attempts: int = 2
    max_credits: float = 60.0
    poll_interval: float = 10.0
    poll_timeout: float = 1200.0
    retry_attempts: int = 3
    retry_base_delay: float = 2.0
    min_width: int = 720
    min_height: int = 1280
    final_width: int = 1080
    final_height: int = 1920
    min_score: int = 6
    min_mean_score: float = 7.0

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        values: dict[str, object] = {}
        for name in cls.model_fields:
            raw = os.environ.get(f"ACO_{name.upper()}")
            if raw is not None:
                values[name] = raw
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)
