"""Job persistence: one folder per job, holding job.json and the job's media files."""

from __future__ import annotations

import os
import secrets
from datetime import datetime
from pathlib import Path

from .models import Brief, Job, Storyboard, now


class JobNotFound(Exception):
    pass


class JobStore:
    def __init__(self, root: Path):
        self.root = root

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def create(
        self,
        brief: Brief,
        provider: str,
        video_model: str,
        storyboard: Storyboard | None = None,
        llm: str = "claude",
        video_params: dict[str, str] | None = None,
    ) -> Job:
        job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        job = Job(
            id=job_id,
            brief=brief,
            provider=provider,
            video_model=video_model,
            video_params=video_params or {},
            llm=llm,
            storyboard=storyboard,
        )
        self.save(job)
        return job

    def save(self, job: Job) -> None:
        job.updated_at = now()
        folder = self.job_dir(job.id)
        folder.mkdir(parents=True, exist_ok=True)
        # Write-then-rename, so a crash mid-write never leaves a half-written job.json.
        temp = folder / "job.json.tmp"
        temp.write_text(job.model_dump_json(indent=2))
        os.replace(temp, folder / "job.json")

    def load(self, job_id: str) -> Job:
        path = self.job_dir(job_id) / "job.json"
        if not path.is_file():
            raise JobNotFound(job_id)
        return Job.model_validate_json(path.read_text())

    def list(self) -> list[Job]:
        if not self.root.is_dir():
            return []
        jobs = [self.load(path.parent.name) for path in self.root.glob("*/job.json")]
        return sorted(jobs, key=lambda job: job.created_at)
