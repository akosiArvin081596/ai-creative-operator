"""The job state machine. Each step is saved before the next begins, so a run can stop anywhere
and `run()` picks it up again from job.json."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from .config import Settings
from .errors import PermanentError, PipelineError, PollTimeout, with_retries
from .llm.base import LLM
from .models import Attempt, Event, Job, JobError, JobState, Storyboard, TechnicalQA, now
from .providers.base import GenerationRequest, ProviderState, ProviderStatus, VideoProvider
from .qa.creative import creative_problems, retake_notes, review
from .qa.technical import check_video
from .stages.prompt_builder import build_prompt
from .stages.storyboard import plan_storyboard, storyboard_problems
from .stages.strategy import plan_strategy
from .store import JobStore

T = TypeVar("T")
SUBMITTING = "submitting"
# (raw video, destination, storyboard, brand name, probe of the raw video)
Finisher = Callable[[Path, Path, Storyboard, str, TechnicalQA], object]


class Pipeline:
    def __init__(
        self,
        store: JobStore,
        provider: VideoProvider,
        settings: Settings,
        llm: LLM | None = None,
        finisher: Finisher | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.store = store
        self.provider = provider
        self.settings = settings
        self.llm = llm
        self.finisher = finisher
        self.sleep = sleep
        self.clock = clock

    def run(self, job: Job) -> Job:
        """Advance the job as far as it will go. Safe to call again after a crash or a failure."""
        if job.state in (JobState.FINALIZED, JobState.REJECTED):
            return job
        try:
            if job.state == JobState.FAILED:
                stage = job.error.stage if job.error else JobState.PLANNING
                job.error = None
                self._move(job, stage, "resumed")
            if job.state == JobState.CREATED:
                self._move(job, JobState.PLANNING, "planning started")
            if job.state == JobState.PLANNING:
                self._plan(job)
            while job.state in (JobState.GENERATING, JobState.EVALUATING):
                if job.state == JobState.GENERATING:
                    self._generate(job)
                else:
                    self._evaluate(job)
        except PipelineError as exc:
            job.error = JobError(
                stage=job.state, kind=exc.kind, message=str(exc), retryable=exc.retryable
            )
            self._move(job, JobState.FAILED, f"{exc.kind}: {exc}")
        return job

    def _plan(self, job: Job) -> None:
        if job.storyboard is None:
            llm, brief = self.llm, job.brief
            if llm is None:
                raise PermanentError(
                    "this job has no storyboard and no language model is configured",
                    kind="configuration",
                )
            if job.strategy is None:
                job.strategy = self._retry(lambda: plan_strategy(llm, brief))
                # Saved on its own, so a failure while storyboarding does not redo the strategy.
                self._note(job, f"strategy ready, selected: {job.strategy.selection.selected}")
            strategy = job.strategy
            job.storyboard = self._retry(lambda: plan_storyboard(llm, brief, strategy))
        board = self._usable_storyboard(job)
        self._move(
            job,
            JobState.GENERATING,
            f"storyboard ready: {len(board.scenes)} scenes, {board.total_seconds}s",
        )

    def settle_submit(self, job: Job, provider_job_id: str | None) -> None:
        """A person's answer to an unconfirmed submit: adopt the provider's job, or submit again."""
        attempt = job.attempts[-1] if job.attempts else None
        if attempt is None or attempt.provider_job_id or attempt.provider_status != SUBMITTING:
            raise PermanentError("this job has no unconfirmed submit", kind="configuration")
        if provider_job_id:
            # Asked before anything is saved: a mistyped id raises here and can be given again.
            self._retry(lambda: self.provider.get_status(provider_job_id))
        attempt.provider_job_id = provider_job_id
        attempt.provider_status = "submitted" if provider_job_id else None
        answer = f"adopted provider job {provider_job_id}" if provider_job_id else "will resubmit"
        self._note(job, f"attempt {attempt.number}: {answer}")

    def _generate(self, job: Job) -> None:
        attempt = self._open_attempt(job)
        if attempt.provider_job_id is None:
            request = self._request(job, attempt)
            # Marked before the call. If the process dies inside it, the provider may hold a take
            # that is already paid for, and a resume must not send another one on its own.
            attempt.provider_status = SUBMITTING
            self.store.save(job)
            try:
                attempt.provider_job_id = self._retry(lambda: self.provider.generate(request))
            except PipelineError as exc:
                if exc.kind == "submit_unconfirmed":
                    raise self._unconfirmed(job, str(exc)) from exc
                # A definite rejection: nothing was accepted, so a resume may submit again.
                attempt.provider_status = None
                raise
            attempt.provider_status = "submitted"
            # Saved before the first poll: from here a crash resumes this job, it never pays twice.
            self.store.save(job)

        status = self._wait(job, attempt)
        if status.state == ProviderState.FAILED:
            attempt.error = f"the provider job ended as '{status.detail}'"
            attempt.passed = False
            attempt.finished_at = now()
            self.store.save(job)
            if status.permanent:
                raise PermanentError(
                    f"the provider refused the prompt ({status.detail}); the same prompt would be "
                    "refused again. Edit the storyboard in job.json, then resume",
                    kind="content_policy",
                )
            if attempt.number >= self.settings.max_attempts:
                raise PermanentError(
                    f"generation failed on all {attempt.number} attempts; "
                    f"last provider status: {status.detail}",
                    kind="provider_failed",
                )
            self._note(job, f"attempt {attempt.number} failed at the provider; trying again")
            return

        job_id = attempt.provider_job_id
        dest = self.store.job_dir(job.id) / f"attempt-{attempt.number}-raw.mp4"
        self._retry(lambda: self.provider.get_result(job_id, dest))
        attempt.raw_video = dest.name
        self._move(job, JobState.EVALUATING, f"attempt {attempt.number} downloaded")

    def _open_attempt(self, job: Job) -> Attempt:
        """Return the attempt still in flight, or start the next one if the budget allows it."""
        last = job.attempts[-1] if job.attempts else None
        if last and last.passed is None and last.error is None:
            if last.provider_job_id:
                return last
            if last.provider_status == SUBMITTING:
                raise self._unconfirmed(job, "the job stopped while the take was being submitted")
            # It never reached the provider. Rebuilt from scratch, so an edited storyboard and
            # the credit ceiling apply to what is sent now.
            job.attempts.pop()
        number = len(job.attempts) + 1
        if number > self.settings.max_attempts:
            raise PermanentError(
                f"all {self.settings.max_attempts} attempts are used (ACO_MAX_ATTEMPTS)",
                kind="attempts_exhausted",
            )
        board = self._usable_storyboard(job)
        # A take that failed creative review passes the reviewer's corrections to the next one.
        reviewed = next((a.creative for a in reversed(job.attempts) if a.creative), None)
        notes = retake_notes(reviewed) if reviewed else ""
        attempt = Attempt(
            number=number,
            model=job.video_model,
            prompt=build_prompt(board, job.brief.aspect_ratio, job.video_model, notes),
            duration=board.total_seconds,
        )
        request = self._request(job, attempt)
        cost = self._retry(lambda: self.provider.estimate_cost(request))
        attempt.estimated_credits = cost
        used = sum(a.estimated_credits or 0 for a in job.attempts if a.provider_job_id)
        if used + cost > self.settings.max_credits:
            raise PermanentError(
                f"attempt {number} is estimated at {cost:g} credits; with {used:g} already used "
                f"that passes the ceiling of {self.settings.max_credits:g} (ACO_MAX_CREDITS)",
                kind="budget",
            )
        job.attempts.append(attempt)
        self.store.save(job)
        return attempt

    def _wait(self, job: Job, attempt: Attempt) -> ProviderStatus:
        job_id = attempt.provider_job_id
        assert job_id is not None
        deadline = self.clock() + self.settings.poll_timeout
        while True:
            status = self._retry(lambda: self.provider.get_status(job_id))
            if status.detail != attempt.provider_status:
                attempt.provider_status = status.detail
                self.store.save(job)
            if status.state != ProviderState.RUNNING:
                return status
            if self.clock() >= deadline:
                raise PollTimeout(
                    f"provider job {job_id} was still running after "
                    f"{self.settings.poll_timeout:g}s. It may yet finish: run "
                    f"`aco resume {job.id}` to keep waiting without paying again"
                )
            self.sleep(self.settings.poll_interval)

    def _evaluate(self, job: Job) -> None:
        attempt = job.attempts[-1]
        settings, brief, board = self.settings, job.brief, job.storyboard
        assert board is not None
        folder = self.store.job_dir(job.id)
        width, height = (int(part) for part in brief.aspect_ratio.split(":"))

        def check(path, min_width: int, min_height: int):
            return check_video(
                path,
                min_seconds=brief.min_seconds,
                max_seconds=brief.max_seconds,
                min_width=min_width,
                min_height=min_height,
                aspect=(width, height),
            )

        # The raw file is checked first: a broken download is not worth finishing or reviewing.
        video = folder / (attempt.raw_video or "")
        technical = check(video, settings.min_width, settings.min_height)
        if technical.valid and self.finisher:
            video = folder / f"attempt-{attempt.number}-final.mp4"
            self.finisher(folder / (attempt.raw_video or ""), video, board, brief.brand, technical)
            technical = check(video, settings.final_width, settings.final_height)
        attempt.technical = technical
        attempt.final_video = video.name
        attempt.qa_problems = list(technical.problems)

        llm = self.llm
        if technical.valid and llm:
            frames = folder / f"attempt-{attempt.number}-frames"
            duration = technical.duration or float(board.total_seconds)
            attempt.creative = self._retry(lambda: review(llm, video, duration, job, frames))
            attempt.qa_problems = creative_problems(attempt.creative, settings)
        elif technical.valid:
            self._note(job, "creative QA skipped: no language model is configured")

        attempt.passed = not attempt.qa_problems
        attempt.finished_at = now()
        # The latest take stays on the job whatever happens next, so a rejected one, or one whose
        # retry the credit ceiling refuses, can still be found and looked at.
        job.final_video = attempt.final_video
        reasons = "; ".join(attempt.qa_problems)
        if attempt.passed:
            self._move(job, JobState.FINALIZED, f"attempt {attempt.number} passed QA")
        elif attempt.number < settings.max_attempts:
            self._move(
                job,
                JobState.GENERATING,
                f"attempt {attempt.number} failed QA ({reasons}); generating again",
            )
        else:
            self._move(job, JobState.REJECTED, f"attempt {attempt.number} failed QA ({reasons})")

    def _usable_storyboard(self, job: Job) -> Storyboard:
        """Checked before planning ends and before every take: job.json can be edited by hand."""
        board = job.storyboard
        assert board is not None
        problems = storyboard_problems(board, job.brief)
        if problems:
            raise PermanentError(
                "the storyboard is not usable: " + "; ".join(problems), kind="invalid_storyboard"
            )
        return board

    def _unconfirmed(self, job: Job, reason: str) -> PermanentError:
        return PermanentError(
            f"{reason}. The provider may hold a take that is already paid for, so this job will "
            f"not submit again by itself. Look at the provider's job list, then run "
            f"`aco resume {job.id} --provider-job <id>` to continue with that take, or "
            f"`aco resume {job.id} --resubmit` if the provider has none",
            kind="submit_unconfirmed",
        )

    def _request(self, job: Job, attempt: Attempt) -> GenerationRequest:
        return GenerationRequest(
            model=attempt.model,
            prompt=attempt.prompt,
            duration=attempt.duration,
            aspect_ratio=job.brief.aspect_ratio,
        )

    def _retry(self, call: Callable[[], T]) -> T:
        return with_retries(
            call,
            attempts=self.settings.retry_attempts,
            base_delay=self.settings.retry_base_delay,
            sleep=self.sleep,
        )

    def _move(self, job: Job, state: JobState, message: str) -> None:
        job.state = state
        self._note(job, message)

    def _note(self, job: Job, message: str) -> None:
        job.events.append(Event(state=job.state, message=message))
        self.store.save(job)
