"""Command line entry point: `aco run`, `aco resume`, `aco status`, `aco list`."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated, TypeVar

import typer
from pydantic import BaseModel, ValidationError

from .config import Settings
from .errors import PermanentError
from .llm.base import LLM
from .llm.claude import ClaudeLLM
from .llm.recorded import RecordingLLM, ReplayLLM
from .models import Brief, Job, JobState, Storyboard
from .pipeline import Pipeline
from .post.assemble import finish
from .providers.base import VideoProvider
from .providers.higgsfield import HiggsfieldProvider
from .providers.mock import MockProvider
from .qa.creative import DIMENSIONS
from .store import JobNotFound, JobStore

M = TypeVar("M", bound=BaseModel)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Turn a marketing brief into a short vertical video ad.",
)


def _provider(job: Job) -> VideoProvider:
    if job.provider == "mock":
        return MockProvider()
    if job.provider == "higgsfield":
        return HiggsfieldProvider(job.video_params)
    raise typer.BadParameter(f"unknown provider '{job.provider}'")


def _llm(job: Job, store: JobStore, settings: Settings) -> LLM:
    if job.llm == "recorded":
        return ReplayLLM(settings.fixtures_dir)
    claude = ClaudeLLM(settings.llm_model, settings.llm_effort)
    return RecordingLLM(claude, store.job_dir(job.id) / "llm")


def _pipeline(job: Job, store: JobStore, settings: Settings) -> Pipeline:
    finisher = partial(finish, size=(settings.final_width, settings.final_height))
    return Pipeline(store, _provider(job), settings, _llm(job, store, settings), finisher)


def _read(model: type[M], path: Path) -> M:
    try:
        return model.model_validate_json(path.read_text())
    except (OSError, ValidationError) as exc:
        raise typer.BadParameter(f"{path} is not a valid {model.__name__}: {exc}") from exc


def _load(store: JobStore, job_id: str) -> Job:
    try:
        return store.load(job_id)
    except JobNotFound:
        raise typer.BadParameter(f"no job '{job_id}' in {store.root}") from None


def _show(job: Job, store: JobStore) -> None:
    typer.echo(f"job {job.id}  {job.state.value}  ({job.provider}, {job.video_model})")
    if job.strategy:
        typer.echo(f"  angle       {job.strategy.selection.selected}")
    if job.storyboard:
        board = job.storyboard
        typer.echo(f"  storyboard  {len(board.scenes)} scenes, {board.total_seconds}s")
    for attempt in job.attempts:
        line = f"  attempt {attempt.number}  provider job {attempt.provider_job_id or '-'}"
        line += f"  status {attempt.provider_status or '-'}"
        if attempt.technical:
            qa = attempt.technical
            line += f"  {qa.resolution} {qa.aspect_ratio} {qa.duration}s"
        if attempt.passed is not None and not attempt.error:
            problems = "; ".join(attempt.qa_problems)
            line += "  QA passed" if attempt.passed else f"  QA failed: {problems}"
        if attempt.error:
            line += f"  error: {attempt.error}"
        typer.echo(line)
        if attempt.creative:
            scores = "  ".join(
                f"{name} {getattr(attempt.creative, name).score}" for name in DIMENSIONS
            )
            typer.echo(f"    creative  {scores}")
            for defect in attempt.creative.defects:
                typer.echo(f"    defect    {defect}")
    if job.final_video:
        typer.echo(f"  video  {store.job_dir(job.id) / job.final_video}")
    if job.error:
        typer.echo(f"  failed in {job.error.stage.value} ({job.error.kind}): {job.error.message}")
        # An unconfirmed submit names its own two ways forward; a plain resume would only stop.
        if job.error.kind != "submit_unconfirmed":
            typer.echo(f"  next   aco resume {job.id}")


def _finish(job: Job, store: JobStore) -> None:
    _show(job, store)
    raise typer.Exit(0 if job.state == JobState.FINALIZED else 1)


@app.command()
def run(
    brief: Annotated[Path, typer.Option(help="Brief JSON file.")] = Path("briefs/nomadguard.json"),
    storyboard: Annotated[
        Path | None, typer.Option(help="Use this storyboard JSON instead of planning one.")
    ] = None,
    provider: Annotated[str, typer.Option(help="Video provider: higgsfield or mock.")] = (
        "higgsfield"
    ),
    model: Annotated[str | None, typer.Option(help="Video model id.")] = None,
    param: Annotated[
        list[str] | None,
        typer.Option(help="Extra model setting as name=value, for example draft=true."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="No keys, no spend: recorded answers and a test clip."),
    ] = False,
) -> None:
    """Create a job from a brief and run it to a finished video."""
    settings = Settings.from_env(video_model=model)
    store = JobStore(settings.runs_dir)
    try:
        video_params = dict(item.split("=", 1) for item in param or [])
    except ValueError:
        raise typer.BadParameter("--param takes name=value") from None
    job = store.create(
        _read(Brief, brief),
        "mock" if dry_run else provider,
        settings.video_model,
        _read(Storyboard, storyboard) if storyboard else None,
        llm="recorded" if dry_run else "claude",
        video_params=video_params,
    )
    # Shown first: a run can wait many minutes, and an interrupted one is resumed by this id.
    typer.echo(f"job {job.id} started (if interrupted: aco resume {job.id})")
    _finish(_pipeline(job, store, settings).run(job), store)


@app.command()
def resume(
    job_id: str,
    provider_job: Annotated[
        str | None,
        typer.Option(help="After an unconfirmed submit: continue with this provider job."),
    ] = None,
    resubmit: Annotated[
        bool,
        typer.Option(
            "--resubmit", help="After an unconfirmed submit: nothing arrived, send again."
        ),
    ] = False,
) -> None:
    """Continue a job that failed, timed out or was interrupted."""
    settings = Settings.from_env()
    store = JobStore(settings.runs_dir)
    job = _load(store, job_id)
    pipeline = _pipeline(job, store, settings)
    if provider_job or resubmit:
        try:
            pipeline.settle_submit(job, provider_job)
        except PermanentError as exc:
            raise typer.BadParameter(str(exc)) from None
    _finish(pipeline.run(job), store)


@app.command()
def status(job_id: str) -> None:
    """Show where a job is and what happened to it."""
    store = JobStore(Settings.from_env().runs_dir)
    job = _load(store, job_id)
    _show(job, store)
    for event in job.events:
        typer.echo(f"  {event.at:%H:%M:%S}  {event.state.value:<10}  {event.message}")


@app.command(name="list")
def list_jobs() -> None:
    """List every job in the runs folder."""
    store = JobStore(Settings.from_env().runs_dir)
    for job in store.list():
        typer.echo(f"{job.id}  {job.state.value:<10}  {job.provider}  {job.video_model}")
