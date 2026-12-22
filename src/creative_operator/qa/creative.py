"""Creative QA: a vision model reviews frames of the finished ad; the pass rule lives in code."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..config import Settings
from ..errors import PermanentError
from ..llm.base import LLM, ask_checked
from ..models import CreativeQA, Job

DIMENSIONS = (
    "realism",
    "visual_consistency",
    "brief_adherence",
    "hook_strength",
    "advertising_quality",
)
# The first seconds decide whether anyone keeps watching, so half the frames come from there.
HOOK_TIMES = (0.1, 0.7, 1.4, 2.1, 2.8)
LATER_FRAMES = 5

SYSTEM = """\
You are a strict creative QA reviewer for paid social video ads.
You are shown still frames sampled in order from one finished vertical ad. You cannot hear the \
audio or see motion between frames, so judge only what the frames show, and say so when that \
limits a judgment.

First list the visible defects: distorted hands or faces, garbled lettering or signage, the \
protagonist's identity or wardrobe changing between frames, impossible objects, captions that \
cover a face or are cut off, text outside the central safe area. An empty list is allowed.

Then score each dimension from 1 to 10, with one sentence of evidence that cites frame times:
- realism: do the frames look like live-action footage?
- visual_consistency: the same person, wardrobe, place and colour grade throughout?
- brief_adherence: does the ad carry the brief's core message for its audience?
- hook_strength: would the first 2 to 3 seconds stop a scroll and set up the problem?
- advertising_quality: does it read as one finished ad from a premium brand, not as unrelated \
clips joined together?

Be critical. 7 means good enough to publish, 5 is mediocre, 9 or more is exceptional.
prompt_changes: if the video should be generated again, the specific changes to make to the \
video prompt; otherwise an empty string."""


def frame_times(duration: float) -> list[float]:
    hook = [time for time in HOOK_TIMES if time < duration]
    start, end = HOOK_TIMES[-1], duration - 0.2
    step = (end - start) / LATER_FRAMES
    later = [round(start + step * number, 2) for number in range(1, LATER_FRAMES + 1)]
    return hook + [time for time in later if time > start]


def extract_frames(video: Path, times: list[float], folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for number, time in enumerate(times, 1):
        frame = folder / f"frame-{number:02d}-{time:05.2f}s.jpg"
        command = [
            "ffmpeg", "-v", "error", "-y", "-ss", f"{time:.2f}", "-i", str(video),
            "-frames:v", "1", "-vf", "scale=540:-2", "-q:v", "3", str(frame),
        ]  # fmt: skip
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise PermanentError(
                "ffmpeg was not found; install ffmpeg", kind="environment"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise PermanentError(
                f"could not read a frame at {time}s: {exc.stderr.strip()[-200:]}", kind="frames"
            ) from exc
        if frame.is_file():
            frames.append(frame)
    return frames


def review(llm: LLM, video: Path, duration: float, job: Job, folder: Path) -> CreativeQA:
    times = frame_times(duration)
    frames = extract_frames(video, times, folder)
    board = job.storyboard
    assert board is not None
    labels = ", ".join(f"frame {n} = {time}s" for n, time in enumerate(times[: len(frames)], 1))
    prompt = (
        f"The {len(frames)} frames above are from a {duration:.1f}-second ad: {labels}.\n\n"
        f"The brief:\n{job.brief.model_dump_json(indent=2)}\n\n"
        "What the ad was meant to show:\n"
        + "\n".join(
            f"- scene {n} ({scene.duration}s): {scene.description} Caption: '{scene.caption}'"
            for n, scene in enumerate(board.scenes, 1)
        )
        + f"\n- end card: '{board.end_card.headline}' with the button '{board.end_card.cta}'"
    )
    return ask_checked(
        llm, CreativeQA, system=SYSTEM, prompt=prompt, images=frames, check=scale_problems
    )


def scale_problems(qa: CreativeQA) -> list[str]:
    """Scores on another scale would pass or fail everything.

    This is the only rule a review is sent back for. It says nothing about the pass marks: a
    reviewer that knows them can turn a fail into a pass by raising its scores.
    """
    return [
        f"the {dimension} score is {getattr(qa, dimension).score}; scores run from 1 to 10"
        for dimension in DIMENSIONS
        if not 1 <= getattr(qa, dimension).score <= 10
    ]


def retake_notes(qa: CreativeQA) -> str:
    """What the next take should change, so a failed take is never followed by the same prompt.

    The reviewer's own instructions when it gave any, otherwise the faults it listed, and last
    its weakest score, which always exists.
    """
    if qa.prompt_changes.strip():
        return qa.prompt_changes.strip()
    if qa.defects:
        return "avoid " + "; ".join(qa.defects)
    weakest = min(DIMENSIONS, key=lambda dimension: getattr(qa, dimension).score)
    evidence = getattr(qa, weakest).evidence
    return qa.summary.strip() or f"improve {weakest.replace('_', ' ')}: {evidence}"


def creative_problems(qa: CreativeQA, settings: Settings) -> list[str]:
    """The pass rule. The model gives scores; code decides what counts as good enough."""
    scores = {dimension: getattr(qa, dimension).score for dimension in DIMENSIONS}
    problems = [
        f"{dimension} scored {score}, below the minimum of {settings.min_score}"
        for dimension, score in scores.items()
        if score < settings.min_score
    ]
    mean = sum(scores.values()) / len(scores)
    if mean < settings.min_mean_score:
        problems.append(f"mean score {mean:.1f} is below {settings.min_mean_score:g}")
    return problems
