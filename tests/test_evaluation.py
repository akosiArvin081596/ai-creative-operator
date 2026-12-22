"""Finishing and creative QA, run for real on a small clip with a scripted reviewer."""

from functools import partial

import pytest
from PIL import Image, ImageStat

from conftest import FINAL, SMALL, ScriptedLLM
from creative_operator.models import CreativeQA, JobState, Score
from creative_operator.pipeline import Pipeline
from creative_operator.post.assemble import finish
from creative_operator.providers.mock import MockProvider


def make_review(score: int, changes: str = "", defects: tuple[str, ...] = ()) -> CreativeQA:
    given = Score(score=score, evidence="seen at 0.7s")
    return CreativeQA(
        defects=list(defects),
        realism=given,
        visual_consistency=given,
        brief_adherence=given,
        hook_strength=given,
        advertising_quality=given,
        summary="",
        prompt_changes=changes,
    )


def test_a_good_take_is_finished_to_the_delivery_format_and_reviewed_on_ten_frames(
    store, settings, brief, storyboard
):
    reviewer = ScriptedLLM(make_review(8))
    pipeline = Pipeline(
        store, MockProvider(size=SMALL), settings, reviewer, partial(finish, size=FINAL)
    )

    job = pipeline.run(store.create(brief, "mock", "kling3_0", storyboard))

    assert job.state == JobState.FINALIZED, job.events[-1].message
    assert job.final_video == "attempt-1-final.mp4"
    technical = job.attempts[0].technical
    assert (technical.resolution, technical.fps, technical.pixel_format) == (
        "270x480",
        30.0,
        "yuv420p",
    )
    assert technical.video_codec == "h264"
    assert technical.has_audio

    # The overlays are judged on the frames themselves: 0.7s is under the hook caption,
    # 6.4s is a scene with no caption, 11.8s is under the end card.
    frames = reviewer.images[0]
    assert len(frames) == 10
    hook, plain, card = frames[1], frames[6], frames[9]
    assert white_pixels(hook, 0.61, 0.75) > 10 * white_pixels(plain, 0.61, 0.75) + 300
    assert brightness(card, 0.88, 1.0) < 0.4 * brightness(plain, 0.88, 1.0)
    assert white_pixels(card, 0.70, 0.80) > 10 * white_pixels(plain, 0.70, 0.80) + 300
    # The end card must not darken the part of the frame that holds the closing face.
    assert brightness(card, 0.30, 0.40) > 0.85 * brightness(plain, 0.30, 0.40)


def band(frame, top: float, bottom: float) -> Image.Image:
    image = Image.open(frame).convert("L")
    width, height = image.size
    return image.crop((0, int(height * top), width, int(height * bottom)))


def white_pixels(frame, top: float, bottom: float) -> int:
    return sum(band(frame, top, bottom).histogram()[241:])


def brightness(frame, top: float, bottom: float) -> float:
    return ImageStat.Stat(band(frame, top, bottom)).mean[0]


def test_a_review_on_the_wrong_scale_is_sent_back_instead_of_passing_everything(
    store, settings, brief, storyboard
):
    reviewer = ScriptedLLM(make_review(80), make_review(8))

    job = Pipeline(store, MockProvider(size=SMALL), settings, reviewer).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FINALIZED
    assert "scores run from 1 to 10" in reviewer.prompts[1]
    assert job.attempts[0].creative.realism.score == 8


def test_a_low_creative_score_regenerates_once_with_the_reviewers_notes_then_rejects(
    store, settings, brief, storyboard
):
    provider = MockProvider(size=SMALL)
    reviewer = ScriptedLLM(make_review(4, "Keep the coat camel in every shot."), make_review(5))

    job = Pipeline(store, provider, settings, reviewer).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.REJECTED
    assert provider.generate_calls == 2
    assert "Keep the coat camel in every shot." in job.attempts[1].prompt
    assert job.attempts[1].qa_problems[0] == "realism scored 5, below the minimum of 6"
    assert (store.job_dir(job.id) / job.final_video).is_file()


@pytest.mark.parametrize(
    ("defects", "notes"),
    [
        (("the coat changes colour at 8.2s",), "avoid the coat changes colour at 8.2s"),
        ((), "improve realism: seen at 0.7s"),
    ],
    ids=["defects listed", "nothing written"],
)
def test_a_failed_review_without_notes_is_never_asked_again_and_its_faults_become_the_notes(
    store, settings, brief, storyboard, defects, notes
):
    """Asking again would let the reviewer raise its scores; an identical prompt would be waste."""
    reviewer = ScriptedLLM(make_review(5, defects=defects), make_review(8))

    job = Pipeline(store, MockProvider(size=SMALL), settings, reviewer).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FINALIZED
    assert [attempt.passed for attempt in job.attempts] == [False, True]
    assert len(reviewer.prompts) == 2
    assert notes in job.attempts[1].prompt
