"""Finishing and creative QA, run for real on a small clip with a scripted reviewer."""

from functools import partial

from conftest import FINAL, SMALL, ScriptedLLM
from creative_operator.models import CreativeQA, JobState, Score
from creative_operator.pipeline import Pipeline
from creative_operator.post.assemble import finish
from creative_operator.providers.mock import MockProvider


def make_review(score: int, changes: str = "") -> CreativeQA:
    given = Score(score=score, evidence="seen at 0.7s")
    return CreativeQA(
        defects=[],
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
    folder = store.job_dir(job.id)
    assert job.final_video == "attempt-1-final.mp4"
    technical = job.attempts[0].technical
    assert (technical.resolution, technical.fps, technical.pixel_format) == (
        "270x480",
        30.0,
        "yuv420p",
    )
    assert technical.video_codec == "h264"
    assert technical.has_audio
    # Scene 2 has no caption; scene 3's caption shows until the end card takes over.
    assert {path.name for path in (folder / "overlays").iterdir()} == {
        "caption-1.png",
        "caption-3.png",
        "end-card.png",
    }
    assert len(reviewer.images[0]) == 10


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
