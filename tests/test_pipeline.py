"""The failure paths that cost money or lose work if they go wrong."""

import pytest

from conftest import SMALL
from creative_operator.models import JobState
from creative_operator.pipeline import Pipeline
from creative_operator.providers.mock import MockProvider


class InterruptedProvider(MockProvider):
    """Accepts the job, then the process is killed while waiting for the video."""

    def get_status(self, job_id):
        raise KeyboardInterrupt


def test_resume_after_a_crash_polls_the_saved_job_and_never_submits_twice(
    store, settings, brief, storyboard
):
    job = store.create(brief, "mock", "kling3_0", storyboard)
    with pytest.raises(KeyboardInterrupt):
        Pipeline(store, InterruptedProvider(size=SMALL), settings).run(job)

    on_disk = store.load(job.id)
    assert on_disk.state == JobState.GENERATING
    assert on_disk.attempts[0].provider_job_id == "mock-1"

    fresh_process = MockProvider(size=SMALL)
    resumed = Pipeline(store, fresh_process, settings).run(on_disk)

    assert resumed.state == JobState.FINALIZED
    assert fresh_process.generate_calls == 0
    assert len(resumed.attempts) == 1
    assert (store.job_dir(job.id) / resumed.final_video).is_file()


def test_transient_errors_are_retried_with_backoff(store, settings, brief, storyboard):
    provider = MockProvider(submit_failures=2, size=SMALL)
    waits: list[float] = []

    job = Pipeline(store, provider, settings, sleep=waits.append).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FINALIZED
    assert provider.generate_calls == 3
    assert waits == [1, 2]


def test_a_refused_prompt_stops_the_job_without_retrying(store, settings, brief, storyboard):
    provider = MockProvider(outcomes=["nsfw"], size=SMALL)

    job = Pipeline(store, provider, settings).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FAILED
    assert job.error.kind == "content_policy"
    assert job.error.stage == JobState.GENERATING
    assert not job.error.retryable
    assert provider.generate_calls == 1
    assert "nsfw" in job.attempts[0].error


def test_the_credit_ceiling_stops_the_job_before_anything_is_submitted(
    store, settings, brief, storyboard
):
    provider = MockProvider(cost=40, size=SMALL)
    settings.max_credits = 30

    job = Pipeline(store, provider, settings).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FAILED
    assert job.error.kind == "budget"
    assert provider.generate_calls == 0


def test_failed_qa_regenerates_once_then_rejects_and_keeps_the_asset(
    store, settings, brief, storyboard
):
    landscape = MockProvider(size=(320, 180))

    job = Pipeline(store, landscape, settings).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.REJECTED
    assert landscape.generate_calls == 2
    assert [attempt.passed for attempt in job.attempts] == [False, False]
    assert "aspect ratio is 16:9" in job.attempts[-1].technical.problems[0]
    assert (store.job_dir(job.id) / job.final_video).is_file()
