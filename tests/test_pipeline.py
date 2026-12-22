"""The failure paths that cost money or lose work if they go wrong."""

import pytest

from conftest import SMALL
from creative_operator.errors import PermanentError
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


class UnclearSubmitProvider(MockProvider):
    """The provider may have accepted the job, but the caller never learns its id."""

    def __init__(self, failure, **kwargs):
        super().__init__(**kwargs)
        self.failure = failure

    def generate(self, request):
        self.generate_calls += 1
        raise self.failure


@pytest.mark.parametrize(
    "failure",
    [PermanentError("the submit timed out", kind="submit_unconfirmed"), KeyboardInterrupt()],
    ids=["outcome unknown", "process killed mid-submit"],
)
def test_an_unconfirmed_submit_is_never_sent_again_until_a_person_settles_it(
    store, settings, brief, storyboard, failure
):
    job = store.create(brief, "mock", "kling3_0", storyboard)
    first = UnclearSubmitProvider(failure, size=SMALL)
    try:
        Pipeline(store, first, settings).run(job)
    except KeyboardInterrupt:
        pass

    resumed_process = MockProvider(size=SMALL)
    pipeline = Pipeline(store, resumed_process, settings)
    stopped = pipeline.run(store.load(job.id))

    assert stopped.state == JobState.FAILED
    assert stopped.error.kind == "submit_unconfirmed"
    assert "--provider-job" in stopped.error.message
    assert first.generate_calls == 1
    assert resumed_process.generate_calls == 0

    pipeline.settle_submit(stopped, "job-found-at-the-provider")
    finished = pipeline.run(stopped)

    assert finished.state == JobState.FINALIZED
    assert resumed_process.generate_calls == 0
    assert finished.attempts[0].provider_job_id == "job-found-at-the-provider"


class StrictProvider(MockProvider):
    """Like the real provider, it does not know a job id it never issued."""

    def get_status(self, job_id):
        if job_id != "mock-1":
            raise PermanentError("Job not found", kind="provider_request")
        return super().get_status(job_id)


def unconfirmed_job(store, settings, brief, storyboard):
    failure = PermanentError("the submit timed out", kind="submit_unconfirmed")
    job = store.create(brief, "mock", "kling3_0", storyboard)
    return Pipeline(store, UnclearSubmitProvider(failure), settings).run(job)


def test_a_mistyped_provider_job_id_is_refused_and_can_be_given_again(
    store, settings, brief, storyboard
):
    job = unconfirmed_job(store, settings, brief, storyboard)
    pipeline = Pipeline(store, StrictProvider(size=SMALL), settings)

    with pytest.raises(PermanentError, match="Job not found"):
        pipeline.settle_submit(job, "mock-l")
    assert store.load(job.id).attempts[0].provider_job_id is None

    pipeline.settle_submit(job, "mock-1")
    assert pipeline.run(job).state == JobState.FINALIZED


def test_resubmit_sends_the_take_once_more_and_only_once(store, settings, brief, storyboard):
    job = unconfirmed_job(store, settings, brief, storyboard)
    provider = MockProvider(size=SMALL)
    pipeline = Pipeline(store, provider, settings)

    pipeline.settle_submit(job, None)
    finished = pipeline.run(job)

    assert finished.state == JobState.FINALIZED
    assert provider.generate_calls == 1
    assert len(finished.attempts) == 1


def test_a_take_that_never_reached_the_provider_is_rebuilt_on_resume(
    store, settings, brief, storyboard
):
    """So an edited storyboard is the one sent, and the credit ceiling is checked again."""
    rejected = UnclearSubmitProvider(PermanentError("bad parameter", kind="provider_request"))
    job = Pipeline(store, rejected, settings).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )
    assert job.error.kind == "provider_request"

    job.storyboard.scenes[0].video_prompt = "She reads the board and breathes out."
    provider = MockProvider(cost=40, size=SMALL)
    fixed = Pipeline(store, provider, settings).run(job)

    assert fixed.state == JobState.FINALIZED
    assert len(fixed.attempts) == 1
    assert "She reads the board and breathes out." in fixed.attempts[0].prompt
    assert fixed.attempts[0].estimated_credits == 40


def test_a_poll_timeout_leaves_the_job_resumable_without_paying_again(
    store, settings, brief, storyboard
):
    settings.poll_timeout = 0
    slow = MockProvider(never_finishes=True, size=SMALL)
    job = Pipeline(store, slow, settings).run(store.create(brief, "mock", "kling3_0", storyboard))

    assert job.state == JobState.FAILED
    assert (job.error.kind, job.error.retryable) == ("timeout", True)

    later = MockProvider(size=SMALL)
    resumed = Pipeline(store, later, settings).run(store.load(job.id))

    assert resumed.state == JobState.FINALIZED
    assert slow.generate_calls == 1
    assert later.generate_calls == 0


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

    # The error says to edit the storyboard and resume. An edit that breaks the rules must be
    # caught before another take is paid for.
    job.storyboard.scenes[1].duration = 40
    resumed = Pipeline(store, provider, settings).run(job)

    assert resumed.error.kind == "invalid_storyboard"
    assert provider.generate_calls == 1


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


def test_the_ceiling_counts_takes_already_paid_for_and_the_paid_take_stays_on_the_job(
    store, settings, brief, storyboard
):
    fails_qa = MockProvider(cost=40, size=(320, 180))
    settings.max_credits = 60

    job = Pipeline(store, fails_qa, settings).run(
        store.create(brief, "mock", "kling3_0", storyboard)
    )

    assert job.state == JobState.FAILED
    assert job.error.kind == "budget"
    assert "40 already used" in job.error.message
    assert fails_qa.generate_calls == 1
    assert (store.job_dir(job.id) / job.final_video).is_file()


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
