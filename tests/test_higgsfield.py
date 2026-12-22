"""How the Higgsfield adapter sorts CLI output into retry, stop, running or done."""

import subprocess

import pytest

from creative_operator.errors import PermanentError, TransientError
from creative_operator.providers.base import GenerationRequest, ProviderState
from creative_operator.providers.higgsfield import HiggsfieldProvider


def fake_cli(monkeypatch, returncode=0, stdout="", stderr=""):
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "error", "kind"),
    [
        (1, "", "Error: Session expired", PermanentError, "sign_in"),
        (1, "", "Error: Invalid values: aspect_ratio=99:99", PermanentError, "provider_request"),
        (0, "<html><body>Verify you are human</body></html>", "", TransientError, "transient"),
    ],
)
def test_cli_failures_are_sorted_into_retry_or_stop(
    monkeypatch, returncode, stdout, stderr, error, kind
):
    fake_cli(monkeypatch, returncode, stdout, stderr)

    with pytest.raises(error) as caught:
        HiggsfieldProvider().get_status("job-1")

    assert caught.value.kind == kind


@pytest.mark.parametrize(
    ("status", "state", "permanent"),
    [
        ("completed", ProviderState.SUCCEEDED, False),
        ("queued", ProviderState.RUNNING, False),
        ("failed", ProviderState.FAILED, False),
        ("nsfw", ProviderState.FAILED, True),
    ],
)
def test_provider_statuses_map_to_pipeline_states(monkeypatch, status, state, permanent):
    fake_cli(monkeypatch, stdout=f'{{"id": "job-1", "status": "{status}"}}')

    result = HiggsfieldProvider().get_status("job-1")

    assert (result.state, result.permanent) == (state, permanent)


def test_a_submit_with_an_unknown_outcome_is_never_retried_blindly(monkeypatch):
    """The same failures are retried for a status read, where repeating costs nothing."""
    request = GenerationRequest(model="kling3_0", prompt="p", duration=12)

    def timed_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(subprocess, "run", timed_out)
    with pytest.raises(PermanentError) as caught:
        HiggsfieldProvider().generate(request)
    assert caught.value.kind == "submit_unconfirmed"
    with pytest.raises(TransientError):
        HiggsfieldProvider().get_status("job-1")

    fake_cli(monkeypatch, stdout="<html><body>Verify you are human</body></html>")
    with pytest.raises(PermanentError) as caught:
        HiggsfieldProvider().generate(request)
    assert caught.value.kind == "submit_unconfirmed"
