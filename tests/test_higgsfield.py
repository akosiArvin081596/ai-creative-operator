"""How the Higgsfield adapter sorts CLI output into retry, stop, running or done."""

import http.client
import io
import subprocess
import urllib.request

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
        ("in_progress", ProviderState.RUNNING, False),
        ("failed", ProviderState.FAILED, False),
        ("nsfw", ProviderState.FAILED, True),
    ],
)
def test_provider_statuses_map_to_pipeline_states(monkeypatch, status, state, permanent):
    fake_cli(monkeypatch, stdout=f'{{"id": "job-1", "status": "{status}"}}')

    result = HiggsfieldProvider().get_status("job-1")

    assert (result.state, result.permanent) == (state, permanent)


REQUEST = GenerationRequest(model="kling3_0", prompt="p", duration=12)


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr"),
    [
        (None, "", ""),
        (1, "", "Error: request timed out"),
        (1, "", "Error: connection reset by peer"),
        (1, "", "Error: 502 Bad Gateway"),
        (0, "<html><body>504 Gateway Time-out</body></html>", ""),
    ],
    ids=["no answer in time", "cli timeout", "connection reset", "bad gateway", "html page"],
)
def test_a_submit_with_an_unknown_outcome_is_never_retried_blindly(
    monkeypatch, returncode, stdout, stderr
):
    """The same failures are retried for a status read, where repeating costs nothing."""

    def run(command, **kwargs):
        if returncode is None:
            raise subprocess.TimeoutExpired(command, 120)
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(PermanentError) as caught:
        HiggsfieldProvider().generate(REQUEST)
    assert caught.value.kind == "submit_unconfirmed"
    with pytest.raises(TransientError):
        HiggsfieldProvider().get_status("job-1")


@pytest.mark.parametrize(
    ("stderr", "kind"),
    [
        ("Error: HTTP 500 Internal Server Error", "submit_unconfirmed"),
        ("Error: EOF", "submit_unconfirmed"),
        ("Error: Invalid values: duration=99 (allowed: 3-15)", "provider_request"),
        ("Error: Session expired", "sign_in"),
    ],
)
def test_a_failed_submit_counts_as_unknown_unless_the_cli_names_a_rejection(
    monkeypatch, stderr, kind
):
    """Only a named rejection lets a later resume submit again by itself."""
    fake_cli(monkeypatch, returncode=1, stderr=stderr)

    with pytest.raises(PermanentError) as caught:
        HiggsfieldProvider().generate(REQUEST)

    assert caught.value.kind == kind


def test_a_chunked_download_that_breaks_is_retried(monkeypatch, tmp_path):
    class Broken(io.BytesIO):
        headers = {}

        def read(self, size=-1):
            raise http.client.IncompleteRead(b"partial")

    fake_cli(monkeypatch, stdout='{"status": "completed", "result_url": "https://cdn.test/a.mp4"}')
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Broken())

    with pytest.raises(TransientError):
        HiggsfieldProvider().get_result("job-1", tmp_path / "take.mp4")


def test_a_submit_sends_the_models_settings_and_reads_back_the_job_id(monkeypatch):
    sent = []

    def run(command, **kwargs):
        sent.append(command)
        answer = '{"credits": 30}' if "cost" in command else '["job-1"]'
        return subprocess.CompletedProcess(command, 0, answer, "")

    monkeypatch.setattr(subprocess, "run", run)
    provider = HiggsfieldProvider({"mode": "std"})

    assert provider.estimate_cost(REQUEST) == 30.0
    assert provider.generate(REQUEST) == "job-1"
    assert sent[1] == [
        "higgsfield", "generate", "create", "kling3_0",
        "--prompt", "p", "--duration", "12", "--aspect_ratio", "9:16",
        "--mode", "std", "--sound", "on", "--json",
    ]  # fmt: skip


def test_a_download_that_stops_early_is_retried_not_saved(monkeypatch, tmp_path):
    class CutOff(io.BytesIO):
        headers = {"Content-Length": "5000"}

    fake_cli(monkeypatch, stdout='{"status": "completed", "result_url": "https://cdn.test/a.mp4"}')
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: CutOff(b"x" * 1000))
    dest = tmp_path / "take.mp4"

    with pytest.raises(TransientError, match="1000 of 5000 bytes"):
        HiggsfieldProvider().get_result("job-1", dest)

    assert not dest.exists()
