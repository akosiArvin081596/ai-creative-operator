"""Higgsfield through its command-line tool, which owns sign-in and billing."""

from __future__ import annotations

import http.client
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..errors import PermanentError, TransientError
from .base import GenerationRequest, ProviderState, ProviderStatus

# Settings outside the generic request. Each model names its quality and audio switches itself.
MODEL_PARAMS = {
    "kling3_0": {"mode": "pro", "sound": "on"},
    "seedance_2_5": {"mode": "t2v", "resolution": "720p", "generate_audio": "true"},
}
REFUSED = {"nsfw", "ip_detected"}
FAILED = {"failed", "canceled", "cancelled"} | REFUSED
# The CLI's wording for a request it refused before any job existed.
REJECTED_SIGNS = ("invalid values", "unknown params", "missing required params")
# Failures worth repeating for a read: the call may simply not have reached the API.
UNCLEAR_SIGNS = (
    "timed out", "timeout", "connection", "temporar", "<html", "captcha", "gateway",
    "502", "503", "504",
)  # fmt: skip
SIGN_IN_SIGNS = ("session expired", "not authenticated")
CREDIT_SIGNS = ("insufficient", "not enough credits")


class HiggsfieldProvider:
    name = "higgsfield"

    def __init__(
        self,
        params: dict[str, str] | None = None,
        binary: str = "higgsfield",
        timeout: float = 120,
    ):
        self.params = params or {}
        self.binary = binary
        self.timeout = timeout

    def estimate_cost(self, request: GenerationRequest) -> float:
        data = self._cli("generate", "cost", *self._args(request))
        try:
            return float(data["credits"])
        except (KeyError, TypeError, ValueError) as exc:
            # Refusing beats guessing: without an estimate the credit ceiling cannot hold.
            raise PermanentError(
                f"could not read a cost estimate from: {str(data)[:200]}", kind="provider_request"
            ) from exc

    def generate(self, request: GenerationRequest) -> str:
        data = self._cli("generate", "create", *self._args(request), submit=True)
        job_id = _first_id(data)
        if job_id is None:
            raise PermanentError(
                f"the submit call returned no job id: {str(data)[:200]}", kind="submit_unconfirmed"
            )
        return job_id

    def get_status(self, job_id: str) -> ProviderStatus:
        status = str(self._get(job_id).get("status", "")).lower()
        if status == "completed":
            return ProviderStatus(state=ProviderState.SUCCEEDED, detail=status)
        if status in FAILED:
            return ProviderStatus(
                state=ProviderState.FAILED, detail=status, permanent=status in REFUSED
            )
        return ProviderStatus(state=ProviderState.RUNNING, detail=status or "unknown")

    def get_result(self, job_id: str, dest: Path) -> Path:
        url = self._get(job_id).get("result_url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise TransientError(f"provider job {job_id} has no downloadable result yet")
        part = dest.with_suffix(".part")
        try:
            with (
                urllib.request.urlopen(url, timeout=self.timeout) as response,
                part.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
                expected = response.headers.get("Content-Length")
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise TransientError(f"downloading the video failed: {exc!r}") from exc
        # A connection that drops mid-body ends the copy without an error. A short file would
        # fail QA and buy a new take while the finished one is still at the provider.
        written = part.stat().st_size
        if expected is not None and written != int(expected):
            raise TransientError(f"the download stopped at {written} of {expected} bytes")
        part.replace(dest)
        return dest

    def _args(self, request: GenerationRequest) -> list[str]:
        args = [
            request.model,
            "--prompt", request.prompt,
            "--duration", str(request.duration),
            "--aspect_ratio", request.aspect_ratio,
        ]  # fmt: skip
        for name, value in {**MODEL_PARAMS.get(request.model, {}), **self.params}.items():
            args += [f"--{name}", value]
        return args

    def _get(self, job_id: str) -> dict[str, Any]:
        data = self._cli("generate", "get", job_id)
        if not isinstance(data, dict):
            raise TransientError(f"unexpected status output: {str(data)[:200]}")
        return data

    def _cli(self, *args: str, submit: bool = False) -> Any:
        try:
            result = subprocess.run(
                [self.binary, *args, "--json"],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except FileNotFoundError as exc:
            raise PermanentError(
                f"the `{self.binary}` command was not found; install the Higgsfield CLI",
                kind="environment",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise self._unclear(f"timed out after {self.timeout:g}s", submit) from exc
        output = (result.stderr.strip() or result.stdout.strip())[:300]
        lowered = (result.stdout + result.stderr).lower()
        if result.returncode != 0:
            if any(sign in lowered for sign in SIGN_IN_SIGNS):
                raise PermanentError(
                    "Higgsfield is not signed in; run `higgsfield auth login`", kind="sign_in"
                )
            if any(sign in lowered for sign in CREDIT_SIGNS):
                raise PermanentError(f"Higgsfield is out of credits: {output}", kind="credits")
            # A read is repeated only for errors known to be passing. A submit is the reverse:
            # unless the CLI names a rejection, the job may exist and may already be paid for.
            rejected = any(sign in lowered for sign in REJECTED_SIGNS)
            unclear = submit or any(sign in lowered for sign in UNCLEAR_SIGNS)
            if unclear and not rejected:
                raise self._unclear(f"failed: {output}", submit)
            raise PermanentError(f"Higgsfield rejected the call: {output}", kind="provider_request")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            # A zero exit with non-JSON output is usually an anti-bot page in front of the API.
            raise self._unclear(f"returned unreadable output: {output}", submit) from exc

    @staticmethod
    def _unclear(reason: str, submit: bool) -> Exception:
        """A call whose outcome is unknown: safe to repeat for a read, never for a submit."""
        if not submit:
            return TransientError(f"the Higgsfield call {reason}")
        return PermanentError(
            f"the Higgsfield submit {reason} (`higgsfield generate list` shows what it holds)",
            kind="submit_unconfirmed",
        )


def _first_id(data: Any) -> str | None:
    """The CLI prints job ids as a list; accept an object or a list of objects as well."""
    if isinstance(data, dict):
        data = data.get("id") or data.get("ids") or data.get("job_ids") or data.get("jobs")
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        data = data.get("id")
    return data if isinstance(data, str) and data else None
