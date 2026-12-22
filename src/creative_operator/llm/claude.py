"""Claude through the Anthropic SDK, with structured output parsed into Pydantic models."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from pathlib import Path

import anthropic
from pydantic import ValidationError

from ..errors import PermanentError, TransientError
from .base import M

SIGN_IN_HELP = "sign in with `ant auth login` or set ANTHROPIC_API_KEY"
MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class ClaudeLLM:
    def __init__(self, model: str = "claude-opus-5-6", effort: str = "high"):
        self.model = model
        self.effort = effort
        self._client: anthropic.Anthropic | None = None

    def ask(self, schema: type[M], *, system: str, prompt: str, images: Sequence[Path] = ()) -> M:
        content: list[dict] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": MEDIA_TYPES[image.suffix.lower()],
                    "data": base64.standard_b64encode(image.read_bytes()).decode(),
                },
            }
            for image in images
        ]
        content.append({"type": "text", "text": prompt})
        try:
            if self._client is None:
                self._client = anthropic.Anthropic()
            response = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=schema,
                # This model's default effort is medium; planning and judging want more.
                output_config={"effort": self.effort},
                # If a safety classifier declines, the API retries on its recommended model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise PermanentError(
                f"Claude rejected the credentials ({exc.message}); {SIGN_IN_HELP}", kind="sign_in"
            ) from exc
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as exc:
            raise TransientError(f"Claude is unreachable or rate limited: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientError(f"Claude server error {exc.status_code}") from exc
            raise PermanentError(
                f"Claude refused the request ({exc.status_code}): {exc.message}", kind="llm_request"
            ) from exc
        except anthropic.AnthropicError as exc:
            raise PermanentError(
                f"no usable Claude credentials ({exc}); {SIGN_IN_HELP}", kind="sign_in"
            ) from exc
        except (ValidationError, json.JSONDecodeError) as exc:
            # The SDK raises these when the reply is cut short; asking again can succeed.
            raise TransientError(f"Claude returned malformed {schema.__name__} JSON") from exc

        if response.stop_reason == "refusal":
            raise PermanentError("Claude declined this request", kind="llm_refusal")
        if response.stop_reason == "schema_enforcement_failed":
            raise TransientError(f"Claude's output never matched the {schema.__name__} schema")
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise PermanentError(
                f"Claude stopped without a usable answer ({response.stop_reason})",
                kind="llm_output",
            )
        return response.parsed_output
