"""Save every model answer of a run, and replay saved answers for a run without an API key."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ..errors import PermanentError
from .base import LLM, M


class RecordingLLM:
    """Wraps a real model and writes each exchange to the job folder, so a run can be audited."""

    def __init__(self, inner: LLM, folder: Path):
        self.inner = inner
        self.folder = folder

    def ask(self, schema: type[M], *, system: str, prompt: str, images: Sequence[Path] = ()) -> M:
        answer = self.inner.ask(schema, system=system, prompt=prompt, images=images)
        self.folder.mkdir(parents=True, exist_ok=True)
        number = len(list(self.folder.glob("*.json"))) + 1
        record = {
            "system": system,
            "prompt": prompt,
            "images": [image.name for image in images],
            "answer": answer.model_dump(mode="json"),
        }
        path = self.folder / f"{number:02d}-{schema.__name__}.json"
        path.write_text(json.dumps(record, indent=2))
        return answer


class ReplayLLM:
    """Serves recorded answers in order. Used by --dry-run."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.remaining = sorted(folder.glob("*.json"))

    def ask(self, schema: type[M], *, system: str, prompt: str, images: Sequence[Path] = ()) -> M:
        for path in self.remaining:
            if path.stem.endswith(f"-{schema.__name__}"):
                self.remaining.remove(path)
                return schema.model_validate(json.loads(path.read_text())["answer"])
        raise PermanentError(
            f"no recorded {schema.__name__} answer is left in {self.folder}", kind="configuration"
        )
