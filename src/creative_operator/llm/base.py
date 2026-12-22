"""The language-model contract, and the one-repair rule every planning stage uses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from ..errors import PermanentError

M = TypeVar("M", bound=BaseModel)


class LLM(Protocol):
    def ask(self, schema: type[M], *, system: str, prompt: str, images: Sequence[Path] = ()) -> M:
        """Return an answer that matches the schema. Images are sent before the prompt."""


def ask_checked(
    llm: LLM,
    schema: type[M],
    *,
    system: str,
    prompt: str,
    check: Callable[[M], list[str]],
    images: Sequence[Path] = (),
) -> M:
    """Ask, check the answer against rules written in code, and allow exactly one repair.

    A schema guarantees the shape of an answer, not that it makes sense. The rules do that,
    and on a miss the model is told which ones it broke.
    """
    answer = llm.ask(schema, system=system, prompt=prompt, images=images)
    problems = check(answer)
    if not problems:
        return answer
    repair = (
        f"{prompt}\n\nYour previous answer was:\n{answer.model_dump_json()}\n\n"
        "It broke these rules:\n"
        + "\n".join(f"- {problem}" for problem in problems)
        + "\n\nReturn the full corrected answer."
    )
    answer = llm.ask(schema, system=system, prompt=repair, images=images)
    problems = check(answer)
    if problems:
        raise PermanentError(
            f"the {schema.__name__} still broke the rules after one repair: " + "; ".join(problems),
            kind="invalid_answer",
        )
    return answer
