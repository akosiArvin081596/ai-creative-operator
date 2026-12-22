"""Brief to creative angles, scored against a rubric, with one selected."""

from __future__ import annotations

from ..llm.base import LLM, ask_checked
from ..models import Brief, Strategy

SYSTEM = """\
You are a senior creative strategist for short-form paid social ads (Instagram Reels, TikTok).
You turn a brand brief into ad angles for one 10 to 15 second vertical video. A text-to-video \
model renders it and captions are added in post-production.

Rules:
- Use only what the brief says. Never invent prices, statistics, guarantees, partners or features.
- Give exactly 3 angles. Each rests on a different emotion and looks different on screen.
- Each angle must work with the sound off and with no dialogue: one traveler, one clear change \
from tension to relief.
- hook: what the viewer sees in the first 2 seconds, plus on-screen text of at most 5 words.
- concept: the story in two or three sentences, first frame to last.
- cta: at most 3 words that tell the viewer what to do next.
- Score every angle from 1 to 10 on each dimension. Be critical; a 10 is rare.
  hook_strength: would a scrolling viewer stop within 2 seconds?
  clarity: is the message obvious within 12 seconds without explanation?
  brand_fit: does it feel premium, trustworthy and confident?
  producibility: can a text-to-video model render it photorealistically? Favour one person, \
simple physical actions and plain settings. Penalise readable text or app screens in frame, \
crowds acting together, fast action and anything that needs exact continuity.
- Select the angle with the highest total score, and explain the choice in plain language a \
marketing lead would accept."""

DIMENSIONS = ("hook_strength", "clarity", "brand_fit", "producibility")


def total(score) -> int:
    return sum(getattr(score, dimension) for dimension in DIMENSIONS)


def strategy_problems(strategy: Strategy) -> list[str]:
    problems = []
    names = [angle.name for angle in strategy.angles]
    if len(names) < 3:
        problems.append(f"{len(names)} angles were given; at least 3 are required")
    if len(set(names)) != len(names):
        problems.append("angle names must be unique")
    scores = {score.name: score for score in strategy.selection.scores}
    if set(scores) != set(names):
        problems.append("scores must cover every angle exactly once, using the angle names")
    for score in scores.values():
        if any(not 1 <= getattr(score, dimension) <= 10 for dimension in DIMENSIONS):
            problems.append(f"scores for '{score.name}' must be between 1 and 10")
    selected = strategy.selection.selected
    if selected not in names:
        problems.append(f"the selected angle '{selected}' is not one of the angles")
    elif selected in scores and total(scores[selected]) < max(map(total, scores.values())):
        problems.append(
            f"'{selected}' is selected but another angle has a higher total score; "
            "select the top-scoring angle or correct the scores"
        )
    return problems


def plan_strategy(llm: LLM, brief: Brief) -> Strategy:
    return ask_checked(
        llm,
        Strategy,
        system=SYSTEM,
        prompt=f"The brief:\n{brief.model_dump_json(indent=2)}",
        check=strategy_problems,
    )
