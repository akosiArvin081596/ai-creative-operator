"""Storyboard rules that are checked in code, before any credits are spent."""

from __future__ import annotations

from ..models import Brief, Storyboard

# Reels and TikTok viewers decide in the first seconds, so the opening shot must be short.
MAX_HOOK_SECONDS = 3


def storyboard_problems(storyboard: Storyboard, brief: Brief) -> list[str]:
    problems = []
    scenes = storyboard.scenes
    if len(scenes) < 2:
        problems.append("an ad needs at least 2 scenes")
    if any(scene.duration < 1 for scene in scenes):
        problems.append("every scene must last at least 1 second")
    total = storyboard.total_seconds
    if not brief.min_seconds <= total <= brief.max_seconds:
        problems.append(
            f"scene durations add up to {total}s; the ad must run "
            f"{brief.min_seconds} to {brief.max_seconds}s"
        )
    if scenes and scenes[0].duration > MAX_HOOK_SECONDS:
        problems.append(
            f"the opening scene runs {scenes[0].duration}s; the hook must land within "
            f"{MAX_HOOK_SECONDS}s"
        )
    return problems
