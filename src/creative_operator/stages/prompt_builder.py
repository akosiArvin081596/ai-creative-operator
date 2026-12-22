"""Turns a storyboard into the single multi-shot prompt a video model receives."""

from __future__ import annotations

from ..models import Storyboard

# Video models garble lettering, so every word on screen is added in post. The line is phrased
# positively because these models follow "blank" better than "no text".
CLEAN_FRAME = (
    "Every sign, screen, garment and bag is blank and unbranded. "
    "Clean frames with open space for titles added later."
)


def build_prompt(storyboard: Storyboard, aspect_ratio: str) -> str:
    look = storyboard.look
    lines = [
        f"Photorealistic vertical {aspect_ratio} commercial, one continuous story in "
        f"{len(storyboard.scenes)} shots.",
        # The look is stated once, by code, so consistency does not rely on each shot repeating it.
        f"The same person and the same grade in every shot: {look.protagonist}. "
        f"Setting: {look.setting}. Lighting: {look.lighting}. Camera: {look.camera_style}.",
    ]
    start = 0
    for number, scene in enumerate(storyboard.scenes, 1):
        end = start + scene.duration
        lines.append(
            f"Shot {number} ({start}-{end}s): {scene.video_prompt} Camera: {scene.camera}."
        )
        start = end
    lines.append(f"Audio: {storyboard.audio}")
    lines.append(CLEAN_FRAME)
    return "\n".join(lines)
