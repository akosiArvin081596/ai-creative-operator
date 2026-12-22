"""Turns a storyboard into the single multi-shot prompt a video model receives."""

from __future__ import annotations

from ..models import Storyboard

# Video models garble lettering, so every word on screen is added in post. The line says what
# should be there instead of "no text", following the provider's advice to phrase positively.
CLEAN_FRAME = (
    "Every sign, screen, garment and bag is blank and unbranded. "
    "Clean frames with open space for titles added later."
)


def _plain(text: str) -> str:
    return text.strip().rstrip(".")


def build_prompt(storyboard: Storyboard, aspect_ratio: str, model: str, notes: str = "") -> str:
    look = storyboard.look
    lines = [
        f"Photorealistic {aspect_ratio} vertical commercial, cinematic and premium, one "
        f"continuous story told in {len(storyboard.scenes)} shots.",
        # The look is stated once, by code, so consistency does not depend on every shot
        # prompt repeating it word for word.
        f"The traveler: {_plain(look.protagonist)}. The same traveler, wardrobe and colour "
        "grade from the first frame to the last.",
        f"Setting: {_plain(look.setting)}. Lighting: {_plain(look.lighting)}. "
        f"Camera: {_plain(look.camera_style)}.",
    ]
    start = 0
    for number, scene in enumerate(storyboard.scenes, 1):
        end = start + scene.duration
        camera, action = _plain(scene.camera), scene.video_prompt.strip()
        if model.startswith("seedance"):
            # Seedance's guide times events with consecutive second ranges.
            lines.append(f"{start}-{end} seconds: {camera}. {action}")
        else:
            # Kling's multi-shot guide labels shots in brackets and gives each a duration.
            lines.append(f"[Shot {number}: {camera}] {action} (Duration: {scene.duration} seconds)")
        start = end
    lines.append(f"Audio: {_plain(storyboard.audio)}. No dialogue.")
    lines.append(CLEAN_FRAME)
    if notes.strip():
        lines.append(f"Corrections from the last take: {notes.strip()}")
    return "\n".join(lines)
