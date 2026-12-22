"""Selected angle to storyboard, with rules that are checked in code before credits are spent."""

from __future__ import annotations

import re

from ..llm.base import LLM, ask_checked
from ..models import Brief, Storyboard, Strategy

# Reels and TikTok viewers decide in the first seconds, so the opening shot must be short.
MAX_HOOK_SECONDS = 3
# The end card fades in over the last scene and needs time to be read.
MIN_FINAL_SECONDS = 4
MAX_SCENES = 6
MAX_CAPTION_WORDS = 6
MAX_PROMPT_WORDS = 60
# A number on screen is a claim (a price, a payout, a percentage) that the brief never made.
CLAIM = re.compile(r"[0-9$€£%]")

SYSTEM = """\
You are a commercial director writing the storyboard for one AI-generated vertical video ad.
A text-to-video model renders all scenes in a single generation. Captions and a brand end card \
are added afterwards in post-production, so nothing in the generated frames may contain readable \
text.

Structure:
- 3 or 4 scenes, whole seconds each. The total must be between {min_seconds} and {max_seconds} \
seconds; aim for 12.
- Scene 1 is the hook: at most 3 seconds. It opens on the protagonist's face, large in the frame \
and turned towards the camera, with the tension readable in the first second.
- Every caption sits two thirds of the way down the frame. Keep faces in the upper half, so a \
caption falls on clothing or plain background and never on a face.
- The final scene runs at least 4 seconds and settles into a calm, stable frame. The end card \
covers the lower half of the frame, so the protagonist's face stays in the upper third and \
nothing that matters sits below the middle.
- Follow the selected angle's concept from first frame to last. The story must read with the \
sound off: the viewer sees the problem, then what changes it, then the result.
- The turning point shows its cause, for example the protagonist reading their phone, and that \
scene's caption names the brand as what changed.

look (stated once; code repeats it in front of every shot):
- protagonist: one specific person the audience identifies with: age, hair, wardrobe with colours.
- setting, lighting, camera_style: one consistent world, light and lens for the whole ad. \
Premium and modern.

Each scene:
- description: one plain sentence saying what the scene does for the story.
- camera: shot size plus one camera move, for example "medium close-up, slow push-in".
- video_prompt: what the camera sees, present tense, 20 to 40 words, one clear action, concrete \
physical detail such as expression, gesture and light. Call the protagonist "the traveler" and \
do not describe them again. No dialogue and nobody speaking to camera.
- Never ask for readable text, logos, brand names, numbers or app interfaces in frame. A phone \
is seen from behind or as a soft glow on the face; boards and signs stay out of focus.
- caption: on-screen text added in post, at most 5 words, or an empty string. Scene 1's caption \
is the hook line.

audio: one sentence of ambience and music for the whole ad. No voice.
end_card: a headline of at most 5 words that carries the core message, and a cta of at most 3 \
words that tells the viewer what to do next and does not repeat the headline.

Never invent prices, statistics, guarantees or features. On-screen text has no digits and no \
currency symbols."""


def storyboard_problems(storyboard: Storyboard, brief: Brief) -> list[str]:
    problems = []
    scenes = storyboard.scenes
    if not 2 <= len(scenes) <= MAX_SCENES:
        problems.append(f"{len(scenes)} scenes were given; use 2 to {MAX_SCENES}")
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
    if scenes and scenes[-1].duration < MIN_FINAL_SECONDS:
        problems.append(
            f"the final scene runs {scenes[-1].duration}s; it needs at least "
            f"{MIN_FINAL_SECONDS}s for the end card"
        )
    for number, scene in enumerate(scenes, 1):
        if len(scene.video_prompt.split()) > MAX_PROMPT_WORDS:
            problems.append(f"scene {number}'s video_prompt is over {MAX_PROMPT_WORDS} words")
    on_screen = [scene.caption for scene in scenes]
    on_screen += [storyboard.end_card.headline, storyboard.end_card.cta]
    if any(len(text.split()) > MAX_CAPTION_WORDS for text in on_screen):
        problems.append(f"on-screen text must be at most {MAX_CAPTION_WORDS} words per line")
    if any(CLAIM.search(text) for text in on_screen):
        problems.append("on-screen text must not contain digits, prices or percentages")
    if not storyboard.end_card.headline.strip() or not storyboard.end_card.cta.strip():
        problems.append("the end card needs both a headline and a cta")
    return problems


def plan_storyboard(llm: LLM, brief: Brief, strategy: Strategy) -> Storyboard:
    angle = next(a for a in strategy.angles if a.name == strategy.selection.selected)
    return ask_checked(
        llm,
        Storyboard,
        system=SYSTEM.format(min_seconds=brief.min_seconds, max_seconds=brief.max_seconds),
        prompt=(
            f"The brief:\n{brief.model_dump_json(indent=2)}\n\n"
            f"The selected angle:\n{angle.model_dump_json(indent=2)}"
        ),
        check=lambda storyboard: storyboard_problems(storyboard, brief),
    )
