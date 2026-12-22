from pathlib import Path

import pytest

from creative_operator.config import Settings
from creative_operator.models import Brief, EndCard, Look, Scene, Storyboard
from creative_operator.store import JobStore

ROOT = Path(__file__).parent.parent
# A 9:16 frame small enough for ffmpeg to render a 12-second clip in well under a second.
SMALL = (180, 320)
# The finishing step is run at this size in tests; the layout scales with the frame.
FINAL = (270, 480)


@pytest.fixture
def brief() -> Brief:
    return Brief.model_validate_json((ROOT / "briefs" / "nomadguard.json").read_text())


@pytest.fixture
def storyboard() -> Storyboard:
    return Storyboard(
        title="Covered",
        look=Look(
            protagonist="a woman in her early thirties, dark hair in a low bun, camel coat",
            setting="a modern airport terminal at dusk",
            lighting="soft window light, teal and amber grade",
            camera_style="35mm lens, shallow depth of field, gentle handheld",
        ),
        scenes=[
            Scene(
                duration=3,
                description="She reads a cancelled flight on the departures board.",
                camera="slow push-in",
                video_prompt="She looks up at a departures board and her shoulders drop.",
                caption="Flight cancelled.",
            ),
            Scene(
                duration=5,
                description="A phone alert tells her she is covered.",
                camera="over-the-shoulder, rack focus to the phone",
                video_prompt="She checks her phone, exhales and smiles.",
                caption="",
            ),
            Scene(
                duration=4,
                description="She walks calmly to a lounge.",
                camera="tracking shot from behind",
                video_prompt="She walks through the terminal, relaxed, pulling a suitcase.",
                caption="You're covered.",
            ),
        ],
        audio="Low ambient terminal hum under a warm, minimal piano motif.",
        end_card=EndCard(headline="Travel with confidence.", cta="Get NomadGuard"),
    )


class ScriptedLLM:
    """Returns prepared answers in order and keeps what it was sent."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.images: list[list[Path]] = []

    def ask(self, schema, *, system, prompt, images=()):
        self.prompts.append(prompt)
        self.images.append(list(images))
        return self.answers.pop(0)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        runs_dir=tmp_path / "runs",
        min_width=SMALL[0],
        min_height=SMALL[1],
        final_width=FINAL[0],
        final_height=FINAL[1],
        poll_interval=0,
        retry_base_delay=1,
    )


@pytest.fixture
def store(settings: Settings) -> JobStore:
    return JobStore(settings.runs_dir)
