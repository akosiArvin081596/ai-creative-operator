"""Technical QA against real files made by ffmpeg, not mocked probe output."""

import pytest

from conftest import SMALL
from creative_operator.providers.mock import render_test_clip
from creative_operator.qa.technical import check_video


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clips")
    good = render_test_clip(folder / "good.mp4", 12, SMALL)
    truncated = folder / "truncated.mp4"
    truncated.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    return {
        "good": good,
        "wide": render_test_clip(folder / "wide.mp4", 12, (320, 180)),
        "short": render_test_clip(folder / "short.mp4", 5, SMALL),
        "truncated": truncated,
        "missing": folder / "missing.mp4",
    }


def check(path):
    return check_video(path, min_seconds=10, max_seconds=15, min_width=180, min_height=320)


def test_a_valid_vertical_clip_passes(clips):
    qa = check(clips["good"])

    assert qa.valid, qa.problems
    assert qa.playable
    assert qa.resolution == "180x320"
    assert qa.aspect_ratio == "9:16"
    assert qa.duration == pytest.approx(12, abs=0.3)
    assert qa.has_audio


@pytest.mark.parametrize(
    ("clip", "reason"),
    [
        ("wide", "aspect ratio is 16:9"),
        ("short", "duration is 5"),
        ("truncated", "ffprobe could not read the file"),
        ("missing", "missing or empty"),
    ],
)
def test_a_bad_clip_fails_and_says_why(clips, clip, reason):
    qa = check(clips[clip])

    assert not qa.valid
    assert any(reason in problem for problem in qa.problems), qa.problems
