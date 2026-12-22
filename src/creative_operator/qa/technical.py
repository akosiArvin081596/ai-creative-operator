"""Technical QA: is the file a real, playable video of the right length and shape?"""

from __future__ import annotations

import json
import subprocess
from math import gcd
from pathlib import Path

from ..errors import PermanentError
from ..models import TechnicalQA

# Providers return clips a few frames long or short of the requested whole second.
DURATION_TOLERANCE = 0.3
ASPECT_TOLERANCE = 0.01


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise PermanentError(
            f"{command[0]} was not found; install ffmpeg", kind="environment"
        ) from exc


def _fps(rate: str | None) -> float | None:
    try:
        top, bottom = (rate or "").split("/")
        return round(int(top) / int(bottom), 2)
    except (ValueError, ZeroDivisionError):
        return None


def check_video(
    path: Path,
    *,
    min_seconds: float,
    max_seconds: float,
    min_width: int,
    min_height: int,
    aspect: tuple[int, int] = (9, 16),
) -> TechnicalQA:
    qa = TechnicalQA()
    if not path.is_file() or path.stat().st_size == 0:
        qa.problems.append("the video file is missing or empty")
        return qa
    qa.exists = True

    probe = _run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", str(path)]
    )
    if probe.returncode != 0:
        qa.problems.append(f"ffprobe could not read the file: {probe.stderr.strip()[:200]}")
        return qa
    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        qa.problems.append("the file has no video stream")
        return qa

    width, height = int(video["width"]), int(video["height"])
    qa.resolution = f"{width}x{height}"
    qa.video_codec = video.get("codec_name")
    qa.pixel_format = video.get("pix_fmt")
    qa.fps = _fps(video.get("avg_frame_rate"))
    qa.has_audio = any(s.get("codec_type") == "audio" for s in streams)
    qa.duration = round(float(info.get("format", {}).get("duration", 0)), 2)

    target = aspect[0] / aspect[1]
    if abs(width / height - target) <= ASPECT_TOLERANCE * target:
        qa.aspect_ratio = f"{aspect[0]}:{aspect[1]}"
    else:
        divisor = gcd(width, height)
        qa.aspect_ratio = f"{width // divisor}:{height // divisor}"
        qa.problems.append(f"aspect ratio is {qa.aspect_ratio}, expected {aspect[0]}:{aspect[1]}")

    if not min_seconds - DURATION_TOLERANCE <= qa.duration <= max_seconds + DURATION_TOLERANCE:
        qa.problems.append(
            f"duration is {qa.duration}s, expected {min_seconds:g} to {max_seconds:g}s"
        )
    if width < min_width or height < min_height:
        qa.problems.append(f"resolution {qa.resolution} is below {min_width}x{min_height}")

    # A full decode catches files whose header is fine but whose frames are damaged.
    decode = _run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"])
    qa.playable = decode.returncode == 0 and not decode.stderr.strip()
    if not qa.playable:
        qa.problems.append(f"the video does not decode cleanly: {decode.stderr.strip()[:200]}")

    qa.valid = not qa.problems
    return qa
