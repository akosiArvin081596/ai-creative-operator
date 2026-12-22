"""Finishing: the raw generation becomes the deliverable.

Output is one fixed size and codec. Captions and the end card are drawn as images and laid over
the video, because lettering produced by a video model is unreliable.
"""

from __future__ import annotations

import subprocess
from itertools import combinations, pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..errors import PermanentError
from ..models import Storyboard, TechnicalQA

FONTS = [
    ("/System/Library/Fonts/Avenir Next.ttc", "Demi Bold"),
    ("/System/Library/Fonts/HelveticaNeue.ttc", "Bold"),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None),
]
END_CARD_SECONDS = 2.5
FADE = 0.3
WHITE = (255, 255, 255, 255)
INK = (16, 22, 34, 255)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path, style in FONTS:
        # A .ttc holds several faces; walk them until the wanted weight turns up.
        for index in range(16 if style else 1):
            try:
                font = ImageFont.truetype(path, size, index=index)
            except OSError:
                break
            if style is None or font.getname()[1] == style:
                return font
    return ImageFont.load_default(size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> list[str]:
    """Filling each line in turn decides how many lines are needed. The breaks are then moved
    to make the lines as even as possible, so one word is never left alone on the last line."""
    words = text.split()
    lines: list[str] = []
    for word in words:
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and draw.textlength(candidate, font=font) <= max_width:
            lines[-1] = candidate
        else:
            lines.append(word)
    if len(lines) < 2:
        return lines

    def widest(candidate: list[str]) -> float:
        return max(draw.textlength(line, font=font) for line in candidate)

    for breaks in combinations(range(1, len(words)), len(lines) - 1):
        edges = (0, *breaks, len(words))
        candidate = [" ".join(words[a:b]) for a, b in pairwise(edges)]
        if widest(candidate) < widest(lines):
            lines = candidate
    return lines


def _text(image: Image.Image, text: str, center_y: float, size: int, fill=WHITE) -> None:
    """Centred text with a soft shadow, so it stays readable over any footage."""
    width, _ = image.size
    font = _font(size)
    measure = ImageDraw.Draw(image)
    lines = _wrap(measure, text, font, width * 0.84)
    line_height = int(size * 1.2)
    top = center_y - line_height * len(lines) / 2
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    for row, line in enumerate(lines):
        position = (width / 2, top + row * line_height + line_height / 2)
        shadow_draw.text(position, line, font=font, fill=(0, 0, 0, 190), anchor="mm")
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(size * 0.14)))
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        position = (width / 2, top + row * line_height + line_height / 2)
        draw.text(position, line, font=font, fill=fill, anchor="mm")


def caption_image(text: str, size: tuple[int, int], *, hook: bool) -> Image.Image:
    """Captions sit two thirds of the way down: under a face framed in the upper half, and above
    the part of the screen the apps cover with their own buttons and labels."""
    width, height = size
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    _text(image, text, height * 0.68, int(height * (0.05 if hook else 0.04)))
    return image


def end_card_image(brand: str, headline: str, cta: str, size: tuple[int, int]) -> Image.Image:
    width, height = size
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    # The scrim is at full strength before the first line of type, so whatever the shot holds
    # there never competes with the words. It starts below the upper 40% of the frame, which is
    # where the storyboard keeps the face in the closing shot.
    scrim = Image.new("L", (1, height), 0)
    for y in range(height):
        scrim.putpixel((0, y), int(228 * min(1.0, max(0.0, (y / height - 0.40) / 0.15))))
    image.paste((8, 12, 22, 255), (0, 0, width, height), scrim.resize(size))

    _text(image, " ".join(brand.upper()), height * 0.575, int(height * 0.019))
    _text(image, headline, height * 0.645, int(height * 0.048))

    font = _font(int(height * 0.026))
    draw = ImageDraw.Draw(image)
    pad_x, pad_y = height * 0.03, height * 0.014
    text_width = draw.textlength(cta, font=font)
    center_y = height * 0.745
    box = (
        width / 2 - text_width / 2 - pad_x,
        center_y - font.size / 2 - pad_y,
        width / 2 + text_width / 2 + pad_x,
        center_y + font.size / 2 + pad_y,
    )
    draw.rounded_rectangle(box, radius=(box[3] - box[1]) / 2, fill=WHITE)
    draw.text((width / 2, center_y), cta, font=font, fill=INK, anchor="mm")
    return image


def _overlays(storyboard: Storyboard, brand: str, duration: float, size, folder: Path):
    """Yield (image path, start, end) for each caption and for the end card."""
    folder.mkdir(parents=True, exist_ok=True)
    card_start = max(0.0, duration - END_CARD_SECONDS)
    start = 0.0
    for number, scene in enumerate(storyboard.scenes, 1):
        end = min(start + scene.duration, card_start)
        # The hook is on screen from the first frame; later captions let the cut land first.
        shown_from = start if number == 1 else start + 0.2
        if scene.caption.strip() and end - shown_from >= 1.0:
            path = folder / f"caption-{number}.png"
            caption_image(scene.caption, size, hook=number == 1).save(path)
            yield path, shown_from, end
        start += scene.duration
    path = folder / "end-card.png"
    end_card_image(brand, storyboard.end_card.headline, storyboard.end_card.cta, size).save(path)
    yield path, card_start, duration + 1


def finish(
    raw: Path,
    dest: Path,
    storyboard: Storyboard,
    brand: str,
    probe: TechnicalQA,
    *,
    size: tuple[int, int] = (1080, 1920),
) -> Path:
    width, height = size
    duration = probe.duration or float(storyboard.total_seconds)
    overlays = list(_overlays(storyboard, brand, duration, size, dest.parent / "overlays"))

    command = ["ffmpeg", "-v", "error", "-y", "-i", str(raw)]
    for path, _, _ in overlays:
        command += ["-loop", "1", "-framerate", "30", "-t", f"{duration:.3f}", "-i", str(path)]
    if not probe.has_audio:
        command += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]

    graph = [
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps=30,setsar=1[v0]"
    ]
    for index, (_, start, end) in enumerate(overlays, 1):
        fade_in = 0.15 if start == 0 else FADE
        graph.append(
            f"[{index}:v]format=rgba,fade=t=in:st={start:.2f}:d={fade_in}:alpha=1,"
            f"fade=t=out:st={end - FADE:.2f}:d={FADE}:alpha=1[o{index}]"
        )
        graph.append(
            f"[v{index - 1}][o{index}]overlay=enable='between(t,{start:.2f},{end:.2f})'[v{index}]"
        )
    audio_input = "0:a" if probe.has_audio else f"{len(overlays) + 1}:a"
    graph.append(
        f"[{audio_input}]loudnorm=I=-16:TP=-1.5:LRA=11,"
        f"afade=t=out:st={max(0.0, duration - 0.5):.2f}:d=0.5[a]"
    )
    command += [
        "-filter_complex", ";".join(graph),
        "-map", f"[v{len(overlays)}]", "-map", "[a]",
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(dest),
    ]  # fmt: skip
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise PermanentError("ffmpeg was not found; install ffmpeg", kind="environment") from exc
    except subprocess.CalledProcessError as exc:
        raise PermanentError(
            f"finishing failed: {exc.stderr.strip()[-300:]}", kind="finishing"
        ) from exc
    return dest
