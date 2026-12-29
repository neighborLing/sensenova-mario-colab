"""HUD video renderer and Colab inline playback utilities for SenseNova Mario."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mario_env import ACTION_KEYS
from .sensenova_agent import DecisionResult

# Short ASCII labels for universal rendering in headless Linux containers without CJK fonts.
SHORT_LABELS: dict[str, str] = {
    "right_run": "RIGHT RUN",
    "right_jump": "RIGHT JUMP",
    "right_high_jump": "HIGH JUMP",
    "jump_in_place": "JUMP UP",
    "left_retreat": "LEFT BACK",
    "wait": "WAIT / NOOP",
}


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_normalized_box(
    draw: ImageDraw.ImageDraw,
    box: dict[str, float] | None,
    width: int,
    height: int,
    color: tuple[int, int, int],
    label: str,
    font: ImageFont.ImageFont,
    min_conf: float = 0.2,
) -> None:
    if not box or float(box.get("confidence", 0.0)) < min_conf:
        return
    x1 = int(round(max(0.0, min(1.0, float(box.get("x1", 0.0)))) * width))
    y1 = int(round(max(0.0, min(1.0, float(box.get("y1", 0.0)))) * height))
    x2 = int(round(max(0.0, min(1.0, float(box.get("x2", 0.0)))) * width))
    y2 = int(round(max(0.0, min(1.0, float(box.get("y2", 0.0)))) * height))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    tag = f"{label} {box.get('confidence', 0.0):.2f}"
    ty = max(2, y1 - 16)
    draw.rectangle([x1, ty, x1 + len(tag) * 7 + 8, ty + 15], fill=color)
    draw.text((x1 + 4, ty + 1), tag, fill=(10, 10, 15), font=font)


def render_hud_frame(
    game_frame: np.ndarray,
    decision: DecisionResult,
    *,
    step_idx: int,
    info: dict[str, Any] | None = None,
    max_x: int = 0,
    scale: int = 2,
) -> np.ndarray:
    """Compose a crisp side-by-side frame: NES gameplay (+boxes) on left, Decision HUD on right."""
    info = info or {}
    h, w = game_frame.shape[:2]
    gw, gh = w * scale, h * scale
    panel_w = 340

    # Ensure even total dimensions for H.264/yuv420p video compatibility.
    total_w = gw + panel_w
    if total_w % 2 != 0:
        panel_w += 1
        total_w += 1
    total_h = gh if gh % 2 == 0 else gh + 1

    game_img = Image.fromarray(game_frame.astype(np.uint8), mode="RGB").resize(
        (gw, gh), Image.Resampling.NEAREST
    )
    game_draw = ImageDraw.Draw(game_img)
    font_sm = _load_font(12)
    font_md = _load_font(14)
    font_lg = _load_font(18)

    _draw_normalized_box(
        game_draw, decision.mario_box, gw, gh, (56, 239, 125), "MARIO", font_sm
    )
    _draw_normalized_box(
        game_draw, decision.hazard_box, gw, gh, (255, 95, 109), "HAZARD", font_sm
    )

    canvas = Image.new("RGB", (total_w, total_h), (16, 20, 30))
    canvas.paste(game_img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    x0 = gw + 18
    pw = panel_w - 36

    # Header
    draw.text((x0, 14), "SenseNova-Decision-4B", fill=(255, 214, 70), font=font_lg)
    draw.text((x0, 38), "Zero-Shot Multimodal Mario Agent", fill=(155, 170, 195), font=font_sm)
    draw.line([(x0, 58), (x0 + pw, 58)], fill=(45, 55, 78), width=1)

    # Chosen action highlight card
    draw.rounded_rectangle([x0, 70, x0 + pw, 134], radius=8, fill=(28, 36, 54), outline=(72, 95, 135))
    chosen_label = SHORT_LABELS.get(decision.action, decision.action.upper())
    draw.text((x0 + 12, 78), "SELECTED ACTION", fill=(140, 160, 190), font=font_sm)
    draw.text((x0 + 12, 96), f"{chosen_label}", fill=(82, 245, 154), font=font_lg)
    conf_txt = f"{decision.confidence * 100:5.1f}%"
    draw.text((x0 + pw - 74, 98), conf_txt, fill=(255, 214, 70), font=font_md)
    if decision.override_reason:
        draw.text((x0 + 12, 118), f"fallback: {decision.override_reason}", fill=(255, 145, 90), font=font_sm)

    # Probability bars
    draw.text((x0, 150), "ACTION PROBABILITIES (1 Forward Pass)", fill=(165, 180, 205), font=font_sm)
    y = 172
    bar_max_w = pw - 145
    for key in ACTION_KEYS:
        prob = max(0.0, min(1.0, float(decision.probabilities.get(key, 0.0))))
        is_selected = key == decision.action
        label = SHORT_LABELS.get(key, key)
        txt_col = (240, 246, 255) if is_selected else (150, 162, 184)
        bar_col = (56, 224, 142) if is_selected else (76, 128, 218)

        draw.text((x0, y), label, fill=txt_col, font=font_sm)
        bx = x0 + 95
        draw.rounded_rectangle([bx, y + 2, bx + bar_max_w, y + 14], radius=3, fill=(32, 40, 58))
        fill_w = max(2, int(round(bar_max_w * prob))) if prob > 0.005 else 0
        if fill_w > 0:
            draw.rounded_rectangle([bx, y + 2, bx + fill_w, y + 14], radius=3, fill=bar_col)
        draw.text((bx + bar_max_w + 8, y), f"{prob * 100:4.1f}%", fill=txt_col, font=font_sm)
        y += 28

    # Telemetry footer
    draw.line([(x0, 348), (x0 + pw, 348)], fill=(45, 55, 78), width=1)
    x_pos = int(info.get("x_pos", 0))
    score = int(info.get("score", 0))
    coins = int(info.get("coins", 0))
    t_left = int(info.get("time", 0))
    stage_pct = min(100.0, x_pos / 3161.0 * 100.0)

    draw.text((x0, 360), f"STEP : {step_idx:04d}   LATENCY: {decision.latency_ms:5.0f} ms", fill=(220, 230, 245), font=font_sm)
    draw.text((x0, 382), f"X POS: {x_pos:4d}   MAX X  : {max(max_x, x_pos):4d} ({stage_pct:4.1f}%)", fill=(220, 230, 245), font=font_sm)
    draw.text((x0, 404), f"SCORE: {score:5d}  COINS  : {coins:2d}   TIME: {t_left:3d}", fill=(220, 230, 245), font=font_sm)

    # World 1-1 progress bar (Flagpole is at x_pos ~ 3161)
    draw.text((x0, 432), "WORLD 1-1 PROGRESS", fill=(140, 160, 190), font=font_sm)
    draw.rounded_rectangle([x0, 450, x0 + pw, 464], radius=4, fill=(32, 40, 58))
    prog_w = int(round(pw * min(1.0, max(0.0, x_pos / 3161.0))))
    if prog_w > 0:
        draw.rounded_rectangle([x0, 450, x0 + max(4, prog_w), 464], radius=4, fill=(255, 200, 55))

    return np.asarray(canvas, dtype=np.uint8)


def save_video(frames: list[np.ndarray], output_path: str | Path, *, fps: int = 20) -> Path:
    """Save a list of RGB frames as an H.264 MP4 video playable in browsers & Colab."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    return out


def make_colab_video_html(video_path: str | Path, *, width: int = 860) -> str:
    """Return an inline HTML5 <video> tag with base64 MP4 data for Google Colab."""
    data = Path(video_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return (
        f'<video width="{width}" controls autoplay loop muted playsinline '
        f'style="border-radius:10px;box-shadow:0 6px 24px rgba(0,0,0,0.35);">'
        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
        f"</video>"
    )
