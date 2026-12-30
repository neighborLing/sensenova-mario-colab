"""League of Legends (LOL) enemy position detector powered by SenseNova-Decision-4B."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _pil_to_data_url(img: Image.Image, *, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@dataclass
class LolTargetBox:
    """One localized bounding box on a League of Legends screenshot."""

    key: str
    label: str
    kind: str  # "enemy" | "ally" | "custom"
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def to_pixel_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = int(round(max(0.0, min(1.0, self.x1)) * width))
        py1 = int(round(max(0.0, min(1.0, self.y1)) * height))
        px2 = int(round(max(0.0, min(1.0, self.x2)) * width))
        py2 = int(round(max(0.0, min(1.0, self.y2)) * height))
        return px1, py1, px2, py2

    def center_pixel(self, width: int, height: int) -> tuple[int, int]:
        px1, py1, px2, py2 = self.to_pixel_rect(width, height)
        return (px1 + px2) // 2, (py1 + py2) // 2


@dataclass
class LolDetectionResult:
    """Structured output returned by LolEnemyDetector."""

    has_enemy_prob: float
    boxes: list[LolTargetBox]
    latency_ms: float
    input_tokens: int
    image_size: tuple[int, int]  # (width, height)
    raw_answers: dict[str, Any] = field(default_factory=dict)


def _box_iou(a: LolTargetBox, b: LolTargetBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _load_pil_image(image: str | Path | Image.Image | bytes | Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if hasattr(image, "__array__"):
        return Image.fromarray(image).convert("RGB")
    return Image.open(Path(image)).convert("RGB")


def _resize_for_inference(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if max_side <= 0 or longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class LolEnemyDetector:
    """Zero-shot League of Legends enemy localizer using SenseNova-Decision-4B."""

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor

    def build_payload(
        self,
        img: Image.Image,
        *,
        custom_target: str = "",
        detect_second_enemy: bool = True,
        detect_ally: bool = True,
    ) -> dict[str, Any]:
        """Build a dedicated single-image payload with noul presence check + bbox heads."""
        data_url = _pil_to_data_url(img, quality=92)
        state = (
            "League of Legends (LOL) gameplay screenshot <image:1>. "
            "In League of Legends, enemy champions have a red health bar with a level badge "
            "above their head, while the player's own champion has a green or yellow health bar "
            "and allied champions have a blue health bar. Ignore the small minimap at the corner "
            "and focus on the main battlefield."
        )

        questions: dict[str, Any] = {
            "has_enemy": {
                "type": "noul",
                "instructions": (
                    "Is there at least one visible enemy champion (with a red health bar) "
                    "on the main battlefield in this League of Legends screenshot?"
                ),
                "criteria": {
                    "true": "Yes",
                    "false": "No",
                },
            },
            "enemy_1": {
                "type": "bbox",
                "image": 0,
                "instructions": (
                    "The most prominent or closest enemy champion character on the main battlefield "
                    "(with a red health bar and level number above their head, excluding the minimap)"
                ),
            },
        }

        if detect_second_enemy:
            questions["enemy_2"] = {
                "type": "bbox",
                "image": 0,
                "instructions": (
                    "A second, different enemy champion character on the main battlefield "
                    "(with a red health bar and level number, excluding the minimap)"
                ),
            }

        if detect_ally:
            questions["ally_self"] = {
                "type": "bbox",
                "image": 0,
                "instructions": (
                    "The player's own champion character on the main battlefield "
                    "(with a green or yellow health bar above their head, excluding the minimap)"
                ),
            }

        custom_target = custom_target.strip()
        if custom_target:
            questions["custom_target"] = {
                "type": "bbox",
                "image": 0,
                "instructions": custom_target,
            }

        return {
            "images": [data_url],
            "state": state,
            "questions": questions,
        }

    def detect(
        self,
        image: str | Path | Image.Image | bytes | Any,
        *,
        custom_target: str = "",
        detect_second_enemy: bool = True,
        detect_ally: bool = True,
        min_confidence: float = 0.25,
        max_infer_side: int = 1280,
    ) -> tuple[Image.Image, LolDetectionResult]:
        """Run SenseNova-Decision-4B on a LOL screenshot and return `(orig_image, result)`."""
        orig_img = _load_pil_image(image)
        infer_img = _resize_for_inference(orig_img, max_infer_side)

        payload = self.build_payload(
            infer_img,
            custom_target=custom_target,
            detect_second_enemy=detect_second_enemy,
            detect_ally=detect_ally,
        )

        t0 = time.perf_counter()
        raw = self.predictor.predict(payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answers = dict(raw.get("answers", {}))
        input_tokens = int(raw.get("usage", {}).get("input_tokens", 0))

        has_enemy_ans = answers.get("has_enemy", {})
        has_enemy_prob = float(
            has_enemy_ans.get(
                "noul",
                has_enemy_ans.get(
                    "probability",
                    has_enemy_ans.get("probabilities", {}).get("true", 0.0),
                ),
            )
        )

        spec_map = [
            ("enemy_1", "ENEMY", "enemy"),
            ("enemy_2", "ENEMY #2", "enemy"),
            ("custom_target", "TARGET", "custom"),
            ("ally_self", "SELF", "ally"),
        ]

        boxes: list[LolTargetBox] = []
        primary_enemy: LolTargetBox | None = None

        for key, label, kind in spec_map:
            ans = answers.get(key)
            if not isinstance(ans, dict):
                continue
            bbox = ans.get("bbox")
            if not isinstance(bbox, dict):
                continue
            conf = float(ans.get("confidence", 0.0))
            if conf < min_confidence:
                continue
            x1 = float(bbox.get("x1", 0.0))
            y1 = float(bbox.get("y1", 0.0))
            x2 = float(bbox.get("x2", 0.0))
            y2 = float(bbox.get("y2", 0.0))
            if x2 <= x1 or y2 <= y1:
                continue

            item = LolTargetBox(
                key=key,
                label=label,
                kind=kind,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=conf,
            )

            # Deduplicate enemy_2 if it collapses onto the same champion as enemy_1.
            if key == "enemy_1":
                primary_enemy = item
            elif key == "enemy_2" and primary_enemy is not None:
                if _box_iou(primary_enemy, item) >= 0.55:
                    continue

            boxes.append(item)

        result = LolDetectionResult(
            has_enemy_prob=has_enemy_prob,
            boxes=boxes,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            image_size=orig_img.size,
            raw_answers=answers,
        )
        return orig_img, result


_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "enemy": (255, 68, 78),
    "custom": (255, 196, 46),
    "ally": (56, 232, 138),
}


def render_lol_annotations(
    image: Image.Image,
    result: LolDetectionResult,
) -> Image.Image:
    """Draw high-visibility bounding boxes and center crosshairs onto a LOL screenshot."""
    annotated = image.convert("RGB").copy()
    w, h = annotated.size
    draw = ImageDraw.Draw(annotated)

    # Scale stroke & font proportionally so annotations look crisp on both 720p and 4K screenshots.
    scale = max(1.0, min(w, h) / 720.0)
    line_w = max(3, int(round(3.5 * scale)))
    font_size = max(14, int(round(16 * scale)))
    cross_r = max(8, int(round(10 * scale)))
    font = _load_font(font_size)

    for box in result.boxes:
        px1, py1, px2, py2 = box.to_pixel_rect(w, h)
        if px2 <= px1 + 2 or py2 <= py1 + 2:
            continue
        color = _KIND_COLORS.get(box.kind, (255, 68, 78))

        # Outer dark shadow + main colored rectangle for contrast on bright spell effects.
        draw.rectangle(
            [px1 - 1, py1 - 1, px2 + 1, py2 + 1],
            outline=(15, 18, 25),
            width=line_w + 2,
        )
        draw.rectangle([px1, py1, px2, py2], outline=color, width=line_w)

        # Center crosshair for enemy / custom targets.
        cx, cy = (px1 + px2) // 2, (py1 + py2) // 2
        if box.kind in ("enemy", "custom"):
            draw.line([(cx - cross_r, cy), (cx + cross_r, cy)], fill=color, width=max(2, line_w - 1))
            draw.line([(cx, cy - cross_r), (cx, cy + cross_r)], fill=color, width=max(2, line_w - 1))
            dot_r = max(3, int(round(3.5 * scale)))
            draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=color, outline=(15, 18, 25))

        # Label pill
        tag = f"{box.label} {box.confidence * 100:.0f}% ({cx},{cy})"
        text_bbox = draw.textbbox((0, 0), tag, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad_x = max(6, int(round(6 * scale)))
        pad_y = max(3, int(round(3 * scale)))

        label_y = py1 - th - pad_y * 2 - 2
        if label_y < 4:
            label_y = min(h - th - pad_y * 2 - 4, py1 + 4)
        label_x = max(4, min(w - tw - pad_x * 2 - 4, px1))

        draw.rectangle(
            [label_x, label_y, label_x + tw + pad_x * 2, label_y + th + pad_y * 2],
            fill=color,
        )
        draw.text((label_x + pad_x, label_y + pad_y), tag, fill=(12, 14, 20), font=font)

    return annotated
