"""League of Legends (LOL) enemy position detector (image & video) powered by SenseNova-Decision-4B."""

from __future__ import annotations

import base64
import io
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts"}


def _pil_to_data_url(img: Image.Image, *, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@dataclass
class LolTargetBox:
    """One localized bounding box on a League of Legends frame."""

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
    """Structured output returned by LolEnemyDetector for one image/frame."""

    has_enemy_prob: float
    boxes: list[LolTargetBox]
    latency_ms: float
    input_tokens: int
    image_size: tuple[int, int]  # (width, height)
    enemy_presence_checked: bool = True
    raw_answers: dict[str, Any] = field(default_factory=dict)


@dataclass
class LolVideoSummary:
    """Summary returned by LolEnemyDetector.annotate_video."""

    input_path: Path
    output_path: Path
    source_duration_sec: float | None
    processed_duration_sec: float
    source_fps: float
    output_fps: int
    detect_fps: float
    output_size: tuple[int, int]
    frames_written: int
    keyframes_detected: int
    keyframes_with_enemy: int
    avg_latency_ms: float
    total_wall_sec: float
    keyframe_logs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LolEventGroundingResult:
    """Structured output returned by native video temporal_grounding."""

    start_sec: float
    end_sec: float
    duration_sec: float
    confidence: float
    latency_ms: float
    input_tokens: int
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


def _even_output_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        width = int(round(width * scale))
        height = int(round(height * scale))
    # H.264 yuv420p requires even width and height >= 2.
    width = max(2, width - (width % 2))
    height = max(2, height - (height % 2))
    return width, height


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
    """Zero-shot League of Legends enemy localizer (images & videos) using SenseNova-Decision-4B."""

    def __init__(self, predictor: Any) -> None:
        self.predictor = predictor

    def build_payload(
        self,
        img: Image.Image,
        *,
        custom_target: str = "",
        check_enemy_presence: bool = True,
        detect_second_enemy: bool = True,
        detect_ally: bool = True,
    ) -> dict[str, Any]:
        """Build a dedicated single-image payload with optional noul check + bbox heads."""
        data_url = _pil_to_data_url(img, quality=92)
        state = (
            "League of Legends (LOL) gameplay screenshot <image:1>. "
            "In League of Legends, enemy champions have a red health bar with a level badge "
            "above their head, while the player's own champion has a green or yellow health bar "
            "and allied champions have a blue health bar. Ignore the small minimap at the corner "
            "and focus on the main battlefield."
        )

        questions: dict[str, Any] = {}
        if check_enemy_presence:
            questions["has_enemy"] = {
                "type": "noul",
                "instructions": (
                    "Is there at least one visible enemy champion (with a red health bar) "
                    "on the main battlefield in this League of Legends screenshot?"
                ),
                "criteria": {
                    "true": "Yes",
                    "false": "No",
                },
            }

        questions["enemy_1"] = {
            "type": "bbox",
            "image": 0,
            "instructions": (
                "The most prominent or closest enemy champion character on the main battlefield "
                "(with a red health bar and level number above their head, excluding the minimap)"
            ),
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
        check_enemy_presence: bool = True,
        min_enemy_prob: float = 0.0,
        detect_second_enemy: bool = True,
        detect_ally: bool = True,
        min_confidence: float = 0.25,
        max_infer_side: int = 1280,
    ) -> tuple[Image.Image, LolDetectionResult]:
        """Run SenseNova-Decision-4B on one LOL image/frame and return `(orig_image, result)`."""
        orig_img = _load_pil_image(image)
        infer_img = _resize_for_inference(orig_img, max_infer_side)

        payload = self.build_payload(
            infer_img,
            custom_target=custom_target,
            check_enemy_presence=check_enemy_presence,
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

        suppress_enemy = (
            check_enemy_presence
            and min_enemy_prob > 0.0
            and has_enemy_prob < min_enemy_prob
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
            if kind == "enemy" and suppress_enemy:
                continue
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

        if not check_enemy_presence:
            has_enemy_prob = max((b.confidence for b in boxes if b.kind == "enemy"), default=0.0)

        result = LolDetectionResult(
            has_enemy_prob=has_enemy_prob,
            boxes=boxes,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            image_size=orig_img.size,
            enemy_presence_checked=check_enemy_presence,
            raw_answers=answers,
        )
        return orig_img, result

    def annotate_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        *,
        detect_fps: float = 2.0,
        start_second: float = 0.0,
        max_seconds: float = 15.0,
        max_output_fps: int = 24,
        output_max_width: int = 1280,
        custom_target: str = "",
        check_enemy_presence: bool = True,
        min_enemy_prob: float = 0.35,
        detect_second_enemy: bool = False,
        detect_ally: bool = False,
        min_confidence: float = 0.25,
        max_infer_side: int = 960,
        progress_callback: Callable[[dict[str, Any], Image.Image], None] | None = None,
    ) -> LolVideoSummary:
        """Stream-decode a LOL video, annotate enemy positions on sampled keyframes, and export H.264 MP4."""
        import av

        in_path = Path(video_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"找不到视频文件: {in_path}")
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        start_second = max(0.0, float(start_second))
        max_seconds = max(0.0, float(max_seconds))
        detect_fps = max(0.1, float(detect_fps))
        detect_interval = 1.0 / detect_fps

        t_wall_start = time.perf_counter()
        latencies: list[float] = []
        keyframe_logs: list[dict[str, Any]] = []
        frames_written = 0
        keyframes_with_enemy = 0
        last_clip_t = 0.0

        with av.open(str(in_path)) as inp:
            if not inp.streams.video:
                raise ValueError(f"文件不包含视频轨道: {in_path}")
            vstream = inp.streams.video[0]
            vstream.thread_type = "AUTO"

            rate = vstream.average_rate or vstream.guessed_rate
            src_fps = float(rate) if rate is not None else 30.0
            if not math.isfinite(src_fps) or src_fps < 1.0 or src_fps > 120.0:
                src_fps = 30.0

            source_duration_sec: float | None = None
            if inp.duration is not None and inp.duration > 0:
                source_duration_sec = float(inp.duration) / float(av.time_base)
            elif vstream.duration is not None and vstream.time_base is not None and vstream.duration > 0:
                source_duration_sec = float(vstream.duration * vstream.time_base)

            out_fps = max(1, int(round(min(src_fps, float(max(1, max_output_fps))))))
            if out_fps < int(math.ceil(detect_fps)) and src_fps >= detect_fps:
                out_fps = min(int(round(src_fps)), int(math.ceil(detect_fps)))
            out_interval = 1.0 / float(out_fps)

            src_w = int(vstream.codec_context.width or 0)
            src_h = int(vstream.codec_context.height or 0)
            out_w, out_h = _even_output_size(src_w, src_h, output_max_width) if src_w and src_h else (0, 0)

            out_container = None
            out_stream = None
            first_pts_sec: float | None = None
            next_out_t: float | None = None
            next_detect_t: float | None = None
            latest_res: LolDetectionResult | None = None

            try:
                for raw_idx, frame in enumerate(inp.decode(video=0)):
                    t = float(frame.time) if frame.time is not None else raw_idx / src_fps
                    if first_pts_sec is None:
                        first_pts_sec = t
                    rel_t = max(0.0, t - first_pts_sec)

                    if rel_t + 1e-4 < start_second:
                        continue
                    clip_t = rel_t - start_second
                    if max_seconds > 0.0 and clip_t > max_seconds + 1e-4:
                        break
                    last_clip_t = clip_t

                    if next_out_t is None:
                        next_out_t = 0.0
                    if clip_t + 1e-4 < next_out_t:
                        continue

                    pil_img = frame.to_image().convert("RGB")
                    if out_container is None:
                        if out_w <= 0 or out_h <= 0:
                            out_w, out_h = _even_output_size(pil_img.width, pil_img.height, output_max_width)
                        out_container = av.open(str(out_path), mode="w", options={"movflags": "+faststart"})
                        out_stream = out_container.add_stream("libx264", rate=out_fps)
                        out_stream.width = out_w
                        out_stream.height = out_h
                        out_stream.pix_fmt = "yuv420p"
                        out_stream.time_base = Fraction(1, out_fps)
                        out_stream.options = {"crf": "23", "preset": "fast"}

                    if pil_img.size != (out_w, out_h):
                        out_img = pil_img.resize((out_w, out_h), Image.Resampling.LANCZOS)
                    else:
                        out_img = pil_img

                    is_keyframe = next_detect_t is None or clip_t + 1e-4 >= next_detect_t
                    if is_keyframe:
                        _, latest_res = self.detect(
                            out_img,
                            custom_target=custom_target,
                            check_enemy_presence=check_enemy_presence,
                            min_enemy_prob=min_enemy_prob,
                            detect_second_enemy=detect_second_enemy,
                            detect_ally=detect_ally,
                            min_confidence=min_confidence,
                            max_infer_side=max_infer_side,
                        )
                        latencies.append(latest_res.latency_ms)
                        enemy_boxes = [b for b in latest_res.boxes if b.kind == "enemy"]
                        if enemy_boxes:
                            keyframes_with_enemy += 1
                        kf_entry = {
                            "keyframe_idx": len(latencies),
                            "timestamp_sec": round(rel_t, 2),
                            "clip_sec": round(clip_t, 2),
                            "has_enemy_prob": round(latest_res.has_enemy_prob, 4),
                            "enemy_count": len(enemy_boxes),
                            "boxes": [
                                {
                                    "label": b.label,
                                    "kind": b.kind,
                                    "confidence": round(b.confidence, 4),
                                    "center": b.center_pixel(out_w, out_h),
                                    "rect": b.to_pixel_rect(out_w, out_h),
                                }
                                for b in latest_res.boxes
                            ],
                            "latency_ms": round(latest_res.latency_ms, 1),
                            "input_tokens": latest_res.input_tokens,
                        }
                        keyframe_logs.append(kf_entry)

                        next_detect_t = (0.0 if next_detect_t is None else next_detect_t) + detect_interval
                        while next_detect_t <= clip_t + 1e-4:
                            next_detect_t += detect_interval

                    if latest_res is not None:
                        enemy_cnt = sum(1 for b in latest_res.boxes if b.kind == "enemy")
                        prob_tag = (
                            f"EnemyProb {latest_res.has_enemy_prob * 100:4.0f}%"
                            if latest_res.enemy_presence_checked
                            else f"Enemies:{enemy_cnt}"
                        )
                        hud_text = (
                            f"SenseNova-Decision-4B | t={rel_t:05.1f}s | {prob_tag} | "
                            f"Boxes:{len(latest_res.boxes)} | {latest_res.latency_ms:.0f}ms"
                        )
                    else:
                        hud_text = f"SenseNova-Decision-4B | t={rel_t:05.1f}s"

                    annotated = render_lol_annotations(out_img, latest_res, hud_text=hud_text)

                    # Keep output timeline aligned to real time even for VFR screen recordings.
                    repeat = 0
                    max_repeat = max(1, out_fps)
                    while next_out_t <= clip_t + 1e-4 and repeat < max_repeat:
                        vf = av.VideoFrame.from_image(annotated)
                        vf.pts = frames_written
                        vf.time_base = Fraction(1, out_fps)
                        for pkt in out_stream.encode(vf):
                            out_container.mux(pkt)
                        frames_written += 1
                        next_out_t += out_interval
                        repeat += 1
                    if next_out_t <= clip_t + 1e-4:
                        next_out_t = clip_t + out_interval

                    if is_keyframe and progress_callback is not None:
                        est_clip = (
                            max_seconds
                            if max_seconds > 0.0 and (source_duration_sec is None or source_duration_sec - start_second > max_seconds)
                            else max(0.0, (source_duration_sec or clip_t) - start_second)
                        )
                        est_total_kf = max(len(latencies), int(math.floor(est_clip * detect_fps)) + 1) if est_clip > 0 else len(latencies)
                        progress_callback(
                            {
                                **keyframe_logs[-1],
                                "est_total_keyframes": est_total_kf,
                                "est_clip_sec": round(est_clip, 1),
                                "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
                                "frames_written": frames_written,
                            },
                            annotated,
                        )
            finally:
                if out_container is not None and out_stream is not None:
                    for pkt in out_stream.encode():
                        out_container.mux(pkt)
                    out_container.close()

        if frames_written == 0:
            raise RuntimeError(
                f"未从视频中解码到可处理帧（请检查 START_SECOND={start_second}s 是否超过视频时长）。"
            )

        total_wall_sec = time.perf_counter() - t_wall_start
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        return LolVideoSummary(
            input_path=in_path,
            output_path=out_path,
            source_duration_sec=source_duration_sec,
            processed_duration_sec=max(last_clip_t, frames_written / float(out_fps)),
            source_fps=src_fps,
            output_fps=out_fps,
            detect_fps=detect_fps,
            output_size=(out_w, out_h),
            frames_written=frames_written,
            keyframes_detected=len(latencies),
            keyframes_with_enemy=keyframes_with_enemy,
            avg_latency_ms=avg_latency,
            total_wall_sec=total_wall_sec,
            keyframe_logs=keyframe_logs,
        )

    def locate_video_event(
        self,
        video_path: str | Path,
        event_instructions: str,
        *,
        state: str = "League of Legends (LOL) gameplay video.",
    ) -> LolEventGroundingResult:
        """Run native SenseNova-Decision-4B temporal_grounding on a LOL video file."""
        in_path = Path(video_path).expanduser().resolve()
        if not in_path.is_file():
            raise FileNotFoundError(f"找不到视频文件: {in_path}")
        query = event_instructions.strip()
        if not query:
            raise ValueError("请输入需要定位的视频事件描述（event_instructions）。")

        payload = {
            "state": state,
            "videos": [{"path": str(in_path)}],
            "questions": {
                "event": {
                    "type": "temporal_grounding",
                    "video": 0,
                    "instructions": query,
                }
            },
        }
        t0 = time.perf_counter()
        raw = self.predictor.predict(payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answers = dict(raw.get("answers", {}))
        ev = answers.get("event", {})
        seg = ev.get("segment") or [0.0, 0.0]
        start_sec = float(seg[0]) if len(seg) >= 1 else 0.0
        end_sec = float(seg[1]) if len(seg) >= 2 else start_sec
        duration_sec = float(ev.get("duration", 0.0))
        confidence = float(ev.get("confidence", 0.0))
        input_tokens = int(raw.get("usage", {}).get("input_tokens", 0))

        return LolEventGroundingResult(
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=duration_sec,
            confidence=confidence,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            raw_answers=answers,
        )


_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "enemy": (255, 68, 78),
    "custom": (255, 196, 46),
    "ally": (56, 232, 138),
}


def render_lol_annotations(
    image: Image.Image,
    result: LolDetectionResult | None,
    *,
    hud_text: str | None = None,
) -> Image.Image:
    """Draw high-visibility bounding boxes, crosshairs, and optional HUD bar onto a LOL frame."""
    annotated = image.convert("RGB").copy()
    w, h = annotated.size
    draw = ImageDraw.Draw(annotated)

    # Scale stroke & font proportionally so annotations look crisp on both 720p and 4K frames.
    scale = max(1.0, min(w, h) / 720.0)
    line_w = max(3, int(round(3.5 * scale)))
    font_size = max(14, int(round(16 * scale)))
    cross_r = max(8, int(round(10 * scale)))
    font = _load_font(font_size)

    if result is not None:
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

    if hud_text:
        hud_font = _load_font(max(13, int(round(14 * scale))))
        tb = draw.textbbox((0, 0), hud_text, font=hud_font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        pad_x = max(8, int(round(8 * scale)))
        pad_y = max(5, int(round(5 * scale)))
        margin = max(10, int(round(10 * scale)))
        draw.rounded_rectangle(
            [margin, margin, min(w - margin, margin + tw + pad_x * 2), margin + th + pad_y * 2],
            radius=max(5, int(round(6 * scale))),
            fill=(14, 18, 28),
            outline=(70, 90, 125),
            width=max(1, int(round(1.5 * scale))),
        )
        draw.text((margin + pad_x, margin + pad_y), hud_text, fill=(238, 244, 255), font=hud_font)

    return annotated
