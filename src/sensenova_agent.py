"""SenseNova-Decision-4B inference loader & Super Mario Bros decision agent.

Optimized for Google Colab Free T4 (15 GB VRAM, Turing sm_75) as well as L4 / A100.
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .mario_env import ACTION_KEYS, MARIO_ACTIONS


def frame_to_data_url(frame: np.ndarray, *, fmt: str = "JPEG", quality: int = 92) -> str:
    """Encode an HxWx3 RGB numpy frame into a base64 Data URL accepted by SenseNova-Decision."""
    img = Image.fromarray(frame.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _verify_predictor(predictor: Any) -> bool:
    """Run a tiny dummy single-image choice forward pass to verify finite probabilities."""
    dummy = np.zeros((120, 128, 3), dtype=np.uint8)
    dummy[40:80, 40:80, 0] = 220
    payload = {
        "images": [frame_to_data_url(dummy)],
        "state": "Sanity check frame <image:1>.",
        "questions": {
            "ping": {
                "type": "choice",
                "instructions": "Pick any valid test option.",
                "criteria": {"a": "Option A", "b": "Option B"},
            }
        },
    }
    res = predictor.predict(payload)
    probs = res.get("answers", {}).get("ping", {}).get("probabilities", {})
    if not probs:
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in probs.values())


def load_sensenova_for_colab(
    model_dir: str | Path = "./models/SenseNova-Decision-4B",
    *,
    repo_dir: str | Path | None = "./SenseNova-Decision",
    dtype_mode: str = "auto",
    max_ctx: int = 8192,
    profile: str = "raw",
) -> tuple[Any, dict[str, Any]]:
    """Load SenseNova-Decision-4B with automatic Colab T4 / L4 / A100 adaptation.

    Args:
        model_dir: Local directory containing `model.safetensors` and `native/`.
        repo_dir: Cloned `OpenSenseNova/SenseNova-Decision` repo path.
        dtype_mode: `"auto"` (FP16 on T4 sm_75 with NaN fallback to BF16; BF16 on sm_80+),
            `"fp16"`, or `"bf16"`.
        max_ctx: Context limit (`SENSENOVA_DECISION_MAX_CTX`) to avoid OOM on 15 GB T4.
        profile: Output profile (`"raw"` or `"decisive"`).

    Returns:
        `(predictor, runtime_info)` tuple.
    """
    import torch

    os.environ.setdefault("SENSENOVA_DECISION_MAX_CTX", str(max_ctx))

    if repo_dir is not None:
        repo_path = str(Path(repo_dir).expanduser().resolve())
        if Path(repo_path).is_dir() and repo_path not in sys.path:
            sys.path.insert(0, repo_path)

    from sensenova_decision import load_model

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        is_ampere_plus = major >= 8
        device = "cuda:0"
    else:
        gpu_name = "CPU (未检测到 GPU)"
        major, minor = 0, 0
        vram_gb = 0.0
        is_ampere_plus = False
        device = "cpu"
        print(
            "[警告] 未检测到 CUDA GPU！请在 Colab 菜单选择：代码执行程序 -> 更改运行时类型 -> T4 GPU。"
        )

    # On Turing T4 (sm_75), disable BF16 Triton prefill fusion & CUDA graph to avoid PTX failures.
    fast_kernels = bool(is_ampere_plus)
    cuda_graph = "lazy" if is_ampere_plus else "off"

    t0 = time.perf_counter()
    predictor = load_model(
        str(model_dir),
        device=device,
        profile=profile,
        fast_kernels=fast_kernels,
        cuda_graph=cuda_graph,
    )

    active_dtype = "bfloat16"
    want_fp16 = (
        device.startswith("cuda")
        and (dtype_mode == "fp16" or (dtype_mode == "auto" and not is_ampere_plus))
    )

    if want_fp16:
        try:
            predictor.model.half()
            if _verify_predictor(predictor):
                active_dtype = "float16 (backbone) + float32 (heads)"
            else:
                raise RuntimeError("FP16 sanity check returned non-finite probabilities")
        except Exception as exc:
            print(f"[提示] T4 FP16 校验未通过 ({exc})，自动回退至安全的 BF16 + FP32 决策头模式。")
            predictor.model.bfloat16()
            active_dtype = "bfloat16 (fallback) + float32 (heads)"
            if not _verify_predictor(predictor):
                raise RuntimeError("SenseNova-Decision-4B 推理自检失败，请检查模型权重完整性。")
    else:
        if not _verify_predictor(predictor):
            raise RuntimeError("SenseNova-Decision-4B 推理自检失败，请检查模型权重完整性。")
        active_dtype = "bfloat16 (backbone) + float32 (heads)"

    load_sec = time.perf_counter() - t0
    allocated_gb = (
        torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    )

    info = {
        "gpu_name": gpu_name,
        "compute_capability": f"sm_{major}{minor}" if major else "cpu",
        "vram_total_gb": round(vram_gb, 2),
        "vram_allocated_gb": round(allocated_gb, 2),
        "dtype": active_dtype,
        "fast_kernels": fast_kernels,
        "cuda_graph": cuda_graph,
        "load_seconds": round(load_sec, 1),
    }
    return predictor, info


@dataclass
class DecisionResult:
    """Structured output returned by SenseNovaMarioAgent on one decision step."""

    action: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    input_tokens: int = 0
    mario_box: dict[str, float] | None = None
    hazard_box: dict[str, float] | None = None
    override_reason: str | None = None
    raw_answers: dict[str, Any] = field(default_factory=dict)


class SenseNovaMarioAgent:
    """Zero-shot multimodal Super Mario Bros player powered by SenseNova-Decision-4B."""

    def __init__(
        self,
        predictor: Any,
        *,
        use_history_frame: bool = True,
        anti_stuck_assist: bool = True,
    ) -> None:
        self.predictor = predictor
        self.use_history_frame = use_history_frame
        self.anti_stuck_assist = anti_stuck_assist
        self._criteria = {k: MARIO_ACTIONS[k]["description"] for k in ACTION_KEYS}

    def build_payload(
        self,
        curr_frame: np.ndarray,
        prev_frame: np.ndarray | None,
        *,
        info: dict[str, Any] | None = None,
        last_action: str | None = None,
        stuck_steps: int = 0,
        detect_boxes: bool = False,
    ) -> dict[str, Any]:
        info = info or {}
        curr_url = frame_to_data_url(curr_frame)

        if self.use_history_frame and prev_frame is not None:
            prev_url = frame_to_data_url(prev_frame)
            images = [prev_url, curr_url]
            frame_desc = (
                "Two consecutive NES Super Mario Bros World 1-1 screenshots: "
                "Previous frame <image:1> and Current frame <image:2>. "
                "Compare them to perceive Mario's motion and approaching enemies."
            )
            curr_img_idx = 1
        else:
            images = [curr_url]
            frame_desc = "Current NES Super Mario Bros World 1-1 screenshot <image:1>."
            curr_img_idx = 0

        x_pos = info.get("x_pos", 0)
        y_pos = info.get("y_pos", 0)
        status = info.get("status", "small")
        time_left = info.get("time", 400)

        stuck_hint = (
            " WARNING: Mario's horizontal x_pos has been blocked for multiple steps "
            "(likely touching a green pipe, staircase, or wall). You MUST jump high "
            "(right_high_jump) or step back (left_retreat) to clear the obstacle!"
            if stuck_steps >= 2
            else ""
        )

        state = (
            f"{frame_desc}\n"
            f"Telemetry: x_pos={x_pos}, y_pos={y_pos}, status={status}, "
            f"time={time_left}, last_action={last_action or 'none'}, stuck_steps={stuck_steps}."
            f"{stuck_hint}"
        )

        instructions = (
            "You are playing Super Mario Bros (NES) to advance rightward safely to the flagpole. "
            "Inspect the current frame around Mario (small red-and-brown/blue character):\n"
            "1. If a Goomba/Koopa enemy, green pipe, or staircase block is just ahead to Mario's right, "
            "choose right_jump or right_high_jump BEFORE colliding with it.\n"
            "2. If a tall pipe or wide bottomless gap/pit is ahead, choose right_high_jump.\n"
            "3. If Mario is stuck right up against a tall pipe with no runway, choose right_high_jump or left_retreat.\n"
            "4. If the ground ahead is flat and clear of enemies/pits/pipes, choose right_run.\n"
            "Choose the single best next controller action."
        )

        questions: dict[str, Any] = {
            "action": {
                "type": "choice",
                "instructions": instructions,
                "criteria": self._criteria,
            }
        }

        return {
            "images": images,
            "state": state,
            "questions": questions,
        }

    def build_bbox_payload(self, curr_frame: np.ndarray) -> dict[str, Any]:
        """Build a dedicated single-image payload for bbox tasks (`len(images) == 1`, `image == 0`)."""
        return {
            "images": [frame_to_data_url(curr_frame)],
            "state": "NES Super Mario Bros screenshot <image:1>.",
            "questions": {
                "mario_box": {
                    "type": "bbox",
                    "image": 0,
                    "instructions": "Mario, the player character wearing a red hat/shirt",
                },
                "hazard_box": {
                    "type": "bbox",
                    "image": 0,
                    "instructions": (
                        "The nearest obstacle or enemy ahead to the right of Mario "
                        "(such as a green pipe, brown Goomba enemy, or bottomless pit)"
                    ),
                },
            },
        }

    def decide(
        self,
        curr_frame: np.ndarray,
        prev_frame: np.ndarray | None = None,
        *,
        info: dict[str, Any] | None = None,
        last_action: str | None = None,
        stuck_steps: int = 0,
        detect_boxes: bool = False,
    ) -> DecisionResult:
        """Run SenseNova-Decision-4B single-forward-pass inference and return the chosen action."""
        payload = self.build_payload(
            curr_frame,
            prev_frame,
            info=info,
            last_action=last_action,
            stuck_steps=stuck_steps,
            detect_boxes=False,
        )

        t0 = time.perf_counter()
        result = self.predictor.predict(payload)
        action_latency_ms = (time.perf_counter() - t0) * 1000.0

        answers = dict(result.get("answers", {}))
        input_tokens = int(result.get("usage", {}).get("input_tokens", 0))

        action_ans = answers.get("action", {})
        chosen = str(action_ans.get("choice", "right_run"))
        probs = {k: float(action_ans.get("probabilities", {}).get(k, 0.0)) for k in ACTION_KEYS}
        confidence = float(action_ans.get("confidence", probs.get(chosen, 0.0)))

        # Optional lightweight anti-stuck safety fallback when stuck against a tall pipe for 4+ steps.
        override_reason = None
        if self.anti_stuck_assist and stuck_steps >= 4 and chosen == "right_run":
            chosen = "right_high_jump" if stuck_steps % 2 == 0 else "left_retreat"
            override_reason = f"anti-stuck ({stuck_steps} steps)"

        mario_box = None
        hazard_box = None
        if detect_boxes:
            bbox_res = self.predictor.predict(self.build_bbox_payload(curr_frame))
            bbox_answers = bbox_res.get("answers", {})
            answers.update(bbox_answers)
            input_tokens += int(bbox_res.get("usage", {}).get("input_tokens", 0))
            if "mario_box" in bbox_answers and isinstance(bbox_answers["mario_box"].get("bbox"), dict):
                mario_box = {
                    **bbox_answers["mario_box"]["bbox"],
                    "confidence": float(bbox_answers["mario_box"].get("confidence", 0.0)),
                }
            if "hazard_box" in bbox_answers and isinstance(bbox_answers["hazard_box"].get("bbox"), dict):
                hazard_box = {
                    **bbox_answers["hazard_box"]["bbox"],
                    "confidence": float(bbox_answers["hazard_box"].get("confidence", 0.0)),
                }

        return DecisionResult(
            action=chosen,
            confidence=confidence,
            probabilities=probs,
            latency_ms=action_latency_ms,
            input_tokens=input_tokens,
            mario_box=mario_box,
            hazard_box=hazard_box,
            override_reason=override_reason,
            raw_answers=answers,
        )
