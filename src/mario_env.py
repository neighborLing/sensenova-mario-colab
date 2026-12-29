"""Super Mario Bros environment wrapper with Python 3.12 + NumPy 2.x compatibility.

Fixes NEP 50 uint8 overflow bugs in `nes-py` and `gym-super-mario-bros` at runtime
so Google Colab users do NOT need to downgrade NumPy or restart the runtime.
Also handles NES jump-button release timing so consecutive jumps always register.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Six high-signal macro actions tailored for SenseNova-Decision-4B structured choice.
MARIO_ACTIONS: dict[str, dict[str, Any]] = {
    "right_run": {
        "buttons": ["right", "B"],
        "hold_frames": 8,
        "release_tail": 0,
        "label_zh": "向右快跑",
        "description": (
            "Sprint right on flat safe ground when no enemy, pipe, or pit is immediately "
            "blocking Mario's path."
        ),
    },
    "right_jump": {
        "buttons": ["right", "A"],
        "hold_frames": 10,
        "release_tail": 2,
        "label_zh": "向右跳跃",
        "description": (
            "Jump forward-right to hop over a nearby Goomba/Koopa enemy, small pipe, "
            "low staircase block, or small gap."
        ),
    },
    "right_high_jump": {
        "buttons": ["right", "A", "B"],
        "hold_frames": 16,
        "release_tail": 2,
        "label_zh": "向右助跑大跳",
        "description": (
            "Long high running jump to clear a tall green pipe, wide bottomless pit, "
            "high brick ledge, or multiple enemies ahead."
        ),
    },
    "jump_in_place": {
        "buttons": ["A"],
        "hold_frames": 10,
        "release_tail": 2,
        "label_zh": "原地跳跃",
        "description": (
            "Jump vertically in place to hit a question-mark/brick block directly above "
            "Mario or avoid a ground hazard without moving forward."
        ),
    },
    "left_retreat": {
        "buttons": ["left"],
        "hold_frames": 8,
        "release_tail": 0,
        "label_zh": "向左后退",
        "description": (
            "Step back to the left to create runway space before a tall pipe/ledge or "
            "back away from a close incoming enemy."
        ),
    },
    "wait": {
        "buttons": ["NOOP"],
        "hold_frames": 6,
        "release_tail": 0,
        "label_zh": "原地等待",
        "description": (
            "Pause briefly while airborne/landing or waiting for a moving enemy or "
            "hazard timing to clear."
        ),
    },
}

ACTION_KEYS: list[str] = list(MARIO_ACTIONS.keys())
JOYPAD_MOVEMENTS: list[list[str]] = [MARIO_ACTIONS[k]["buttons"] for k in ACTION_KEYS] + [
    ["right"]  # Index -1: helper button combo used for releasing 'A' during macro tail
]

_PATCHED = False


def patch_nes_numpy2() -> None:
    """Monkey-patch `nes_py._rom.ROM`, `SuperMarioBrosEnv`, and `gym` for NumPy 2.x safety."""
    global _PATCHED
    if _PATCHED:
        return

    # gym==0.26.2 passive_env_checker references removed `np.bool8` under NumPy 2.x.
    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_  # type: ignore[attr-defined]

    import gym_super_mario_bros.smb_env as smb_mod
    import nes_py._rom as rom_mod

    # Patch nes_py._rom.ROM uint8 header arithmetic (prevents OverflowError on NumPy 2.x).
    rom_mod.ROM.prg_rom_size = property(lambda self: 16 * int(self.header[4]))
    rom_mod.ROM.chr_rom_size = property(lambda self: 8 * int(self.header[5]))
    rom_mod.ROM.prg_ram_size = property(
        lambda self: 8 * (1 if int(self.header[8]) == 0 else int(self.header[8]))
    )
    rom_mod.ROM.prg_rom_stop = property(
        lambda self: int(self.prg_rom_start) + int(self.prg_rom_size) * 1024
    )
    rom_mod.ROM.chr_rom_stop = property(
        lambda self: int(self.chr_rom_start) + int(self.chr_rom_size) * 1024
    )

    # Patch SuperMarioBrosEnv RAM reads so all arithmetic operates on Python ints.
    cls = smb_mod.SuperMarioBrosEnv
    cls._level = property(lambda self: int(self.ram[0x075F]) * 4 + int(self.ram[0x075C]))
    cls._world = property(lambda self: int(self.ram[0x075F]) + 1)
    cls._stage = property(lambda self: int(self.ram[0x075C]) + 1)
    cls._area = property(lambda self: int(self.ram[0x0760]) + 1)
    cls._life = property(lambda self: int(self.ram[0x075A]))
    cls._x_position = property(
        lambda self: int(self.ram[0x6D]) * 0x100 + int(self.ram[0x86])
    )
    cls._left_x_position = property(
        lambda self: (int(self.ram[0x86]) - int(self.ram[0x071C])) % 256
    )
    cls._y_pixel = property(lambda self: int(self.ram[0x03B8]))
    cls._y_viewport = property(lambda self: int(self.ram[0x00B5]))
    cls._player_state = property(lambda self: int(self.ram[0x000E]))

    _PATCHED = True


@dataclass
class StepSummary:
    """Aggregated result of executing one high-level decision macro in NES Mario."""

    frame: np.ndarray
    frames_captured: list[np.ndarray] = field(default_factory=list)
    total_reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    x_delta: int = 0
    stuck_steps: int = 0


_BUTTON_BITS: dict[str, int] = {
    "right": 0b10000000,
    "left": 0b01000000,
    "down": 0b00100000,
    "up": 0b00010000,
    "start": 0b00001000,
    "select": 0b00000100,
    "B": 0b00000010,
    "A": 0b00000001,
    "NOOP": 0b00000000,
}

_ROM_MODES = ("vanilla", "downsample", "pixel", "rectangle")


def _buttons_to_byte(buttons: list[str]) -> int:
    value = 0
    for btn in buttons:
        value |= _BUTTON_BITS[btn]
    return value


def _parse_mario_env_id(env_id: str) -> dict[str, Any]:
    """Parse standard gym-super-mario-bros env IDs into SuperMarioBrosEnv kwargs."""
    import re

    m = re.fullmatch(r"SuperMarioBros(2)?(?:-(\d+)-(\d+))?-v([0-3])", env_id.strip())
    if not m:
        return {"rom_mode": "vanilla", "lost_levels": False, "target": (1, 1)}
    is_lost = m.group(1) == "2"
    target = (int(m.group(2)), int(m.group(3))) if m.group(2) and m.group(3) else None
    rom_mode = _ROM_MODES[int(m.group(4))]
    return {"rom_mode": rom_mode, "lost_levels": is_lost, "target": target}


class MarioGameEnv:
    """Clean, Colab-safe Super Mario Bros environment with macro action execution.

    Instantiates `SuperMarioBrosEnv` directly and sends raw NES joypad bitmasks,
    completely bypassing `gym.make()` / `PassiveEnvChecker` / `JoypadSpace` so
    `gym` vs `gymnasium` space-type mismatches never occur on Colab Python 3.13.
    """

    def __init__(self, env_id: str = "SuperMarioBros-1-1-v0") -> None:
        patch_nes_numpy2()

        import warnings
        from gym_super_mario_bros.smb_env import SuperMarioBrosEnv

        self.env_id = env_id
        kwargs = _parse_mario_env_id(env_id)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.env = SuperMarioBrosEnv(**kwargs)

        self._action_to_byte = {
            k: _buttons_to_byte(MARIO_ACTIONS[k]["buttons"]) for k in ACTION_KEYS
        }
        self._right_only_byte = _buttons_to_byte(["right"])
        self._noop_byte = _buttons_to_byte(["NOOP"])

        self.last_info: dict[str, Any] = {}
        self.last_x: int = 0
        self.max_x: int = 0
        self.stuck_steps: int = 0
        self.last_frame: np.ndarray | None = None

    def _unpack_reset(self, result: Any) -> tuple[np.ndarray, dict[str, Any]]:
        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
            return np.array(obs, copy=True), dict(info or {})
        return np.array(result, copy=True), {}

    def _unpack_step(self, result: Any) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            return np.array(obs, copy=True), float(reward), bool(terminated or truncated), dict(info)
        obs, reward, done, info = result
        return np.array(obs, copy=True), float(reward), bool(done), dict(info)

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self._unpack_reset(self.env.reset())
        # Step 1 NOOP frame so `info` is populated with x_pos, y_pos, time, etc.
        obs, _, _, info = self._unpack_step(self.env.step(self._noop_byte))
        self.last_frame = obs
        self.last_info = info
        self.last_x = int(info.get("x_pos", 0))
        self.max_x = self.last_x
        self.stuck_steps = 0
        return obs, info

    def step_macro(
        self,
        action_name: str,
        *,
        frame_scale: float = 1.0,
        record_every: int = 2,
    ) -> StepSummary:
        """Execute a macro action over multiple NES frames with proper jump release."""
        if action_name not in self._action_to_byte:
            action_name = "right_run"

        spec = MARIO_ACTIONS[action_name]
        action_byte = self._action_to_byte[action_name]
        hold_frames = max(2, int(round(spec["hold_frames"] * frame_scale)))
        release_tail = int(spec["release_tail"])
        active_frames = max(1, hold_frames - release_tail)

        # Tail action releases 'A' while preserving horizontal momentum if moving right.
        tail_byte = self._right_only_byte if "right" in spec["buttons"] else self._noop_byte

        prev_x = int(self.last_info.get("x_pos", self.last_x))
        total_reward = 0.0
        done = False
        frames: list[np.ndarray] = []
        obs = self.last_frame
        info = self.last_info

        for f_idx in range(hold_frames):
            btn_byte = action_byte if f_idx < active_frames else tail_byte
            obs, reward, done, info = self._unpack_step(self.env.step(btn_byte))
            total_reward += reward
            if f_idx % max(1, record_every) == 0 or done or f_idx == hold_frames - 1:
                frames.append(obs)
            if done:
                break

        curr_x = int(info.get("x_pos", prev_x))
        x_delta = curr_x - prev_x
        if curr_x > self.max_x:
            self.max_x = curr_x

        if abs(x_delta) <= 2 and not done:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0

        self.last_x = curr_x
        self.last_frame = obs
        self.last_info = info

        return StepSummary(
            frame=obs,
            frames_captured=frames,
            total_reward=total_reward,
            done=done,
            info=info,
            x_delta=x_delta,
            stuck_steps=self.stuck_steps,
        )

    def close(self) -> None:
        self.env.close()
