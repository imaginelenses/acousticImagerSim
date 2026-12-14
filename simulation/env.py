"""Event-driven acoustic environment with observations and privileged metadata."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from .pose import RigidPose
from .propagation import synthesize_block
from .room import ShoeboxRoom
from .sources import Source


class Observation(TypedDict):
    mic_signals: np.ndarray
    time_s: float
    sample_rate: float


class Info(TypedDict):
    pose: RigidPose
    sources: list[Source]
    reflection_order: int
    step: int
    move_rejected: bool


class Action(TypedDict, total=False):
    yaw: float
    pitch: float
    local_delta: tuple[float, float, float]
    reset_pose: bool


class AcousticEnv:
    """Advance simulated time one block only when reset or step is requested."""

    def __init__(
        self, room: ShoeboxRoom, sources: Sequence[Source], mic_positions_local: np.ndarray,
        sample_rate: float = 96_000.0, block_duration_s: float = 0.07,
        reflection_order: int = 0, noise_std: float = 1e-7,
        initial_pose: RigidPose | None = None, speed_of_sound: float = 343.0,
        front_baffle: bool = False,
    ) -> None:
        if sample_rate <= 0 or block_duration_s <= 0:
            raise ValueError("sample rate and block duration must be positive")
        self.room = room
        self.sources = list(sources)
        self.mic_positions_local = np.asarray(mic_positions_local, dtype=float).copy()
        self.sample_rate = sample_rate
        self.block_samples = int(round(sample_rate * block_duration_s))
        if self.block_samples < 1:
            raise ValueError("block duration must contain at least one sample")
        self.noise_std = noise_std
        self.speed_of_sound = speed_of_sound
        self.front_baffle = front_baffle
        self.initial_pose = initial_pose or RigidPose.identity((0, 0, -room.depth / 2 + 0.25))
        self.pose = self.initial_pose
        self.set_reflection_order(reflection_order)
        self._initial_reflection_order = reflection_order
        self.seed = 0
        self.sample_cursor = 0
        self.step_count = 0

    def set_reflection_order(self, order: int) -> None:
        if order not in (0, 1, 2):
            raise ValueError("reflection order must be 0, 1, or 2")
        self.reflection_order = order

    def _observe(self, move_rejected: bool = False) -> tuple[Observation, Info]:
        signals = synthesize_block(
            self.sources, self.mic_positions_local, self.pose, self.room,
            self.sample_rate, self.sample_cursor, self.block_samples,
            max_order=self.reflection_order, noise_std=self.noise_std,
            front_baffle=self.front_baffle, seed=(self.seed, self.step_count),
            speed_of_sound=self.speed_of_sound,
        )
        observation: Observation = {"mic_signals": signals, "time_s": self.sample_cursor / self.sample_rate,
                                    "sample_rate": self.sample_rate}
        info: Info = {"pose": self.pose, "sources": self.sources, "reflection_order": self.reflection_order,
                      "step": self.step_count, "move_rejected": move_rejected}
        self.sample_cursor += self.block_samples
        self.step_count += 1
        return observation, info

    def reset(self, seed: int = 0) -> tuple[Observation, Info]:
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.seed = seed
        self.sample_cursor = 0
        self.step_count = 0
        self.pose = self.initial_pose
        self.reflection_order = self._initial_reflection_order
        return self._observe()

    def step(self, action: Action | None = None) -> tuple[Observation, Info]:
        rejected = False
        if action:
            unknown = set(action) - {"yaw", "pitch", "local_delta", "reset_pose"}
            if unknown:
                raise ValueError(f"unknown action fields: {sorted(unknown)}")
            if action.get("reset_pose", False):
                candidate = self.initial_pose
            else:
                candidate = self.pose.moved(
                    yaw=float(action.get("yaw", 0.0)),
                    pitch=float(action.get("pitch", 0.0)),
                    local_delta=action.get("local_delta", (0.0, 0.0, 0.0)),
                )
            low, high = self.room.bounds
            if np.all(candidate.translation >= low + 0.05) and np.all(candidate.translation <= high - 0.05):
                self.pose = candidate
            else:
                rejected = True
        return self._observe(rejected)
