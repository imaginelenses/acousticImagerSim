"""Event-driven acoustic environment with observations and privileged metadata."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from .pose import RigidPose
from .propagation import DiffuseNoiseField, synthesize_block
from .room import ShoeboxRoom
from .sources import Source

_REFERENCE_PRESSURE_PA = 20e-6


@dataclass(frozen=True)
class MicTolerances:
    """Seeded synthetic microphone tolerances for repeatable hardware variation.

    The values are deliberately configurable and are not claims about a specific
    microphone product. They are sampled once per ``AcousticEnv.reset(seed)``:
    variation stays fixed across blocks within a run and varies across seeds.
    """

    gain_tolerance_db: float = 1.0          # +/- 1.0 dB sensitivity matching
    phase_tolerance_deg: float = 3.0        # +/- 3.0 deg phase matching
    position_tolerance_xy_m: float = 0.0001 # +/- 0.10 mm SMT pick-and-place / port tolerance
    position_tolerance_z_m: float = 0.00005 # +/- 0.05 mm PCB coplanarity tolerance
    self_noise_db_spl: float = 28.0         # ~28 dB SPL equivalent input noise (EIN)
    diffuse_noise_db_spl: float = 35.0      # ~35 dB SPL isotropic ambient room noise floor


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
        reflection_order: int = 1, noise_std: float | None = None,
        initial_pose: RigidPose | None = None, speed_of_sound: float = 343.0,
        front_baffle: bool = True, tolerances: MicTolerances | None = None,
        air_absorption: bool = True, temperature_c: float = 20.0,
        relative_humidity_pct: float = 50.0, pressure_kpa: float = 101.325,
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
        self.tolerances = tolerances or MicTolerances()
        self.noise_std = (
            _REFERENCE_PRESSURE_PA * 10.0 ** (self.tolerances.self_noise_db_spl / 20.0)
            if noise_std is None
            else float(noise_std)
        )
        self.speed_of_sound = speed_of_sound
        self.front_baffle = front_baffle
        self.air_absorption = bool(air_absorption)
        self.temperature_c = float(temperature_c)
        self.relative_humidity_pct = float(relative_humidity_pct)
        self.pressure_kpa = float(pressure_kpa)
        self.initial_pose = initial_pose or RigidPose.identity((0, 0, -room.depth / 2 + 0.25))
        self.pose = self.initial_pose
        self.set_reflection_order(reflection_order)
        self._initial_reflection_order = reflection_order
        self.seed = 0
        self.sample_cursor = 0
        self.step_count = 0
        self._configure_seed(0)

    def _configure_seed(self, seed: int) -> None:
        """Sample deterministic per-mic tolerances and diffuse ambient floor from seed."""
        n_mics = len(self.mic_positions_local)
        rng = np.random.default_rng((seed, 1009))
        tol = self.tolerances

        def _clipped_normal(limit: float, shape: int | tuple[int, ...]) -> np.ndarray:
            if limit <= 0.0:
                return np.zeros(shape, dtype=float)
            return np.clip(rng.normal(0.0, limit / 3.0, size=shape), -limit, limit)

        gain_db = _clipped_normal(tol.gain_tolerance_db, n_mics)
        self.mic_gain_linear = 10.0 ** (gain_db / 20.0)
        self.mic_phase_rad = np.deg2rad(_clipped_normal(tol.phase_tolerance_deg, n_mics))
        xy_err = _clipped_normal(tol.position_tolerance_xy_m, (n_mics, 2))
        z_err = _clipped_normal(tol.position_tolerance_z_m, (n_mics, 1))
        self.mic_pos_offset_m = np.hstack((xy_err, z_err))
        # Physical mic positions include manufacturing offsets; imager only knows nominal CAD coords
        self._physical_mic_positions_local = self.mic_positions_local + self.mic_pos_offset_m
        self.diffuse_field = DiffuseNoiseField.create(
            self.sample_rate,
            total_db_spl=tol.diffuse_noise_db_spl,
            seed=seed + 7919,
            reference_pa=_REFERENCE_PRESSURE_PA,
        )

    def set_reflection_order(self, order: int) -> None:
        if order not in (0, 1, 2):
            raise ValueError("reflection order must be 0, 1, or 2")
        self.reflection_order = order

    def _observe(self, move_rejected: bool = False) -> tuple[Observation, Info]:
        signals = synthesize_block(
            self.sources, self._physical_mic_positions_local, self.pose, self.room,
            self.sample_rate, self.sample_cursor, self.block_samples,
            max_order=self.reflection_order, noise_std=self.noise_std,
            front_baffle=self.front_baffle, seed=(self.seed, self.step_count),
            speed_of_sound=self.speed_of_sound,
            mic_gain_linear=self.mic_gain_linear,
            mic_phase_rad=self.mic_phase_rad,
            diffuse_field=self.diffuse_field,
            air_absorption=self.air_absorption,
            temperature_c=self.temperature_c,
            relative_humidity_pct=self.relative_humidity_pct,
            pressure_kpa=self.pressure_kpa,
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
        self._configure_seed(seed)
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
