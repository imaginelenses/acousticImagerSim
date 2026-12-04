"""Deterministic Phase 1 acceptance checks.

Run from the repository root:
    python tests/verify_phase1.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acoustic_sim import (  # noqa: E402
    RigidPose,
    ShoeboxRoom,
    SoundSource,
    default_sources,
    get_paths,
    synthesize_microphone_signals,
)
from array_geometry import build_spiral_geometry  # noqa: E402
from beamformer import (  # noqa: E402
    BeamformerEngine,
    PinholeCamera,
    ScanGrid,
    apply_dynamic_range,
)


SAMPLE_RATE = 96_000.0


class ArrayGeometryTests(unittest.TestCase):
    def test_counts_keepout_and_aperture(self) -> None:
        geometry = build_spiral_geometry()
        self.assertEqual(geometry.active_coords_m.shape, (64, 3))
        self.assertEqual(geometry.dummy_coords_m.shape, (40, 3))
        self.assertEqual(len(geometry.nodes), 104)
        radii_mm = np.linalg.norm(geometry.all_coords_m[:, :2], axis=1) * 1000.0
        self.assertGreaterEqual(float(radii_mm.min()), 8.5 - 1e-9)
        self.assertGreaterEqual(geometry.max_active_aperture_m * 1000.0, 74.0)
        self.assertLessEqual(geometry.max_active_aperture_m * 1000.0, 76.0)
        self.assertTrue(np.array_equal(geometry.all_coords_m[:, 2], np.zeros(104)))

    def test_occupancy_is_repeatable_and_exportable(self) -> None:
        first = build_spiral_geometry(seed=1234)
        second = build_spiral_geometry(seed=1234)
        self.assertTrue(np.array_equal(first.occupancy, second.occupancy))
        exported = first.as_dict()
        self.assertEqual(exported["active_count"], 64)
        self.assertEqual(exported["dummy_count"], 40)
        self.assertEqual(len(exported["nodes"]), 104)


class PropagationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.array = build_spiral_geometry()
        cls.room = ShoeboxRoom()
        cls.pose = RigidPose.identity((0.0, 0.0, -1.25))

    def test_frequency_transfer_preserves_fractional_delay_phase(self) -> None:
        samples = 4096
        tone_hz = 30_000.0
        waveform = np.zeros(samples)
        waveform[0] = 1.0
        source = SoundSource(np.asarray([0.31, -0.17, 0.82]), waveform)
        channels = synthesize_microphone_signals(
            [source],
            self.array.active_coords_m,
            self.pose,
            self.room,
            SAMPLE_RATE,
        )
        microphones = self.pose.transform_points(self.array.active_coords_m)
        source_bin = np.rint(tone_hz * channels.shape[1] / SAMPLE_RATE).astype(int)
        actual_frequency = source_bin * SAMPLE_RATE / channels.shape[1]
        dry_spectrum = np.fft.rfft(
            waveform, n=channels.shape[1]
        )[source_bin]
        actual = np.fft.rfft(channels, axis=1)[:, source_bin] / dry_spectrum
        distances = np.linalg.norm(microphones - source.position, axis=1)
        expected = np.exp(
            -1j * 2.0 * np.pi * actual_frequency * distances / 343.0
        ) / distances
        normalized_error = np.linalg.norm(actual / expected - 1.0) / np.sqrt(
            actual.size
        )
        self.assertLess(float(normalized_error), 0.08)

    def test_reflection_images_are_dimmer_than_direct(self) -> None:
        source_position = np.asarray([1.6, 0.2, 0.7])
        direct_images, direct_gains = get_paths(
            self.room, source_position, self.pose, max_order=0
        )
        images, gains = get_paths(
            self.room, source_position, self.pose, max_order=1
        )
        self.assertEqual(direct_images.shape, (1, 3))
        self.assertEqual(images.shape[0], 7)
        self.assertEqual(float(direct_gains[0]), 1.0)
        self.assertTrue(np.all(gains[1:] > 0.0))
        self.assertTrue(np.all(gains[1:] < 1.0))
        mirror = source_position.copy()
        mirror[0] = 2.0 * self.room.bounds[1, 0] - mirror[0]
        self.assertTrue(np.any(np.linalg.norm(images - mirror, axis=1) < 1e-9))

    def test_second_order_images_are_deduplicated(self) -> None:
        source_position = np.asarray([0.1, 0.2, 0.3])
        images, gains = get_paths(
            self.room, source_position, self.pose, max_order=2
        )
        unique_positions = np.unique(np.round(images, 9), axis=0)
        self.assertEqual(images.shape[0], 25)
        self.assertEqual(unique_positions.shape[0], 25)
        self.assertEqual(gains.shape[0], 25)


class BeamformingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.array = build_spiral_geometry()
        cls.room = ShoeboxRoom()
        cls.camera = PinholeCamera()

    def _peak_for_pose(
        self,
        yaw: float,
        pitch: float,
        local_source: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pose = RigidPose.identity((0.0, 0.0, -1.25)).moved(
            yaw=yaw, pitch=pitch
        )
        source_position = pose.transform_points(local_source[None, :])[0]
        self.assertTrue(self.room.contains(source_position))
        samples = 4_800
        time_axis = np.arange(samples) / SAMPLE_RATE
        waveform = np.sin(2.0 * np.pi * 30_000.0 * time_axis)
        signals = synthesize_microphone_signals(
            [SoundSource(source_position, waveform)],
            self.array.active_coords_m,
            pose,
            self.room,
            SAMPLE_RATE,
            max_order=0,
        )
        grid = ScanGrid.camera_plane(
            self.camera, pose, float(local_source[2]), rows=48, cols=64
        )
        engine = BeamformerEngine(
            signals,
            self.array.active_coords_m,
            pose,
            SAMPLE_RATE,
            grid,
        )
        acoustic_map = engine.power_map_db(29_500.0, 30_500.0)
        actual = np.asarray(
            np.unravel_index(np.argmax(acoustic_map), acoustic_map.shape)
        )
        expected = grid.world_to_grid_indices(
            self.camera, pose, np.asarray([source_position])
        )[0]
        return actual, expected

    def test_free_field_peak_tracks_projection_at_multiple_rotations(self) -> None:
        cases = [
            (0.0, 0.0, np.asarray([0.40, -0.20, 2.25])),
            (0.18, -0.06, np.asarray([-0.30, 0.35, 2.25])),
            (-0.22, 0.05, np.asarray([0.15, 0.25, 2.10])),
        ]
        for yaw, pitch, position in cases:
            with self.subTest(yaw=yaw, pitch=pitch):
                actual, expected = self._peak_for_pose(yaw, pitch, position)
                self.assertLessEqual(float(np.max(np.abs(actual - expected))), 2.0)

    def test_low_and_ultrasonic_passbands_select_independent_sources(self) -> None:
        pose = RigidPose.identity((0.0, 0.0, -1.25))
        sources = default_sources(duration_s=0.08, sample_rate=SAMPLE_RATE)
        signals = synthesize_microphone_signals(
            sources,
            self.array.active_coords_m,
            pose,
            self.room,
            SAMPLE_RATE,
            max_order=0,
        )
        grid = ScanGrid.camera_plane(self.camera, pose, 2.25, rows=48, cols=64)
        engine = BeamformerEngine(
            signals,
            self.array.active_coords_m,
            pose,
            SAMPLE_RATE,
            grid,
        )
        low_peak = np.asarray(
            np.unravel_index(np.argmax(engine.power_map_db(1_000, 3_000)), (48, 64))
        )
        high_peak = np.asarray(
            np.unravel_index(
                np.argmax(engine.power_map_db(25_000, 35_000)), (48, 64)
            )
        )
        expected = grid.world_to_grid_indices(
            self.camera,
            pose,
            np.asarray([source.position for source in sources]),
        )
        self.assertLessEqual(float(np.max(np.abs(low_peak - expected[0]))), 2.0)
        self.assertLessEqual(float(np.max(np.abs(high_peak - expected[1]))), 2.0)
        self.assertGreater(float(np.linalg.norm(low_peak - high_peak)), 10.0)

    def test_dynamic_range_changes_do_not_repeat_audio_analysis(self) -> None:
        map_db = np.asarray([[-30.0, -12.0], [-6.0, 0.0]])
        started = time.perf_counter()
        for dynamic_range in range(3, 31):
            values, alpha = apply_dynamic_range(
                map_db, float(dynamic_range), ceiling_db=-1.0
            )
            self.assertEqual(values.shape, map_db.shape)
            self.assertEqual(alpha.shape, map_db.shape)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.assertLess(elapsed_ms, 5.0)


class RendererAndArrayImageTests(unittest.TestCase):
    def test_renderer_clips_edges_crossing_near_plane(self) -> None:
        from scene_renderer import SceneRenderer

        room = ShoeboxRoom()
        camera = PinholeCamera()
        renderer = SceneRenderer(room, camera)
        pose = RigidPose.identity((0.0, 0.0, -1.25)).moved(yaw=0.55, pitch=0.20)
        clipped = renderer._project_clipped_line(
            np.asarray([2.5, 2.0, -1.5]),
            np.asarray([2.5, 2.0, 1.5]),
            pose,
        )
        self.assertIsNotNone(clipped)

    def test_faceplate_image_render_has_expected_shape(self) -> None:
        from app import render_faceplate_image

        image = render_faceplate_image(build_spiral_geometry(), size=320)
        self.assertEqual(image.shape, (320, 320, 3))
        self.assertEqual(image.dtype, np.uint8)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
