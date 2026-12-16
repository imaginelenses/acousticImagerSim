"""Tests for FBX compressor loading, material texture mapping, scaling, and rendering."""
import unittest

import numpy as np

from imager import PinholeCamera, build_spiral_array
from rendering.compressor import (
    ASSETS_DIR,
    MATERIAL_TEXTURES,
    load_compressor_mesh,
)
from rendering.scene import SceneRenderer
from session import ImagingSession
from simulation import (
    AcousticEnv,
    MicTolerances,
    NoiseSource,
    PulsedNoiseSource,
    RigidPose,
    ShoeboxRoom,
    compressor_anchor_room_m,
    default_compressor_placement,
    default_sources,
)
from simulation.propagation import synthesize_block


class CompressorAssetTests(unittest.TestCase):
    def test_material_texture_dictionary_has_all_twelve_maps(self):
        expected_materials = {
            "777_01 - Default",
            "777_20 - Default",
            "777_Mat_plastik",
            "777_Tsiferblat",
        }
        self.assertEqual(set(MATERIAL_TEXTURES), expected_materials)
        for mat_name, maps in MATERIAL_TEXTURES.items():
            self.assertEqual(set(maps), {"base_color", "normal", "orm"}, mat_name)
            for channel, filename in maps.items():
                self.assertTrue((ASSETS_DIR / filename).is_file(), f"missing {channel}: {filename}")

    def test_compressor_mesh_scales_to_meters_inside_room(self):
        mesh = load_compressor_mesh()
        self.assertEqual(mesh.vertices.ndim, 2)
        self.assertEqual(mesh.vertices.shape[1], 12)
        self.assertEqual(mesh.vertices.dtype, np.float32)

        extent = mesh.bounds_max - mesh.bounds_min
        # Asset-derived target extents (hose-inclusive width x height x depth).
        self.assertAlmostEqual(float(extent[1]), 0.955, delta=0.02)
        self.assertAlmostEqual(float(extent[2]), 0.563, delta=0.02)
        self.assertAlmostEqual(float(extent[0]), 1.859, delta=0.03)

        room = ShoeboxRoom()
        low, high = room.bounds
        self.assertTrue(np.all(mesh.bounds_min >= low))
        self.assertTrue(np.all(mesh.bounds_max <= high))
        self.assertAlmostEqual(float(mesh.bounds_min[1]), float(low[1]), places=5)

        mapped_textures = {b.texture_key for b in mesh.batches if b.texture_key is not None}
        self.assertEqual(mapped_textures, set(MATERIAL_TEXTURES))

    def test_scene_renderer_renders_textured_compressor_and_floor(self):
        room = ShoeboxRoom()
        camera = PinholeCamera()
        renderer = SceneRenderer(room, camera)
        pose = RigidPose.identity((0.0, -0.95, -room.depth / 2 + 0.15))
        frame = renderer.render_rgb(pose, [], show_sources=False)
        self.assertEqual(frame.shape, (camera.height_px, camera.width_px, 3))
        self.assertEqual(frame.dtype, np.uint8)
        # Red tank pixels (R clearly exceeds B) should be visible on the floor
        red_mask = (frame[:, :, 0].astype(int) - frame[:, :, 2].astype(int)) > 40
        self.assertGreater(int(red_mask.sum()), 2000)
        # MuJoCo checkerboard floor in bottom strip has blue-tinted checker variation (B > R)
        bottom_strip = frame[-30:, :, :]
        self.assertGreater(float(bottom_strip[:, :, 2].mean()), float(bottom_strip[:, :, 0].mean()))
        self.assertGreater(float(bottom_strip.std()), 8.0)
        np.testing.assert_array_equal(frame, renderer.render_rgb(pose, [], show_sources=False))


class CompressorSourceTests(unittest.TestCase):
    def test_pulsed_noise_source_is_random_access_and_block_continuous(self):
        rate = 96_000.0
        source = PulsedNoiseSource(
            [-0.5, -1.4, 0.9],
            rate,
            12_000,
            20_000,
            amplitude=0.71,
            pulse_rate_hz=143.0,
            burst_duration_s=0.002,
            decay_s=0.00055,
            amplitude_jitter_db=3.0,
            timing_jitter_frac=0.05,
            modulation_hz=47.5,
            seed=7,
        )
        whole = source.read(-200, 14_000)
        np.testing.assert_allclose(source.read(100, 700), whole[300:1000], atol=1e-12)
        np.testing.assert_allclose(
            np.concatenate((source.read(-200, 6720), source.read(6520, 7280))),
            whole,
            atol=1e-12,
        )

        # Adjacent 0.07 s blocks through synthesize_block equal one continuous 0.14 s block
        array = build_spiral_array()
        room = ShoeboxRoom()
        pose = RigidPose.identity((0.0, -0.95, -1.35))
        block_n = 6720
        b1 = synthesize_block([source], array.active_coords_m[:4], pose, room, rate, 0, block_n)
        b2 = synthesize_block([source], array.active_coords_m[:4], pose, room, rate, block_n, block_n)
        both = synthesize_block([source], array.active_coords_m[:4], pose, room, rate, 0, 2 * block_n)
        np.testing.assert_allclose(np.concatenate((b1, b2), axis=1), both, rtol=1e-5, atol=1e-5)

        fast = PulsedNoiseSource(
            [-0.5, -1.4, 0.9], rate, 12_000, 20_000, pulse_rate_hz=143.0 * 1.2, seed=7
        )
        self.assertFalse(np.allclose(source.read(0, 6720), fast.read(0, 6720)))

    def test_default_sources_align_with_compressor_anchors_and_separate_in_passbands(self):
        sources = default_sources()
        self.assertEqual(len(sources), 2)
        bearing, leak = sources
        self.assertIsInstance(bearing, PulsedNoiseSource)
        self.assertIsInstance(leak, NoiseSource)

        placement = default_compressor_placement()
        expected_bearing = compressor_anchor_room_m("motor_end_cap", (0.0, 0.0, -2.0), placement)
        expected_leak = compressor_anchor_room_m("hose_coupling", (-2.5, 0.0, 2.0), placement)
        np.testing.assert_allclose(bearing.position, expected_bearing)
        np.testing.assert_allclose(leak.position, expected_leak)

        self.assertGreater(float(leak.position[0] - bearing.position[0]), 1.0)
        self.assertTrue(ShoeboxRoom().contains(bearing.position))
        self.assertTrue(ShoeboxRoom().contains(leak.position))

        # Check direct-path passband isolation and calibrated SPL levels (~67 dB and ~70 dB)
        session = ImagingSession.create_default()
        session.set_reflection_order(0)
        session.render(10_000, 20_000, 55, 80, False, colorbar=False)
        self.assertEqual(len(session.detected_peaks), 1)
        self.assertAlmostEqual(session.detected_peaks[0].level_db_spl, 67.0, delta=2.5)

        session.render(25_000, 35_000, 62, 80, False, colorbar=False)
        self.assertEqual(len(session.detected_peaks), 1)
        self.assertAlmostEqual(session.detected_peaks[0].level_db_spl, 70.0, delta=2.0)

        session.render(10_000, 45_000, 62, 80, False, colorbar=False)
        self.assertEqual(len(session.detected_peaks), 2)

    def test_seeded_mic_tolerances_and_noise_floors(self):
        array = build_spiral_array()
        tol = MicTolerances()
        env = AcousticEnv(ShoeboxRoom(), default_sources(), array.active_coords_m, tolerances=tol)
        obs_a1, _ = env.reset(seed=4)
        gain_a = env.mic_gain_linear.copy()
        phase_a = env.mic_phase_rad.copy()
        pos_a = env.mic_pos_offset_m.copy()

        obs_b, _ = env.reset(seed=5)
        gain_b = env.mic_gain_linear.copy()
        phase_b = env.mic_phase_rad.copy()
        pos_b = env.mic_pos_offset_m.copy()

        obs_a2, _ = env.reset(seed=4)
        np.testing.assert_array_equal(obs_a1["mic_signals"], obs_a2["mic_signals"])
        self.assertFalse(np.allclose(obs_a1["mic_signals"], obs_b["mic_signals"]))
        self.assertFalse(np.allclose(gain_a, gain_b))
        self.assertFalse(np.allclose(phase_a, phase_b))
        self.assertFalse(np.allclose(pos_a, pos_b))

        # Verify that seeded errors stay within the configured synthetic bounds.
        gain_db = 20.0 * np.log10(gain_a)
        self.assertTrue(np.all(np.abs(gain_db) <= tol.gain_tolerance_db + 1e-12))
        self.assertTrue(np.all(np.abs(np.rad2deg(phase_a)) <= tol.phase_tolerance_deg + 1e-12))
        self.assertTrue(np.all(np.abs(pos_a[:, :2]) <= tol.position_tolerance_xy_m + 1e-12))
        self.assertTrue(np.all(np.abs(pos_a[:, 2]) <= tol.position_tolerance_z_m + 1e-12))
        self.assertGreater(env.noise_std, 1e-4)
        self.assertGreater(env.diffuse_field.frequencies_hz.size, 0)
