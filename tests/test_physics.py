"""Mechanical geometry, propagation, and blind beamforming acceptance tests."""
import unittest
from dataclasses import replace

import numpy as np
from scipy.signal import find_peaks

from imager import AcousticImager, PinholeCamera, build_spiral_array
from imager.array import _validate_geometry, load_occupancy_mask
from simulation import (
    AcousticEnv,
    NoiseSource,
    PulsedNoiseSource,
    RigidPose,
    ShoeboxRoom,
    ToneSource,
    air_absorption_db_per_m,
    default_sources,
    get_paths,
)
from simulation.propagation import synthesize_block


RATE = 96_000.0


class GeometryTests(unittest.TestCase):
    def test_counts_keepout_and_aperture(self):
        array = build_spiral_array()
        self.assertEqual(array.active_coords_m.shape, (64, 3))
        self.assertEqual(len(array.nodes), 182)
        self.assertEqual(array.dummy_coords_m.shape, (118, 3))
        self.assertGreaterEqual(np.linalg.norm(array.all_coords_m[:, :2], axis=1).min(), array.r_min_m - 1e-12)
        self.assertTrue(np.all(array.all_coords_m[:, 2] == 0))
        self.assertGreaterEqual(array.min_active_pitch_m, 0.004)
        distances = np.linalg.norm(array.active_coords_m[:, None] - array.active_coords_m[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        self.assertAlmostEqual(array.min_active_pitch_m, distances.min())

    def test_faceplate_contains_all_nodes(self):
        array = build_spiral_array()
        outline = array.faceplate_outline_xy
        self.assertTrue(np.all(np.abs(array.all_coords_m[:, 0]) < outline[:, 0].max()))
        self.assertTrue(np.all(np.abs(array.all_coords_m[:, 1]) < outline[:, 1].max()))

    def test_pitch_validation_rejects_overlapping_active_mics(self):
        array = build_spiral_array()
        coords = array.active_coords_m.copy()
        coords[1] = coords[0]
        with self.assertRaisesRegex(AssertionError, "pitch"):
            _validate_geometry(replace(array, active_coords_m=coords))

    def test_fixed_pattern_and_spacing_unit(self):
        first, second = build_spiral_array(), build_spiral_array()
        np.testing.assert_array_equal(first.all_coords_m, second.all_coords_m)
        self.assertAlmostEqual(first.min_resolvable_wavelength_m, 2 * first.node_spacing_m)
        wide = build_spiral_array(node_spacing_m=0.005)
        self.assertGreater(wide.max_active_aperture_m, first.max_active_aperture_m)

    def test_mask_must_have_64_active(self):
        mask = load_occupancy_mask()
        self.assertEqual(int(mask.sum()), 64)
        mask[mask == 0] = 1
        with self.assertRaisesRegex(ValueError, "64"):
            build_spiral_array(mask)


class PropagationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.array = build_spiral_array()
        cls.room = ShoeboxRoom()
        cls.pose = RigidPose.identity((0, 0, -1.25))

    def test_continuous_fractional_delay_phase(self):
        source = ToneSource([0.31, -0.17, 0.82], RATE, 30_000)
        n = 4096
        channels = synthesize_block([source], self.array.active_coords_m, self.pose,
                                    self.room, RATE, 0, n)
        dry = source.read(0, n)
        actual = np.fft.rfft(channels, axis=1)[:, 1280] / np.fft.rfft(dry)[1280]
        mics = self.pose.transform_points(self.array.active_coords_m)
        distances = np.linalg.norm(mics - source.position, axis=1)
        expected = np.exp(-2j * np.pi * 30_000 * distances / 343) / distances
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_reflection_images_and_gains(self):
        position = np.array([1.6, 0.2, 0.7])
        for order, expected in ((0, 1), (1, 7), (2, 25)):
            images, gains = get_paths(self.room, position, self.pose, max_order=order)
            self.assertEqual(len(images), expected)
            self.assertEqual(len(np.unique(np.round(images, 9), axis=0)), expected)
            self.assertEqual(gains[0], 1)
            self.assertTrue(np.all((gains[1:] > 0) & (gains[1:] < 1)))
        images, _ = get_paths(self.room, position, self.pose, max_order=1)
        mirror = position.copy()
        mirror[0] = 2 * self.room.bounds[1, 0] - mirror[0]
        self.assertTrue(np.any(np.linalg.norm(images - mirror, axis=1) < 1e-9))

    def test_adjacent_blocks_equal_long_block(self):
        sources = default_sources()
        kwargs = dict(sources=sources, microphone_coords_local_m=self.array.active_coords_m[:4],
                      array_pose=self.pose, scene=self.room, sample_rate=RATE, noise_std=0)
        first = synthesize_block(**kwargs, start_sample=0, sample_count=1024)
        second = synthesize_block(**kwargs, start_sample=1024, sample_count=1024)
        both = synthesize_block(**kwargs, start_sample=0, sample_count=2048)
        np.testing.assert_allclose(np.concatenate((first, second), axis=1), both, rtol=1e-5, atol=1e-5)
        self.assertFalse(np.allclose(first, second))

    def test_fft_lossless_equivalence_orders_0_1_2(self):
        noise_src = NoiseSource([0.4, -0.3, 0.8], RATE, 25_000, 38_000, amplitude=0.25, seed=11)
        pulsed_src = PulsedNoiseSource(
            [-0.4, -0.3, 0.8], RATE, 12_000, 20_000, amplitude=0.6, seed=19
        )
        mics_local = self.array.active_coords_m[:8]
        mics_world = self.pose.transform_points(mics_local)
        n = 2048
        t_act = np.arange(n, dtype=np.float64) / RATE

        for src in (noise_src, pulsed_src):
            for order in (0, 1, 2):
                with self.subTest(source=type(src).__name__, order=order):
                    actual = synthesize_block(
                        [src], mics_local, self.pose, self.room, RATE, 0, n,
                        max_order=order, air_absorption=False,
                    )
                    images, gains = get_paths(self.room, src.position, self.pose, max_order=order)
                    exact = np.zeros_like(actual)
                    for image, gain in zip(images, gains):
                        dists = np.linalg.norm(image - mics_world, axis=1)
                        t_del = t_act[None, :] - dists[:, None] / 343.0
                        waves = np.exp(2j * np.pi * src.frequencies_hz[:, None] * t_del.ravel())
                        carrier = np.real(src.amplitudes @ waves).reshape(len(mics_world), n)
                        if hasattr(src, "envelope"):
                            carrier *= src.envelope(t_del)
                        exact += (gain / dists)[:, None] * carrier
                    rel_rms = np.linalg.norm(actual - exact) / np.linalg.norm(exact)
                    self.assertLess(rel_rms, 1e-3)

    def test_iso9613_air_absorption_values_and_order2_attenuation(self):
        freqs = np.array([10_000.0, 20_000.0, 30_000.0, 40_000.0])
        alpha = air_absorption_db_per_m(freqs, temperature_c=20.0, relative_humidity_pct=50.0, pressure_kpa=101.325)
        for val, expected in zip(alpha, (0.16, 0.53, 0.94, 1.32)):
            self.assertAlmostEqual(float(val), expected, delta=0.05)

        # Verify Order 2 reflections attenuate much more at 35 kHz than at 15 kHz
        mics_local = self.array.active_coords_m[:4]
        losses = {}
        for freq_hz in (15_000.0, 35_000.0):
            src = ToneSource([1.2, 0.1, 0.9], RATE, freq_hz)
            lossless_o0 = synthesize_block([src], mics_local, self.pose, self.room, RATE, 0, 2048, max_order=0, air_absorption=False)
            lossless_o2 = synthesize_block([src], mics_local, self.pose, self.room, RATE, 0, 2048, max_order=2, air_absorption=False)
            air_o0 = synthesize_block([src], mics_local, self.pose, self.room, RATE, 0, 2048, max_order=0, air_absorption=True)
            air_o2 = synthesize_block([src], mics_local, self.pose, self.room, RATE, 0, 2048, max_order=2, air_absorption=True)
            refl_lossless = lossless_o2 - lossless_o0
            refl_air = air_o2 - air_o0
            losses[freq_hz] = 20.0 * np.log10(np.linalg.norm(refl_lossless) / np.linalg.norm(refl_air))
        self.assertGreater(losses[35_000.0] - losses[15_000.0], 3.0)

    def test_order2_step_latency_under_budget(self):
        import time

        env = AcousticEnv(self.room, default_sources(), self.array.active_coords_m, reflection_order=2)
        env.reset(0)
        t0 = time.perf_counter()
        env.step(None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)


class BeamformingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.array = build_spiral_array()
        cls.room = ShoeboxRoom()
        cls.camera = PinholeCamera()

    def imager_for(self, pose, sources, focus):
        signals = synthesize_block(sources, self.array.active_coords_m, pose, self.room,
                                   RATE, 0, 4800)
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera)
        imager.set_focus(focus)
        imager.process(signals)
        return imager

    def test_rotated_camera_tracks_source(self):
        for yaw, pitch, local in (
            (0., 0., [0.4, -0.2, 2.25]),
            (0.18, -0.06, [-0.3, 0.35, 2.25]),
            (-0.22, 0.05, [0.15, 0.25, 2.10]),
        ):
            with self.subTest(yaw=yaw, pitch=pitch):
                pose = RigidPose.identity((0, 0, -1.25)).moved(yaw, pitch)
                position = pose.transform_points(np.array([local]))[0]
                self.assertTrue(self.room.contains(position))
                source = ToneSource(position, RATE, 30_000)
                imager = self.imager_for(pose, [source], local[2])
                actual = np.array(np.unravel_index(np.argmax(imager.power_map_db(29_500, 30_500)), (48, 64)))
                expected = imager.pixel_to_grid_index(self.camera.project(pose.to_local([position])))[0]
                self.assertLessEqual(np.max(np.abs(actual - expected)), 2)

    def test_passbands_select_different_sources(self):
        pose = RigidPose.identity((0, -0.95, -1.35))
        sources = default_sources()
        imager = self.imager_for(pose, sources, 2.25)
        expected = imager.pixel_to_grid_index(
            self.camera.project(pose.to_local([s.position for s in sources]))
        )
        peaks = []
        for band, location in zip(((10_000, 20_000), (25_000, 35_000)), expected):
            peak = np.array(np.unravel_index(np.argmax(imager.power_map_db(*band)), (48, 64)))
            self.assertLessEqual(np.max(np.abs(peak - location)), 2)
            peaks.append(peak)
        self.assertGreater(np.linalg.norm(peaks[0] - peaks[1]), 10)

    def test_40khz_source_at_one_metre_localizes_within_five_cm(self):
        pose = RigidPose.identity((0, 0, -1.25))
        for local in ([0., 0., 1.], [0.30, -0.15, 1.], [-0.40, 0.22, 1.]):
            with self.subTest(local=local):
                position = pose.transform_points(np.array([local]))[0]
                imager = self.imager_for(pose, [ToneSource(position, RATE, 40_000)], 1.0)
                index = np.unravel_index(np.argmax(imager.power_map(39_500, 40_500)), imager.grid_shape)
                estimate = imager.grid.points_local.reshape(*imager.grid_shape, 3)[index]
                self.assertLessEqual(np.linalg.norm(estimate - local), 0.05)

    def test_single_source_produces_physical_sidelobes(self):
        pose = RigidPose.identity((0, 0, -1.25))
        source = ToneSource([0, 0, -0.25], RATE, 30_000)
        signals = synthesize_block([source], self.array.active_coords_m, pose, self.room, RATE, 0, 4800)
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera, grid_shape=(81, 161))
        imager.set_focus(1)
        imager.process(signals)
        cut = imager.power_map(29_500, 30_500)[40]
        peak_indices, _ = find_peaks(cut)
        main_index = int(np.argmax(cut))
        sidelobes = [cut[index] for index in peak_indices if abs(index - main_index) > 5]
        self.assertTrue(sidelobes)
        level = 10 * np.log10(max(sidelobes) / cut[main_index])
        self.assertGreater(level, -20)
        self.assertLess(level, -13)

    def test_reflection_creates_secondary_hotspot(self):
        pose = RigidPose.identity((1.8, 0, -1.25))
        source = NoiseSource([1.9, 0, 0.8], RATE, 25_000, 35_000, seed=12)
        signals = synthesize_block([source], self.array.active_coords_m, pose, self.room,
                                   RATE, 0, 6720, max_order=1)
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera)
        imager.set_focus(2.05)
        imager.process(signals)
        power = imager.power_map(25_000, 35_000)
        locations = np.array([source.position, [3.1, 0, 0.8]])
        direct, reflected = imager.pixel_to_grid_index(self.camera.project(pose.to_local(locations)))
        def neighborhood(index):
            row, col = index
            return power[row - 2:row + 3, col - 2:col + 3].max()
        direct_peak = neighborhood(direct)
        reflection_peak = neighborhood(reflected)
        self.assertGreater(reflection_peak, 0.2 * direct_peak)
        self.assertLess(reflection_peak, direct_peak)
        self.assertGreater(reflection_peak, power[reflected[0], reflected[1] - 6])

    def test_independent_handmade_inputs_and_cache_invalidation(self):
        coords = np.array([[-0.01, 0, 0], [0.01, 0, 0]])
        imager = AcousticImager(coords, RATE, grid_shape=(4, 5))
        t = np.arange(1024) / RATE
        imager.process(np.stack([np.sin(2 * np.pi * 30000 * t)] * 2))
        imager.power_map_db(29_000, 31_000)
        self.assertGreater(imager.cached_map_count, 0)
        csm = imager.csm
        imager.set_focus(3)
        self.assertIs(imager.csm, csm)
        self.assertEqual(imager.cached_map_count, 0)

    def test_spl_is_absolute_and_tracks_signal_amplitude(self):
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera,
                                grid_shape=(5, 5))
        point = imager.grid.points_local[12]
        distances = np.linalg.norm(point - self.array.active_coords_m, axis=1)
        t = np.arange(4096) / RATE
        signals = (np.sqrt(2) * 0.1 * np.mean(distances) / distances[:, None]
                   * np.sin(2 * np.pi * 30_000 * (t[None, :] - distances[:, None] / 343)))
        imager.process(signals)
        peak = np.max(imager.power_map_db(29_000, 31_000))
        expected = 20 * np.log10(np.sqrt(np.mean(signals ** 2)) / 20e-6)
        self.assertAlmostEqual(peak, expected, delta=0.1)
        imager.process(signals * 0.1)
        self.assertAlmostEqual(np.max(imager.power_map_db(29_000, 31_000)), peak - 20, delta=0.01)

    def test_zero_signal_has_no_finite_spl(self):
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera, grid_shape=(5, 5))
        imager.process(np.zeros((64, 1024)))
        self.assertTrue(np.all(np.isneginf(imager.power_map_db(25_000, 35_000))))

    def test_passbands_share_absolute_reference(self):
        imager = AcousticImager(self.array.active_coords_m, RATE, self.camera, grid_shape=(5, 5))
        distances = np.linalg.norm(imager.grid.points_local[12] - self.array.active_coords_m, axis=1)
        t = np.arange(4096) / RATE
        delayed = t[None, :] - distances[:, None] / 343
        gain = np.sqrt(2) * np.mean(distances) / distances[:, None]
        signals = gain * (0.1 * np.sin(2 * np.pi * 30_000 * delayed)
                          + 0.01 * np.sin(2 * np.pi * 12_000 * delayed))
        imager.process(signals)
        strong = imager.power_map_db(29_000, 31_000)
        weak = imager.power_map_db(11_000, 13_000)
        self.assertAlmostEqual(float(np.max(strong) - np.max(weak)), 20, delta=0.1)
        both = imager.power_map(11_000, 31_000)
        narrow_sum = imager.power_map(11_000, 13_000) + imager.power_map(29_000, 31_000)
        self.assertAlmostEqual(float(both[2, 2]), float(narrow_sum[2, 2]), delta=1e-8)
