"""Peak detection and manual SPL display behavior."""
import unittest
from unittest.mock import patch

import numpy as np

from imager.beamformer import REFERENCE_PRESSURE_PA
from rendering.heatmap import apply_dynamic_range, blend_heatmap
from rendering.peaks import detect_peaks
from session import ImagingSession


def power(level_db):
    return REFERENCE_PRESSURE_PA**2 * 10 ** (level_db / 10)


class PeakMarkerTests(unittest.TestCase):
    def test_threshold_separation_order_and_count(self):
        image = np.zeros((24, 24))
        image[3, 3] = power(70)
        image[3, 6] = power(65)
        image[15, 15] = power(60)
        image[20, 2] = power(45)
        peaks = detect_peaks(image, min_db_spl=50, separation_cells=5, max_peaks=2)
        self.assertEqual([(p.row, p.col) for p in peaks], [(3, 3), (15, 15)])
        self.assertAlmostEqual(peaks[0].level_db_spl, 70)
        self.assertAlmostEqual(peaks[1].level_db_spl, 60)

    def test_plateau_has_one_peak_including_threshold(self):
        image = np.zeros((10, 10))
        image[1:3, 1:3] = power(30)
        peaks = detect_peaks(image, min_db_spl=30, separation_cells=2, max_peaks=6)
        self.assertEqual(len(peaks), 1)
        self.assertGreaterEqual(peaks[0].level_db_spl, 30)
        self.assertEqual(detect_peaks(np.zeros((10, 10)), 30, 2, 6), [])

    def test_min_max_colors_and_transparency(self):
        db = np.array([[-10., 0., 20., 40., 60., 80., 100.]])
        colors, alpha = apply_dynamic_range(db, 20, 80)
        np.testing.assert_array_equal(alpha, [[0, 0, 1, 1, 1, 1, 1]])
        np.testing.assert_allclose(colors, [[0, 0, 0, 1 / 3, 2 / 3, 1, 1]])
        rgb = np.zeros((1, 7, 3), dtype=np.uint8)
        rgb[:] = [12, 34, 56]
        result = blend_heatmap(rgb, colors, alpha)
        np.testing.assert_array_equal(result[0, :2], rgb[0, :2])
        np.testing.assert_array_equal(result[0, 5], result[0, 6])
        self.assertFalse(np.array_equal(result[0, 5], rgb[0, 5]))

    def test_markers_depend_on_beamformer_not_ground_truth(self):
        session = ImagingSession.create_default()
        frame = session.render(25_000, 35_000, 62, 80, False, colorbar=False)
        peaks = session.detected_peaks[:]
        self.assertGreaterEqual(len(peaks), 1)
        self.assertLessEqual(len(peaks), 6)
        expected = session.imager.pixel_to_grid_index(
            session.imager.camera.project(
                session.env.pose.to_local([session.env.sources[1].position])
            )
        )[0]
        peak_row = (peaks[0].row + 0.5) * 48 / frame.shape[0] - 0.5
        peak_col = (peaks[0].col + 0.5) * 64 / frame.shape[1] - 0.5
        self.assertLessEqual(max(abs(peak_row - expected[0]), abs(peak_col - expected[1])), 2)
        with_truth = session.render(25_000, 35_000, 62, 80, True, colorbar=False)
        self.assertTrue(np.any(np.all(with_truth == [238, 157, 58], axis=2)))
        self.assertFalse(np.array_equal(with_truth, frame))
        self.assertEqual(session.detected_peaks, peaks)
        session.info["sources"] = []
        np.testing.assert_array_equal(
            session.render(25_000, 35_000, 62, 80, False, colorbar=False), frame
        )
        self.assertEqual(session.detected_peaks, peaks)

    def test_peak_threshold_applies_to_displayed_interpolated_power(self):
        session = ImagingSession.create_default()
        native = np.zeros((48, 64))
        native[24, 32] = power(60)
        with patch.object(session.imager, "signed_power_map", return_value=native):
            frame = session.render(25_000, 35_000, 59.9, 65, False, colorbar=False)
        optical = session.renderer.render_rgb(session.info["pose"], session.info["sources"], False)
        np.testing.assert_array_equal(frame, optical)
        self.assertEqual(session.detected_peaks, [])
