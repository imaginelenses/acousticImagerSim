"""Integration checks for source time, update boundaries, rendering and CLI."""
import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from imager import PinholeCamera, build_spiral_array
from rendering.faceplate import render_faceplate_image
from rendering.heatmap import apply_dynamic_range
from rendering.scene import SceneRenderer
from session import ImagingSession
from simulation import AcousticEnv, NoiseSource, RigidPose, ShoeboxRoom, ToneSource


ROOT = Path(__file__).resolve().parents[1]


class SourceTests(unittest.TestCase):
    def test_random_access_tone_and_noise(self):
        sources = [ToneSource([0, 0, 0], 96_000, 30_000),
                   NoiseSource([0, 0, 0], 96_000, 900, 2100, seed=3)]
        for source in sources:
            with self.subTest(source=type(source).__name__):
                whole = source.read(-200, 2000)
                np.testing.assert_allclose(source.read(100, 700), whole[300:1000], atol=1e-12)
                np.testing.assert_allclose(np.concatenate((source.read(-200, 1000),
                                                           source.read(800, 1000))), whole, atol=1e-12)
        self.assertTrue(np.all((sources[1].frequencies_hz >= 900) & (sources[1].frequencies_hz <= 2100)))
        rms = np.sqrt(np.mean(sources[1].read(0, 96_000) ** 2))
        self.assertAlmostEqual(rms, 1.0, delta=0.15)

    def test_environment_fresh_reproducible_blocks_and_room_limits(self):
        array = build_spiral_array()
        source = NoiseSource([0, 0, 0.7], 96_000, 900, 2100, seed=4)
        env = AcousticEnv(ShoeboxRoom(), [source], array.active_coords_m[:3],
                          block_duration_s=0.01)
        first, _ = env.reset(seed=4)
        second, _ = env.step(None)
        repeated, _ = env.reset(seed=4)
        np.testing.assert_array_equal(first["mic_signals"], repeated["mic_signals"])
        self.assertFalse(np.allclose(first["mic_signals"], second["mic_signals"]))
        initial = env.pose.translation.copy()
        _, info = env.step({"local_delta": (100, 0, 0)})
        self.assertTrue(info["move_rejected"])
        np.testing.assert_array_equal(env.pose.translation, initial)


class BoundaryTests(unittest.TestCase):
    def test_signed_power_is_clipped_after_interpolation(self):
        from rendering.heatmap import resize_power_map

        native = np.array([[-1.0, 1.0], [-1.0, 1.0]])
        resized = resize_power_map(native, 100, 2)
        np.testing.assert_array_equal(resized[:, :50], 0)
        self.assertTrue(np.all(resized[:, 50:] > 0))
        self.assertLessEqual(resized.max(), 1)

    def test_resampled_power_has_no_new_isolated_bright_lines(self):
        from rendering.heatmap import resize_power_map

        session = ImagingSession.create_default()
        native = session.imager.signed_power_map(19_000, 33_000)
        resized = resize_power_map(native, 640, 480)
        ys = np.clip((np.arange(480) + 0.5) * 48 / 480 - 0.5, 0, 47)
        xs = np.clip((np.arange(640) + 0.5) * 64 / 640 - 0.5, 0, 63)
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y1, x1 = np.minimum(y0 + 1, 47), np.minimum(x0 + 1, 63)
        local_max = np.maximum(0, np.maximum.reduce([
            native[y0[:, None], x0], native[y0[:, None], x1],
            native[y1[:, None], x0], native[y1[:, None], x1],
        ]))
        self.assertTrue(np.all(resized >= 0))
        self.assertTrue(np.all(resized <= local_max + 1e-9 * native.max()))

    def test_session_resamples_signed_band_estimates(self):
        session = ImagingSession.create_default()
        session.set_focus(2.6)
        signed = session.imager.signed_power_map(3_000, 26_000)
        self.assertTrue(np.any(signed < 0))
        session.render(3_000, 26_000, -6, 42, False, colorbar=False)
        np.testing.assert_array_equal(session._last_map, signed)

    def test_package_import_boundaries(self):
        denied = {
            "imager": {"simulation", "rendering", "ui", "session", "PIL", "PySide6"},
            "simulation": {"imager", "rendering", "ui", "session", "PIL", "PySide6"},
            "rendering": {"ui", "session", "PySide6"},
            "ui": {"imager", "simulation", "rendering"},
        }
        for package, forbidden in denied.items():
            for path in (ROOT / package).glob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        names = [node.module]
                    else:
                        continue
                    for name in names:
                        self.assertNotIn(name.split(".")[0], forbidden, f"{path}: {name}")

    def test_update_policy(self):
        session = ImagingSession.create_default()
        self.assertEqual(session.imager.speed_of_sound, session.env.speed_of_sound)
        with patch.object(session.env, "step", wraps=session.env.step) as step:
            session.render(29_500, 30_500, 62, 80, False)
            session.render(29_500, 30_500, 50, 90, True)
            session.render(29_000, 31_000, 62, 80, False)
            session.set_focus(2.5)
            self.assertEqual(step.call_count, 0)
            session.move_camera(yaw=0.03)
            self.assertEqual(step.call_count, 1)
            session.set_reflection_order(2)
            self.assertEqual(step.call_count, 2)
            session.set_reflection_order(2)
            self.assertEqual(step.call_count, 2)

    def test_recolor_performance(self):
        data = np.array([[-30., -12.], [-6., 0.]])
        start = time.perf_counter()
        for dynamic_range in range(3, 31):
            values, alpha = apply_dynamic_range(data, -30, -30 + dynamic_range)
            self.assertEqual(values.shape, data.shape)
            self.assertEqual(alpha.shape, data.shape)
        self.assertLess((time.perf_counter() - start) * 1000, 5)

    def test_spl_display_uses_manual_min_and_max(self):
        values, alpha = apply_dynamic_range(np.array([[19., 20., 39., 40., 50., 70.]]),
                                            20, 70)
        np.testing.assert_allclose(values, [[0, 0, 19 / 50, 20 / 50, 30 / 50, 1]])
        np.testing.assert_array_equal(alpha, [[0, 1, 1, 1, 1, 1]])
        with self.assertRaises(ValueError):
            apply_dynamic_range(np.array([1.]), 20, 22)

    def test_default_scene_passbands_select_sources_and_leave_gap_empty(self):
        session = ImagingSession.create_default()
        optical = session.renderer.render_rgb(session.info["pose"], session.info["sources"], False)
        peaks = {}
        for band in ((10_000, 20_000), (25_000, 35_000), (42_000, 45_000)):
            frame = session.render(*band, 20, 90, False, colorbar=False)
            peaks[band] = float(np.max(session.imager.power_map_db(*band)))
            if band == (42_000, 45_000):
                np.testing.assert_array_equal(frame, optical)
                self.assertEqual(session.detected_peaks, [])
            else:
                self.assertFalse(np.array_equal(frame, optical))
        self.assertGreater(peaks[(10_000, 20_000)], 55)
        self.assertGreater(peaks[(25_000, 35_000)], 55)
        self.assertLess(peaks[(42_000, 45_000)], 20)

    def test_default_display_shows_each_source_without_sidelobe_markers(self):
        session = ImagingSession.create_default()
        session.set_reflection_order(0)
        for band, expected_count in (((10_000, 20_000), 1), ((25_000, 35_000), 1),
                                     ((10_000, 45_000), 2)):
            with self.subTest(band=band):
                session.render(*band, 62, 80, False, colorbar=False)
                self.assertEqual(len(session.detected_peaks), expected_count)
        session.render(10_000, 45_000, 20, 90, False, colorbar=False)
        self.assertGreater(len(session.detected_peaks), 2)
        first = session.detected_peaks[0]
        for peak in session.detected_peaks[1:]:
            self.assertGreaterEqual(np.hypot(peak.row - first.row, peak.col - first.col), 90)

    def test_spectrum_is_raw_microphone_power(self):
        session = ImagingSession.create_default()
        # Disable directional front baffle and reflections so raw mic autospectrum is orientation-invariant
        session.env.front_baffle = False
        session.set_reflection_order(0)
        freqs, first = session.spectrum_db()
        session.move_camera(yaw=-1.5)
        _, turned = session.spectrum_db()
        peak = freqs[np.argmax(np.where((freqs > 10_000) & (freqs < 20_000), first, -np.inf))]
        self.assertTrue(12_000 <= peak <= 20_000)
        self.assertEqual(first.shape, freqs.shape)
        band = (freqs > 25_000) & (freqs < 35_000)
        self.assertLess(abs(first[band].max() - turned[band].max()), 1.0)

    def test_renderer_and_faceplate(self):
        renderer = SceneRenderer(ShoeboxRoom(), PinholeCamera())
        pose = RigidPose.identity((0, 0, -1.25)).moved(yaw=.55, pitch=.2)
        self.assertIsNotNone(renderer._project_clipped_line(
            np.array([2.5, 2., -1.5]), np.array([2.5, 2., 1.5]), pose))
        image = render_faceplate_image(build_spiral_array(), 320)
        self.assertEqual(image.shape, (320, 320, 3))
        self.assertEqual(image.dtype, np.uint8)

    def test_preview_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "preview.png"
            subprocess.run([sys.executable, str(ROOT / "main.py"), "--preview", str(target),
                            "--steps", "1"], cwd=directory, check=True, timeout=120,
                           capture_output=True, text=True)
            from PIL import Image
            with Image.open(target) as image:
                self.assertEqual(image.size, (640, 480))

    def test_preview_and_missing_qt_error_without_pyside(self):
        program = """
import importlib.abc, runpy, sys
class BlockQt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            raise ModuleNotFoundError("blocked for test", name="PySide6")
sys.meta_path.insert(0, BlockQt())
script, *arguments = sys.argv[1:]
sys.argv = [script, *arguments]
runpy.run_path(script, run_name="__main__")
"""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "preview.png"
            command = [sys.executable, "-c", program, str(ROOT / "main.py")]
            subprocess.run(command + ["--preview", str(target)], cwd=ROOT, check=True,
                           timeout=120, capture_output=True, text=True)
            self.assertTrue(target.is_file())
            result = subprocess.run(command, cwd=ROOT, timeout=120, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PySide6 is not installed", result.stderr)

    @unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
    def test_offscreen_window(self):
        program = """
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QPushButton
from session import ImagingSession
from ui.window import AcousticImagerWindow
app = QApplication([])
window = AcousticImagerWindow(ImagingSession.create_default())
window.show()
app.processEvents()
assert window.array_image_label.pixmap().width() >= 220
assert window._last_rendered_frame.shape == (480, 640, 3)
assert (window.camera_label.width(), window.camera_label.height()) == (640, 480)
assert not any("inspect" in b.text().lower() for b in window.findChildren(QPushButton))
group_titles = {g.title() for g in window.findChildren(QGroupBox)}
assert group_titles == {
    "Frequency (kHz)",
    "Sensitivity (dB)",
    "Camera Focus (m)",
    "Beamforming Mic Array",
    "Simulator Settings",
}
button_texts = {b.text() for b in window.findChildren(QPushButton)}
assert "Reset Position" in button_texts
label_texts = [lbl.text() for lbl in window.findChildren(QLabel)]
assert any("max aperture" in t.lower() for t in label_texts)
assert not any(t.startswith("Focus:") or "Drag to pan" in t for t in label_texts)
assert "q/e vertical" in window.status_label.text().lower()
assert window.controls_widget.width() == 360
assert window.content_container.width() == 1012
assert window.camera_label.y() < 40
window.resize(1800, 1000)
app.processEvents()
assert window.controls_widget.width() == 360
assert window.content_container.width() == 1012
assert window.content_container.x() > 300
guide_texts = [t for t in label_texts if "How It Finds Sound:" in t]
assert len(guide_texts) == 1
assert "107 mm spiral" in guide_texts[0] and "acoustically transparent" in guide_texts[0]
assert "simulator" not in guide_texts[0].lower() and "virtual" not in guide_texts[0].lower()
# Check pan kept (-dx) and tilt swapped (+dy)
captured = []
orig_cb = window.camera_label.move_callback
window.camera_label.move_callback = lambda yaw, pitch: captured.append((yaw, pitch))
press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(110, 120), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
window.camera_label.mousePressEvent(press)
window.camera_label.mouseMoveEvent(move)
window.camera_label.move_callback = orig_cb
assert captured == [(-0.03, 0.06)]
sens = window.sensitivity_slider
assert (sens.low_value(), sens.high_value()) == (62, 70)
sens.set_values(20, 70)
assert (sens.low_value(), sens.high_value()) == (20, 70)
sens.set_values(55, 56)
assert sens.high_value() - sens.low_value() >= 3
window.passband_slider.set_values(1, 45)
assert window.passband_slider.low_value() == 10
assert window.passband_slider.high_value() == 45
assert "In-band peak:" not in window.status_label.text()
window.passband_slider.set_values(12, 20)
assert window.passband_slider.high_value() == 20
assert window.windowTitle() == "Acoustic Imaging Simulator"
assert "phase 1" not in window.windowTitle().lower()
assert window.reflections.currentIndex() == 1
assert window.palette_combo.currentText() == "Blue-Red"
before = window._last_rendered_frame.copy()
window.palette_combo.setCurrentText("Ironbow")
assert window.palette_combo.count() == 3
assert window._last_rendered_frame.shape == before.shape
assert not np.array_equal(window._last_rendered_frame, before)
window.grab()
window.close()
"""
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        subprocess.run([sys.executable, "-c", program], cwd=ROOT, env=env, check=True,
                       timeout=120, capture_output=True, text=True)
