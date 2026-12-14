"""Qt window and event handlers for the acoustic imaging session."""
from __future__ import annotations
import sys
from typing import Callable
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget)
from session import DEFAULT_PALETTE, PALETTES, ImagingSession
from .widgets import CameraLabel, FrequencyResponseSelector, SensitivitySelector

def _numpy_rgb_to_qimage(frame: np.ndarray) -> QImage:
    """Copy a contiguous RGB array into Qt-owned image memory."""

    contiguous = np.ascontiguousarray(frame, dtype=np.uint8)
    return QImage(
        contiguous.data,
        contiguous.shape[1],
        contiguous.shape[0],
        contiguous.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()

class AcousticImagerWindow(QMainWindow):
    """Connect user controls to the controller's invalidation workflow."""

    def __init__(self, session: ImagingSession) -> None:
        super().__init__()
        self.controller = session
        self.setWindowTitle("Phase 1 Virtual Acoustic Imager")
        self.resize(1280, 820)
        self._pending_yaw = 0.0
        self._pending_pitch = 0.0
        self._last_rendered_frame: np.ndarray | None = None
        self._drag_timer = QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(16)
        self._drag_timer.timeout.connect(self._flush_drag_camera)
        self._build_ui()
        self._refresh_frame()

    def _build_ui(self) -> None:
        """Construct the viewfinder, status line, and control groups."""

        central = QWidget()
        root = QHBoxLayout(central)
        view_column = QVBoxLayout()
        self.camera_label = CameraLabel(self._on_drag_camera)
        self.status_label = QLabel()
        self.status_label.setStyleSheet("color: #d6dee8; padding: 4px;")
        view_column.addWidget(self.camera_label, stretch=1)
        view_column.addWidget(self.status_label)
        root.addLayout(view_column, stretch=4)

        controls_widget = QWidget()
        controls_widget.setMinimumWidth(380)
        controls = QVBoxLayout(controls_widget)
        controls.setSpacing(6)
        controls.addWidget(self._make_passband_group())
        controls.addWidget(self._make_intensity_group())
        controls.addWidget(self._make_focus_group())
        controls.addWidget(self._make_array_group())
        controls.addWidget(self._make_utility_group())
        controls.addStretch(1)
        root.addWidget(controls_widget, stretch=1)
        self.setCentralWidget(central)

    @staticmethod
    def _slider_row(
        name: str,
        minimum: int,
        maximum: int,
        value: int,
        suffix: str,
        callback: Callable[[int], None],
    ) -> tuple[QLabel, QSlider]:
        label = QLabel(f"{name}: {value}{suffix}")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.valueChanged.connect(callback)
        slider.valueChanged.connect(
            lambda current: label.setText(f"{name}: {current}{suffix}")
        )
        return label, slider

    def _make_passband_group(self) -> QGroupBox:
        box = QGroupBox("Passband (frequency response)")
        layout = QVBoxLayout(box)
        self.passband_slider = FrequencyResponseSelector(10, 45, 25, 35, min_span=1)
        self.passband_slider.rangeChanged.connect(self._on_passband_changed)
        layout.addWidget(self.passband_slider)
        return box

    def _make_intensity_group(self) -> QGroupBox:
        box = QGroupBox("Sensitivity")
        layout = QVBoxLayout(box)
        self.sensitivity_slider = SensitivitySelector(20, 120, 62, 80, min_span=3)
        self.sensitivity_slider.rangeChanged.connect(self._on_sensitivity_changed)
        layout.addWidget(self.sensitivity_slider)
        return box

    def _make_focus_group(self) -> QGroupBox:
        box = QGroupBox("Camera / focus")
        layout = QVBoxLayout(box)
        focus_label = QLabel("Focus: 2.3 m")
        self.focus_slider = QSlider(Qt.Orientation.Horizontal)
        self.focus_slider.setRange(5, 50)
        self.focus_slider.setValue(23)
        self.focus_slider.valueChanged.connect(
            lambda value: focus_label.setText(f"Focus: {value / 10.0:.1f} m")
        )
        self.focus_slider.valueChanged.connect(self._on_focus)
        layout.addWidget(focus_label)
        layout.addWidget(self.focus_slider)
        layout.addWidget(QLabel("Drag to pan/tilt. WASD move, Q/E vertical."))
        return box

    def _make_array_group(self) -> QGroupBox:
        box = QGroupBox("Mic array")
        layout = QVBoxLayout(box)
        self.array_image_label = QLabel()
        self.array_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        faceplate = self.controller.faceplate_image(size=700)
        pixmap = QPixmap.fromImage(_numpy_rgb_to_qimage(faceplate)).scaled(
            340,
            340,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.array_image_label.setPixmap(pixmap)
        aperture_mm = self.controller.aperture_mm
        caption = QLabel(f"64 active (cyan) / 40 dummy  |  {aperture_mm:.1f} mm")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption.setStyleSheet("color: #aebbc9; font-size: 11px;")
        layout.addWidget(self.array_image_label)
        layout.addWidget(caption)
        return box

    def _make_utility_group(self) -> QGroupBox:
        box = QGroupBox("Phase 1 validation")
        layout = QGridLayout(box)
        self.source_toggle = QCheckBox("Show source markers")
        self.source_toggle.setChecked(False)
        self.source_toggle.toggled.connect(lambda _: self._refresh_frame())
        self.reflections = QComboBox()
        self.reflections.addItems(["0 - direct only", "1 - first order", "2 - second order"])
        self.reflections.currentIndexChanged.connect(self._on_reflection_order)
        reset_button = QPushButton("Reset camera")
        reset_button.clicked.connect(self._reset_camera)
        self.palette_combo = QComboBox()
        self.palette_combo.addItems(list(PALETTES))
        self.palette_combo.setCurrentText(DEFAULT_PALETTE)
        self.palette_combo.currentTextChanged.connect(self._on_palette_changed)
        layout.addWidget(self.source_toggle, 0, 0, 1, 2)
        layout.addWidget(QLabel("ISM order"), 1, 0)
        layout.addWidget(self.reflections, 1, 1)
        layout.addWidget(QLabel("Heatmap"), 2, 0)
        layout.addWidget(self.palette_combo, 2, 1)
        layout.addWidget(reset_button, 3, 0, 1, 2)
        return box

    def _on_passband_changed(self, low_khz: float, high_khz: float) -> None:
        """Change FFT-bin aggregation without resynthesizing microphone audio."""

        self._refresh_frame()

    def _on_sensitivity_changed(self, min_db: float, max_db: float) -> None:
        self._refresh_frame()

    def _on_palette_changed(self, name: str) -> None:
        self.sensitivity_slider.set_palette(name)
        self._refresh_frame()

    def _on_focus(self, value: int) -> None:
        """Rebuild the camera-plane beamformer at a new focus distance."""

        self.controller.set_focus(value / 10.0)
        self._refresh_frame()

    def _on_reflection_order(self, value: int) -> None:
        """Regenerate image-source propagation at the selected wall-bounce order."""

        self.controller.set_reflection_order(value)
        self._refresh_frame()

    def _on_drag_camera(self, yaw: float, pitch: float) -> None:
        """Coalesce mouse movement into at most one physical update per frame."""

        self._pending_yaw += yaw
        self._pending_pitch += pitch
        if not self._drag_timer.isActive():
            self._drag_timer.start()

    def _flush_drag_camera(self) -> None:
        """Apply accumulated drag after the 16 ms camera-update debounce."""

        yaw, pitch = self._pending_yaw, self._pending_pitch
        self._pending_yaw = 0.0
        self._pending_pitch = 0.0
        if yaw != 0.0 or pitch != 0.0:
            self.controller.move_camera(yaw=yaw, pitch=pitch)
            self._refresh_frame()

    def _reset_camera(self) -> None:
        """Restore the initial pose and rerun the physical simulation."""

        self._drag_timer.stop()
        self._pending_yaw = 0.0
        self._pending_pitch = 0.0
        self.controller.reset_camera()
        self._refresh_frame()

    def _refresh_frame(self) -> None:
        """Run the current render pipeline and publish its status readout."""

        # dB map -> threshold/alpha -> optical render -> heatmap blend ->
        # colorbar -> scaled Qt pixmap. The controller reuses expensive work
        # whenever the changed UI setting does not invalidate it.
        frame = self.controller.render(
            self.passband_slider.low_value() * 1000.0,
            self.passband_slider.high_value() * 1000.0,
            self.sensitivity_slider.low_value(),
            self.sensitivity_slider.high_value(),
            self.source_toggle.isChecked(),
            palette=self.palette_combo.currentText(),
        )
        self.passband_slider.set_spectrum(
            *self.controller.spectrum_db(self.passband_slider.minimum_value() * 1000.0,
                                         self.passband_slider.maximum_value() * 1000.0))
        self._show_frame(frame)
        cache = self.controller.cached_map_count
        self.status_label.setText(
            f"Focus {self.controller.focus_distance_m:.2f} m  |  "
            f"Cached frequency maps: {cache}  |  "
            "WASD move, arrows rotate"
        )

    def _show_frame(self, frame: np.ndarray) -> None:
        self._last_rendered_frame = frame
        image = _numpy_rgb_to_qimage(frame)
        pixmap = QPixmap.fromImage(image).scaled(
            self.camera_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.camera_label.setPixmap(pixmap)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        if self._last_rendered_frame is not None:
            self._show_frame(self._last_rendered_frame)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Map keyboard movement/rotation to an immediate physical update."""

        key = event.text().lower()
        delta = {
            "w": (0.0, 0.0, 0.10),
            "s": (0.0, 0.0, -0.10),
            "a": (-0.10, 0.0, 0.0),
            "d": (0.10, 0.0, 0.0),
            "q": (0.0, 0.10, 0.0),
            "e": (0.0, -0.10, 0.0),
        }.get(key, (0.0, 0.0, 0.0))
        yaw = {
            Qt.Key.Key_Left: -0.04,
            Qt.Key.Key_Right: 0.04,
        }.get(event.key(), 0.0)
        pitch = {
            Qt.Key.Key_Up: 0.04,
            Qt.Key.Key_Down: -0.04,
        }.get(event.key(), 0.0)
        if any(delta) or yaw or pitch:
            self.controller.move_camera(yaw, pitch, delta)
            self._refresh_frame()
        else:
            super().keyPressEvent(event)


def run_app(session: ImagingSession) -> int:
    """Launch the Qt event loop for an already-initialized session."""
    application = QApplication(sys.argv)
    window = AcousticImagerWindow(session)
    window.show()
    return application.exec()
