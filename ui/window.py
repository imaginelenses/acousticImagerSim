"""Qt window and event handlers for the acoustic imaging session."""
from __future__ import annotations
import sys
from typing import Callable
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from session import DEFAULT_PALETTE, PALETTES, ImagingSession
from .widgets import CameraLabel, FrequencyResponseSelector, SensitivitySelector

# Minimal surface styling; native widgets (buttons, sliders, combos, checkboxes)
# inherit the forced dark color scheme and QPalette from QApplication.
_DARK_STYLESHEET = """
QMainWindow, QWidget#rootCentral, QWidget#contentContainer, QWidget#controlsPanel, QWidget#guideContent {
    background-color: #12161d;
    color: #d6dee8;
}
QGroupBox {
    background-color: #171c24;
    border: 1px solid #2a3340;
    border-radius: 6px;
    margin-top: 10px;
    padding: 8px 8px 8px 8px;
    font-weight: 600;
    color: #cfd8e3;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #cfd8e3;
}
QLabel {
    background-color: transparent;
    color: #d6dee8;
}
QScrollArea#deviceGuideScroll {
    background-color: #171c24;
    border: 1px solid #2a3340;
    border-radius: 6px;
}
"""

_DEVICE_GUIDE_HTML = """
<div style="font-family: Helvetica, Arial, sans-serif; font-size: 12px; color: #cfd8e3;">
  <p style="margin: 0 0 10px 0;">
    An acoustic imager works like a thermal camera, except it sees sound instead of heat. It pairs
    a regular camera with 64 tiny microphones to display invisible, high-pitched sounds as a live
    color map right over the video.
  </p>
  <p style="margin: 0 0 10px 0;">
    <b style="color: #46dce6;">How It Finds Sound:</b>
    Because the 64 microphones are spread out in a spiral, sound reaches each microphone a tiny
    fraction of a second apart. The device compares those arrival times to pinpoint the exact spot
    the sound came from while tuning out noise from other directions.
  </p>
  <p style="margin: 0 0 3px 0;"><b style="color: #46dce6;">How to Use It:</b></p>
  <p style="margin: 0 0 3px 0;">
    &bull; <b>Frequency (kHz):</b> Drag the handles to listen only to a specific pitch range. Different
    problems make different pitches, such as worn bearings (12 to 20 kHz) or air leaks (25 to 40 kHz).
  </p>
  <p style="margin: 0 0 3px 0;">
    &bull; <b>Sensitivity (dB):</b> Controls how loud a sound must be to appear in color. Raise the left
    handle to hide quiet background noise and wall echoes; adjust the right handle to set the peak red level.
  </p>
  <p style="margin: 0 0 10px 0;">
    &bull; <b>Camera Focus (m):</b> Set this to roughly how far away the machine is so the color hotspot stays sharp and lined up.
  </p>
  <p style="margin: 0 0 3px 0;"><b style="color: #46dce6;">Device Specs:</b></p>
  <p style="margin: 0 0 3px 0;">
    &bull; <b>Microphones:</b> 64 active microphones arranged in a 107 mm spiral, built to hear from
    10 kHz up to 45 kHz (human hearing stops around 20 kHz).
  </p>
  <p style="margin: 0 0 3px 0;">
    &bull; <b>Camera &amp; Range:</b> 640 x 480 video camera with a wide 78&deg; view, focusing cleanly from 0.5 m to 5.0 m away.
  </p>
  <p style="margin: 0 0 10px 0;">
    &bull; <b>Precision:</b> Resolves a spot about 10&deg; to 21&deg; wide at 12 to 20 kHz and 5&deg; to 8&deg; wide at 30 to 45 kHz, while filtering out the microphones' own internal electronic hiss.
  </p>
  <p style="margin: 0 0 10px 0;">
    <b style="color: #46dce6;">Common Uses:</b>
    Finding compressed-air, gas, and vacuum leaks (25 to 40 kHz); catching early bearing and gearbox
    wear (12 to 20 kHz); detecting hidden electrical sparking; and checking valves or steam traps.
  </p>
  <p style="margin: 0;">
    <b style="color: #46dce6;">Note:</b>
    The compressor is acoustically transparent, so sound passes straight through it unblocked.
  </p>
</div>
"""


def _apply_dark_palette(widget: QWidget) -> None:
    """Force dark color scheme and dark palette for consistent native widgets."""
    app = QApplication.instance()
    if isinstance(app, QApplication):
        hints = app.styleHints()
        if hasattr(hints, "setColorScheme"):
            hints.setColorScheme(Qt.ColorScheme.Dark)
    palette = widget.palette()
    roles = {
        QPalette.ColorRole.Window: QColor("#12161d"),
        QPalette.ColorRole.WindowText: QColor("#d6dee8"),
        QPalette.ColorRole.Base: QColor("#10151c"),
        QPalette.ColorRole.AlternateBase: QColor("#171c24"),
        QPalette.ColorRole.Text: QColor("#d6dee8"),
        QPalette.ColorRole.Button: QColor("#1f2631"),
        QPalette.ColorRole.ButtonText: QColor("#e6edf5"),
        QPalette.ColorRole.Highlight: QColor("#264857"),
        QPalette.ColorRole.HighlightedText: QColor("#ffffff"),
    }
    for role, color in roles.items():
        palette.setColor(role, color)
    widget.setPalette(palette)
    if isinstance(app, QApplication):
        app.setPalette(palette)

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
        self.setWindowTitle("Acoustic Imaging Simulator")
        self.resize(1040, 880)
        self._pending_yaw = 0.0
        self._pending_pitch = 0.0
        self._last_rendered_frame: np.ndarray | None = None
        self._last_spectrum_step: int = -1
        self._drag_timer = QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(16)
        self._drag_timer.timeout.connect(self._flush_drag_camera)
        _apply_dark_palette(self)
        self.setStyleSheet(_DARK_STYLESHEET)
        self._build_ui()
        self._refresh_frame()

    def _build_ui(self) -> None:
        """Construct the centered, width-limited workspace with fixed right controls."""

        central = QWidget()
        central.setObjectName("rootCentral")
        outer = QHBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 8)
        outer.addStretch(1)

        content = QWidget()
        content.setObjectName("contentContainer")
        content.setFixedWidth(1012)  # 640 left + 12 gap + 360 fixed right panel
        self.content_container = content
        root = QHBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        view_column = QVBoxLayout()
        view_column.setSpacing(8)
        self.camera_label = CameraLabel(self._on_drag_camera)
        view_column.addWidget(self.camera_label, alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        view_column.addWidget(self._make_device_guide(), stretch=1)

        self.status_label = QLabel()
        self.status_label.setStyleSheet("color: #b8c5d4; padding: 2px 4px; font-size: 12px;")
        view_column.addWidget(self.status_label)
        root.addLayout(view_column, stretch=0)

        controls_widget = QWidget()
        controls_widget.setObjectName("controlsPanel")
        controls_widget.setFixedWidth(360)
        controls_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        controls = QVBoxLayout(controls_widget)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(6)
        controls.addWidget(self._make_passband_group())
        controls.addWidget(self._make_intensity_group())
        controls.addWidget(self._make_focus_group())
        controls.addWidget(self._make_array_group(), stretch=1)
        controls.addWidget(self._make_utility_group())
        self.controls_widget = controls_widget
        root.addWidget(controls_widget, stretch=0)

        outer.addWidget(content)
        outer.addStretch(1)
        self.setCentralWidget(central)

    def _make_device_guide(self) -> QScrollArea:
        """Create the scrollable dark-themed device guide displayed below the camera feed."""
        scroll = QScrollArea()
        scroll.setObjectName("deviceGuideScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(640)
        scroll.setMinimumHeight(210)
        content = QWidget()
        content.setObjectName("guideContent")
        content.setStyleSheet("background-color: #171c24;")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 10, 12, 10)
        guide_label = QLabel(_DEVICE_GUIDE_HTML)
        guide_font = QFont("Helvetica")
        guide_font.setPixelSize(12)
        guide_label.setFont(guide_font)
        guide_label.setWordWrap(True)
        guide_label.setTextFormat(Qt.TextFormat.RichText)
        guide_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(guide_label)
        scroll.setWidget(content)
        return scroll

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
        box = QGroupBox("Frequency (kHz)")
        layout = QVBoxLayout(box)
        self.passband_slider = FrequencyResponseSelector(10, 45, 25, 35, min_span=1)
        self.passband_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.passband_slider.rangeChanged.connect(self._on_passband_changed)
        layout.addWidget(self.passband_slider)
        return box

    def _make_intensity_group(self) -> QGroupBox:
        box = QGroupBox("Sensitivity (dB)")
        layout = QVBoxLayout(box)
        self.sensitivity_slider = SensitivitySelector(20, 70, 62, 70, min_span=3)
        self.sensitivity_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sensitivity_slider.rangeChanged.connect(self._on_sensitivity_changed)
        layout.addWidget(self.sensitivity_slider)
        return box

    def _make_focus_group(self) -> QGroupBox:
        box = QGroupBox("Camera Focus (m)")
        layout = QVBoxLayout(box)
        self.focus_slider = QSlider(Qt.Orientation.Horizontal)
        self.focus_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.focus_slider.setRange(5, 50)
        self.focus_slider.setValue(23)
        self.focus_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.focus_slider.setTickInterval(5)
        self.focus_slider.valueChanged.connect(self._on_focus)
        layout.addWidget(self.focus_slider)
        return box

    def _make_array_group(self) -> QGroupBox:
        box = QGroupBox("Beamforming Mic Array")
        layout = QVBoxLayout(box)
        self.array_image_label = QLabel()
        self.array_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.array_image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.array_image_label.setMinimumSize(220, 220)
        faceplate = self.controller.faceplate_image(size=700)
        self._faceplate_pixmap = QPixmap.fromImage(_numpy_rgb_to_qimage(faceplate))
        self._update_faceplate_pixmap(250)
        aperture_mm = self.controller.aperture_mm
        caption = QLabel(f"64 active (cyan) / 118 dummy  |  Max aperture: {aperture_mm:.1f} mm")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption.setStyleSheet("color: #aebbc9; font-size: 11px;")
        layout.addWidget(self.array_image_label, stretch=1)
        layout.addWidget(caption)
        return box

    def _update_faceplate_pixmap(self, target_side: int) -> None:
        """Scale the high-res faceplate schematic cleanly to the right panel width."""
        side = max(240, min(640, target_side))
        self.array_image_label.setPixmap(
            self._faceplate_pixmap.scaled(
                side,
                side,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _make_utility_group(self) -> QGroupBox:
        box = QGroupBox("Simulator Settings")
        layout = QGridLayout(box)
        layout.setColumnStretch(1, 1)
        self.source_toggle = QCheckBox("Show source markers")
        self.source_toggle.setChecked(False)
        self.source_toggle.toggled.connect(lambda _: self._refresh_frame())
        self.reflections = QComboBox()
        self.reflections.addItems(["0 - direct only", "1 - first order", "2 - second order"])
        self.reflections.setCurrentIndex(int(self.controller.info["reflection_order"]))
        self.reflections.currentIndexChanged.connect(self._on_reflection_order)
        reset_button = QPushButton("Reset Position")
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

        frame = self.controller.render(
            self.passband_slider.low_value() * 1000.0,
            self.passband_slider.high_value() * 1000.0,
            self.sensitivity_slider.low_value(),
            self.sensitivity_slider.high_value(),
            self.source_toggle.isChecked(),
            palette=self.palette_combo.currentText(),
        )
        step = self.controller.info["step"]
        if step != self._last_spectrum_step:
            self.passband_slider.set_spectrum(*self.controller.spectrum_db())
            self._last_spectrum_step = step
        self._show_frame(frame)
        cache = self.controller.cached_map_count
        self.status_label.setText(
            f"Focus {self.controller.focus_distance_m:.2f} m  |  "
            f"Cached frequency maps: {cache}  |  "
            "WASD move, Q/E vertical, arrows/drag rotate"
        )

    def _show_frame(self, frame: np.ndarray) -> None:
        """Display the rendered RGB frame at its exact native pixel dimensions."""
        self._last_rendered_frame = frame
        height, width = frame.shape[:2]
        if (self.camera_label.width(), self.camera_label.height()) != (width, height):
            self.camera_label.setFixedSize(width, height)
        self.camera_label.setPixmap(QPixmap.fromImage(_numpy_rgb_to_qimage(frame)))

    def showEvent(self, event: object) -> None:
        super().showEvent(event)
        self._fit_faceplate_to_label()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._fit_faceplate_to_label()

    def _fit_faceplate_to_label(self) -> None:
        if hasattr(self, "array_image_label") and hasattr(self, "_faceplate_pixmap"):
            avail = min(self.array_image_label.width(), self.array_image_label.height()) - 4
            if avail > 100:
                self._update_faceplate_pixmap(avail)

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
