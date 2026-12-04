"""Interactive desktop Phase 1 virtual acoustic imager."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING, Callable

import numpy as np
from PIL import Image, ImageDraw

from acoustic_sim import (
    RigidPose,
    ShoeboxRoom,
    default_sources,
    synthesize_microphone_signals,
)
from array_geometry import ArrayGeometry, build_spiral_geometry, chamfered_rectangle_xy
from beamformer import BeamformerEngine, PinholeCamera, ScanGrid, apply_dynamic_range
from scene_renderer import (
    SceneRenderer,
    blend_heatmap,
    draw_db_colorbar,
    inspect_open3d_scene,
)

try:
    from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
    from PySide6.QtGui import (
        QColor,
        QImage,
        QKeyEvent,
        QMouseEvent,
        QPainter,
        QPen,
        QPixmap,
    )
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QSlider,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # The numerical core is usable without the optional UI.
    QApplication = None  # type: ignore[assignment,misc]


class PhaseOneController:
    """UI-independent state and expensive operation boundary."""

    def __init__(
        self,
        duration_s: float = 0.07,
        camera: PinholeCamera | None = None,
    ) -> None:
        self.camera = camera or PinholeCamera()
        self.room = ShoeboxRoom()
        self.array = build_spiral_geometry()
        self.pose = RigidPose.identity((0.0, 0.0, -self.room.depth / 2.0 + 0.25))
        self.sample_rate = 96_000.0
        self.sources = default_sources(duration_s, self.sample_rate, self.room)
        self.renderer = SceneRenderer(self.room, self.camera)
        self.reflection_order = 0
        self.focus_distance_m = 2.30
        self._microphone_signals: np.ndarray | None = None
        self.engine: BeamformerEngine | None = None
        self._last_map_db: np.ndarray | None = None
        self._last_map_band: tuple[float, float] | None = None
        self._last_rgb: np.ndarray | None = None
        self.resimulate()

    def resimulate(self) -> None:
        self._microphone_signals = synthesize_microphone_signals(
            self.sources,
            self.array.active_coords_m,
            self.pose,
            self.room,
            self.sample_rate,
            max_order=self.reflection_order,
            front_baffle=False,
            noise_std=1e-7,
        )
        self.rebuild_beamformer()

    def rebuild_beamformer(self) -> None:
        if self._microphone_signals is None:
            raise RuntimeError("Microphone signals are unavailable")
        grid = ScanGrid.camera_plane(
            self.camera,
            self.pose,
            self.focus_distance_m,
            rows=48,
            cols=64,
        )
        self.engine = BeamformerEngine(
            self._microphone_signals,
            self.array.active_coords_m,
            self.pose,
            self.sample_rate,
            grid,
        )
        self._last_map_db = None
        self._last_map_band = None

    def acoustic_map_db(self, low_hz: float, high_hz: float) -> np.ndarray:
        if self.engine is None:
            raise RuntimeError("Beamformer has not been initialized")
        band = (float(low_hz), float(high_hz))
        if self._last_map_db is None or self._last_map_band != band:
            self._last_map_db = self.engine.power_map_db(*band)
            self._last_map_band = band
        return self._last_map_db

    def recolor(
        self,
        low_hz: float,
        high_hz: float,
        dynamic_range_db: float,
        ceiling_db: float,
        show_sources: bool,
    ) -> np.ndarray:
        map_db = self.acoustic_map_db(low_hz, high_hz)
        normalized, alpha = apply_dynamic_range(
            map_db, dynamic_range_db, ceiling_db
        )
        rgb = self.renderer.render_rgb(self.pose, self.sources, show_sources)
        return blend_heatmap(rgb, normalized, alpha)

    @property
    def peak_spl_db(self) -> float:
        if self._microphone_signals is None:
            return float("-inf")
        rms = float(np.sqrt(np.mean(self._microphone_signals**2)))
        return 20.0 * np.log10(max(rms, np.finfo(float).tiny) / 20e-6)

    def move_camera(
        self,
        yaw: float = 0.0,
        pitch: float = 0.0,
        local_delta: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        candidate = self.pose.moved(yaw, pitch, local_delta)
        low, high = self.room.bounds
        if np.all(candidate.translation >= low + 0.05) and np.all(
            candidate.translation <= high - 0.05
        ):
            self.pose = candidate
            self.resimulate()

    def set_reflection_order(self, value: int) -> None:
        if value not in (0, 1, 2):
            raise ValueError("Reflection order must be 0, 1, or 2")
        if value != self.reflection_order:
            self.reflection_order = value
            self.resimulate()

    def set_focus(self, focus_distance_m: float) -> None:
        if not 0.25 <= focus_distance_m <= 10.0:
            raise ValueError("Focus distance must be between 0.25 and 10 metres")
        if abs(focus_distance_m - self.focus_distance_m) > 1e-9:
            self.focus_distance_m = focus_distance_m
            self.rebuild_beamformer()


def render_faceplate_image(geometry: ArrayGeometry, size: int = 700) -> np.ndarray:
    """Render an RGB top-down schematic of the 64-active / 40-dummy spiral faceplate."""

    scale = 6_200.0 * (size / 700.0)
    center = np.asarray([size / 2.0, size / 2.0])
    image = Image.new("RGB", (size, size), (20, 23, 28))
    draw = ImageDraw.Draw(image)
    outline = chamfered_rectangle_xy()
    polygon = [
        tuple(center + point[:2] * scale * np.asarray([1.0, -1.0]))
        for point in outline
    ]
    border_width = max(1, round(3 * size / 700.0))
    draw.polygon(polygon, fill=(74, 81, 90), outline=(180, 190, 202), width=border_width)
    active_radius = max(2, round(5 * size / 700.0))
    dummy_radius = max(2, round(4 * size / 700.0))
    for node in geometry.nodes:
        x, y = center + node.xyz[:2] * scale * np.asarray([1.0, -1.0])
        radius = active_radius if node.active else dummy_radius
        fill = (7, 10, 14) if node.active else (145, 154, 166)
        outline_colour = (70, 220, 230) if node.active else (220, 225, 230)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=fill,
            outline=outline_colour,
            width=1,
        )
    keepout = 37.0 * (size / 700.0)
    draw.ellipse(
        (center[0] - keepout, center[1] - keepout, center[0] + keepout, center[1] + keepout),
        outline=(240, 160, 50),
        width=border_width,
    )
    return np.asarray(image)


if TYPE_CHECKING and QApplication is not None:
    QtBase = QLabel
else:
    QtBase = object


if QApplication is not None:

    def _numpy_rgb_to_qimage(frame: np.ndarray) -> QImage:
        contiguous = np.ascontiguousarray(frame, dtype=np.uint8)
        return QImage(
            contiguous.data,
            contiguous.shape[1],
            contiguous.shape[0],
            contiguous.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

    class PassbandRangeSlider(QWidget):
        """Single horizontal slider with two handles for low/high passband cutoffs."""

        rangeChanged = Signal(int, int)

        def __init__(
            self,
            minimum: int = 1,
            maximum: int = 45,
            low: int = 25,
            high: int = 35,
            min_span: int = 1,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            if minimum >= maximum or min_span < 1 or maximum - minimum < min_span:
                raise ValueError("Invalid PassbandRangeSlider bounds")
            self._minimum = int(minimum)
            self._maximum = int(maximum)
            self._min_span = int(min_span)
            self._low = 0
            self._high = 0
            self._active_handle: str | None = None
            self._hover_handle: str | None = None
            self.setMouseTracking(True)
            self.setMinimumHeight(28)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.set_values(low, high, emit=False)

        def low_value(self) -> int:
            return self._low

        def high_value(self) -> int:
            return self._high

        def set_values(self, low: int, high: int, *, emit: bool = True) -> None:
            clamped_low = max(self._minimum, min(int(low), self._maximum - self._min_span))
            clamped_high = max(clamped_low + self._min_span, min(int(high), self._maximum))
            if clamped_low == self._low and clamped_high == self._high:
                return
            self._low = clamped_low
            self._high = clamped_high
            self.update()
            if emit:
                self.rangeChanged.emit(self._low, self._high)

        def sizeHint(self) -> QSize:
            return QSize(220, 28)

        def _track_geometry(self) -> tuple[float, float, float]:
            margin = 11.0
            span_px = max(1.0, self.width() - 2.0 * margin)
            center_y = self.height() / 2.0
            return margin, span_px, center_y

        def _value_to_x(self, value: int) -> float:
            margin, span_px, _ = self._track_geometry()
            ratio = (value - self._minimum) / (self._maximum - self._minimum)
            return margin + ratio * span_px

        def _x_to_value(self, x: float) -> int:
            margin, span_px, _ = self._track_geometry()
            ratio = min(1.0, max(0.0, (x - margin) / span_px))
            return int(round(self._minimum + ratio * (self._maximum - self._minimum)))

        def _pick_handle(self, x: float) -> str:
            low_x = self._value_to_x(self._low)
            high_x = self._value_to_x(self._high)
            dist_low = abs(x - low_x)
            dist_high = abs(x - high_x)
            if abs(dist_low - dist_high) <= 1e-6:
                return "low" if x < (low_x + high_x) / 2.0 else "high"
            return "low" if dist_low < dist_high else "high"

        def paintEvent(self, event: object) -> None:
            del event
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            margin, span_px, center_y = self._track_geometry()
            track_h = 6.0
            track_rect = QRectF(margin, center_y - track_h / 2.0, span_px, track_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#2b3440"))
            painter.drawRoundedRect(track_rect, 3.0, 3.0)

            low_x = self._value_to_x(self._low)
            high_x = self._value_to_x(self._high)
            active_rect = QRectF(low_x, center_y - track_h / 2.0, max(1.0, high_x - low_x), track_h)
            painter.setBrush(QColor("#46dce6"))
            painter.drawRoundedRect(active_rect, 3.0, 3.0)

            for name, x_pos in (("low", low_x), ("high", high_x)):
                is_active = self._active_handle == name
                is_hover = self._hover_handle == name
                radius = 8.0 if is_active else (7.5 if is_hover else 7.0)
                painter.setPen(QPen(QColor("#46dce6" if (is_active or is_hover) else "#9fb1c4"), 2.0))
                painter.setBrush(QColor("#eef4fa"))
                painter.drawEllipse(QRectF(x_pos - radius, center_y - radius, 2.0 * radius, 2.0 * radius))

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                x = event.position().x()
                self._active_handle = self._pick_handle(x)
                self._apply_drag(x)

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            x = event.position().x()
            if self._active_handle is not None:
                self._apply_drag(x)
                return
            low_x = self._value_to_x(self._low)
            high_x = self._value_to_x(self._high)
            hover = None
            if min(abs(x - low_x), abs(x - high_x)) <= 12.0:
                hover = self._pick_handle(x)
            if hover != self._hover_handle:
                self._hover_handle = hover
                self.update()

        def mouseReleaseEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._active_handle = None
                self.update()

        def leaveEvent(self, event: object) -> None:
            del event
            if self._hover_handle is not None:
                self._hover_handle = None
                self.update()

        def _apply_drag(self, x: float) -> None:
            value = self._x_to_value(x)
            if self._active_handle == "low":
                self.set_values(min(value, self._high - self._min_span), self._high)
            elif self._active_handle == "high":
                self.set_values(self._low, max(value, self._low + self._min_span))

    class CameraLabel(QLabel):
        def __init__(self, move_callback: Callable[[float, float], None]) -> None:
            super().__init__()
            self.move_callback = move_callback
            self.setMinimumSize(640, 480)
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.setFrameShape(QFrame.Shape.Box)
            self.setStyleSheet("background: #0a0d12; color: #dfe6ed;")
            self._drag_start: tuple[float, float] | None = None

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_start = (event.position().x(), event.position().y())
                self.setFocus()

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            if self._drag_start is None:
                return
            x, y = event.position().x(), event.position().y()
            previous_x, previous_y = self._drag_start
            self._drag_start = (x, y)
            self.move_callback((x - previous_x) * -0.003, (y - previous_y) * -0.003)

        def mouseReleaseEvent(self, event: QMouseEvent) -> None:
            self._drag_start = None


    class AcousticImagerWindow(QMainWindow):
        """Single-window acoustic viewfinder and controls."""

        def __init__(self, controller: PhaseOneController | None = None) -> None:
            super().__init__()
            self.controller = controller or PhaseOneController()
            self.setWindowTitle("Phase 1 Virtual Acoustic Imager")
            self.resize(1140, 740)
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
            central = QWidget()
            root = QHBoxLayout(central)
            view_column = QVBoxLayout()
            self.camera_label = CameraLabel(self._on_drag_camera)
            self.status_label = QLabel()
            self.status_label.setStyleSheet("color: #d6dee8; padding: 4px;")
            view_column.addWidget(self.camera_label, stretch=1)
            view_column.addWidget(self.status_label)
            root.addLayout(view_column, stretch=4)

            controls = QVBoxLayout()
            controls.setSpacing(6)
            controls.addWidget(self._make_passband_group())
            controls.addWidget(self._make_intensity_group())
            controls.addWidget(self._make_focus_group())
            controls.addWidget(self._make_array_group())
            controls.addWidget(self._make_utility_group())
            controls.addStretch(1)
            root.addLayout(controls, stretch=1)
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
            box = QGroupBox("Passband")
            layout = QVBoxLayout(box)
            self.passband_label = QLabel("Passband: 25 – 35 kHz")
            self.passband_slider = PassbandRangeSlider(1, 45, 25, 35, min_span=1)
            self.passband_slider.rangeChanged.connect(self._on_passband_changed)
            bounds_row = QHBoxLayout()
            min_label = QLabel("1 kHz")
            max_label = QLabel("45 kHz")
            min_label.setStyleSheet("color: #93a1b2; font-size: 11px;")
            max_label.setStyleSheet("color: #93a1b2; font-size: 11px;")
            bounds_row.addWidget(min_label)
            bounds_row.addStretch(1)
            bounds_row.addWidget(max_label)
            layout.addWidget(self.passband_label)
            layout.addWidget(self.passband_slider)
            layout.addLayout(bounds_row)
            return box

        def _make_intensity_group(self) -> QGroupBox:
            box = QGroupBox("Intensity")
            layout = QVBoxLayout(box)
            dynamic_label, self.dynamic_slider = self._slider_row(
                "Dynamic range", 3, 30, 12, " dB", lambda _: self._recolor_only()
            )
            ceiling_label, self.ceiling_slider = self._slider_row(
                "Ceiling", -18, 0, 0, " dB", lambda _: self._recolor_only()
            )
            layout.addWidget(dynamic_label)
            layout.addWidget(self.dynamic_slider)
            layout.addWidget(ceiling_label)
            layout.addWidget(self.ceiling_slider)
            layout.addWidget(QLabel("0 dB colour ceiling is the current peak."))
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
            faceplate = render_faceplate_image(self.controller.array, size=480)
            pixmap = QPixmap.fromImage(_numpy_rgb_to_qimage(faceplate)).scaled(
                180,
                180,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.array_image_label.setPixmap(pixmap)
            aperture_mm = self.controller.array.max_active_aperture_m * 1000.0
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
            inspect_button = QPushButton("Inspect 3D faceplate")
            inspect_button.clicked.connect(self._inspect_faceplate)
            reset_button = QPushButton("Reset camera")
            reset_button.clicked.connect(self._reset_camera)
            layout.addWidget(self.source_toggle, 0, 0, 1, 2)
            layout.addWidget(QLabel("ISM order"), 1, 0)
            layout.addWidget(self.reflections, 1, 1)
            layout.addWidget(inspect_button, 2, 0, 1, 2)
            layout.addWidget(reset_button, 3, 0, 1, 2)
            return box

        def _on_passband_changed(self, low_khz: int, high_khz: int) -> None:
            self.passband_label.setText(f"Passband: {low_khz} – {high_khz} kHz")
            self._refresh_frame()

        def _on_focus(self, value: int) -> None:
            self.controller.set_focus(value / 10.0)
            self._refresh_frame()

        def _on_reflection_order(self, value: int) -> None:
            self.controller.set_reflection_order(value)
            self._refresh_frame()

        def _on_drag_camera(self, yaw: float, pitch: float) -> None:
            self._pending_yaw += yaw
            self._pending_pitch += pitch
            if not self._drag_timer.isActive():
                self._drag_timer.start()

        def _flush_drag_camera(self) -> None:
            yaw, pitch = self._pending_yaw, self._pending_pitch
            self._pending_yaw = 0.0
            self._pending_pitch = 0.0
            if yaw != 0.0 or pitch != 0.0:
                self.controller.move_camera(yaw=yaw, pitch=pitch)
                self._refresh_frame()

        def _reset_camera(self) -> None:
            self._drag_timer.stop()
            self._pending_yaw = 0.0
            self._pending_pitch = 0.0
            self.controller.pose = RigidPose.identity(
                (0.0, 0.0, -self.controller.room.depth / 2.0 + 0.25)
            )
            self.controller.resimulate()
            self._refresh_frame()

        def _refresh_frame(self) -> None:
            frame = self.controller.recolor(
                self.passband_slider.low_value() * 1000.0,
                self.passband_slider.high_value() * 1000.0,
                self.dynamic_slider.value(),
                self.ceiling_slider.value(),
                self.source_toggle.isChecked(),
            )
            frame = draw_db_colorbar(
                frame, self.dynamic_slider.value(), self.ceiling_slider.value()
            )
            self._show_frame(frame)
            engine = self.controller.engine
            cache = engine.cached_map_count if engine else 0
            peak = self.controller.peak_spl_db
            self.status_label.setText(
                f"Peak level: {peak:5.1f} dB SPL (assuming source pressure calibration)  |  "
                f"Focus {self.controller.focus_distance_m:.2f} m  |  "
                f"Cached frequency maps: {cache}  |  "
                "WASD move, arrows rotate"
            )

        def _recolor_only(self) -> None:
            self._refresh_frame()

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

        def _inspect_faceplate(self) -> None:
            try:
                inspect_open3d_scene(
                    self.controller.room,
                    self.controller.sources,
                    self.controller.array,
                    self.controller.pose,
                )
            except RuntimeError:
                self._show_faceplate_fallback()

        def _show_faceplate_fallback(self) -> None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Sparse spiral faceplate - 64 active / 40 dummy")
            dialog.resize(700, 700)
            frame = render_faceplate_image(self.controller.array, size=700)
            label = QLabel(dialog)
            label.setPixmap(QPixmap.fromImage(_numpy_rgb_to_qimage(frame)))
            layout = QVBoxLayout(dialog)
            layout.addWidget(label)
            dialog.exec()

else:
    AcousticImagerWindow = None  # type: ignore[assignment,misc]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        metavar="PATH",
        help="Render a headless camera/heatmap preview and save it as PNG",
    )
    args = parser.parse_args(argv)
    controller = PhaseOneController()
    if args.preview:
        Image.fromarray(
            controller.recolor(25_000.0, 35_000.0, 12.0, 0.0, False)
        ).save(args.preview)
        print(f"saved {args.preview}")
        return 0
    if QApplication is None:
        raise SystemExit(
            "PySide6 is not installed. Install requirements.txt or use --preview."
        )
    application = QApplication(sys.argv)
    window = AcousticImagerWindow(controller)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
