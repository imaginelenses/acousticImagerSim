"""Draggable range selectors (shared base) and the camera viewport widget."""
from __future__ import annotations
from typing import Callable
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QLabel, QWidget
from session import DEFAULT_PALETTE, palette_rgb

class RangeSelector(QWidget):
    """Base for horizontal axes with a draggable selection box.

    The box edges carry grip dots. Content inside the box is painted bright,
    content outside is dimmed. Subclasses supply the plot via ``paint_content``.
    """

    rangeChanged = Signal(float, float)
    ACCENT = QColor("#46dce6")
    PLOT_TOP = 6.0
    AXIS_HEIGHT = 18.0
    SIDE_MARGIN = 14.0
    GRAB_PX = 10.0

    def __init__(self, minimum: float, maximum: float, low: float, high: float,
                 min_span: float = 1.0, step: float = 1.0, unit: str = "",
                 tick_step: float = 5.0, height: int = 60,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if minimum >= maximum or step <= 0 or min_span < step or maximum - minimum < min_span:
            raise ValueError("Invalid RangeSelector bounds")
        self._minimum, self._maximum = float(minimum), float(maximum)
        self._min_span, self._step = float(min_span), float(step)
        self._unit, self._tick_step = unit, float(tick_step)
        self._low = self._high = 0.0
        self._drag: str | None = None
        self._drag_offset = 0.0
        self._hover: str | None = None
        self.setMouseTracking(True)
        self.setMinimumHeight(height)
        self.set_values(low, high, emit=False)

    def low_value(self) -> float:
        return self._low

    def high_value(self) -> float:
        return self._high

    def minimum_value(self) -> float:
        return self._minimum

    def maximum_value(self) -> float:
        return self._maximum

    def set_values(self, low: float, high: float, *, emit: bool = True) -> None:
        low = self._snap(low)
        high = self._snap(high)
        low = max(self._minimum, min(low, self._maximum - self._min_span))
        high = max(low + self._min_span, min(high, self._maximum))
        if low == self._low and high == self._high:
            return
        self._low, self._high = low, high
        self.update()
        if emit:
            self.rangeChanged.emit(self._low, self._high)

    def _snap(self, value: float) -> float:
        return self._minimum + round((value - self._minimum) / self._step) * self._step

    def sizeHint(self) -> QSize:
        return QSize(240, self.minimumHeight())

    def plot_rect(self) -> QRectF:
        return QRectF(self.SIDE_MARGIN, self.PLOT_TOP, max(1.0, self.width() - 2 * self.SIDE_MARGIN),
                      max(1.0, self.height() - self.PLOT_TOP - self.AXIS_HEIGHT))

    def value_to_x(self, value: float) -> float:
        rect = self.plot_rect()
        return rect.left() + (value - self._minimum) / (self._maximum - self._minimum) * rect.width()

    def x_to_value(self, x: float) -> float:
        rect = self.plot_rect()
        ratio = min(1.0, max(0.0, (x - rect.left()) / rect.width()))
        return self._minimum + ratio * (self._maximum - self._minimum)

    def paint_content(self, painter: QPainter, rect: QRectF, bright: bool) -> None:
        """Draw the plot; called once dimmed and once bright inside the box."""
        raise NotImplementedError

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.plot_rect()
        painter.fillRect(rect, QColor("#10151c"))
        painter.save()
        painter.setClipRect(rect)
        self.paint_content(painter, rect, False)
        painter.restore()

        low_x, high_x = self.value_to_x(self._low), self.value_to_x(self._high)
        box = QRectF(low_x, rect.top(), high_x - low_x, rect.height())
        painter.save()
        painter.setClipRect(box)
        self.paint_content(painter, rect, True)
        painter.restore()

        painter.setPen(QPen(self.ACCENT, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(box)
        painter.setPen(QPen(QColor("#2b3440"), 1.0))
        painter.drawRect(rect)
        self._paint_axis(painter, rect)
        for name, x in (("low", low_x), ("high", high_x)):
            self._paint_grip(painter, x, rect.center().y(), name in (self._drag, self._hover))

    def _paint_axis(self, painter: QPainter, rect: QRectF) -> None:
        painter.setPen(QColor("#93a1b2"))
        font = painter.font()
        font.setPointSizeF(8.0)
        painter.setFont(font)
        tick = self._minimum
        while tick <= self._maximum + 1e-9:
            x = self.value_to_x(tick)
            painter.drawLine(QPointF(x, rect.bottom()), QPointF(x, rect.bottom() + 3))
            label = QRectF(x - 20, rect.bottom() + 3, 40, 12)
            painter.drawText(label, Qt.AlignmentFlag.AlignCenter, f"{tick:g}")
            tick += self._tick_step

    @staticmethod
    def _paint_grip(painter: QPainter, x: float, y: float, emphasised: bool) -> None:
        radius = 6.5 if emphasised else 5.5
        painter.setPen(QPen(RangeSelector.ACCENT, 1.5))
        painter.setBrush(QColor("#eef4fa"))
        painter.drawEllipse(QPointF(x, y), radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#2b3440"))
        painter.drawEllipse(QPointF(x, y), 1.8, 1.8)

    def _pick(self, x: float) -> str:
        low_x, high_x = self.value_to_x(self._low), self.value_to_x(self._high)
        near_low, near_high = abs(x - low_x), abs(x - high_x)
        if min(near_low, near_high) <= self.GRAB_PX:
            return "low" if near_low <= near_high else "high"
        return "move" if low_x < x < high_x else ("low" if x < low_x else "high")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x = event.position().x()
        self._drag = self._pick(x)
        self._drag_offset = self.x_to_value(x) - self._low
        self._apply_drag(x)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._drag is not None:
            self._apply_drag(x)
            return
        hover = self._pick(x)
        hover = hover if hover in ("low", "high") and min(
            abs(x - self.value_to_x(self._low)), abs(x - self.value_to_x(self._high))) <= self.GRAB_PX else (
            "move" if hover == "move" else None)
        self.setCursor(Qt.CursorShape.SizeHorCursor if hover in ("low", "high")
                       else Qt.CursorShape.OpenHandCursor if hover == "move"
                       else Qt.CursorShape.ArrowCursor)
        if hover != self._hover:
            self._hover = hover
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.update()

    def leaveEvent(self, event: object) -> None:
        del event
        if self._hover is not None:
            self._hover = None
            self.update()

    def _apply_drag(self, x: float) -> None:
        value = self.x_to_value(x)
        if self._drag == "low":
            self.set_values(min(value, self._high - self._min_span), self._high)
        elif self._drag == "high":
            self.set_values(self._low, max(value, self._low + self._min_span))
        elif self._drag == "move":
            span = self._high - self._low
            low = max(self._minimum, min(value - self._drag_offset, self._maximum - span))
            self.set_values(low, low + span)


class FrequencyResponseSelector(RangeSelector):
    """Frequency-response plot (dB SPL per bin) with a draggable passband box."""

    # Fixed absolute scale (typical MEMS measurement range) so the plot never renormalizes.
    FLOOR_DB = 20.0
    CEILING_DB = 120.0

    def __init__(self, minimum: float = 10, maximum: float = 45, low: float = 25,
                 high: float = 35, min_span: float = 1, parent: QWidget | None = None) -> None:
        super().__init__(minimum, maximum, low, high, min_span, 1.0, "", 5.0, 96, parent)
        self._khz = np.empty(0)
        self._db = np.empty(0)

    def set_spectrum(self, frequencies_hz: np.ndarray, level_db: np.ndarray) -> None:
        keep = np.isfinite(level_db)
        self._khz = np.asarray(frequencies_hz, dtype=float)[keep] / 1000.0
        self._db = np.asarray(level_db, dtype=float)[keep]
        self.update()

    def paint_content(self, painter: QPainter, rect: QRectF, bright: bool) -> None:
        shown = (self._khz >= self._minimum) & (self._khz <= self._maximum)
        if shown.sum() < 2:
            return
        top, bottom = self.CEILING_DB, self.FLOOR_DB
        xs = rect.left() + (self._khz[shown] - self._minimum) / (self._maximum - self._minimum) * rect.width()
        ys = rect.bottom() - np.clip((self._db[shown] - bottom) / (top - bottom), 0, 1) * rect.height()
        outline = QPolygonF([QPointF(rect.left(), rect.bottom())]
                            + [QPointF(float(x), float(y)) for x, y in zip(xs, ys)]
                            + [QPointF(rect.right(), rect.bottom())])
        fill = QColor("#46dce6") if bright else QColor("#4a5563")
        fill.setAlpha(120 if bright else 70)
        painter.setPen(QPen(QColor("#9af3fa") if bright else QColor("#5f6b7a"), 1.2))
        painter.setBrush(fill)
        painter.drawPolygon(outline)


class SensitivitySelector(RangeSelector):
    """dB SPL axis whose selected box shows the heatmap palette (Min to Max)."""

    def __init__(self, minimum: float = 20, maximum: float = 70, low: float = 62,
                 high: float = 70, min_span: float = 3, palette: str = DEFAULT_PALETTE,
                 parent: QWidget | None = None) -> None:
        self._palette = palette
        super().__init__(minimum, maximum, low, high, min_span, 1.0, "", 10.0, 90, parent)

    def set_palette(self, palette: str) -> None:
        self._palette = palette
        self.update()

    def paint_content(self, painter: QPainter, rect: QRectF, bright: bool) -> None:
        low_x, high_x = self.value_to_x(self._low), self.value_to_x(self._high)
        gradient = QLinearGradient(low_x, 0.0, high_x, 0.0)
        for position in np.linspace(0.0, 1.0, 12):
            r, g, b = palette_rgb(np.asarray(position), self._palette)
            gradient.setColorAt(float(position), QColor(int(r), int(g), int(b)))
        if bright:
            painter.fillRect(QRectF(low_x, rect.top(), high_x - low_x, rect.height()), gradient)
        else:
            painter.fillRect(rect, QColor("#2a313b"))


class CameraLabel(QLabel):
    """Fixed-size native-resolution viewport translating mouse drag into yaw/pitch."""

    def __init__(self, move_callback: Callable[[float, float], None]) -> None:
        super().__init__()
        self.move_callback = move_callback
        self.setFixedSize(640, 480)
        self.setScaledContents(False)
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
        # Pan keeps horizontal drag sign; tilt is inverted for natural scene-drag feel
        self.move_callback((x - previous_x) * -0.003, (y - previous_y) * 0.003)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        del _event
        self._drag_start = None
