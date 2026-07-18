from __future__ import annotations

import ctypes
import math
import platform
import time
from collections import deque
from collections.abc import Callable
from ctypes import wintypes

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from desktop_overlay.state import OverlayState, cursor_pixel
from desktop_overlay.interaction import DragController, InteractionSnapshot
from temporary_transfer.coordinator import TransferCoordinator, TransferSnapshot


TelemetryProvider = Callable[[], dict[str, object]]


class CursorOverlay(QWidget):
    FRAME_INTERVAL_MS = 33
    CURSOR_RADIUS = 15

    def __init__(
        self,
        telemetry_provider: TelemetryProvider,
        interaction: DragController | None = None,
        transfer: TransferCoordinator | None = None,
    ) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self._telemetry_provider = telemetry_provider
        self._interaction = interaction
        self._transfer = transfer
        self._interaction_state = InteractionSnapshot("idle", bool(interaction), False)
        self._transfer_state = TransferSnapshot()
        self._state = OverlayState.from_telemetry({})
        self._last_cursor: tuple[int, int] | None = None
        self._drag_trail: deque[tuple[QPoint, float]] = deque(maxlen=12)

        self.setObjectName("spatialCursorOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAutoFillBackground(False)

        screen = QGuiApplication.primaryScreen()
        if screen is None:
            raise RuntimeError("No primary display is available")
        self._screen = screen
        self._fit_primary_screen()
        self._screen.geometryChanged.connect(self._fit_primary_screen)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(self.FRAME_INTERVAL_MS)
        self._timer.timeout.connect(self._refresh_state)
        self._timer.start()

    def showEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_windows_styles)

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if self._state.error:
            self._draw_status(painter, self._state.error, QColor("#ef6262"))
            return

        display_cursor = self._interaction_state.cursor_override or self._state.cursor
        self._draw_edge_transfer(painter)
        self._draw_remote_transfer(painter, display_cursor)

        position = None
        opacity = 1.0
        if self._state.hand_visible and display_cursor is not None:
            position = cursor_pixel(display_cursor, self.width(), self.height())
            self._last_cursor = position
        elif (
            self._state.held or self._transfer_state.direction == "incoming"
        ) and self._last_cursor is not None:
            position = self._last_cursor
            opacity = 0.45

        if position is None:
            identity = self._state.identity_name or "Looking for hand"
            self._draw_status(painter, identity, QColor("#77d5ed"))
            return

        painter.setOpacity(opacity)
        center = QPoint(*position)
        color = self._cursor_color()
        self._draw_drag_trail(painter, color)
        self._draw_cursor(painter, center, color)
        if self._transfer_state.phase in {"idle", "edge_arming"}:
            self._draw_cursor_label(painter, center, color)

    def set_overlay_visible(self, visible: bool) -> None:
        if visible:
            self.show()
            self.raise_()
            self._apply_windows_styles()
        else:
            self.hide()

    def _refresh_state(self) -> None:
        try:
            telemetry = self._telemetry_provider()
            self._state = OverlayState.from_telemetry(telemetry)
            if self._interaction is not None:
                timestamp_ms = time.monotonic_ns() // 1_000_000
                if self._transfer is not None:
                    self._transfer.prepare(self._state, timestamp_ms)
                self._interaction_state = self._interaction.update(self._state, timestamp_ms)
                if self._transfer is not None:
                    self._transfer_state = self._transfer.update(
                        self._state,
                        self._interaction_state,
                        timestamp_ms,
                    )
            self._update_drag_trail()
        except Exception as exc:
            self._state = OverlayState.from_telemetry({"status": "error", "error": str(exc)})
        self.update()

    def _fit_primary_screen(self, *_: object) -> None:
        self.setGeometry(self._screen.geometry())

    def _cursor_color(self) -> QColor:
        if self._interaction_state.mode in {"dragging", "remote_carrying"}:
            return QColor("#51e3a4")
        if self._interaction_state.mode in {"pinching", "pressed", "remote_pinching"}:
            return QColor("#ffd166")
        if self._interaction_state.mode in {"suspended", "remote_waiting"}:
            return QColor("#ef7b72")
        return QColor("#55c7e8")

    def _draw_cursor(self, painter: QPainter, center: QPoint, color: QColor) -> None:
        outer = QRectF(
            center.x() - self.CURSOR_RADIUS,
            center.y() - self.CURSOR_RADIUS,
            self.CURSOR_RADIUS * 2,
            self.CURSOR_RADIUS * 2,
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 150), 6))
        painter.drawEllipse(outer)
        painter.setPen(QPen(color, 3))
        painter.drawEllipse(outer)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(center, 4, 4)

        if self._interaction_state.mode == "hover":
            pulse = 4.0 + 2.5 * (1.0 + math.sin(time.monotonic() * 5.0))
            hover_rect = outer.adjusted(-pulse, -pulse, pulse, pulse)
            hover_color = QColor(color)
            hover_color.setAlpha(95)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(hover_color, 2))
            painter.drawEllipse(hover_rect)

        if self._state.gesture_state in {"pinch_candidate", "release_candidate"}:
            progress_rect = outer.adjusted(-7, -7, 7, 7)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(progress_rect, 90 * 16, -round(self._state.gesture_progress * 360 * 16))

    def _draw_cursor_label(self, painter: QPainter, center: QPoint, color: QColor) -> None:
        identity = self._state.identity_name or (
            "Identifying" if self._state.identity_status == "confirming" else "Unknown person"
        )
        gesture = self._interaction_state.mode.replace("_", " ").upper()
        primary_text = f"{identity}  |  {gesture}"

        holding_text = self._state.holding_label
        if self._state.pending_identity:
            holding_text = "Waiting for identity"
        elif self._interaction_state.mode in {"pressed", "dragging"} and not holding_text:
            holding_text = "Dragging selected item"

        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        text_width = metrics.horizontalAdvance(primary_text)
        if holding_text:
            text_width = max(text_width, metrics.horizontalAdvance(holding_text))
        width = min(max(text_width + 24, 150), 360)
        height = 52 if holding_text else 34

        x = center.x() + 30
        y = center.y() - height // 2
        if x + width > self.width() - 10:
            x = center.x() - width - 30
        x = max(10, min(x, self.width() - width - 10))
        y = max(10, min(y, self.height() - height - 10))
        rect = QRect(x, y, width, height)
        primary_text = metrics.elidedText(primary_text, Qt.TextElideMode.ElideMiddle, width - 24)
        if holding_text:
            holding_text = metrics.elidedText(holding_text, Qt.TextElideMode.ElideMiddle, width - 24)

        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 190), 1))
        painter.setBrush(QColor(12, 17, 21, 218))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor("#f4f7f9"))
        painter.drawText(rect.adjusted(12, 5, -12, -5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, primary_text)
        if holding_text:
            painter.setPen(color)
            painter.drawText(rect.adjusted(12, 24, -12, -5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, holding_text)

    def _update_drag_trail(self) -> None:
        display_cursor = self._interaction_state.cursor_override or self._state.cursor
        if self._interaction_state.mode not in {"dragging", "remote_carrying"} or not display_cursor:
            self._drag_trail.clear()
            return
        point = QPoint(*cursor_pixel(display_cursor, self.width(), self.height()))
        now = time.monotonic()
        if not self._drag_trail or self._drag_trail[-1][0] != point:
            self._drag_trail.append((point, now))
        while self._drag_trail and now - self._drag_trail[0][1] > 0.35:
            self._drag_trail.popleft()

    def _draw_drag_trail(self, painter: QPainter, color: QColor) -> None:
        if len(self._drag_trail) < 2:
            return
        points = list(self._drag_trail)
        for index in range(1, len(points)):
            alpha = round(35 + 150 * index / len(points))
            segment_color = QColor(color)
            segment_color.setAlpha(alpha)
            painter.setPen(QPen(segment_color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(points[index - 1][0], points[index][0])

    def _draw_edge_transfer(self, painter: QPainter) -> None:
        transfer = self._transfer_state
        if transfer.phase == "idle" or transfer.edge is None:
            return
        anchor = self._edge_anchor(transfer.edge)
        color = QColor("#55c7e8")
        if transfer.phase in {"ready", "holding", "delivered"}:
            color = QColor("#51e3a4")
        elif transfer.phase in {"error", "cancelled"}:
            color = QColor("#ef6f68")

        now_ms = time.monotonic_ns() // 1_000_000
        age_s = max(0.0, (now_ms - transfer.updated_ms) / 1000.0)
        if transfer.phase == "edge_arming":
            radius = 22 + 34 * transfer.edge_progress
            ripple = QColor(color)
            ripple.setAlpha(round(70 + 150 * transfer.edge_progress))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ripple, 2 + 3 * transfer.edge_progress))
            painter.drawEllipse(anchor, round(radius), round(radius))
            self._draw_edge_bar(painter, transfer.edge, anchor, color, transfer.edge_progress)
            return

        wave_speed = 120.0 if transfer.phase in {"resolving", "uploading"} else 150.0
        for index in range(3):
            radius = 22 + ((age_s * wave_speed + index * 34) % 112)
            alpha = max(0, round(190 * (1.0 - radius / 145.0)))
            wave = QColor(color)
            wave.setAlpha(alpha)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(wave, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawEllipse(anchor, round(radius), round(radius))

        progress = transfer.upload_progress if transfer.phase == "uploading" else 1.0
        ring = QRectF(anchor.x() - 28, anchor.y() - 28, 56, 56)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, 90 * 16, -round(progress * 360 * 16))
        self._draw_transfer_label(painter, transfer, anchor, color)

    def _draw_remote_transfer(
        self,
        painter: QPainter,
        display_cursor: tuple[float, float] | None,
    ) -> None:
        transfer = self._transfer_state
        if transfer.direction != "incoming" or transfer.phase == "idle":
            return

        cursor = transfer.anchor_cursor or display_cursor
        if cursor is not None:
            x, y = cursor_pixel(cursor, self.width(), self.height())
            anchor = QPoint(x, y)
        else:
            anchor = QPoint(*(self._last_cursor or (self.width() // 2, self.height() // 2)))

        color = QColor("#55c7e8")
        if transfer.phase in {"incoming", "received"}:
            color = QColor("#51e3a4")
        elif transfer.phase in {"error", "cancelled"}:
            color = QColor("#ef6f68")
        elif transfer.phase in {"claiming", "downloading"}:
            color = QColor("#ffd166")

        now_ms = time.monotonic_ns() // 1_000_000
        age_s = max(0.0, (now_ms - transfer.updated_ms) / 1000.0)
        if transfer.phase == "checking":
            pulse = 21 + 4 * (1.0 + math.sin(time.monotonic() * 7.0))
            wave = QColor(color)
            wave.setAlpha(110)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(wave, 2))
            painter.drawEllipse(anchor, round(pulse), round(pulse))
            return

        if transfer.phase in {"incoming", "received", "error", "cancelled"}:
            wave_count = 3 if transfer.phase == "received" else 2
            for index in range(wave_count):
                radius = 25 + ((age_s * 105 + index * 36) % 118)
                alpha = max(0, round(175 * (1.0 - radius / 150.0)))
                wave = QColor(color)
                wave.setAlpha(alpha)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(wave, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawEllipse(anchor, round(radius), round(radius))

        ring = QRectF(anchor.x() - 29, anchor.y() - 29, 58, 58)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(8, 13, 17, 180), 7))
        painter.drawEllipse(ring)
        painter.setPen(QPen(color, 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if transfer.phase == "downloading":
            painter.drawArc(ring, 90 * 16, -round(transfer.upload_progress * 360 * 16))
        else:
            painter.drawEllipse(ring)

        self._draw_remote_label(painter, transfer, anchor, color)

    def _draw_remote_label(
        self,
        painter: QPainter,
        transfer: TransferSnapshot,
        anchor: QPoint,
        color: QColor,
    ) -> None:
        if transfer.phase == "incoming":
            status = "CARRYING FROM " + (transfer.source_device_name or "ANOTHER DEVICE").upper()
        elif transfer.phase == "claiming":
            status = "SECURING DESTINATION"
        elif transfer.phase == "downloading":
            status = f"RECEIVING  {round(transfer.upload_progress * 100)}%"
        elif transfer.phase == "received":
            status = "RECEIVED"
        elif transfer.phase == "cancelled":
            status = "RECEIVE CANCELLED"
        else:
            status = "RECEIVE FAILED"
        detail = transfer.file_name or transfer.message or "Carried file"
        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width = min(max(metrics.horizontalAdvance(detail) + 24, 210), 390)
        height = 52
        x = anchor.x() + 38
        y = anchor.y() - height // 2
        if x + width > self.width() - 10:
            x = anchor.x() - width - 38
        x = max(10, min(x, self.width() - width - 10))
        y = max(10, min(y, self.height() - height - 10))
        rect = QRect(x, y, width, height)
        status = metrics.elidedText(status, Qt.TextElideMode.ElideRight, width - 24)
        detail = metrics.elidedText(detail, Qt.TextElideMode.ElideMiddle, width - 24)
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 210), 1))
        painter.setBrush(QColor(10, 16, 20, 228))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(color)
        painter.drawText(rect.adjusted(12, 6, -12, -6), Qt.AlignmentFlag.AlignTop, status)
        painter.setPen(QColor("#f4f7f9"))
        painter.drawText(rect.adjusted(12, 26, -12, -5), Qt.AlignmentFlag.AlignTop, detail)

    def _edge_anchor(self, edge: str) -> QPoint:
        point = QPoint(*(self._last_cursor or (self.width() // 2, self.height() // 2)))
        if edge == "left":
            point.setX(0)
        elif edge == "right":
            point.setX(self.width() - 1)
        elif edge == "top":
            point.setY(0)
        else:
            point.setY(self.height() - 1)
        return point

    def _draw_edge_bar(
        self,
        painter: QPainter,
        edge: str,
        anchor: QPoint,
        color: QColor,
        progress: float,
    ) -> None:
        half = round(32 + 48 * progress)
        painter.setPen(QPen(color, 3 + 4 * progress, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if edge in {"left", "right"}:
            painter.drawLine(anchor.x(), anchor.y() - half, anchor.x(), anchor.y() + half)
        else:
            painter.drawLine(anchor.x() - half, anchor.y(), anchor.x() + half, anchor.y())

    def _draw_transfer_label(
        self,
        painter: QPainter,
        transfer: TransferSnapshot,
        anchor: QPoint,
        color: QColor,
    ) -> None:
        if transfer.phase == "uploading":
            status = f"UPLOADING  {round(transfer.upload_progress * 100)}%"
        elif transfer.phase == "resolving":
            status = "PREPARING UPLOAD"
        elif transfer.phase in {"ready", "holding"}:
            status = "READY TO CARRY"
        elif transfer.phase == "delivered":
            status = "DELIVERED"
        elif transfer.phase == "cancelled":
            status = "TRANSFER CANCELLED"
        else:
            status = "UPLOAD FAILED"
        detail = (
            transfer.message
            if transfer.phase == "delivered" and transfer.message
            else transfer.file_name or transfer.message or "Selected file"
        )
        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width = min(max(metrics.horizontalAdvance(detail) + 24, 190), 360)
        height = 52
        if transfer.edge == "left":
            x, y = 18, anchor.y() - height // 2
        elif transfer.edge == "right":
            x, y = self.width() - width - 18, anchor.y() - height // 2
        elif transfer.edge == "top":
            x, y = anchor.x() - width // 2, 18
        else:
            x, y = anchor.x() - width // 2, self.height() - height - 18
        x = max(10, min(x, self.width() - width - 10))
        y = max(10, min(y, self.height() - height - 10))
        rect = QRect(x, y, width, height)
        detail = metrics.elidedText(detail, Qt.TextElideMode.ElideMiddle, width - 24)
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 210), 1))
        painter.setBrush(QColor(10, 16, 20, 225))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(color)
        painter.drawText(rect.adjusted(12, 6, -12, -6), Qt.AlignmentFlag.AlignTop, status)
        painter.setPen(QColor("#f4f7f9"))
        painter.drawText(rect.adjusted(12, 26, -12, -5), Qt.AlignmentFlag.AlignTop, detail)

    def _draw_status(self, painter: QPainter, text: str, color: QColor) -> None:
        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width = min(max(metrics.horizontalAdvance(text) + 24, 140), 420)
        text = metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, width - 24)
        rect = QRect(16, 16, width, 32)
        painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 180), 1))
        painter.setBrush(QColor(12, 17, 21, 205))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor("#eef3f6"))
        painter.drawText(rect.adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter, text)

    def _apply_windows_styles(self) -> None:
        if platform.system() != "Windows" or not self.isVisible():
            return
        hwnd = int(self.winId())
        user32 = ctypes.windll.user32
        get_style = user32.GetWindowLongPtrW
        set_style = user32.SetWindowLongPtrW
        get_style.argtypes = [wintypes.HWND, ctypes.c_int]
        get_style.restype = ctypes.c_ssize_t
        set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_style.restype = ctypes.c_ssize_t

        gwl_exstyle = -20
        ws_ex_transparent = 0x00000020
        ws_ex_toolwindow = 0x00000080
        ws_ex_layered = 0x00080000
        ws_ex_noactivate = 0x08000000
        style = get_style(hwnd, gwl_exstyle)
        style |= ws_ex_transparent | ws_ex_toolwindow | ws_ex_layered | ws_ex_noactivate
        set_style(hwnd, gwl_exstyle, style)

        hwnd_topmost = wintypes.HWND(-1)
        swp_nosize = 0x0001
        swp_nomove = 0x0002
        swp_noactivate = 0x0010
        swp_framechanged = 0x0020
        user32.SetWindowPos(
            wintypes.HWND(hwnd),
            hwnd_topmost,
            0,
            0,
            0,
            0,
            swp_nosize | swp_nomove | swp_noactivate | swp_framechanged,
        )


class OverlayTray(QSystemTrayIcon):
    def __init__(
        self,
        overlay: CursorOverlay,
        interaction: DragController,
        quit_callback: Callable[[], None],
    ) -> None:
        super().__init__(_tray_icon(), overlay)
        self.setToolTip("Spatial Desktop")
        menu = QMenu()
        visibility = menu.addAction("Show cursor overlay")
        visibility.setCheckable(True)
        visibility.setChecked(True)
        drag_enabled = menu.addAction("Enable pinch drag")
        drag_enabled.setCheckable(True)
        drag_enabled.setChecked(True)
        drag_enabled.toggled.connect(interaction.set_enabled)

        def update_visibility(visible: bool) -> None:
            overlay.set_overlay_visible(visible)
            if not visible:
                drag_enabled.setChecked(False)

        visibility.toggled.connect(update_visibility)
        menu.addSeparator()
        quit_action = menu.addAction("Quit Spatial Desktop")
        quit_action.triggered.connect(quit_callback)
        self.setContextMenu(menu)
        self.activated.connect(
            lambda reason: visibility.toggle()
            if reason == QSystemTrayIcon.ActivationReason.Trigger
            else None
        )


def _tray_icon() -> QIcon:
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor("#55c7e8"))
    painter.setPen(QPen(QColor("#10171c"), 3))
    painter.drawEllipse(QRectF(5, 5, 22, 22))
    painter.setBrush(QColor("#10171c"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QPoint(16, 16), 4, 4)
    painter.end()
    return QIcon(pixmap)
