from __future__ import annotations

import ctypes
import math
import os
import platform
from dataclasses import dataclass
from typing import Protocol
from ctypes import wintypes

from desktop_overlay.state import OverlayState


Point = tuple[int, int]
Bounds = tuple[int, int, int, int]


class PointerBackend(Protocol):
    def screen_point(self, cursor: tuple[float, float]) -> Point: ...

    def position(self) -> Point: ...

    def move_to(self, point: Point) -> None: ...

    def left_down(self) -> None: ...

    def left_up(self) -> None: ...

    def window_at(self, point: Point) -> int | None: ...

    def cancel_drag(self) -> None: ...


@dataclass(frozen=True)
class InteractionSnapshot:
    mode: str
    enabled: bool
    dragging: bool
    cursor_override: tuple[float, float] | None = None
    edge_cursor: tuple[float, float] | None = None
    source_hwnd: int | None = None


class DragController:
    """Converts confirmed gesture hold transitions into a guarded mouse drag."""

    def __init__(
        self,
        backend: PointerBackend,
        *,
        lost_hand_release_ms: int = 900,
        drag_threshold_px: int = 6,
        restore_pointer: bool = True,
    ) -> None:
        self.backend = backend
        self.lost_hand_release_ms = lost_hand_release_ms
        self.drag_threshold_px = drag_threshold_px
        self.restore_pointer = restore_pointer
        self.enabled = True
        self._armed = False
        self._active = False
        self._blocked_until_release = False
        self._original_pointer: Point | None = None
        self._press_point: Point | None = None
        self._pinch_anchor: tuple[float, float] | None = None
        self._pinch_anchor_unclamped: tuple[float, float] | None = None
        self._grab_cursor: tuple[float, float] | None = None
        self._grab_unclamped: tuple[float, float] | None = None
        self._source_hwnd: int | None = None
        self._last_visible_ms: int | None = None
        self._mode = "idle"
        self._external_capture = False

    def update(self, state: OverlayState, timestamp_ms: int) -> InteractionSnapshot:
        if not self.enabled:
            return self._snapshot("disabled")
        if self._external_capture:
            return self._update_external(state)

        effective_cursor = self._effective_cursor(state.cursor) if self._active else state.cursor
        point = self.backend.screen_point(effective_cursor) if effective_cursor is not None else None

        if self._active and not state.held:
            if state.hand_visible and point is not None:
                self.backend.move_to(point)
            self._release_drag(restore=True)
            self._blocked_until_release = False
            self._armed = True
            return self._snapshot("dropped")

        if not state.held:
            self._blocked_until_release = False
            self._armed = True
            if state.hand_visible:
                if state.gesture_state == "pinch_candidate" and state.cursor is not None:
                    if self._pinch_anchor is None:
                        self._pinch_anchor = state.cursor
                        self._pinch_anchor_unclamped = state.unclamped_cursor or state.cursor
                    return self._snapshot("pinching", self._pinch_anchor)
                self._pinch_anchor = None
                self._pinch_anchor_unclamped = None
                return self._snapshot("hover")
            self._pinch_anchor = None
            self._pinch_anchor_unclamped = None
            return self._snapshot("idle")

        if self._blocked_until_release or (not self._armed and not self._active):
            return self._snapshot("suspended")

        if not state.hand_visible or point is None:
            if self._active and self._last_visible_ms is not None:
                if timestamp_ms - self._last_visible_ms >= self.lost_hand_release_ms:
                    self._release_drag(restore=True)
                    self._blocked_until_release = True
                    return self._snapshot("suspended")
                return self._snapshot(self._mode)
            return self._snapshot("suspended")

        self._last_visible_ms = timestamp_ms
        if not self._active:
            press_cursor = self._pinch_anchor or state.cursor
            if press_cursor is None:
                return self._snapshot("suspended")
            point = self.backend.screen_point(press_cursor)
            self._original_pointer = self.backend.position()
            self._press_point = point
            self._grab_cursor = state.cursor
            self._grab_unclamped = state.unclamped_cursor or state.cursor
            self._pinch_anchor = press_cursor
            self._source_hwnd = self.backend.window_at(point)
            self.backend.move_to(point)
            self.backend.left_down()
            self._active = True
            self._armed = False
            return self._snapshot("pressed", press_cursor, self._effective_edge_cursor(state))

        if point is None:
            return self._snapshot("suspended")
        self.backend.move_to(point)
        if self._press_point and math.dist(point, self._press_point) >= self.drag_threshold_px:
            return self._snapshot("dragging", effective_cursor, self._effective_edge_cursor(state))
        return self._snapshot("pressed", effective_cursor, self._effective_edge_cursor(state))

    def set_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.enabled and not enabled:
            self._release_drag(restore=True)
            self._armed = False
            self._blocked_until_release = True
        self.enabled = enabled

    def set_external_capture(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._external_capture:
            return
        if enabled and self._active:
            self.backend.cancel_drag()
            self._release_drag(restore=True)
        self._external_capture = enabled
        self._pinch_anchor = None
        self._pinch_anchor_unclamped = None
        self._grab_cursor = None
        self._grab_unclamped = None
        self._armed = False
        self._blocked_until_release = enabled

    def stop(self) -> None:
        self._release_drag(restore=True)
        self.enabled = False
        self._armed = False
        self._external_capture = False

    def handoff_to_transfer(self) -> None:
        if self._active:
            self.backend.cancel_drag()
        self._release_drag(restore=True)
        self._blocked_until_release = True
        self._armed = False

    def _update_external(self, state: OverlayState) -> InteractionSnapshot:
        if not state.hand_visible or state.cursor is None:
            return self._snapshot("remote_waiting")

        if state.held:
            if self._grab_cursor is None:
                self._grab_cursor = state.cursor
                self._grab_unclamped = state.unclamped_cursor or state.cursor
                self._pinch_anchor = self._pinch_anchor or state.cursor
                self._pinch_anchor_unclamped = (
                    self._pinch_anchor_unclamped or state.unclamped_cursor or state.cursor
                )
            return self._snapshot(
                "remote_carrying",
                self._effective_cursor(state.cursor),
                self._effective_edge_cursor(state),
            )

        if state.gesture_event == "drop_confirmed":
            cursor = self._effective_cursor(state.cursor)
            self._pinch_anchor = None
            self._pinch_anchor_unclamped = None
            self._grab_cursor = None
            self._grab_unclamped = None
            return self._snapshot("remote_dropped", cursor)

        if state.gesture_state == "pinch_candidate":
            if self._pinch_anchor is None:
                self._pinch_anchor = state.cursor
                self._pinch_anchor_unclamped = state.unclamped_cursor or state.cursor
            return self._snapshot("remote_pinching", self._pinch_anchor)

        self._pinch_anchor = None
        self._pinch_anchor_unclamped = None
        self._grab_cursor = None
        self._grab_unclamped = None
        return self._snapshot("remote_ready")

    def _release_drag(self, *, restore: bool) -> None:
        if self._active:
            self.backend.left_up()
        if restore and self.restore_pointer and self._original_pointer is not None:
            self.backend.move_to(self._original_pointer)
        self._active = False
        self._original_pointer = None
        self._press_point = None
        self._pinch_anchor = None
        self._pinch_anchor_unclamped = None
        self._grab_cursor = None
        self._grab_unclamped = None
        self._source_hwnd = None
        self._last_visible_ms = None

    def _effective_cursor(
        self,
        cursor: tuple[float, float] | None,
    ) -> tuple[float, float] | None:
        if cursor is None:
            return None
        if self._pinch_anchor is None or self._grab_cursor is None:
            return cursor
        return (
            max(0.0, min(1.0, self._pinch_anchor[0] + cursor[0] - self._grab_cursor[0])),
            max(0.0, min(1.0, self._pinch_anchor[1] + cursor[1] - self._grab_cursor[1])),
        )

    def _snapshot(
        self,
        mode: str,
        cursor_override: tuple[float, float] | None = None,
        edge_cursor: tuple[float, float] | None = None,
    ) -> InteractionSnapshot:
        self._mode = mode
        return InteractionSnapshot(
            mode=mode,
            enabled=self.enabled,
            dragging=self._active,
            cursor_override=cursor_override,
            edge_cursor=edge_cursor,
            source_hwnd=self._source_hwnd,
        )

    def _effective_edge_cursor(self, state: OverlayState) -> tuple[float, float] | None:
        cursor = state.unclamped_cursor or state.cursor
        if cursor is None:
            return None
        if self._pinch_anchor_unclamped is None or self._grab_unclamped is None:
            return cursor
        return (
            self._pinch_anchor_unclamped[0] + cursor[0] - self._grab_unclamped[0],
            self._pinch_anchor_unclamped[1] + cursor[1] - self._grab_unclamped[1],
        )


def normalized_screen_point(cursor: tuple[float, float], bounds: Bounds) -> Point:
    left, top, width, height = bounds
    if width <= 0 or height <= 0:
        raise ValueError("Primary monitor bounds must be positive")
    x = left + round(max(0.0, min(1.0, cursor[0])) * (width - 1))
    y = top + round(max(0.0, min(1.0, cursor[1])) * (height - 1))
    return x, y


class Win32PointerBackend:
    def __init__(self) -> None:
        if platform.system() != "Windows":
            raise RuntimeError("Pinch drag input is only supported on Windows")
        self._user32 = ctypes.windll.user32
        self._bounds = _primary_monitor_bounds(self._user32)
        self._user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self._user32.SetCursorPos.restype = wintypes.BOOL
        self._user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self._user32.GetCursorPos.restype = wintypes.BOOL
        self._user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self._user32.WindowFromPoint.restype = wintypes.HWND
        self._user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self._user32.GetAncestor.restype = wintypes.HWND
        self._user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
        self._user32.GetWindow.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT

    def screen_point(self, cursor: tuple[float, float]) -> Point:
        return normalized_screen_point(cursor, self._bounds)

    def position(self) -> Point:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            raise ctypes.WinError()
        return int(point.x), int(point.y)

    def move_to(self, point: Point) -> None:
        if not self._user32.SetCursorPos(point[0], point[1]):
            raise ctypes.WinError()

    def left_down(self) -> None:
        self._send_button(_MOUSEEVENTF_LEFTDOWN)

    def left_up(self) -> None:
        self._send_button(_MOUSEEVENTF_LEFTUP)

    def window_at(self, point: Point) -> int | None:
        hwnd = self._user32.WindowFromPoint(wintypes.POINT(*point))
        if not hwnd:
            return None
        root = self._user32.GetAncestor(hwnd, 2)
        root = root or hwnd
        while root:
            process_id = wintypes.DWORD()
            self._user32.GetWindowThreadProcessId(root, ctypes.byref(process_id))
            if int(process_id.value) != os.getpid():
                return int(root)
            root = self._user32.GetWindow(root, 2)
        return None

    def cancel_drag(self) -> None:
        self._user32.keybd_event(0x1B, 0, 0, 0)
        self._user32.keybd_event(0x1B, 0, 0x0002, 0)

    def _send_button(self, flag: int) -> None:
        event = _INPUT(type=_INPUT_MOUSE)
        event.data.mi = _MOUSEINPUT(dwFlags=flag)
        if self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT)) != 1:
            raise ctypes.WinError()


_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MONITOR_DEFAULTTOPRIMARY = 0x00000001


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = (
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    )


class _INPUT_DATA(ctypes.Union):
    _fields_ = (("mi", _MOUSEINPUT),)


class _INPUT(ctypes.Structure):
    _fields_ = (("type", wintypes.DWORD), ("data", _INPUT_DATA))


class _MONITORINFO(ctypes.Structure):
    _fields_ = (
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    )


def _primary_monitor_bounds(user32: object) -> Bounds:
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    monitor = user32.MonitorFromPoint(wintypes.POINT(0, 0), _MONITOR_DEFAULTTOPRIMARY)
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise ctypes.WinError()
    rect = info.rcMonitor
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
