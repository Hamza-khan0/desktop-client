from __future__ import annotations

import threading

import cv2
import numpy as np

from config.settings import CursorSettings


CALIBRATION_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")


class CursorMapper:
    def __init__(self, settings: CursorSettings) -> None:
        self.settings = settings
        self._points: dict[str, tuple[float, float]] = {}
        self._matrix: np.ndarray | None = None
        self._last_output: tuple[float, float] | None = None
        self._lock = threading.RLock()

    def capture(self, corner: str, point: tuple[float, float]) -> dict[str, object]:
        if corner not in CALIBRATION_CORNERS:
            raise ValueError(f"Unknown calibration corner: {corner}")
        with self._lock:
            self._points[corner] = point
            self._rebuild_matrix()
            return self.status()

    def reset(self) -> None:
        with self._lock:
            self._points.clear()
            self._matrix = None
            self._last_output = None

    def map(self, point: tuple[float, float]) -> tuple[float, float]:
        return self.map_with_overflow(point)[0]

    def map_with_overflow(
        self,
        point: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        with self._lock:
            if self._matrix is not None:
                source = np.array([[[point[0], point[1]]]], dtype=np.float32)
                mapped = cv2.perspectiveTransform(source, self._matrix)[0, 0]
                projected = float(mapped[0]), float(mapped[1])
            else:
                width = max(self.settings.roi_right - self.settings.roi_left, 1e-5)
                height = max(self.settings.roi_bottom - self.settings.roi_top, 1e-5)
                projected = (
                    (point[0] - self.settings.roi_left) / width,
                    (point[1] - self.settings.roi_top) / height,
                )

            output = tuple(max(0.0, min(1.0, value)) for value in projected)
            if self._last_output is not None:
                dx = output[0] - self._last_output[0]
                dy = output[1] - self._last_output[1]
                if dx * dx + dy * dy < self.settings.dead_zone**2:
                    return self._last_output, projected
            self._last_output = output
            return output, projected

    def status(self) -> dict[str, object]:
        with self._lock:
            return {
                "complete": self._matrix is not None,
                "captured": list(self._points.keys()),
                "points": {key: list(value) for key, value in self._points.items()},
            }

    def _rebuild_matrix(self) -> None:
        if not all(corner in self._points for corner in CALIBRATION_CORNERS):
            self._matrix = None
            return
        source = np.array([self._points[corner] for corner in CALIBRATION_CORNERS], dtype=np.float32)
        target = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
        self._matrix = cv2.getPerspectiveTransform(source, target)
