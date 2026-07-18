from __future__ import annotations

import math
import statistics
from collections import deque

from config.settings import FilterSettings


class LowPassFilter:
    def __init__(self) -> None:
        self.initialized = False
        self.value = 0.0

    def apply(self, value: float, alpha: float) -> float:
        if not self.initialized:
            self.value = value
            self.initialized = True
        else:
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.initialized = False


class OneEuroFilter:
    """Adaptive low-pass filter that stays stable at rest and responsive in motion."""

    def __init__(self, settings: FilterSettings) -> None:
        self.settings = settings
        self.signal = LowPassFilter()
        self.derivative = LowPassFilter()
        self.last_raw: float | None = None
        self.last_timestamp: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-5))
        return 1.0 / (1.0 + tau / max(dt, 1e-5))

    def apply(self, value: float, timestamp_s: float) -> float:
        if self.last_timestamp is None or self.last_raw is None:
            self.last_timestamp = timestamp_s
            self.last_raw = value
            return self.signal.apply(value, 1.0)

        dt = min(max(timestamp_s - self.last_timestamp, 1.0 / 240.0), 0.25)
        raw_derivative = (value - self.last_raw) / dt
        derivative = self.derivative.apply(
            raw_derivative,
            self._alpha(self.settings.derivative_cutoff, dt),
        )
        cutoff = self.settings.min_cutoff + self.settings.beta * abs(derivative)
        filtered = self.signal.apply(value, self._alpha(cutoff, dt))
        self.last_timestamp = timestamp_s
        self.last_raw = value
        return filtered

    def reset(self) -> None:
        self.signal.reset()
        self.derivative.reset()
        self.last_raw = None
        self.last_timestamp = None


class PointOneEuroFilter:
    def __init__(self, settings: FilterSettings) -> None:
        self.x = OneEuroFilter(settings)
        self.y = OneEuroFilter(settings)

    def apply(self, point: tuple[float, float], timestamp_s: float) -> tuple[float, float]:
        return self.x.apply(point[0], timestamp_s), self.y.apply(point[1], timestamp_s)

    def reset(self) -> None:
        self.x.reset()
        self.y.reset()


class RollingMedianFilter:
    """Rejects isolated landmark spikes with a small, fixed sample window."""

    def __init__(self, window_size: int = 3) -> None:
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("Median window size must be a positive odd number")
        self.samples: deque[float] = deque(maxlen=window_size)

    def apply(self, value: float) -> float:
        self.samples.append(float(value))
        return float(statistics.median(self.samples))

    def reset(self) -> None:
        self.samples.clear()
