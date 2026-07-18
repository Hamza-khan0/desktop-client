from __future__ import annotations

from dataclasses import dataclass

from config.settings import GestureSettings
from hand_tracking.mediapipe_tracker import HandObservation


@dataclass(frozen=True)
class GestureSnapshot:
    state: str
    event: str | None
    held: bool
    progress: float
    hand_visible: bool
    pinch_active: bool

    def telemetry(self) -> dict[str, object]:
        return {
            "state": self.state,
            "event": self.event,
            "held": self.held,
            "progress": round(self.progress, 3),
            "hand_visible": self.hand_visible,
            "pinch_active": self.pinch_active,
        }


class GestureEngine:
    def __init__(self, settings: GestureSettings) -> None:
        self.settings = settings
        self.state = "no_hand"
        self.held = False
        self._candidate_started_ms: int | None = None
        self._cooldown_until_ms = 0
        self._last_seen_ms: int | None = None

    def update(self, timestamp_ms: int, hand: HandObservation | None) -> GestureSnapshot:
        event: str | None = None
        if hand is None:
            within_grace = self._last_seen_ms is not None and timestamp_ms - self._last_seen_ms <= self.settings.lost_hand_grace_ms
            if self.held:
                self.state = "holding_lost"
            elif not within_grace:
                self.state = "no_hand"
                self._candidate_started_ms = None
            return self._snapshot(event, within_grace, False, 0.0)

        self._last_seen_ms = timestamp_ms
        pinch_started = hand.pinch_distance <= self.settings.pinch_start_threshold
        pinch_active = pinch_started or (
            self.state == "pinch_candidate"
            and hand.pinch_distance < self.settings.pinch_release_threshold
        )
        released = hand.pinch_distance >= self.settings.pinch_release_threshold

        if not self.held and timestamp_ms < self._cooldown_until_ms:
            self.state = "cooldown"
            progress = 1.0 - (self._cooldown_until_ms - timestamp_ms) / max(self.settings.cooldown_ms, 1)
            return self._snapshot(event, True, pinch_active, progress)

        if self.held:
            if released:
                if self.state != "release_candidate":
                    self.state = "release_candidate"
                    self._candidate_started_ms = timestamp_ms
                    event = "release_started"
                candidate_started = (
                    self._candidate_started_ms
                    if self._candidate_started_ms is not None
                    else timestamp_ms
                )
                elapsed = timestamp_ms - candidate_started
                progress = min(elapsed / max(self.settings.release_confirmation_ms, 1), 1.0)
                if elapsed >= self.settings.release_confirmation_ms:
                    self.held = False
                    self.state = "cooldown"
                    self._candidate_started_ms = None
                    self._cooldown_until_ms = timestamp_ms + self.settings.cooldown_ms
                    event = "drop_confirmed"
                return self._snapshot(event, True, pinch_active, progress)
            self.state = "holding"
            self._candidate_started_ms = None
            return self._snapshot(event, True, pinch_active, 1.0)

        if pinch_active:
            if self.state != "pinch_candidate":
                self.state = "pinch_candidate"
                self._candidate_started_ms = timestamp_ms
                event = "pinch_started"
            candidate_started = (
                self._candidate_started_ms
                if self._candidate_started_ms is not None
                else timestamp_ms
            )
            elapsed = timestamp_ms - candidate_started
            progress = min(elapsed / max(self.settings.grab_confirmation_ms, 1), 1.0)
            if elapsed >= self.settings.grab_confirmation_ms:
                self.held = True
                self.state = "holding"
                self._candidate_started_ms = None
                event = "grab_confirmed"
            return self._snapshot(event, True, pinch_active, progress)

        self.state = "open_palm" if hand.open_palm else "tracking"
        self._candidate_started_ms = None
        return self._snapshot(event, True, False, 0.0)

    def reset(self) -> None:
        self.state = "no_hand"
        self.held = False
        self._candidate_started_ms = None
        self._cooldown_until_ms = 0
        self._last_seen_ms = None

    def _snapshot(self, event: str | None, visible: bool, pinch: bool, progress: float) -> GestureSnapshot:
        return GestureSnapshot(self.state, event, self.held, max(0.0, min(1.0, progress)), visible, pinch)
