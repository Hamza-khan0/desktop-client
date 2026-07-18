import pytest

from desktop_overlay.interaction import DragController, normalized_screen_point
from desktop_overlay.state import OverlayState


class FakePointerBackend:
    def __init__(self) -> None:
        self.pointer = (900, 500)
        self.events: list[tuple[str, tuple[int, int] | None]] = []

    def screen_point(self, cursor: tuple[float, float]) -> tuple[int, int]:
        return normalized_screen_point(cursor, (0, 0, 1000, 800))

    def position(self) -> tuple[int, int]:
        return self.pointer

    def move_to(self, point: tuple[int, int]) -> None:
        self.pointer = point
        self.events.append(("move", point))

    def left_down(self) -> None:
        self.events.append(("down", None))

    def left_up(self) -> None:
        self.events.append(("up", None))

    def window_at(self, point: tuple[int, int]) -> int | None:
        return 1234

    def cancel_drag(self) -> None:
        self.events.append(("cancel", None))


def state(*, cursor=(0.2, 0.3), visible=True, held=False, gesture="tracking") -> OverlayState:
    return OverlayState.from_telemetry(
        {
            "primary_hand": {"cursor": list(cursor)} if cursor else None,
            "gesture": {
                "state": gesture,
                "held": held,
                "hand_visible": visible,
            },
        }
    )


def test_confirmed_pinch_selects_drags_drops_and_restores_pointer():
    backend = FakePointerBackend()
    controller = DragController(backend, drag_threshold_px=5)

    assert controller.update(state(), 0).mode == "hover"
    assert controller.update(state(held=True), 100).mode == "pressed"
    assert backend.events == [("move", (200, 240)), ("down", None)]

    assert controller.update(state(cursor=(0.4, 0.5), held=True), 133).mode == "dragging"
    assert backend.events[-1] == ("move", (400, 400))

    assert controller.update(state(cursor=(0.6, 0.7)), 166).mode == "dropped"
    assert backend.events[-3:] == [
        ("move", (599, 559)),
        ("up", None),
        ("move", (900, 500)),
    ]


def test_controller_requires_open_hand_before_first_grab():
    backend = FakePointerBackend()
    controller = DragController(backend)

    assert controller.update(state(held=True), 0).mode == "suspended"
    assert backend.events == []
    controller.update(state(), 33)
    assert controller.update(state(held=True), 66).mode == "pressed"
    assert backend.events[-1] == ("down", None)


def test_lost_hand_releases_and_blocks_until_gesture_release():
    backend = FakePointerBackend()
    controller = DragController(backend, lost_hand_release_ms=500)

    controller.update(state(), 0)
    controller.update(state(held=True), 100)
    assert controller.update(state(cursor=None, visible=False, held=True), 400).mode == "pressed"
    assert controller.update(state(cursor=None, visible=False, held=True), 700).mode == "suspended"
    assert backend.events[-2:] == [("up", None), ("move", (900, 500))]

    event_count = len(backend.events)
    assert controller.update(state(held=True), 800).mode == "suspended"
    assert len(backend.events) == event_count
    controller.update(state(), 900)
    assert controller.update(state(held=True), 1000).mode == "pressed"


def test_disabling_controller_releases_active_drag():
    backend = FakePointerBackend()
    controller = DragController(backend)
    controller.update(state(), 0)
    controller.update(state(held=True), 100)

    controller.set_enabled(False)

    assert backend.events[-2:] == [("up", None), ("move", (900, 500))]
    assert controller.update(state(held=True), 200).mode == "disabled"


def test_transfer_handoff_cancels_native_drag_before_release():
    backend = FakePointerBackend()
    controller = DragController(backend)
    controller.update(state(), 0)
    controller.update(state(held=True), 100)

    controller.handoff_to_transfer()

    assert backend.events[-3:] == [
        ("cancel", None),
        ("up", None),
        ("move", (900, 500)),
    ]
    assert controller.update(state(held=True), 200).mode == "suspended"


def test_normalized_screen_point_clamps_to_primary_monitor():
    bounds = (-1920, 0, 1920, 1080)
    assert normalized_screen_point((-1.0, 2.0), bounds) == (-1920, 1079)
    assert normalized_screen_point((1.0, 0.0), bounds) == (-1, 0)


def test_pinch_clutch_locks_hover_target_then_applies_relative_drag_motion():
    backend = FakePointerBackend()
    controller = DragController(backend, drag_threshold_px=5)
    controller.update(state(cursor=(0.20, 0.30)), 0)

    pinching = controller.update(
        state(cursor=(0.22, 0.31), gesture="pinch_candidate"),
        33,
    )
    pressed = controller.update(state(cursor=(0.28, 0.37), held=True), 133)
    dragging = controller.update(state(cursor=(0.30, 0.39), held=True), 166)

    assert pinching.cursor_override == (0.22, 0.31)
    assert pressed.cursor_override == (0.22, 0.31)
    assert backend.events[:2] == [("move", (220, 248)), ("down", None)]
    assert dragging.cursor_override == pytest.approx((0.24, 0.33))
    assert backend.events[-1] == ("move", (240, 264))


def test_remote_capture_tracks_the_virtual_object_without_mouse_input():
    backend = FakePointerBackend()
    controller = DragController(backend)
    controller.set_external_capture(True)

    pinching = controller.update(
        state(cursor=(0.30, 0.40), gesture="pinch_candidate"),
        0,
    )
    carrying = controller.update(state(cursor=(0.38, 0.48), held=True), 100)
    released_state = OverlayState.from_telemetry(
        {
            "primary_hand": {"cursor": [0.42, 0.52]},
            "gesture": {
                "state": "cooldown",
                "event": "drop_confirmed",
                "held": False,
                "hand_visible": True,
            },
        }
    )
    dropped = controller.update(released_state, 200)

    assert pinching.mode == "remote_pinching"
    assert carrying.mode == "remote_carrying"
    assert dropped.mode == "remote_dropped"
    assert backend.events == []
