from desktop_overlay.state import OverlayState, cursor_pixel


def test_overlay_state_reads_cursor_gesture_identity_and_holding():
    state = OverlayState.from_telemetry(
        {
            "status": "running",
            "primary_hand": {"cursor": [0.25, 0.75]},
            "gesture": {"state": "holding", "progress": 1.0, "held": True, "hand_visible": True},
            "face": {
                "status": "running",
                "identity": {"display_name": "Hamza", "status": "recognized", "similarity": 0.93},
            },
            "holding": {"recognized_holding": "presentation.pptx", "pending_identity": False},
        }
    )

    assert state.cursor == (0.25, 0.75)
    assert state.hand_visible
    assert state.held
    assert state.identity_name == "Hamza"
    assert state.holding_label == "presentation.pptx"
    assert cursor_pixel(state.cursor, 1920, 1080) == (480, 809)


def test_overlay_state_clamps_coordinates_and_handles_missing_hand():
    clamped = OverlayState.from_telemetry(
        {
            "primary_hand": {"cursor": [-1.0, 2.0]},
            "gesture": {"hand_visible": True},
        }
    )
    missing = OverlayState.from_telemetry({"gesture": {"hand_visible": True}})

    assert clamped.cursor == (0.0, 1.0)
    assert cursor_pixel(clamped.cursor, 100, 50) == (0, 49)
    assert missing.cursor is None
    assert not missing.hand_visible
