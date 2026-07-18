from types import SimpleNamespace

from config.settings import GestureSettings
from hand_tracking.gesture_engine import GestureEngine


def hand(pinch_distance: float, open_palm: bool = False):
    return SimpleNamespace(pinch_distance=pinch_distance, open_palm=open_palm)


def test_pinch_requires_confirmation_and_release_uses_hysteresis():
    settings = GestureSettings(grab_confirmation_ms=180, release_confirmation_ms=160, cooldown_ms=300)
    engine = GestureEngine(settings)

    assert engine.update(0, hand(0.60, True)).state == "open_palm"
    started = engine.update(100, hand(0.25))
    assert started.state == "pinch_candidate"
    assert started.event == "pinch_started"
    assert not engine.update(250, hand(0.28)).held

    grabbed = engine.update(281, hand(0.29))
    assert grabbed.event == "grab_confirmed"
    assert grabbed.held
    assert engine.update(350, hand(0.38)).state == "holding"

    releasing = engine.update(400, hand(0.55, True))
    assert releasing.event == "release_started"
    dropped = engine.update(561, hand(0.60, True))
    assert dropped.event == "drop_confirmed"
    assert not dropped.held
    assert dropped.state == "cooldown"


def test_short_pinch_is_rejected_and_lost_hand_does_not_drop_hold():
    engine = GestureEngine(GestureSettings(grab_confirmation_ms=100, lost_hand_grace_ms=500))
    engine.update(0, hand(0.2))
    assert engine.update(50, hand(0.6)).state == "tracking"

    engine.update(100, hand(0.2))
    assert engine.update(201, hand(0.2)).held
    lost = engine.update(800, None)
    assert lost.held
    assert lost.state == "holding_lost"


def test_pinch_candidate_survives_jitter_inside_hysteresis_band():
    engine = GestureEngine(GestureSettings(grab_confirmation_ms=100))

    assert engine.update(0, hand(0.30)).state == "pinch_candidate"
    jittered = engine.update(50, hand(0.42))
    assert jittered.state == "pinch_candidate"
    assert not jittered.held
    grabbed = engine.update(101, hand(0.39))
    assert grabbed.event == "grab_confirmed"
    assert grabbed.held


def test_pinch_candidate_resets_only_after_release_threshold():
    engine = GestureEngine(GestureSettings(grab_confirmation_ms=100))
    engine.update(0, hand(0.30))

    reset = engine.update(50, hand(0.52))

    assert reset.state == "tracking"
    assert not reset.held
