import pytest

from config.settings import CursorSettings, FilterSettings
from camera.camera_manager import normalized_to_pixel
from hand_tracking.calibration import CursorMapper
from hand_tracking.filters import OneEuroFilter, RollingMedianFilter


def test_one_euro_filter_tracks_without_overshooting():
    filter_ = OneEuroFilter(FilterSettings(min_cutoff=1.0, beta=0.02))
    assert filter_.apply(0.0, 0.0) == 0.0
    values = [filter_.apply(1.0, timestamp / 30.0) for timestamp in range(1, 12)]
    assert all(0.0 < value <= 1.0 for value in values)
    assert values == sorted(values)


def test_roi_mapping_and_four_corner_calibration():
    mapper = CursorMapper(CursorSettings(roi_left=0.2, roi_top=0.2, roi_right=0.8, roi_bottom=0.8, dead_zone=0.0))
    assert mapper.map((0.2, 0.2)) == (0.0, 0.0)
    assert mapper.map((0.8, 0.8)) == (1.0, 1.0)
    clamped, overflow = mapper.map_with_overflow((0.1, 0.9))
    assert clamped == (0.0, 1.0)
    assert overflow == pytest.approx((-1 / 6, 7 / 6))

    mapper.capture("top_left", (0.1, 0.2))
    mapper.capture("top_right", (0.9, 0.1))
    mapper.capture("bottom_right", (0.8, 0.9))
    status = mapper.capture("bottom_left", (0.2, 0.8))
    assert status["complete"]
    top_left = mapper.map((0.1, 0.2))
    top_right = mapper.map((0.9, 0.1))
    bottom_right = mapper.map((0.8, 0.9))
    bottom_left = mapper.map((0.2, 0.8))
    assert all(abs(actual - expected) < 1e-5 for actual, expected in zip(top_left, (0.0, 0.0)))
    assert all(abs(actual - expected) < 1e-5 for actual, expected in zip(top_right, (1.0, 0.0)))
    assert all(abs(actual - expected) < 1e-5 for actual, expected in zip(bottom_right, (1.0, 1.0)))
    assert all(abs(actual - expected) < 1e-5 for actual, expected in zip(bottom_left, (0.0, 1.0)))


def test_camera_cursor_uses_exact_landmark_pixel():
    index_tip = (0.3759, 0.6241, -0.02)
    landmark_pixel = normalized_to_pixel(index_tip, 640, 480)
    cursor_pixel = normalized_to_pixel(index_tip, 640, 480)
    assert cursor_pixel == landmark_pixel == (240, 299)


def test_rolling_median_rejects_single_frame_pinch_spikes():
    filter_ = RollingMedianFilter(3)
    open_samples = [filter_.apply(value) for value in (0.60, 0.20, 0.61)]
    filter_.reset()
    pinched_samples = [filter_.apply(value) for value in (0.20, 0.60, 0.21)]

    assert open_samples == [0.60, 0.40, 0.60]
    assert pinched_samples == [0.20, 0.40, 0.21]
