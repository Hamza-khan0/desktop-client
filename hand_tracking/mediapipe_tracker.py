from __future__ import annotations

import math
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np

from config.settings import AppSettings
from hand_tracking.calibration import CursorMapper
from hand_tracking.filters import PointOneEuroFilter, RollingMedianFilter


WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass(frozen=True)
class HandObservation:
    handedness: str
    handedness_score: float
    landmarks: tuple[tuple[float, float, float], ...]
    world_landmarks: tuple[tuple[float, float, float], ...]
    raw_anchor: tuple[float, float]
    filtered_anchor: tuple[float, float]
    cursor: tuple[float, float]
    unclamped_cursor: tuple[float, float]
    palm_size: float
    raw_pinch_distance: float
    pinch_distance: float
    finger_states: dict[str, bool]
    extended_finger_count: int
    open_palm: bool
    closed_fist: bool
    palm_orientation: str
    palm_facing_score: float

    def telemetry(self) -> dict[str, object]:
        return {
            "handedness": self.handedness,
            "handedness_score": round(self.handedness_score, 3),
            "raw_anchor": [round(v, 4) for v in self.raw_anchor],
            "filtered_anchor": [round(v, 4) for v in self.filtered_anchor],
            "cursor": [round(v, 4) for v in self.cursor],
            "unclamped_cursor": [round(v, 4) for v in self.unclamped_cursor],
            "palm_size": round(self.palm_size, 4),
            "raw_pinch_distance": round(self.raw_pinch_distance, 4),
            "pinch_distance": round(self.pinch_distance, 4),
            "finger_states": self.finger_states,
            "extended_finger_count": self.extended_finger_count,
            "open_palm": self.open_palm,
            "closed_fist": self.closed_fist,
            "palm_orientation": self.palm_orientation,
            "palm_facing_score": round(self.palm_facing_score, 3),
        }


def ensure_model(model_path: str, model_url: str) -> Path:
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    urllib.request.urlretrieve(model_url, temporary)
    temporary.replace(path)
    return path


class MediaPipeHandTracker:
    def __init__(self, settings: AppSettings, mapper: CursorMapper) -> None:
        self.settings = settings
        self.mapper = mapper
        self._filters: dict[str, PointOneEuroFilter] = {}
        self._pinch_filters: dict[str, RollingMedianFilter] = {}
        self._lock = threading.Lock()
        model_path = ensure_model(settings.mediapipe.model_path, settings.mediapipe.model_url)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=settings.mediapipe.num_hands,
            min_hand_detection_confidence=settings.mediapipe.min_hand_detection_confidence,
            min_hand_presence_confidence=settings.mediapipe.min_hand_presence_confidence,
            min_tracking_confidence=settings.mediapipe.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()

    def process(self, rgb_frame: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        with self._lock:
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        observations: list[HandObservation] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[index][0]
            world = result.hand_world_landmarks[index]
            observations.append(
                self._build_observation(
                    handedness.category_name or "Unknown",
                    float(handedness.score or 0.0),
                    tuple((float(p.x), float(p.y), float(p.z)) for p in landmarks),
                    tuple((float(p.x), float(p.y), float(p.z)) for p in world),
                    timestamp_ms / 1000.0,
                    index,
                )
            )
        return observations

    def _build_observation(
        self,
        handedness: str,
        score: float,
        landmarks: tuple[tuple[float, float, float], ...],
        world: tuple[tuple[float, float, float], ...],
        timestamp_s: float,
        index: int,
    ) -> HandObservation:
        palm_anchor = tuple(
            sum(landmarks[i][axis] for i in (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)) / 5.0
            for axis in (0, 1)
        )
        raw_anchor = landmarks[INDEX_TIP][:2] if self.settings.cursor.anchor == "index" else palm_anchor
        filter_key = f"{handedness}:{index}"
        point_filter = self._filters.setdefault(filter_key, PointOneEuroFilter(self.settings.filter))
        filtered_anchor = point_filter.apply(raw_anchor, timestamp_s)
        cursor, unclamped_cursor = self.mapper.map_with_overflow(filtered_anchor)

        palm_size = max(_distance(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-5)
        raw_pinch_distance = _distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / palm_size
        pinch_filter = self._pinch_filters.setdefault(
            filter_key,
            RollingMedianFilter(self.settings.gesture.pinch_smoothing_window),
        )
        pinch_distance = pinch_filter.apply(raw_pinch_distance)
        finger_states = {
            "thumb": _finger_extended(landmarks, THUMB_MCP, THUMB_IP, THUMB_TIP, WRIST, self.settings.gesture.finger_straight_angle_deg),
            "index": _finger_extended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_TIP, WRIST, self.settings.gesture.finger_straight_angle_deg),
            "middle": _finger_extended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, WRIST, self.settings.gesture.finger_straight_angle_deg),
            "ring": _finger_extended(landmarks, RING_MCP, RING_PIP, RING_TIP, WRIST, self.settings.gesture.finger_straight_angle_deg),
            "pinky": _finger_extended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_TIP, WRIST, self.settings.gesture.finger_straight_angle_deg),
        }
        extended_count = sum(finger_states.values())
        facing_score, orientation = _palm_orientation(world, handedness)
        return HandObservation(
            handedness=handedness,
            handedness_score=score,
            landmarks=landmarks,
            world_landmarks=world,
            raw_anchor=raw_anchor,
            filtered_anchor=filtered_anchor,
            cursor=cursor,
            unclamped_cursor=unclamped_cursor,
            palm_size=palm_size,
            raw_pinch_distance=raw_pinch_distance,
            pinch_distance=pinch_distance,
            finger_states=finger_states,
            extended_finger_count=extended_count,
            open_palm=(extended_count >= self.settings.gesture.open_palm_min_fingers and pinch_distance >= self.settings.gesture.pinch_release_threshold),
            closed_fist=extended_count <= 1,
            palm_orientation=orientation,
            palm_facing_score=facing_score,
        )


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b), 3))))


def _angle(a: tuple[float, ...], b: tuple[float, ...], c: tuple[float, ...]) -> float:
    ba = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    bc = np.asarray(c, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator < 1e-7:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _finger_extended(
    landmarks: tuple[tuple[float, float, float], ...],
    mcp: int,
    pip: int,
    tip: int,
    wrist: int,
    straight_angle: float,
) -> bool:
    angle = _angle(landmarks[mcp], landmarks[pip], landmarks[tip])
    radial_extension = _distance(landmarks[wrist], landmarks[tip]) > _distance(landmarks[wrist], landmarks[pip]) * 1.08
    return angle >= straight_angle and radial_extension


def _palm_orientation(world: tuple[tuple[float, float, float], ...], handedness: str) -> tuple[float, str]:
    wrist = np.asarray(world[WRIST], dtype=np.float32)
    index = np.asarray(world[INDEX_MCP], dtype=np.float32) - wrist
    pinky = np.asarray(world[PINKY_MCP], dtype=np.float32) - wrist
    normal = np.cross(index, pinky)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-7:
        return 0.0, "unknown"
    normal /= norm
    facing = float(normal[2]) * (-1.0 if handedness.lower() == "left" else 1.0)
    if abs(facing) < 0.35:
        orientation = "edge"
    else:
        orientation = "camera" if facing > 0 else "away"
    return facing, orientation
