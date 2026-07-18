from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class CameraSettings:
    device_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    mirror: bool = True


@dataclass
class MediaPipeSettings:
    model_path: str = str(ROOT_DIR / "models" / "hand_landmarker.task")
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )
    num_hands: int = 1
    min_hand_detection_confidence: float = 0.60
    min_hand_presence_confidence: float = 0.60
    min_tracking_confidence: float = 0.60


@dataclass
class FilterSettings:
    min_cutoff: float = 1.20
    beta: float = 0.030
    derivative_cutoff: float = 1.00


@dataclass
class CursorSettings:
    anchor: str = "index"
    roi_left: float = 0.1
    roi_top: float = 0.09
    roi_right: float = 0.88
    roi_bottom: float = 0.90
    dead_zone: float = 0.004


@dataclass
class FaceSettings:
    detector_model_path: str = str(ROOT_DIR / "models" / "face_detection_yunet_2023mar.onnx")
    detector_model_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )
    recognizer_model_path: str = str(ROOT_DIR / "models" / "face_recognition_sface_2021dec.onnx")
    recognizer_model_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    )
    profile_database_path: str = str(ROOT_DIR / "data" / "profiles.sqlite3")
    detection_input_width: int = 320
    detection_interval_frames: int = 2
    detection_score_threshold: float = 0.80
    nms_threshold: float = 0.30
    top_k: int = 100
    cosine_match_threshold: float = 0.42
    identity_confirmation_frames: int = 2
    identity_loss_grace_ms: int = 1200
    identity_switch_margin: float = 0.04
    enrollment_samples: int = 5
    enrollment_sample_interval_ms: int = 100
    minimum_face_size: int = 64
    blur_threshold: float = 35.0


@dataclass
class GestureSettings:
    pinch_start_threshold: float = 0.34
    pinch_release_threshold: float = 0.50
    pinch_smoothing_window: int = 3
    grab_confirmation_ms: int = 100
    release_confirmation_ms: int = 140
    cooldown_ms: int = 250
    lost_hand_grace_ms: int = 500
    open_palm_min_fingers: int = 4
    finger_straight_angle_deg: float = 155.0


@dataclass
class RenderSettings:
    jpeg_quality: int = 82
    draw_landmarks: bool = True
    draw_cursor: bool = True
    draw_metrics: bool = True


@dataclass
class AppSettings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    mediapipe: MediaPipeSettings = field(default_factory=MediaPipeSettings)
    filter: FilterSettings = field(default_factory=FilterSettings)
    cursor: CursorSettings = field(default_factory=CursorSettings)
    face: FaceSettings = field(default_factory=FaceSettings)
    gesture: GestureSettings = field(default_factory=GestureSettings)
    render: RenderSettings = field(default_factory=RenderSettings)

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mediapipe"].pop("model_url", None)
        data["face"].pop("detector_model_url", None)
        data["face"].pop("recognizer_model_url", None)
        return data

    def update(self, patch: dict[str, Any]) -> set[str]:
        changed_sections: set[str] = set()
        for section_name, values in patch.items():
            if not hasattr(self, section_name) or not isinstance(values, dict):
                raise ValueError(f"Unknown settings section: {section_name}")
            section = getattr(self, section_name)
            for key, value in values.items():
                if not hasattr(section, key):
                    raise ValueError(f"Unknown setting: {section_name}.{key}")
                setattr(section, key, value)
                changed_sections.add(section_name)
        self.validate()
        return changed_sections

    def validate(self) -> None:
        if self.camera.device_index < 0:
            raise ValueError("camera.device_index must be 0 or greater")
        if not 160 <= self.camera.width <= 3840 or not 120 <= self.camera.height <= 2160:
            raise ValueError("Camera dimensions are outside the supported range")
        if not 1 <= self.camera.target_fps <= 120:
            raise ValueError("camera.target_fps must be between 1 and 120")
        if not 1 <= self.mediapipe.num_hands <= 4:
            raise ValueError("mediapipe.num_hands must be between 1 and 4")
        for name in (
            "min_hand_detection_confidence",
            "min_hand_presence_confidence",
            "min_tracking_confidence",
        ):
            if not 0.0 <= float(getattr(self.mediapipe, name)) <= 1.0:
                raise ValueError(f"mediapipe.{name} must be between 0 and 1")
        if self.gesture.pinch_start_threshold >= self.gesture.pinch_release_threshold:
            raise ValueError("Pinch start must be lower than pinch release")
        if self.gesture.pinch_smoothing_window not in {1, 3, 5, 7}:
            raise ValueError("gesture.pinch_smoothing_window must be 1, 3, 5, or 7")
        if self.cursor.roi_left >= self.cursor.roi_right or self.cursor.roi_top >= self.cursor.roi_bottom:
            raise ValueError("Cursor ROI edges must describe a positive area")
        if self.cursor.anchor not in {"palm", "index"}:
            raise ValueError("cursor.anchor must be 'palm' or 'index'")
        if not 160 <= self.face.detection_input_width <= 1280:
            raise ValueError("face.detection_input_width must be between 160 and 1280")
        if not 1 <= self.face.detection_interval_frames <= 30:
            raise ValueError("face.detection_interval_frames must be between 1 and 30")
        for name in ("detection_score_threshold", "nms_threshold", "cosine_match_threshold"):
            if not 0.0 <= float(getattr(self.face, name)) <= 1.0:
                raise ValueError(f"face.{name} must be between 0 and 1")
        if not 1 <= self.face.identity_confirmation_frames <= 10:
            raise ValueError("face.identity_confirmation_frames must be between 1 and 10")
        if not 1 <= self.face.enrollment_samples <= 20:
            raise ValueError("face.enrollment_samples must be between 1 and 20")
        if not 30 <= self.render.jpeg_quality <= 100:
            raise ValueError("render.jpeg_quality must be between 30 and 100")
