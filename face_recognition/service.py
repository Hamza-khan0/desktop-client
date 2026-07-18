from __future__ import annotations

import queue
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import FaceSettings
from face_recognition.matcher import Identity, IdentityStabilizer, ProfileMatcher
from face_recognition.profile_store import Profile, ProfileStore


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[int, int, int, int]
    landmarks: tuple[tuple[int, int], ...]
    score: float
    is_primary: bool = False

    def telemetry(self) -> dict[str, object]:
        return {
            "bbox": list(self.bbox),
            "landmarks": [list(point) for point in self.landmarks],
            "score": round(self.score, 3),
            "is_primary": self.is_primary,
        }


@dataclass
class EnrollmentSession:
    id: str
    display_name: str
    target_samples: int
    embeddings: list[np.ndarray] = field(default_factory=list)
    qualities: list[float] = field(default_factory=list)
    last_sample_ms: int = 0
    status: str = "capturing"
    message: str = "Look at the camera"
    profile_id: str | None = None

    def telemetry(self) -> dict[str, object]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "target_samples": self.target_samples,
            "collected_samples": len(self.embeddings),
            "progress": round(len(self.embeddings) / max(self.target_samples, 1), 3),
            "status": self.status,
            "message": self.message,
            "profile_id": self.profile_id,
        }


class FaceRecognitionService:
    def __init__(self, settings: FaceSettings) -> None:
        self.settings = settings
        self.store = ProfileStore(settings.profile_database_path)
        self.matcher = ProfileMatcher(self.store, settings.cosine_match_threshold)
        self.stabilizer = IdentityStabilizer(
            settings.identity_confirmation_frames,
            settings.identity_loss_grace_ms,
            settings.identity_switch_margin,
        )
        self._queue: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._detector: Any = None
        self._recognizer: Any = None
        self._enrollment: EnrollmentSession | None = None
        self._snapshot = self._empty_snapshot("loading")
        self._smoothed_bbox: np.ndarray | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="face-recognition", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait((np.empty((0, 0, 3), dtype=np.uint8), 0))
        except queue.Full:
            pass
        if self._thread:
            self._thread.join(timeout=5.0)
        self.store.close()

    def submit(self, frame: np.ndarray, timestamp_ms: int, frame_number: int) -> None:
        if frame_number % max(self.settings.detection_interval_frames, 1) != 0:
            return
        item = (frame.copy(), timestamp_ms)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return _deep_copy(self._snapshot)

    def current_identity(self) -> Identity:
        return self.stabilizer.current

    def start_enrollment(self, display_name: str) -> dict[str, object]:
        name = " ".join(display_name.strip().split())
        if not name:
            raise ValueError("Display name is required")
        with self._lock:
            if self._enrollment and self._enrollment.status == "capturing":
                raise ValueError("Another enrollment is already in progress")
            self._enrollment = EnrollmentSession(str(uuid.uuid4()), name[:80], self.settings.enrollment_samples)
            self._snapshot["enrollment"] = self._enrollment.telemetry()
            return self._enrollment.telemetry()

    def cancel_enrollment(self) -> dict[str, object]:
        with self._lock:
            if self._enrollment:
                self._enrollment.status = "cancelled"
                self._enrollment.message = "Enrollment cancelled"
                self._snapshot["enrollment"] = self._enrollment.telemetry()
            return self._snapshot["enrollment"]

    def list_profiles(self) -> list[dict[str, object]]:
        return [profile.telemetry() for profile in self.store.list_profiles()]

    def delete_profile(self, profile_id: str) -> bool:
        deleted = self.store.delete_profile(profile_id)
        if deleted:
            self.matcher.refresh()
            self.stabilizer.clear_profile(profile_id)
        return deleted

    def import_shared_profile(
        self,
        profile_id: str,
        display_name: str,
        created_at: str,
        centroid: np.ndarray,
    ) -> str:
        local_id = self.store.import_shared_profile(
            profile_id,
            display_name,
            created_at,
            centroid,
        )
        self.matcher.refresh()
        return local_id

    def shared_profile_ids(self, profile_id: str) -> list[str]:
        return self.store.shared_profile_ids(profile_id)

    def _run(self) -> None:
        try:
            detector_path = _ensure_model(
                self.settings.detector_model_path,
                self.settings.detector_model_url,
                minimum_bytes=100_000,
            )
            recognizer_path = _ensure_model(
                self.settings.recognizer_model_path,
                self.settings.recognizer_model_url,
                minimum_bytes=10_000_000,
            )
            self._detector = cv2.FaceDetectorYN.create(
                str(detector_path),
                "",
                (self.settings.detection_input_width, self.settings.detection_input_width),
                self.settings.detection_score_threshold,
                self.settings.nms_threshold,
                self.settings.top_k,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
            with self._lock:
                self._snapshot["status"] = "ready"
                self._snapshot["profiles_loaded"] = len(self.matcher.profiles)
            while not self._stop.is_set():
                try:
                    frame, timestamp_ms = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if frame.size == 0:
                    continue
                self._process(frame, timestamp_ms)
        except Exception as exc:
            with self._lock:
                self._snapshot["status"] = "error"
                self._snapshot["error"] = str(exc)

    def _process(self, frame: np.ndarray, timestamp_ms: int) -> None:
        started = time.perf_counter()
        height, width = frame.shape[:2]
        scale = min(1.0, self.settings.detection_input_width / max(width, 1))
        detection_frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        self._detector.setInputSize((detection_frame.shape[1], detection_frame.shape[0]))
        _, raw_faces = self._detector.detect(detection_frame)
        rows: list[np.ndarray] = []
        if raw_faces is not None:
            for raw in raw_faces[:4]:
                row = raw.astype(np.float32).copy()
                row[:14] /= scale
                rows.append(row)
        primary_row = max(rows, key=lambda row: float(row[2] * row[3] * row[14]), default=None)
        detections = [self._to_detection(row, row is primary_row) for row in rows]

        identity_profile: Profile | None = None
        similarity = 0.0
        embedding: np.ndarray | None = None
        quality = 0.0
        if primary_row is not None:
            quality = self._face_quality(frame, primary_row)
            if self.matcher.profiles or self._is_enrolling():
                embedding = self._extract_embedding(frame, primary_row)
            if embedding is not None and self.matcher.profiles:
                identity_profile, similarity = self.matcher.match(embedding)
        identity = self.stabilizer.update(identity_profile, similarity, timestamp_ms)

        if embedding is not None and primary_row is not None:
            self._capture_enrollment(embedding, quality, primary_row, timestamp_ms)

        holding_object = self.store.get_holding(identity.profile_id) if identity.profile_id else None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            self._snapshot = {
                "status": "ready",
                "error": None,
                "faces_detected": len(detections),
                "detections": [detection.telemetry() for detection in detections],
                "identity": {**identity.telemetry(), "holding_object": holding_object},
                "enrollment": self._enrollment.telemetry() if self._enrollment else _empty_enrollment(),
                "inference_ms": round(elapsed_ms, 1),
                "profiles_loaded": len(self.matcher.profiles),
                "timestamp_ms": timestamp_ms,
            }

    def _to_detection(self, row: np.ndarray, is_primary: bool) -> FaceDetection:
        bbox = np.asarray(row[:4], dtype=np.float32)
        if is_primary:
            if self._smoothed_bbox is None:
                self._smoothed_bbox = bbox.copy()
            else:
                self._smoothed_bbox = 0.60 * bbox + 0.40 * self._smoothed_bbox
            bbox = self._smoothed_bbox
        points = tuple((int(row[index]), int(row[index + 1])) for index in range(4, 14, 2))
        return FaceDetection(tuple(int(value) for value in bbox), points, float(row[14]), is_primary)

    def _extract_embedding(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self._recognizer.alignCrop(frame, face_row)
        feature = self._recognizer.feature(aligned).copy().reshape(-1).astype(np.float32)
        return feature / max(float(np.linalg.norm(feature)), 1e-8)

    def _face_quality(self, frame: np.ndarray, row: np.ndarray) -> float:
        x, y, width, height = (int(value) for value in row[:4])
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame.shape[1]), min(y + height, frame.shape[0])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        size_score = min(width, height) / max(self.settings.minimum_face_size, 1)
        blur_score = blur / max(self.settings.blur_threshold, 1e-5)
        return min(size_score, blur_score, 2.0) * float(row[14])

    def _capture_enrollment(
        self,
        embedding: np.ndarray,
        quality: float,
        face_row: np.ndarray,
        timestamp_ms: int,
    ) -> None:
        with self._lock:
            enrollment = self._enrollment
            if not enrollment or enrollment.status != "capturing":
                return
            if min(float(face_row[2]), float(face_row[3])) < self.settings.minimum_face_size:
                enrollment.message = "Move closer to the camera"
            elif quality < 0.75:
                enrollment.message = "Hold still in better light"
            elif timestamp_ms - enrollment.last_sample_ms < self.settings.enrollment_sample_interval_ms:
                return
            else:
                enrollment.embeddings.append(embedding.copy())
                enrollment.qualities.append(quality)
                enrollment.last_sample_ms = timestamp_ms
                enrollment.message = "Capturing face samples"
            if len(enrollment.embeddings) >= enrollment.target_samples:
                centroid = np.mean(np.stack(enrollment.embeddings), axis=0)
                duplicate, duplicate_score = self.matcher.match(
                    centroid,
                    threshold=min(self.settings.cosine_match_threshold + 0.12, 0.72),
                )
                if duplicate:
                    enrollment.status = "duplicate"
                    enrollment.profile_id = duplicate.id
                    enrollment.message = f"Already enrolled as {duplicate.display_name}"
                else:
                    profile = self.store.create_profile(
                        enrollment.display_name,
                        enrollment.embeddings,
                        enrollment.qualities,
                    )
                    self.matcher.refresh()
                    enrollment.status = "completed"
                    enrollment.profile_id = profile.id
                    enrollment.message = "Profile ready"
                    self.stabilizer.force(profile, 1.0, timestamp_ms)

    def _is_enrolling(self) -> bool:
        with self._lock:
            return bool(self._enrollment and self._enrollment.status == "capturing")

    @staticmethod
    def _empty_snapshot(status: str) -> dict[str, Any]:
        return {
            "status": status,
            "error": None,
            "faces_detected": 0,
            "detections": [],
            "identity": Identity().telemetry() | {"holding_object": None},
            "enrollment": _empty_enrollment(),
            "inference_ms": 0.0,
            "profiles_loaded": 0,
            "timestamp_ms": None,
        }


def _ensure_model(path_value: str, url: str, minimum_bytes: int) -> Path:
    path = Path(path_value)
    if path.exists() and path.stat().st_size >= minimum_bytes:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "spatial-desktop/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    if temporary.stat().st_size < minimum_bytes:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded face model is unexpectedly small: {path.name}")
    temporary.replace(path)
    return path


def _empty_enrollment() -> dict[str, object]:
    return {
        "id": None,
        "display_name": None,
        "target_samples": 0,
        "collected_samples": 0,
        "progress": 0.0,
        "status": "idle",
        "message": "Ready to enroll",
        "profile_id": None,
    }


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _deep_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deep_copy(item) for item in value]
    return value
