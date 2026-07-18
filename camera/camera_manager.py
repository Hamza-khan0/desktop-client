from __future__ import annotations

import copy
import platform
import threading
import time
from typing import Any

import cv2
import numpy as np

from config.settings import AppSettings
from face_recognition.service import FaceRecognitionService
from hand_tracking.calibration import CursorMapper
from hand_tracking.gesture_engine import GestureEngine, GestureSnapshot
from hand_tracking.mediapipe_tracker import HAND_CONNECTIONS, INDEX_TIP, HandObservation, MediaPipeHandTracker
from identity.holding_manager import HoldingManager


def normalized_to_pixel(point: tuple[float, ...], width: int, height: int) -> tuple[int, int]:
    return int(point[0] * width), int(point[1] * height)


class CameraPipeline:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.mapper = CursorMapper(settings.cursor)
        self.gesture = GestureEngine(settings.gesture)
        self.face = FaceRecognitionService(settings.face)
        self.holding = HoldingManager(self.face.store)
        self._tracker: MediaPipeHandTracker | None = None
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._latest_primary: HandObservation | None = None
        self._telemetry: dict[str, Any] = self._empty_telemetry("starting")
        self._frame_number = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera-pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        if self._capture:
            self._capture.release()
            self._capture = None
        if self._tracker:
            self._tracker.close()
            self._tracker = None
        self.face.stop()

    def latest_jpeg(self, last_frame: int = -1, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._condition:
            self._condition.wait_for(lambda: self._frame_number != last_frame or self._stop.is_set(), timeout=timeout)
            return self._frame_number, self._latest_jpeg

    def telemetry(self) -> dict[str, Any]:
        with self._condition:
            return copy.deepcopy(self._telemetry)

    def capture_calibration(self, corner: str) -> dict[str, object]:
        with self._condition:
            primary = self._latest_primary
        if primary is None:
            raise ValueError("No hand is currently visible")
        return self.mapper.capture(corner, primary.filtered_anchor)

    def reset_calibration(self) -> dict[str, object]:
        self.mapper.reset()
        return self.mapper.status()

    def reset_gesture(self) -> None:
        self.gesture.reset()

    def start_face_enrollment(self, display_name: str) -> dict[str, object]:
        return self.face.start_enrollment(display_name)

    def cancel_face_enrollment(self) -> dict[str, object]:
        return self.face.cancel_enrollment()

    def list_profiles(self) -> list[dict[str, object]]:
        return self.face.list_profiles()

    def delete_profile(self, profile_id: str) -> bool:
        return self.face.delete_profile(profile_id)

    def stage_object(self, object_label: str) -> dict[str, object]:
        return self.holding.stage(object_label)

    def attach_uploaded_object(self, profile_id: str, object_label: str) -> None:
        self.holding.attach_uploaded_object(profile_id, object_label)

    def clear_uploaded_object(self, profile_id: str) -> str | None:
        return self.face.store.clear_holding(profile_id)

    def shared_profile_ids(self, profile_id: str) -> list[str]:
        return self.face.shared_profile_ids(profile_id)

    def _run(self) -> None:
        try:
            self.face.start()
            self._tracker = MediaPipeHandTracker(self.settings, self.mapper)
            self._capture = self._open_camera()
            if not self._capture.isOpened():
                raise RuntimeError(f"Could not open camera index {self.settings.camera.device_index}")
            self._process_frames()
        except Exception as exc:
            self._publish_error(str(exc))
        finally:
            if self._capture:
                self._capture.release()

    def _open_camera(self) -> cv2.VideoCapture:
        if platform.system() == "Windows":
            capture = cv2.VideoCapture(self.settings.camera.device_index, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(self.settings.camera.device_index)
        else:
            capture = cv2.VideoCapture(self.settings.camera.device_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera.height)
        capture.set(cv2.CAP_PROP_FPS, self.settings.camera.target_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _process_frames(self) -> None:
        assert self._capture is not None and self._tracker is not None
        previous_time = time.perf_counter()
        fps = 0.0
        consecutive_read_failures = 0
        while not self._stop.is_set():
            frame_started = time.perf_counter()
            ok, frame = self._capture.read()
            if not ok:
                consecutive_read_failures += 1
                if consecutive_read_failures >= 5:
                    self._publish_error("Camera frame read failed; reconnecting")
                if consecutive_read_failures >= 30:
                    self._capture.release()
                    self._stop.wait(0.25)
                    self._capture = self._open_camera()
                    consecutive_read_failures = 0
                time.sleep(0.1)
                continue
            consecutive_read_failures = 0
            if self.settings.camera.mirror:
                frame = cv2.flip(frame, 1)

            timestamp_ms = time.monotonic_ns() // 1_000_000
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = self._tracker.process(rgb, timestamp_ms)
            primary = max(hands, key=lambda hand: hand.handedness_score, default=None)
            gesture = self.gesture.update(timestamp_ms, primary)
            self.face.submit(frame, timestamp_ms, self._frame_number)
            face_state = self.face.snapshot()
            identity = self.face.current_identity()
            self.holding.handle_gesture(gesture.event, identity)
            self.holding.reconcile(gesture.held, identity)
            holding_state = self.holding.telemetry(identity)

            now = time.perf_counter()
            instantaneous_fps = 1.0 / max(now - previous_time, 1e-5)
            fps = instantaneous_fps if fps == 0 else 0.10 * instantaneous_fps + 0.90 * fps
            previous_time = now

            rendered = self._render(frame, hands, primary, gesture, face_state, holding_state, fps)
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.settings.render.jpeg_quality)]
            encoded_ok, encoded = cv2.imencode(".jpg", rendered, encode_params)
            if encoded_ok:
                telemetry = self._build_telemetry(
                    frame, hands, primary, gesture, face_state, holding_state, fps, timestamp_ms
                )
                with self._condition:
                    self._latest_jpeg = encoded.tobytes()
                    self._latest_primary = primary
                    self._telemetry = telemetry
                    self._frame_number += 1
                    self._condition.notify_all()

            target_interval = 1.0 / max(self.settings.camera.target_fps, 1)
            remaining = target_interval - (time.perf_counter() - frame_started)
            if remaining > 0:
                self._stop.wait(remaining)

    def _render(
        self,
        frame: np.ndarray,
        hands: list[HandObservation],
        primary: HandObservation | None,
        gesture: GestureSnapshot,
        face_state: dict[str, Any],
        holding_state: dict[str, object],
        fps: float,
    ) -> np.ndarray:
        height, width = frame.shape[:2]
        if self.settings.render.draw_landmarks:
            for hand in hands:
                points = [(int(x * width), int(y * height)) for x, y, _ in hand.landmarks]
                for start, end in HAND_CONNECTIONS:
                    cv2.line(frame, points[start], points[end], (100, 210, 235), 2, cv2.LINE_AA)
                for index, point in enumerate(points):
                    color = (65, 225, 145) if index in (4, 8) else (235, 240, 245)
                    cv2.circle(frame, point, 4 if index in (4, 8) else 3, color, -1, cv2.LINE_AA)

        if primary and self.settings.render.draw_cursor:
            # The preview is camera space, so its cursor must use the raw MediaPipe
            # fingertip rather than the separately calibrated desktop coordinate.
            cursor = normalized_to_pixel(primary.landmarks[INDEX_TIP], width, height)
            cursor_color = (60, 210, 250) if not gesture.held else (65, 225, 145)
            cv2.circle(frame, cursor, 15, cursor_color, 2, cv2.LINE_AA)
            cv2.circle(frame, cursor, 3, cursor_color, -1, cv2.LINE_AA)
            if gesture.state in {"pinch_candidate", "release_candidate"}:
                cv2.ellipse(frame, cursor, (20, 20), -90, 0, gesture.progress * 360, cursor_color, 4, cv2.LINE_AA)

        identity = face_state.get("identity", {})
        for detection in face_state.get("detections", []):
            x, y, face_width, face_height = detection["bbox"]
            recognized = bool(identity.get("profile_id")) and detection.get("is_primary", False)
            color = (65, 225, 145) if recognized else (85, 189, 224)
            cv2.rectangle(frame, (x, y), (x + face_width, y + face_height), color, 2, cv2.LINE_AA)
            for landmark in detection["landmarks"]:
                cv2.circle(frame, tuple(landmark), 2, color, -1, cv2.LINE_AA)
            label = identity.get("display_name") if recognized else "Face"
            if label:
                score = identity.get("similarity", 0.0)
                cv2.putText(
                    frame,
                    f"{label} {score:.2f}" if recognized else label,
                    (x, max(y - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        if self.settings.render.draw_metrics:
            overlay = frame.copy()
            cv2.rectangle(overlay, (14, 14), (310, 118), (18, 23, 29), -1)
            cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
            cv2.putText(frame, gesture.state.replace("_", " ").upper(), (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (245, 248, 250), 2, cv2.LINE_AA)
            cv2.putText(frame, f"FPS {fps:4.1f}   HANDS {len(hands)}", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 178, 190), 1, cv2.LINE_AA)
            if primary:
                cv2.putText(frame, f"PINCH {primary.pinch_distance:.3f}   {primary.handedness.upper()}", (28, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 210, 235), 1, cv2.LINE_AA)
            recognized_name = identity.get("display_name") or "UNKNOWN"
            held_object = holding_state.get("recognized_holding")
            if held_object:
                cv2.putText(frame, f"{recognized_name}: {held_object}", (28, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (65, 225, 145), 1, cv2.LINE_AA)
        return frame
    def _build_telemetry(
        self,
        frame: np.ndarray,
        hands: list[HandObservation],
        primary: HandObservation | None,
        gesture: GestureSnapshot,
        face_state: dict[str, Any],
        holding_state: dict[str, object],
        fps: float,
        timestamp_ms: int,
    ) -> dict[str, Any]:
        return {
            "status": "running",
            "error": None,
            "timestamp_ms": timestamp_ms,
            "fps": round(fps, 1),
            "frame": {"width": frame.shape[1], "height": frame.shape[0]},
            "hands_detected": len(hands),
            "primary_hand": primary.telemetry() if primary else None,
            "hands": [hand.telemetry() for hand in hands],
            "gesture": gesture.telemetry(),
            "calibration": self.mapper.status(),
            "face": face_state,
            "holding": holding_state,
        }

    def _publish_error(self, message: str) -> None:
        with self._condition:
            self._telemetry = self._empty_telemetry("error")
            self._telemetry["error"] = message
            self._condition.notify_all()

    @staticmethod
    def _empty_telemetry(status: str) -> dict[str, Any]:
        return {
            "status": status,
            "error": None,
            "timestamp_ms": None,
            "fps": 0.0,
            "frame": None,
            "hands_detected": 0,
            "primary_hand": None,
            "hands": [],
            "gesture": {
                "state": "no_hand",
                "event": None,
                "held": False,
                "progress": 0.0,
                "hand_visible": False,
                "pinch_active": False,
            },
            "calibration": {"complete": False, "captured": [], "points": {}},
            "face": FaceRecognitionService._empty_snapshot("loading"),
            "holding": {
                "staged_object": "Selected object",
                "actor_profile_id": None,
                "actor_display_name": None,
                "recognized_holding": None,
                "last_event": None,
                "message": "Ready",
                "pending_identity": False,
                "updated_ms": None,
            },
        }


class PipelineService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._pipeline: CameraPipeline | None = None
        self._lock = threading.RLock()

    @property
    def pipeline(self) -> CameraPipeline:
        with self._lock:
            if self._pipeline is None:
                raise RuntimeError("Camera pipeline has not started")
            return self._pipeline

    def start(self) -> None:
        with self._lock:
            if self._pipeline is None:
                self._pipeline = CameraPipeline(self.settings)
                self._pipeline.start()

    def stop(self) -> None:
        with self._lock:
            pipeline = self._pipeline
            self._pipeline = None
        if pipeline:
            pipeline.stop()

    def restart(self) -> None:
        self.stop()
        self.start()
