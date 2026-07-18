from __future__ import annotations

import threading
import time

from face_recognition.matcher import Identity
from face_recognition.profile_store import ProfileStore


class HoldingManager:
    """Links a confirmed gesture actor to exactly that profile's held object."""

    def __init__(self, store: ProfileStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._staged_object = "Selected object"
        self._actor_profile_id: str | None = None
        self._actor_display_name: str | None = None
        self._last_event: str | None = None
        self._message = "Ready"
        self._pending_grab = False

    def stage(self, object_label: str) -> dict[str, object]:
        label = " ".join(object_label.strip().split())
        if not label:
            raise ValueError("Object name is required")
        with self._lock:
            self._staged_object = label[:255]
            self._message = "Object staged"
            return self.telemetry(None)

    def handle_gesture(self, event: str | None, identity: Identity) -> None:
        if not event:
            return
        with self._lock:
            if event == "grab_confirmed":
                if identity.profile_id and identity.status in {"recognized", "cached"}:
                    self.store.set_holding(identity.profile_id, self._staged_object)
                    self._actor_profile_id = identity.profile_id
                    self._actor_display_name = identity.display_name
                    self._last_event = "object_linked"
                    self._message = f"Linked to {identity.display_name}"
                    self._pending_grab = False
                else:
                    self._last_event = "identity_required"
                    self._message = "Waiting for identity confirmation"
                    self._pending_grab = True
            elif event == "drop_confirmed":
                profile_id = self._actor_profile_id or identity.profile_id
                if profile_id:
                    released = self.store.clear_holding(profile_id)
                    self._last_event = "object_released"
                    self._message = f"Released {released}" if released else "Holding session cleared"
                self._actor_profile_id = None
                self._actor_display_name = None
                self._pending_grab = False

    def reconcile(self, gesture_held: bool, identity: Identity) -> None:
        with self._lock:
            if not gesture_held:
                self._pending_grab = False
                return
            if self._pending_grab and identity.profile_id and identity.status in {"recognized", "cached"}:
                self.store.set_holding(identity.profile_id, self._staged_object)
                self._actor_profile_id = identity.profile_id
                self._actor_display_name = identity.display_name
                self._last_event = "object_linked"
                self._message = f"Linked to {identity.display_name}"
                self._pending_grab = False

    def attach_uploaded_object(self, profile_id: str, object_label: str) -> None:
        label = " ".join(object_label.strip().split()) or "Uploaded file"
        with self._lock:
            self.store.set_holding(profile_id, label)
            self._actor_profile_id = profile_id
            self._last_event = "file_uploaded"
            self._message = f"Ready to carry {label}"
            self._pending_grab = False

    def telemetry(self, identity: Identity | None) -> dict[str, object]:
        with self._lock:
            recognized_holding = self.store.get_holding(identity.profile_id) if identity and identity.profile_id else None
            return {
                "staged_object": self._staged_object,
                "actor_profile_id": self._actor_profile_id,
                "actor_display_name": self._actor_display_name,
                "recognized_holding": recognized_holding,
                "last_event": self._last_event,
                "message": self._message,
                "pending_identity": self._pending_grab,
                "updated_ms": time.monotonic_ns() // 1_000_000,
            }
