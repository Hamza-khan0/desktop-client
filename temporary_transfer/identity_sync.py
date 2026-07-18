from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from face_recognition.service import FaceRecognitionService
from temporary_transfer.client import TemporaryUploadClient
from temporary_transfer.config import TransferConfig
from temporary_transfer.device import DeviceIdentity


@dataclass(frozen=True)
class SharedIdentityProfile:
    id: str
    display_name: str
    created_at: str
    centroid: np.ndarray


class IdentityProfileCodec:
    def __init__(self, token: str) -> None:
        key = hashlib.sha256(b"spatial-profile-sync-v1\0" + token.encode("utf-8")).digest()
        self._cipher = AESGCM(key)

    def encrypt(self, profile: SharedIdentityProfile) -> str:
        vector = np.asarray(profile.centroid, dtype="<f4").reshape(-1)
        payload = json.dumps(
            {
                "version": 1,
                "id": profile.id,
                "display_name": profile.display_name,
                "created_at": profile.created_at,
                "dimension": int(vector.size),
                "centroid": base64.b64encode(vector.tobytes()).decode("ascii"),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        nonce = os.urandom(12)
        encrypted = self._cipher.encrypt(nonce, payload, profile.id.encode("ascii"))
        return base64.urlsafe_b64encode(nonce + encrypted).decode("ascii")

    def decrypt(self, profile_id: str, ciphertext: str) -> SharedIdentityProfile:
        packed = base64.urlsafe_b64decode(ciphertext.encode("ascii"))
        if len(packed) < 29:
            raise ValueError("Encrypted identity profile is invalid")
        payload = self._cipher.decrypt(
            packed[:12],
            packed[12:],
            profile_id.encode("ascii"),
        )
        decoded = json.loads(payload.decode("utf-8"))
        dimension = int(decoded["dimension"])
        if decoded.get("version") != 1 or decoded.get("id") != profile_id:
            raise ValueError("Encrypted identity profile does not match its identifier")
        if dimension < 1 or dimension > 4096:
            raise ValueError("Encrypted identity profile has an invalid dimension")
        raw = base64.b64decode(str(decoded["centroid"]), validate=True)
        if len(raw) != dimension * 4:
            raise ValueError("Encrypted identity profile has an invalid vector")
        centroid = np.frombuffer(raw, dtype="<f4", count=dimension).astype(np.float32, copy=True)
        norm = float(np.linalg.norm(centroid))
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Encrypted identity profile has an invalid vector")
        centroid /= norm
        return SharedIdentityProfile(
            id=profile_id,
            display_name=str(decoded["display_name"]),
            created_at=str(decoded["created_at"]),
            centroid=centroid,
        )


class IdentitySyncAgent:
    def __init__(
        self,
        config: TransferConfig,
        device: DeviceIdentity,
        client: TemporaryUploadClient,
        face: FaceRecognitionService,
    ) -> None:
        if not config.auth_token:
            raise ValueError("Identity synchronization requires a transfer token")
        self.config = config
        self.device = device
        self.client = client
        self.face = face
        self.codec = IdentityProfileCodec(config.auth_token)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._last_error: str | None = None

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def sync_once(self) -> int:
        for profile, centroid in self.face.store.export_profile_centroids():
            shared = SharedIdentityProfile(
                profile.id,
                profile.display_name,
                profile.created_at,
                centroid,
            )
            self.client.put_identity_profile(profile.id, self.codec.encrypt(shared), self.device)

        imported = 0
        invalid = 0
        for envelope in self.client.list_identity_profiles():
            try:
                profile_id = str(envelope["profile_id"])
                shared = self.codec.decrypt(profile_id, str(envelope["ciphertext"]))
                before = len(self.face.matcher.profiles)
                self.face.import_shared_profile(
                    shared.id,
                    shared.display_name,
                    shared.created_at,
                    shared.centroid,
                )
                imported += int(len(self.face.matcher.profiles) > before)
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
        with self._lock:
            self._last_error = (
                f"Ignored {invalid} invalid synchronized identity profile(s)" if invalid else None
            )
        return imported

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="identity-profile-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.wait(self.config.profile_sync_seconds):
            try:
                self.sync_once()
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc) or "Identity profile synchronization failed"
