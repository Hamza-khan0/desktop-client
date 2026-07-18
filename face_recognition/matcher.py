from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from face_recognition.profile_store import Profile, ProfileStore


@dataclass(frozen=True)
class Identity:
    profile_id: str | None = None
    display_name: str | None = None
    similarity: float = 0.0
    status: str = "unknown"

    def telemetry(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "similarity": round(self.similarity, 3),
            "status": self.status,
        }


class ProfileMatcher:
    def __init__(self, store: ProfileStore, threshold: float) -> None:
        self.store = store
        self.threshold = threshold
        self.profiles: list[Profile] = []
        self.centroids = np.empty((0, 0), dtype=np.float32)
        self._lock = threading.RLock()
        self.refresh()

    def refresh(self) -> None:
        profiles, centroids = self.store.load_centroids()
        with self._lock:
            self.profiles, self.centroids = profiles, centroids

    def match(self, embedding: np.ndarray, threshold: float | None = None) -> tuple[Profile | None, float]:
        with self._lock:
            if self.centroids.size == 0:
                return None, 0.0
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            vector /= max(float(np.linalg.norm(vector)), 1e-8)
            similarities = self.centroids @ vector
            index = int(np.argmax(similarities))
            score = float(similarities[index])
            return (self.profiles[index] if score >= (threshold or self.threshold) else None), score


class IdentityStabilizer:
    def __init__(self, confirmation_frames: int, loss_grace_ms: int, switch_margin: float) -> None:
        self.confirmation_frames = confirmation_frames
        self.loss_grace_ms = loss_grace_ms
        self.switch_margin = switch_margin
        self.current = Identity()
        self._candidate: Profile | None = None
        self._candidate_count = 0
        self._last_confirmed_ms: int | None = None

    def update(self, profile: Profile | None, similarity: float, timestamp_ms: int) -> Identity:
        if profile is not None:
            if profile.id == self.current.profile_id:
                smoothed = 0.65 * self.current.similarity + 0.35 * similarity
                self.current = Identity(profile.id, profile.display_name, smoothed, "recognized")
                self._last_confirmed_ms = timestamp_ms
                self._candidate = None
                self._candidate_count = 0
                return self.current

            if self.current.profile_id and similarity < self.current.similarity + self.switch_margin:
                return self._cached_or_unknown(timestamp_ms)

            if self._candidate and self._candidate.id == profile.id:
                self._candidate_count += 1
            else:
                self._candidate = profile
                self._candidate_count = 1
            if self._candidate_count >= self.confirmation_frames:
                self.current = Identity(profile.id, profile.display_name, similarity, "recognized")
                self._last_confirmed_ms = timestamp_ms
                self._candidate = None
                self._candidate_count = 0
                return self.current
            return Identity(None, profile.display_name, similarity, "confirming")

        self._candidate = None
        self._candidate_count = 0
        return self._cached_or_unknown(timestamp_ms)

    def force(self, profile: Profile, similarity: float, timestamp_ms: int) -> Identity:
        self.current = Identity(profile.id, profile.display_name, similarity, "recognized")
        self._last_confirmed_ms = timestamp_ms
        self._candidate = None
        self._candidate_count = 0
        return self.current

    def clear_profile(self, profile_id: str) -> None:
        if self.current.profile_id == profile_id:
            self.current = Identity()
            self._last_confirmed_ms = None
        if self._candidate and self._candidate.id == profile_id:
            self._candidate = None
            self._candidate_count = 0

    def _cached_or_unknown(self, timestamp_ms: int) -> Identity:
        if (
            self.current.profile_id
            and self._last_confirmed_ms is not None
            and timestamp_ms - self._last_confirmed_ms <= self.loss_grace_ms
        ):
            self.current = Identity(
                self.current.profile_id,
                self.current.display_name,
                self.current.similarity,
                "cached",
            )
            return self.current
        self.current = Identity()
        self._last_confirmed_ms = None
        return self.current
