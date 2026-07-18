from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Profile:
    id: str
    display_name: str
    created_at: str
    sample_count: int
    holding_object: str | None = None

    def telemetry(self) -> dict[str, object]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "sample_count": self.sample_count,
            "holding_object": self.holding_object,
        }


class ProfileStore:
    def __init__(self, database_path: str) -> None:
        path = Path(database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL,
                    dimension INTEGER NOT NULL,
                    quality REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS holding_sessions (
                    profile_id TEXT PRIMARY KEY REFERENCES profiles(id) ON DELETE CASCADE,
                    object_label TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profile_aliases (
                    alias_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def create_profile(
        self,
        display_name: str,
        embeddings: list[np.ndarray],
        qualities: list[float],
    ) -> Profile:
        name = " ".join(display_name.strip().split())
        if not name:
            raise ValueError("Display name is required")
        if len(name) > 80:
            raise ValueError("Display name must be 80 characters or fewer")
        if not embeddings:
            raise ValueError("At least one face embedding is required")
        profile_id = str(uuid.uuid4())
        created_at = _utc_now()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO profiles(id, display_name, created_at) VALUES (?, ?, ?)",
                (profile_id, name, created_at),
            )
            for embedding, quality in zip(embeddings, qualities):
                normalized = _normalize(embedding)
                self._connection.execute(
                    """INSERT INTO face_embeddings(profile_id, embedding, dimension, quality, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (profile_id, normalized.tobytes(), normalized.size, float(quality), created_at),
                )
        return Profile(profile_id, name, created_at, len(embeddings))

    def delete_profile(self, profile_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
            return cursor.rowcount > 0

    def list_profiles(self) -> list[Profile]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT p.id, p.display_name, p.created_at, COUNT(e.id) AS sample_count,
                       h.object_label AS holding_object
                FROM profiles p
                LEFT JOIN face_embeddings e ON e.profile_id = p.id
                LEFT JOIN holding_sessions h ON h.profile_id = p.id
                GROUP BY p.id
                ORDER BY p.created_at
                """
            ).fetchall()
        return [
            Profile(row["id"], row["display_name"], row["created_at"], row["sample_count"], row["holding_object"])
            for row in rows
        ]

    def load_centroids(self) -> tuple[list[Profile], np.ndarray]:
        profiles = self.list_profiles()
        centroids: list[np.ndarray] = []
        indexed_profiles: list[Profile] = []
        with self._lock:
            for profile in profiles:
                rows = self._connection.execute(
                    "SELECT embedding, dimension FROM face_embeddings WHERE profile_id = ? ORDER BY quality DESC",
                    (profile.id,),
                ).fetchall()
                if not rows:
                    continue
                samples = [np.frombuffer(row["embedding"], dtype=np.float32, count=row["dimension"]).copy() for row in rows]
                centroids.append(_normalize(np.mean(np.stack(samples), axis=0)))
                indexed_profiles.append(profile)
        if not centroids:
            return [], np.empty((0, 0), dtype=np.float32)
        return indexed_profiles, np.stack(centroids).astype(np.float32)

    def export_profile_centroids(self) -> list[tuple[Profile, np.ndarray]]:
        profiles, centroids = self.load_centroids()
        return [(profile, centroids[index].copy()) for index, profile in enumerate(profiles)]

    def import_shared_profile(
        self,
        profile_id: str,
        display_name: str,
        created_at: str,
        centroid: np.ndarray,
        duplicate_threshold: float = 0.72,
    ) -> str:
        parsed_id = str(uuid.UUID(profile_id))
        name = " ".join(display_name.strip().split())[:80]
        if not name:
            raise ValueError("Shared profile name is required")
        vector = _normalize(centroid)
        with self._lock:
            direct = self._connection.execute(
                "SELECT id FROM profiles WHERE id = ?", (parsed_id,)
            ).fetchone()
            if direct:
                return str(direct["id"])
            alias = self._connection.execute(
                "SELECT profile_id FROM profile_aliases WHERE alias_id = ?", (parsed_id,)
            ).fetchone()
            if alias:
                return str(alias["profile_id"])

            profiles, centroids = self.load_centroids()
            duplicate: Profile | None = None
            if centroids.size and centroids.shape[1] == vector.size:
                similarities = centroids @ vector
                index = int(np.argmax(similarities))
                if float(similarities[index]) >= duplicate_threshold:
                    duplicate = profiles[index]

            with self._connection:
                if duplicate:
                    self._connection.execute(
                        "INSERT OR IGNORE INTO profile_aliases(alias_id, profile_id, created_at) VALUES (?, ?, ?)",
                        (parsed_id, duplicate.id, _utc_now()),
                    )
                    return duplicate.id
                self._connection.execute(
                    "INSERT INTO profiles(id, display_name, created_at) VALUES (?, ?, ?)",
                    (parsed_id, name, created_at or _utc_now()),
                )
                self._connection.execute(
                    """INSERT INTO face_embeddings(profile_id, embedding, dimension, quality, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (parsed_id, vector.tobytes(), vector.size, 1.0, created_at or _utc_now()),
                )
        return parsed_id

    def shared_profile_ids(self, profile_id: str) -> list[str]:
        with self._lock:
            alias = self._connection.execute(
                "SELECT profile_id FROM profile_aliases WHERE alias_id = ?", (profile_id,)
            ).fetchone()
            canonical = str(alias["profile_id"]) if alias else profile_id
            rows = self._connection.execute(
                "SELECT alias_id FROM profile_aliases WHERE profile_id = ? ORDER BY created_at",
                (canonical,),
            ).fetchall()
        return list(dict.fromkeys([canonical, *(str(row["alias_id"]) for row in rows)]))

    def set_holding(self, profile_id: str, object_label: str) -> None:
        label = " ".join(object_label.strip().split()) or "Selected object"
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO holding_sessions(profile_id, object_label, created_at) VALUES (?, ?, ?)
                   ON CONFLICT(profile_id) DO UPDATE SET object_label=excluded.object_label,
                   created_at=excluded.created_at""",
                (profile_id, label[:255], _utc_now()),
            )

    def clear_holding(self, profile_id: str) -> str | None:
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT object_label FROM holding_sessions WHERE profile_id = ?", (profile_id,)
            ).fetchone()
            self._connection.execute("DELETE FROM holding_sessions WHERE profile_id = ?", (profile_id,))
        return row["object_label"] if row else None

    def get_holding(self, profile_id: str) -> str | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT object_label FROM holding_sessions WHERE profile_id = ?", (profile_id,)
            ).fetchone()
        return row["object_label"] if row else None


def _normalize(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-8)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
