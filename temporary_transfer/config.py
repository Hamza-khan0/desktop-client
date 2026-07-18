from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from config.settings import ROOT_DIR


@dataclass(frozen=True)
class TransferConfig:
    mode: str = "local"
    backend_url: str = "http://127.0.0.1:8766"
    bind_host: str = "127.0.0.1"
    bind_port: int = 8766
    auth_token: str | None = None
    storage_dir: Path = ROOT_DIR / "data" / "temporary_uploads"
    ttl_seconds: int = 15 * 60
    claim_ttl_seconds: int = 90
    completed_retention_seconds: int = 30
    max_file_bytes: int = 2 * 1024 * 1024 * 1024
    upload_chunk_bytes: int = 1024 * 1024
    remote_poll_ms: int = 250
    profile_sync_seconds: int = 10
    edge_zone: float = 0.035
    edge_overshoot: float = 0.012
    edge_confirmation_ms: int = 160
    edge_motion_grace_ms: int = 220

    @classmethod
    def from_environment(cls) -> "TransferConfig":
        mode = os.getenv("SPATIAL_TRANSFER_MODE", cls.mode).strip().lower()
        backend_url = os.getenv("SPATIAL_TRANSFER_URL", cls.backend_url).rstrip("/")
        parsed = urlsplit(backend_url)
        config = cls(
            mode=mode,
            backend_url=backend_url,
            bind_host=os.getenv(
                "SPATIAL_TRANSFER_BIND_HOST",
                "0.0.0.0" if mode == "host" else cls.bind_host,
            ),
            bind_port=int(os.getenv("SPATIAL_TRANSFER_BIND_PORT", parsed.port or cls.bind_port)),
            auth_token=os.getenv("SPATIAL_TRANSFER_TOKEN", "").strip() or None,
            storage_dir=Path(os.getenv("SPATIAL_TRANSFER_STORAGE", str(cls.storage_dir))),
            ttl_seconds=int(os.getenv("SPATIAL_TRANSFER_TTL_SECONDS", cls.ttl_seconds)),
            claim_ttl_seconds=int(
                os.getenv("SPATIAL_TRANSFER_CLAIM_TTL_SECONDS", cls.claim_ttl_seconds)
            ),
            max_file_bytes=int(os.getenv("SPATIAL_TRANSFER_MAX_BYTES", cls.max_file_bytes)),
            remote_poll_ms=int(os.getenv("SPATIAL_TRANSFER_POLL_MS", cls.remote_poll_ms)),
            profile_sync_seconds=int(
                os.getenv("SPATIAL_PROFILE_SYNC_SECONDS", cls.profile_sync_seconds)
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.mode not in {"local", "host", "client"}:
            raise ValueError("SPATIAL_TRANSFER_MODE must be local, host, or client")
        if self.mode in {"host", "client"} and (
            not self.auth_token or len(self.auth_token) < 16
        ):
            raise ValueError(
                "SPATIAL_TRANSFER_TOKEN must contain at least 16 characters in host/client mode"
            )
        if self.bind_port < 1 or self.bind_port > 65535:
            raise ValueError("SPATIAL_TRANSFER_BIND_PORT must be a valid TCP port")
        if self.ttl_seconds < 60 or self.claim_ttl_seconds < 15:
            raise ValueError("Transfer and claim expiry values are too short")
        if self.remote_poll_ms < 100:
            raise ValueError("SPATIAL_TRANSFER_POLL_MS must be at least 100")

    @property
    def uses_embedded_backend(self) -> bool:
        return self.mode in {"local", "host"}

    @property
    def profile_sync_enabled(self) -> bool:
        return bool(self.auth_token and self.mode in {"host", "client"})
