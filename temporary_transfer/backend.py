from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from temporary_transfer.config import TransferConfig


class DeviceRegistration(BaseModel):
    id: str
    name: str = Field(min_length=1, max_length=80)


class ClaimRequest(BaseModel):
    device_id: str
    device_name: str = Field(min_length=1, max_length=80)
    actor_profile_id: str


class ClaimCompletion(BaseModel):
    device_id: str
    claim_token: str


class IdentityProfileEnvelope(BaseModel):
    source_device_id: str
    ciphertext: str = Field(min_length=32, max_length=100_000)


def create_transfer_app(config: TransferConfig) -> FastAPI:
    config.storage_dir.mkdir(parents=True, exist_ok=True)
    manifest_lock = threading.RLock()
    registry_lock = threading.RLock()

    async def authorize(authorization: str | None = Header(default=None)) -> None:
        if not config.auth_token:
            return
        supplied = ""
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not hmac.compare_digest(supplied, config.auth_token):
            raise HTTPException(status_code=401, detail="Invalid transfer credentials")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        _cleanup_expired(config, manifest_lock)
        task = asyncio.create_task(_cleanup_loop(config, manifest_lock))
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    app = FastAPI(title="Spatial Temporary Transfer", version="0.2.0", lifespan=lifespan)

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "ok": True,
            "version": "0.2.0",
            "ttl_seconds": config.ttl_seconds,
            "authentication": bool(config.auth_token),
        }

    @app.post("/api/devices/register", dependencies=[Depends(authorize)])
    async def register_device(device: DeviceRegistration) -> dict[str, object]:
        device_id = _uuid_value(device.id, "Invalid device ID")
        now = time.time()
        with registry_lock:
            registry = _read_json(_devices_path(config), default={})
            registry[device_id] = {
                "id": device_id,
                "name": device.name.strip(),
                "last_seen_at": now,
            }
            _write_json_atomic(_devices_path(config), registry)
        return dict(registry[device_id])

    @app.get("/api/devices", dependencies=[Depends(authorize)])
    async def list_devices() -> list[dict[str, object]]:
        with registry_lock:
            registry = _read_json(_devices_path(config), default={})
        return sorted(registry.values(), key=lambda item: str(item.get("name", "")))

    @app.put("/api/identity-profiles/{profile_id}", dependencies=[Depends(authorize)])
    async def put_identity_profile(
        profile_id: str,
        envelope: IdentityProfileEnvelope,
    ) -> dict[str, object]:
        parsed_profile_id = _uuid_value(profile_id, "Invalid profile ID")
        source_device_id = _uuid_value(envelope.source_device_id, "Invalid source device ID")
        profile_path = _identity_profiles_dir(config) / f"{parsed_profile_id}.json"
        payload = {
            "profile_id": parsed_profile_id,
            "source_device_id": source_device_id,
            "ciphertext": envelope.ciphertext,
            "updated_at": time.time(),
        }
        with registry_lock:
            _write_json_atomic(profile_path, payload)
        return {"profile_id": parsed_profile_id, "updated_at": payload["updated_at"]}

    @app.get("/api/identity-profiles", dependencies=[Depends(authorize)])
    async def list_identity_profiles() -> list[dict[str, object]]:
        directory = _identity_profiles_dir(config)
        if not directory.exists():
            return []
        profiles: list[dict[str, object]] = []
        with registry_lock:
            for path in directory.glob("*.json"):
                payload = _read_json(path, default=None)
                if isinstance(payload, dict):
                    profiles.append(payload)
        return profiles

    @app.post("/api/transfers", status_code=201, dependencies=[Depends(authorize)])
    async def create_transfer(
        file: UploadFile = File(...),
        actor_profile_id: str = Form(...),
        actor_display_name: str = Form(...),
        source_device_id: str = Form(...),
        source_device_name: str = Form(...),
    ) -> dict[str, object]:
        profile_id = actor_profile_id.strip()
        if not profile_id:
            raise HTTPException(status_code=422, detail="A recognized profile is required")
        device_id = _uuid_value(source_device_id, "Invalid source device ID")
        original_name = Path(file.filename or "upload.bin").name
        transfer_id = str(uuid.uuid4())
        transfer_dir = config.storage_dir / transfer_id
        transfer_dir.mkdir(parents=False, exist_ok=False)
        partial_path = transfer_dir / "payload.part"
        payload_path = transfer_dir / "payload"
        size = 0
        digest = hashlib.sha256()
        created_at = time.time()
        try:
            with partial_path.open("xb") as output:
                while chunk := await file.read(config.upload_chunk_bytes):
                    size += len(chunk)
                    if size > config.max_file_bytes:
                        raise HTTPException(status_code=413, detail="File exceeds temporary upload limit")
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            os.replace(partial_path, payload_path)
            metadata = {
                "id": transfer_id,
                "actor_profile_id": profile_id,
                "actor_display_name": actor_display_name.strip()[:80],
                "source_device_id": device_id,
                "source_device_name": source_device_name.strip()[:80],
                "original_name": original_name,
                "content_type": file.content_type or "application/octet-stream",
                "size_bytes": size,
                "sha256": digest.hexdigest(),
                "status": "holding",
                "created_at": created_at,
                "expires_at": created_at + config.ttl_seconds,
                "storage_key": f"{transfer_id}/payload",
            }
            with manifest_lock:
                _write_json_atomic(transfer_dir / "manifest.json", metadata)
                _remove_other_profile_transfers(config, profile_id, transfer_id, manifest_lock)
            return _public_metadata(metadata)
        except HTTPException:
            shutil.rmtree(transfer_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(transfer_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail="Temporary upload failed") from exc
        finally:
            await file.close()

    @app.get("/api/transfers/{transfer_id}", dependencies=[Depends(authorize)])
    async def transfer_metadata(transfer_id: str) -> dict[str, object]:
        with manifest_lock:
            return _public_metadata(_load_manifest(config, transfer_id, manifest_lock))

    @app.get("/api/holding/{profile_id}", dependencies=[Depends(authorize)])
    async def holding_for_profile(profile_id: str) -> dict[str, object]:
        with manifest_lock:
            matches = [
                metadata
                for metadata in _active_manifests(config, manifest_lock)
                if metadata.get("actor_profile_id") == profile_id
                and metadata.get("status") == "holding"
            ]
        if not matches:
            raise HTTPException(status_code=404, detail="No active transfer for profile")
        return _public_metadata(
            max(matches, key=lambda metadata: float(metadata.get("created_at", 0)))
        )

    @app.post("/api/transfers/{transfer_id}/claim", dependencies=[Depends(authorize)])
    async def claim_transfer(transfer_id: str, claim: ClaimRequest) -> dict[str, object]:
        device_id = _uuid_value(claim.device_id, "Invalid destination device ID")
        with manifest_lock:
            metadata = _load_manifest(config, transfer_id, manifest_lock)
            if metadata.get("actor_profile_id") != claim.actor_profile_id:
                raise HTTPException(status_code=403, detail="Identity does not own this transfer")
            if metadata.get("source_device_id") == device_id:
                raise HTTPException(status_code=409, detail="Choose a different destination device")
            if metadata.get("status") != "holding":
                raise HTTPException(status_code=409, detail="Transfer is no longer available")
            token = str(uuid.uuid4())
            now = time.time()
            metadata.update(
                {
                    "status": "claimed",
                    "destination_device_id": device_id,
                    "destination_device_name": claim.device_name.strip()[:80],
                    "claim_token": token,
                    "claimed_at": now,
                    "claim_expires_at": now + config.claim_ttl_seconds,
                }
            )
            _write_json_atomic(_transfer_dir(config, transfer_id) / "manifest.json", metadata)
        return {**_public_metadata(metadata), "claim_token": token}

    @app.get("/api/transfers/{transfer_id}/content", dependencies=[Depends(authorize)])
    async def transfer_content(
        transfer_id: str,
        x_spatial_claim: str | None = Header(default=None),
        x_spatial_device: str | None = Header(default=None),
    ) -> FileResponse:
        with manifest_lock:
            metadata = _load_manifest(config, transfer_id, manifest_lock)
            _verify_claim(metadata, x_spatial_device, x_spatial_claim)
            payload = _transfer_dir(config, transfer_id) / "payload"
            if not payload.is_file():
                raise HTTPException(status_code=404, detail="Transfer payload not found")
        return FileResponse(
            payload,
            filename=str(metadata["original_name"]),
            media_type=str(metadata["content_type"]),
        )

    @app.post("/api/transfers/{transfer_id}/release-claim", dependencies=[Depends(authorize)])
    async def release_claim(transfer_id: str, completion: ClaimCompletion) -> dict[str, bool]:
        with manifest_lock:
            metadata = _load_manifest(config, transfer_id, manifest_lock)
            _verify_claim(metadata, completion.device_id, completion.claim_token)
            _clear_claim(metadata)
            metadata["status"] = "holding"
            _write_json_atomic(_transfer_dir(config, transfer_id) / "manifest.json", metadata)
        return {"released": True}

    @app.post("/api/transfers/{transfer_id}/complete", dependencies=[Depends(authorize)])
    async def complete_transfer(transfer_id: str, completion: ClaimCompletion) -> dict[str, object]:
        with manifest_lock:
            metadata = _load_manifest(config, transfer_id, manifest_lock)
            if metadata.get("status") == "completed":
                supplied_digest = hashlib.sha256(completion.claim_token.encode("utf-8")).hexdigest()
                expected_digest = str(metadata.get("completed_claim_digest") or "")
                if (
                    metadata.get("destination_device_id") == completion.device_id
                    and hmac.compare_digest(supplied_digest, expected_digest)
                ):
                    return _public_metadata(metadata)
                raise HTTPException(status_code=409, detail="Transfer is already completed")
            _verify_claim(metadata, completion.device_id, completion.claim_token)
            now = time.time()
            metadata["status"] = "completed"
            metadata["completed_at"] = now
            metadata["expires_at"] = min(
                float(metadata.get("expires_at", now)),
                now + config.completed_retention_seconds,
            )
            metadata["completed_claim_digest"] = hashlib.sha256(
                completion.claim_token.encode("utf-8")
            ).hexdigest()
            metadata.pop("claim_token", None)
            metadata.pop("claim_expires_at", None)
            _write_json_atomic(_transfer_dir(config, transfer_id) / "manifest.json", metadata)
            (_transfer_dir(config, transfer_id) / "payload").unlink(missing_ok=True)
        return _public_metadata(metadata)

    @app.delete("/api/transfers/{transfer_id}", dependencies=[Depends(authorize)])
    async def delete_transfer(transfer_id: str) -> dict[str, bool]:
        transfer_dir = _transfer_dir(config, transfer_id)
        with manifest_lock:
            existed = transfer_dir.exists()
            shutil.rmtree(transfer_dir, ignore_errors=True)
        return {"deleted": existed}

    return app


class LocalTransferServer:
    def __init__(self, config: TransferConfig) -> None:
        self.config = config
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_transfer_app(config),
                host=config.bind_host,
                port=config.bind_port,
                log_level="warning",
                access_log=False,
            )
        )
        self._thread: threading.Thread | None = None

    def start(self, timeout: float = 5.0) -> None:
        self._thread = threading.Thread(target=self._server.run, name="temporary-transfer-api", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._server.started and self._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.025)
        if not self._server.started:
            raise RuntimeError("Temporary transfer backend did not start")

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread:
            self._thread.join(timeout=5.0)


def _system_dir(config: TransferConfig) -> Path:
    path = config.storage_dir / "_system"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _devices_path(config: TransferConfig) -> Path:
    return _system_dir(config) / "devices.json"


def _identity_profiles_dir(config: TransferConfig) -> Path:
    path = _system_dir(config) / "identity_profiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _transfer_dir(config: TransferConfig, transfer_id: str) -> Path:
    parsed = _uuid_value(transfer_id, "Transfer not found", status_code=404)
    return config.storage_dir / parsed


def _uuid_value(value: str, detail: str, status_code: int = 422) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=status_code, detail=detail) from exc


def _load_manifest(
    config: TransferConfig,
    transfer_id: str,
    lock: threading.RLock,
) -> dict[str, object]:
    path = _transfer_dir(config, transfer_id) / "manifest.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=404, detail="Transfer not found") from exc
    now = time.time()
    if float(metadata.get("expires_at", 0)) <= now:
        shutil.rmtree(path.parent, ignore_errors=True)
        raise HTTPException(status_code=410, detail="Transfer expired")
    if metadata.get("status") == "claimed" and float(metadata.get("claim_expires_at", 0)) <= now:
        with lock:
            _clear_claim(metadata)
            metadata["status"] = "holding"
            _write_json_atomic(path, metadata)
    return metadata


def _verify_claim(
    metadata: dict[str, object],
    device_id: str | None,
    claim_token: str | None,
) -> None:
    if metadata.get("status") != "claimed":
        raise HTTPException(status_code=409, detail="Transfer is not claimed")
    expected_device = str(metadata.get("destination_device_id") or "")
    expected_token = str(metadata.get("claim_token") or "")
    if not device_id or not claim_token:
        raise HTTPException(status_code=403, detail="A valid destination claim is required")
    try:
        parsed_device = str(uuid.UUID(device_id))
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="A valid destination claim is required") from exc
    if not hmac.compare_digest(parsed_device, expected_device) or not hmac.compare_digest(
        claim_token, expected_token
    ):
        raise HTTPException(status_code=403, detail="A valid destination claim is required")


def _clear_claim(metadata: dict[str, object]) -> None:
    for key in (
        "destination_device_id",
        "destination_device_name",
        "claim_token",
        "claimed_at",
        "claim_expires_at",
    ):
        metadata.pop(key, None)


def _public_metadata(metadata: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in metadata.items()
        if key not in {"claim_token", "completed_claim_digest", "storage_key"}
    }


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path, default: object) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


async def _cleanup_loop(config: TransferConfig, lock: threading.RLock) -> None:
    while True:
        await asyncio.sleep(30)
        await asyncio.to_thread(_cleanup_expired, config, lock)


def _cleanup_expired(config: TransferConfig, lock: threading.RLock) -> None:
    now = time.time()
    if not config.storage_dir.exists():
        return
    with lock:
        for entry in config.storage_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            manifest = entry / "manifest.json"
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
                if metadata.get("status") == "claimed" and float(
                    metadata.get("claim_expires_at", 0)
                ) <= now:
                    _clear_claim(metadata)
                    metadata["status"] = "holding"
                    _write_json_atomic(manifest, metadata)
                expired = float(metadata.get("expires_at", 0)) <= now
            except (OSError, ValueError, json.JSONDecodeError):
                expired = now - entry.stat().st_mtime > config.ttl_seconds
            if expired:
                shutil.rmtree(entry, ignore_errors=True)


def _active_manifests(
    config: TransferConfig,
    lock: threading.RLock,
) -> list[dict[str, object]]:
    _cleanup_expired(config, lock)
    manifests: list[dict[str, object]] = []
    if not config.storage_dir.exists():
        return manifests
    for entry in config.storage_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("_"):
            continue
        payload = _read_json(entry / "manifest.json", default=None)
        if isinstance(payload, dict):
            manifests.append(payload)
    return manifests


def _remove_other_profile_transfers(
    config: TransferConfig,
    profile_id: str,
    current_transfer_id: str,
    lock: threading.RLock,
) -> None:
    for metadata in _active_manifests(config, lock):
        if (
            metadata.get("actor_profile_id") == profile_id
            and metadata.get("id") != current_transfer_id
            and metadata.get("status") in {"holding", "claimed"}
        ):
            try:
                shutil.rmtree(_transfer_dir(config, str(metadata["id"])), ignore_errors=True)
            except (HTTPException, KeyError):
                continue
