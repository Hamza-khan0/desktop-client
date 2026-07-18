from __future__ import annotations

import hashlib
import hmac
import os
import threading
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import BinaryIO

import httpx

from temporary_transfer.config import TransferConfig
from temporary_transfer.device import DeviceIdentity
from temporary_transfer.selection import SelectedFile


ProgressCallback = Callable[[int, int], None]


class TransferCancelled(RuntimeError):
    pass


class UploadCancelled(TransferCancelled):
    pass


class DownloadCancelled(TransferCancelled):
    pass


class TemporaryUploadClient:
    def __init__(self, config: TransferConfig) -> None:
        self.config = config

    def register_device(self, device: DeviceIdentity) -> dict[str, object]:
        with self._client(5.0) as client:
            response = client.post("/api/devices/register", json=device.payload())
            self._raise(response, "Device registration failed")
            return dict(response.json())

    def upload(
        self,
        selected: SelectedFile,
        actor_profile_id: str,
        actor_display_name: str,
        device: DeviceIdentity,
        progress: ProgressCallback,
        cancel: threading.Event,
    ) -> dict[str, object]:
        if selected.size_bytes > self.config.max_file_bytes:
            raise ValueError("File exceeds temporary upload limit")
        last_error: Exception | None = None
        for attempt in range(2):
            if cancel.is_set():
                raise UploadCancelled("Upload cancelled")
            try:
                with selected.path.open("rb") as source:
                    reader = _ProgressReader(source, selected.size_bytes, progress, cancel)
                    with self._client(None) as client:
                        response = client.post(
                            "/api/transfers",
                            data={
                                "actor_profile_id": actor_profile_id,
                                "actor_display_name": actor_display_name,
                                "source_device_id": device.id,
                                "source_device_name": device.name,
                            },
                            files={"file": (selected.name, reader, selected.content_type)},
                        )
                    self._raise(response, "Temporary upload was rejected")
                    return dict(response.json())
            except (httpx.ConnectError, httpx.ReadError, httpx.WriteError) as exc:
                last_error = exc
                if attempt == 0:
                    continue
                raise RuntimeError("Temporary transfer backend is unavailable") from exc
        raise RuntimeError("Temporary upload failed") from last_error

    def lookup_holding(
        self,
        profile_ids: Iterable[str],
        exclude_device_id: str | None = None,
    ) -> dict[str, object] | None:
        with self._client(4.0) as client:
            for profile_id in dict.fromkeys(profile_ids):
                response = client.get(f"/api/holding/{profile_id}")
                if response.status_code == 404:
                    continue
                self._raise(response, "Could not check carried files")
                result = dict(response.json())
                if exclude_device_id and result.get("source_device_id") == exclude_device_id:
                    continue
                result["matched_profile_id"] = profile_id
                return result
        return None

    def claim(
        self,
        transfer_id: str,
        actor_profile_id: str,
        device: DeviceIdentity,
    ) -> dict[str, object]:
        with self._client(5.0) as client:
            response = client.post(
                f"/api/transfers/{transfer_id}/claim",
                json={
                    "device_id": device.id,
                    "device_name": device.name,
                    "actor_profile_id": actor_profile_id,
                },
            )
            self._raise(response, "The carried file was claimed by another device")
            return dict(response.json())

    def metadata(self, transfer_id: str) -> dict[str, object] | None:
        with self._client(4.0) as client:
            response = client.get(f"/api/transfers/{transfer_id}")
            if response.status_code in {404, 410}:
                return None
            self._raise(response, "Could not refresh transfer status")
            return dict(response.json())

    def download(
        self,
        metadata: dict[str, object],
        claim_token: str,
        device: DeviceIdentity,
        destination_dir: Path,
        progress: ProgressCallback,
        cancel: threading.Event,
    ) -> Path:
        transfer_id = str(metadata["id"])
        expected_size = int(metadata["size_bytes"])
        expected_digest = str(metadata["sha256"]).lower()
        if expected_size < 0 or expected_size > self.config.max_file_bytes:
            raise ValueError("Transfer size is outside the configured limit")
        name = _safe_filename(str(metadata.get("original_name") or "received-file"))
        destination_dir = destination_dir.resolve()
        destination_dir.mkdir(parents=True, exist_ok=True)
        partial = destination_dir / f".{name}.{uuid.uuid4().hex}.spatial-part"
        received = 0
        digest = hashlib.sha256()
        headers = {
            "X-Spatial-Claim": claim_token,
            "X-Spatial-Device": device.id,
        }
        try:
            with self._client(None) as client:
                with client.stream(
                    "GET",
                    f"/api/transfers/{transfer_id}/content",
                    headers=headers,
                ) as response:
                    self._raise(response, "File download failed")
                    with partial.open("xb") as output:
                        for chunk in response.iter_bytes(self.config.upload_chunk_bytes):
                            if cancel.is_set():
                                raise DownloadCancelled("Download cancelled")
                            if not chunk:
                                continue
                            received += len(chunk)
                            if received > expected_size or received > self.config.max_file_bytes:
                                raise RuntimeError("Downloaded file exceeded its declared size")
                            digest.update(chunk)
                            output.write(chunk)
                            progress(received, expected_size)
                        output.flush()
                        os.fsync(output.fileno())
            if received != expected_size:
                raise RuntimeError("Downloaded file size did not match the upload")
            if not hmac.compare_digest(digest.hexdigest(), expected_digest):
                raise RuntimeError("Downloaded file checksum verification failed")
            destination = _commit_without_overwrite(partial, destination_dir, name)
            progress(received, expected_size)
            return destination
        finally:
            partial.unlink(missing_ok=True)

    def complete(self, transfer_id: str, claim_token: str, device: DeviceIdentity) -> None:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                with self._client(5.0) as client:
                    response = client.post(
                        f"/api/transfers/{transfer_id}/complete",
                        json={"device_id": device.id, "claim_token": claim_token},
                    )
                    self._raise(response, "Could not complete the transfer")
                    return
            except (httpx.ConnectError, httpx.ReadError, httpx.WriteError) as exc:
                last_error = exc
                if attempt == 0:
                    continue
        raise RuntimeError("Could not complete the transfer") from last_error

    def release_claim(self, transfer_id: str, claim_token: str, device: DeviceIdentity) -> None:
        try:
            with self._client(5.0) as client:
                client.post(
                    f"/api/transfers/{transfer_id}/release-claim",
                    json={"device_id": device.id, "claim_token": claim_token},
                )
        except httpx.HTTPError:
            pass

    def put_identity_profile(self, profile_id: str, ciphertext: str, device: DeviceIdentity) -> None:
        with self._client(5.0) as client:
            response = client.put(
                f"/api/identity-profiles/{profile_id}",
                json={"source_device_id": device.id, "ciphertext": ciphertext},
            )
            self._raise(response, "Identity profile synchronization failed")

    def list_identity_profiles(self) -> list[dict[str, object]]:
        with self._client(5.0) as client:
            response = client.get("/api/identity-profiles")
            self._raise(response, "Identity profile synchronization failed")
            payload = response.json()
            return [dict(item) for item in payload] if isinstance(payload, list) else []

    def delete(self, transfer_id: str) -> None:
        try:
            with self._client(5.0) as client:
                client.delete(f"/api/transfers/{transfer_id}")
        except httpx.HTTPError:
            pass

    def _client(self, timeout: float | None) -> httpx.Client:
        headers = {"Authorization": f"Bearer {self.config.auth_token}"} if self.config.auth_token else {}
        timeout_config = (
            httpx.Timeout(connect=5.0, read=30.0, write=30.0, pool=5.0)
            if timeout is None
            else httpx.Timeout(timeout)
        )
        return httpx.Client(base_url=self.config.backend_url, headers=headers, timeout=timeout_config)

    @staticmethod
    def _raise(response: httpx.Response, fallback: str) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(_response_detail(response) or fallback) from exc


class _ProgressReader:
    def __init__(
        self,
        source: BinaryIO,
        total: int,
        callback: ProgressCallback,
        cancel: threading.Event,
    ) -> None:
        self.source = source
        self.total = total
        self.callback = callback
        self.cancel = cancel

    def read(self, size: int = -1) -> bytes:
        if self.cancel.is_set():
            raise UploadCancelled("Upload cancelled")
        chunk = self.source.read(size)
        self.callback(self.source.tell(), self.total)
        return chunk

    def seek(self, offset: int, whence: int = 0) -> int:
        return self.source.seek(offset, whence)

    def tell(self) -> int:
        return self.source.tell()

    def fileno(self) -> int:
        return self.source.fileno()


def _safe_filename(value: str) -> str:
    name = Path(value).name.strip().rstrip(". ")
    if not name or name in {".", ".."}:
        return "received-file"
    return name[:240]


def _commit_without_overwrite(partial: Path, directory: Path, name: str) -> Path:
    source = Path(name)
    stem = source.stem or "received-file"
    suffix = source.suffix
    for index in range(10_000):
        candidate_name = name if index == 0 else f"{stem} ({index}){suffix}"
        candidate = directory / candidate_name
        try:
            os.link(partial, candidate)
            partial.unlink()
            return candidate
        except FileExistsError:
            continue
        except OSError:
            if candidate.exists():
                continue
            os.replace(partial, candidate)
            return candidate
    raise RuntimeError("Could not choose an available destination filename")


def _response_detail(response: httpx.Response) -> str | None:
    try:
        payload = response.json()
        return str(payload.get("detail")) if payload.get("detail") else None
    except ValueError:
        return None
