import hashlib
import socket
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from temporary_transfer.backend import LocalTransferServer, create_transfer_app
from temporary_transfer.client import TemporaryUploadClient
from temporary_transfer.config import TransferConfig
from temporary_transfer.coordinator import EdgeIntentDetector
from temporary_transfer.coordinator import TransferCoordinator
from temporary_transfer.device import DeviceIdentity
from temporary_transfer.selection import SelectedFile
from desktop_overlay.interaction import InteractionSnapshot
from desktop_overlay.state import OverlayState


SOURCE_DEVICE_ID = "4e19f29a-1d85-49ff-98f6-1794d7ade083"
DESTINATION_DEVICE_ID = "059efb79-330f-40b7-82f3-bbae5d92bcce"


@pytest.mark.parametrize(
    ("edge", "approach", "border", "outside"),
    [
        ("left", (0.08, 0.5), (0.02, 0.5), (-0.02, 0.5)),
        ("right", (0.92, 0.5), (0.98, 0.5), (1.02, 0.5)),
        ("top", (0.5, 0.08), (0.5, 0.02), (0.5, -0.02)),
        ("bottom", (0.5, 0.92), (0.5, 0.98), (0.5, 1.02)),
    ],
)
def test_edge_intent_requires_continued_outward_pressure(edge, approach, border, outside):
    config = replace(TransferConfig(), edge_confirmation_ms=100, edge_motion_grace_ms=140)
    detector = EdgeIntentDetector(config)

    detector.update(True, approach, 0)
    entering = detector.update(True, border, 10)
    triggered = detector.update(True, outside, 111)

    assert entering.edge == edge
    assert not entering.triggered
    assert triggered.edge == edge
    assert triggered.progress == 1.0
    assert triggered.triggered


def test_parallel_motion_along_edge_does_not_trigger_outbound_intent():
    detector = EdgeIntentDetector(replace(TransferConfig(), edge_confirmation_ms=80))

    detector.update(True, (0.02, 0.30), 0)
    detector.update(True, (0.02, 0.45), 100)
    result = detector.update(True, (0.02, 0.60), 200)

    assert result.edge == "left"
    assert not result.triggered
    assert result.progress < 1.0


def test_temporary_upload_round_trip_and_delete(tmp_path):
    config = replace(TransferConfig(), storage_dir=tmp_path / "uploads", ttl_seconds=900)
    payload = b"spatial-transfer-payload" * 64
    with TestClient(create_transfer_app(config)) as client:
        response = client.post(
            "/api/transfers",
            data={
                "actor_profile_id": "profile-123",
                "actor_display_name": "Hamza",
                "source_device_id": SOURCE_DEVICE_ID,
                "source_device_name": "Source laptop",
            },
            files={"file": ("demo.txt", payload, "text/plain")},
        )
        assert response.status_code == 201
        transfer = response.json()
        assert transfer["original_name"] == "demo.txt"
        assert transfer["size_bytes"] == len(payload)
        assert transfer["sha256"] == hashlib.sha256(payload).hexdigest()
        assert transfer["status"] == "holding"

        metadata = client.get(f"/api/transfers/{transfer['id']}")
        holding = client.get("/api/holding/profile-123")
        assert metadata.status_code == 200
        assert holding.json()["id"] == transfer["id"]
        assert client.get(f"/api/transfers/{transfer['id']}/content").status_code == 409

        claim = client.post(
            f"/api/transfers/{transfer['id']}/claim",
            json={
                "device_id": DESTINATION_DEVICE_ID,
                "device_name": "Destination laptop",
                "actor_profile_id": "profile-123",
            },
        ).json()
        claimed_metadata = client.get(f"/api/transfers/{transfer['id']}").json()
        assert "claim_token" not in claimed_metadata
        content = client.get(
            f"/api/transfers/{transfer['id']}/content",
            headers={
                "X-Spatial-Claim": claim["claim_token"],
                "X-Spatial-Device": DESTINATION_DEVICE_ID,
            },
        )
        assert content.content == payload

        completed = client.post(
            f"/api/transfers/{transfer['id']}/complete",
            json={
                "device_id": DESTINATION_DEVICE_ID,
                "claim_token": claim["claim_token"],
            },
        )
        assert completed.json()["status"] == "completed"
        repeated = client.post(
            f"/api/transfers/{transfer['id']}/complete",
            json={
                "device_id": DESTINATION_DEVICE_ID,
                "claim_token": claim["claim_token"],
            },
        )
        assert repeated.status_code == 200
        assert "completed_claim_digest" not in repeated.json()
        assert client.get("/api/holding/profile-123").status_code == 404

        deleted = client.delete(f"/api/transfers/{transfer['id']}")
        assert deleted.json() == {"deleted": True}
        assert client.get(f"/api/transfers/{transfer['id']}").status_code == 404


def test_temporary_upload_rejects_oversized_file_without_residue(tmp_path):
    config = replace(TransferConfig(), storage_dir=tmp_path / "uploads", max_file_bytes=8)
    with TestClient(create_transfer_app(config)) as client:
        response = client.post(
            "/api/transfers",
            data={
                "actor_profile_id": "profile-123",
                "actor_display_name": "Hamza",
                "source_device_id": SOURCE_DEVICE_ID,
                "source_device_name": "Source laptop",
            },
            files={"file": ("too-large.bin", b"123456789", "application/octet-stream")},
        )

    assert response.status_code == 413
    assert list(config.storage_dir.iterdir()) == []


def test_transfer_id_validation_prevents_storage_path_escape(tmp_path):
    config = replace(TransferConfig(), storage_dir=tmp_path / "uploads")
    with TestClient(create_transfer_app(config)) as client:
        response = client.get("/api/transfers/not-a-uuid")

    assert response.status_code == 404


class _FakeInteraction:
    def __init__(self):
        self.handoffs = 0
        self.external_capture = False
        self.backend = _FakePointerBackend()

    def handoff_to_transfer(self):
        self.handoffs += 1

    def set_external_capture(self, enabled):
        self.external_capture = enabled


class _FakePointerBackend:
    def screen_point(self, cursor):
        return round(cursor[0] * 1000), round(cursor[1] * 800)

    def window_at(self, point):
        return 9001


class _FakeResolver:
    def __init__(self, selected):
        self.selected = selected
        self.source_hwnd = None

    def resolve(self, source_hwnd):
        self.source_hwnd = source_hwnd
        return self.selected


class _FakeUploader:
    def __init__(self):
        self.deleted = []

    def upload(self, selected, profile_id, display_name, device, progress, cancel):
        progress(selected.size_bytes, selected.size_bytes)
        return {"id": "6eca85e4-d349-45f9-bb5e-496f1ec3cb4a"}

    def delete(self, transfer_id):
        self.deleted.append(transfer_id)


def test_edge_handoff_resolves_uploads_and_attaches_file_to_profile(tmp_path):
    path = tmp_path / "presentation.pptx"
    path.write_bytes(b"deck")
    selected = SelectedFile(path, path.name, 4, "application/octet-stream", path.stat().st_mtime)
    interaction = _FakeInteraction()
    resolver = _FakeResolver(selected)
    uploader = _FakeUploader()
    attached = []
    config = replace(TransferConfig(), edge_confirmation_ms=100, edge_motion_grace_ms=150)
    coordinator = TransferCoordinator(config, interaction, resolver, uploader, lambda *args: attached.append(args))
    state = OverlayState.from_telemetry(
        {
            "primary_hand": {"cursor": [0.02, 0.5], "unclamped_cursor": [0.02, 0.5]},
            "gesture": {"state": "holding", "held": True, "hand_visible": True},
            "face": {"identity": {"profile_id": "profile-1", "display_name": "Hamza", "status": "recognized"}},
        }
    )

    try:
        coordinator.update(state, InteractionSnapshot("dragging", True, True, edge_cursor=(0.08, 0.5), source_hwnd=42), 0)
        coordinator.update(state, InteractionSnapshot("dragging", True, True, edge_cursor=(0.02, 0.5), source_hwnd=42), 10)
        coordinator.update(state, InteractionSnapshot("dragging", True, True, edge_cursor=(-0.02, 0.5), source_hwnd=42), 111)
        deadline = time.time() + 2
        while coordinator.snapshot().phase not in {"ready", "error"} and time.time() < deadline:
            time.sleep(0.01)

        snapshot = coordinator.snapshot()
        assert interaction.handoffs == 1
        assert resolver.source_hwnd == 42
        assert snapshot.phase == "ready"
        assert snapshot.file_name == "presentation.pptx"
        assert snapshot.upload_progress == 1.0
        assert attached == [("profile-1", "presentation.pptx")]
    finally:
        coordinator.stop()


def test_shared_routes_require_the_configured_token(tmp_path):
    config = replace(
        TransferConfig(),
        storage_dir=tmp_path / "uploads",
        auth_token="a-secure-test-token",
    )
    with TestClient(create_transfer_app(config)) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/devices").status_code == 401
        authorized = client.get(
            "/api/devices",
            headers={"Authorization": "Bearer a-secure-test-token"},
        )
        assert authorized.status_code == 200


def test_only_one_destination_can_claim_a_transfer(tmp_path):
    config = replace(TransferConfig(), storage_dir=tmp_path / "uploads")
    third_device = str(uuid.uuid4())
    with TestClient(create_transfer_app(config)) as client:
        transfer = client.post(
            "/api/transfers",
            data={
                "actor_profile_id": "profile-123",
                "actor_display_name": "Hamza",
                "source_device_id": SOURCE_DEVICE_ID,
                "source_device_name": "Source laptop",
            },
            files={"file": ("demo.txt", b"payload", "text/plain")},
        ).json()
        first = client.post(
            f"/api/transfers/{transfer['id']}/claim",
            json={
                "device_id": DESTINATION_DEVICE_ID,
                "device_name": "Destination laptop",
                "actor_profile_id": "profile-123",
            },
        )
        second = client.post(
            f"/api/transfers/{transfer['id']}/claim",
            json={
                "device_id": third_device,
                "device_name": "Third laptop",
                "actor_profile_id": "profile-123",
            },
        )
        assert first.status_code == 200
        assert second.status_code == 409


class _IncomingUploader:
    def __init__(self, destination: Path):
        self.destination = destination
        self.completed = []

    def lookup_holding(self, profile_ids, exclude_device_id=None):
        assert "profile-remote" in profile_ids
        return {
            "id": "d1e67f3a-720c-4768-8465-dd63cecc37bc",
            "actor_profile_id": "profile-remote",
            "matched_profile_id": "profile-remote",
            "source_device_id": SOURCE_DEVICE_ID,
            "source_device_name": "Source laptop",
            "original_name": "handoff.txt",
            "size_bytes": 7,
            "sha256": hashlib.sha256(b"payload").hexdigest(),
        }

    def claim(self, transfer_id, profile_id, device):
        return {
            "id": transfer_id,
            "actor_profile_id": profile_id,
            "original_name": "handoff.txt",
            "size_bytes": 7,
            "sha256": hashlib.sha256(b"payload").hexdigest(),
            "claim_token": "claim-token",
        }

    def download(self, metadata, claim_token, device, destination_dir, progress, cancel):
        path = destination_dir / "handoff.txt"
        path.write_bytes(b"payload")
        progress(7, 7)
        return path

    def complete(self, transfer_id, claim_token, device):
        self.completed.append((transfer_id, device.id))

    def release_claim(self, transfer_id, claim_token, device):
        raise AssertionError("A successful receive must not release its claim")

    def delete(self, transfer_id):
        pass


class _DestinationResolver:
    def __init__(self, destination):
        self.destination = destination
        self.hwnd = None

    def resolve_directory(self, hwnd):
        self.hwnd = hwnd
        return self.destination


def test_remote_holding_attaches_and_release_places_file(tmp_path):
    interaction = _FakeInteraction()
    uploader = _IncomingUploader(tmp_path)
    destination = _DestinationResolver(tmp_path)
    attached = []
    cleared = []
    coordinator = TransferCoordinator(
        replace(TransferConfig(), remote_poll_ms=100),
        interaction,
        _FakeResolver(None),
        uploader,
        lambda *args: attached.append(args),
        device=DeviceIdentity(DESTINATION_DEVICE_ID, "Destination laptop"),
        destination_resolver=destination,
        clear_holding=lambda profile_id: cleared.append(profile_id),
        identity_keys=lambda profile_id: [profile_id, "profile-remote"],
    )
    recognized = OverlayState.from_telemetry(
        {
            "primary_hand": {"cursor": [0.4, 0.6]},
            "gesture": {"state": "holding", "held": True, "hand_visible": True},
            "face": {
                "identity": {
                    "profile_id": "profile-local",
                    "display_name": "Hamza",
                    "status": "recognized",
                }
            },
        }
    )
    try:
        coordinator.prepare(recognized, 1000)
        deadline = time.time() + 2
        while coordinator.snapshot().phase not in {"incoming", "error"} and time.time() < deadline:
            time.sleep(0.01)
        assert coordinator.snapshot().phase == "incoming"
        assert interaction.external_capture
        assert attached == [("profile-local", "handoff.txt")]

        released = OverlayState.from_telemetry(
            {
                "primary_hand": {"cursor": [0.45, 0.65]},
                "gesture": {
                    "state": "cooldown",
                    "event": "drop_confirmed",
                    "held": False,
                    "hand_visible": True,
                },
                "face": {
                    "identity": {
                        "profile_id": "profile-local",
                        "display_name": "Hamza",
                        "status": "recognized",
                    }
                },
            }
        )
        coordinator.update(
            released,
            InteractionSnapshot("remote_dropped", True, False, cursor_override=(0.45, 0.65)),
            1200,
        )
        deadline = time.time() + 2
        while coordinator.snapshot().phase not in {"received", "error"} and time.time() < deadline:
            time.sleep(0.01)

        snapshot = coordinator.snapshot()
        assert snapshot.phase == "received"
        assert Path(snapshot.destination_path).read_bytes() == b"payload"
        assert destination.hwnd == 9001
        assert uploader.completed == [(snapshot.transfer_id, DESTINATION_DEVICE_ID)]
        assert cleared == ["profile-local"]
    finally:
        coordinator.stop()


def test_real_two_device_http_round_trip_is_verified_and_completed(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = replace(
        TransferConfig(),
        backend_url=f"http://127.0.0.1:{port}",
        bind_port=port,
        auth_token="two-device-test-token",
        storage_dir=tmp_path / "uploads",
    )
    server = LocalTransferServer(config)
    client = TemporaryUploadClient(config)
    source = DeviceIdentity(SOURCE_DEVICE_ID, "Source laptop")
    destination = DeviceIdentity(DESTINATION_DEVICE_ID, "Destination laptop")
    payload = b"verified-cross-device-payload" * 4096
    source_path = tmp_path / "source" / "handoff.bin"
    source_path.parent.mkdir()
    source_path.write_bytes(payload)
    selected = SelectedFile(
        source_path,
        source_path.name,
        len(payload),
        "application/octet-stream",
        source_path.stat().st_mtime,
    )
    receive_dir = tmp_path / "received"
    progress = []
    server.start()
    try:
        client.register_device(source)
        client.register_device(destination)
        uploaded = client.upload(
            selected,
            "profile-123",
            "Hamza",
            source,
            lambda sent, total: progress.append((sent, total)),
            threading.Event(),
        )
        holding = client.lookup_holding(["profile-123"], exclude_device_id=destination.id)
        assert holding and holding["id"] == uploaded["id"]
        claim = client.claim(uploaded["id"], "profile-123", destination)
        received = client.download(
            claim,
            str(claim["claim_token"]),
            destination,
            receive_dir,
            lambda *_: None,
            threading.Event(),
        )
        client.complete(uploaded["id"], str(claim["claim_token"]), destination)

        assert received.read_bytes() == payload
        assert progress[-1] == (len(payload), len(payload))
        assert client.lookup_holding(["profile-123"]) is None
        assert not (config.storage_dir / uploaded["id"] / "payload").exists()
    finally:
        server.stop()
