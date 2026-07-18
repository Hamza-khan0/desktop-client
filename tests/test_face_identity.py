import numpy as np
import uuid
from dataclasses import replace

from config.settings import FaceSettings
from face_recognition.matcher import Identity, IdentityStabilizer, ProfileMatcher
from face_recognition.profile_store import ProfileStore
from face_recognition.service import FaceRecognitionService
from identity.holding_manager import HoldingManager
from temporary_transfer.config import TransferConfig
from temporary_transfer.device import DeviceIdentity
from temporary_transfer.identity_sync import IdentityProfileCodec, IdentitySyncAgent, SharedIdentityProfile


def test_profile_embeddings_and_holding_are_keyed_by_profile(tmp_path):
    store = ProfileStore(str(tmp_path / "profiles.sqlite3"))
    first = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    second = np.array([0.9, 0.1, 0.0], dtype=np.float32)
    profile = store.create_profile("Hamza", [first, second], [1.2, 1.1])

    profiles = store.list_profiles()
    assert len(profiles) == 1
    assert profiles[0].sample_count == 2
    indexed, centroids = store.load_centroids()
    assert indexed[0].id == profile.id
    assert np.isclose(np.linalg.norm(centroids[0]), 1.0)

    store.set_holding(profile.id, "presentation.pptx")
    assert store.get_holding(profile.id) == "presentation.pptx"
    assert store.list_profiles()[0].holding_object == "presentation.pptx"
    assert store.clear_holding(profile.id) == "presentation.pptx"
    assert store.delete_profile(profile.id)
    store.close()


def test_matching_stabilization_and_identity_linked_grab(tmp_path):
    store = ProfileStore(str(tmp_path / "profiles.sqlite3"))
    profile = store.create_profile("Sara", [np.array([0.0, 1.0], dtype=np.float32)], [1.0])
    matcher = ProfileMatcher(store, threshold=0.42)
    matched, score = matcher.match(np.array([0.05, 0.99], dtype=np.float32))
    assert matched and matched.id == profile.id
    assert score > 0.9

    stabilizer = IdentityStabilizer(confirmation_frames=2, loss_grace_ms=1000, switch_margin=0.04)
    assert stabilizer.update(matched, score, 100).status == "confirming"
    identity = stabilizer.update(matched, score, 180)
    assert identity.status == "recognized"
    assert stabilizer.update(None, 0.0, 900).status == "cached"
    assert stabilizer.update(None, 0.0, 1300).status == "unknown"

    holding = HoldingManager(store)
    holding.stage("logo.png")
    holding.handle_gesture("grab_confirmed", Identity(profile.id, profile.display_name, 0.8, "recognized"))
    assert store.get_holding(profile.id) == "logo.png"
    holding.handle_gesture("drop_confirmed", Identity(profile.id, profile.display_name, 0.8, "recognized"))
    assert store.get_holding(profile.id) is None

    holding.handle_gesture("grab_confirmed", Identity())
    assert holding.telemetry(None)["pending_identity"]
    holding.reconcile(True, Identity(profile.id, profile.display_name, 0.8, "recognized"))
    assert store.get_holding(profile.id) == "logo.png"
    store.close()


def test_encrypted_shared_profile_links_an_existing_local_identity(tmp_path):
    store = ProfileStore(str(tmp_path / "profiles.sqlite3"))
    local = store.create_profile(
        "Hamza local",
        [np.array([1.0, 0.0, 0.0], dtype=np.float32)],
        [1.0],
    )
    remote_id = str(uuid.uuid4())
    codec = IdentityProfileCodec("a-shared-profile-token")
    encrypted = codec.encrypt(
        SharedIdentityProfile(
            remote_id,
            "Hamza",
            "2026-07-18T00:00:00+00:00",
            np.array([0.999, 0.01, 0.0], dtype=np.float32),
        )
    )
    decoded = codec.decrypt(remote_id, encrypted)
    canonical = store.import_shared_profile(
        decoded.id,
        decoded.display_name,
        decoded.created_at,
        decoded.centroid,
    )

    assert canonical == local.id
    assert set(store.shared_profile_ids(local.id)) == {local.id, remote_id}
    assert len(store.list_profiles()) == 1
    store.close()


class _SharedProfileClient:
    def __init__(self):
        self.envelopes = {}

    def put_identity_profile(self, profile_id, ciphertext, device):
        self.envelopes[profile_id] = {
            "profile_id": profile_id,
            "source_device_id": device.id,
            "ciphertext": ciphertext,
        }

    def list_identity_profiles(self):
        return list(self.envelopes.values())


def test_identity_sync_agent_makes_source_profile_recognizable_on_destination(tmp_path):
    shared_client = _SharedProfileClient()
    config = replace(
        TransferConfig(),
        mode="host",
        auth_token="shared-profile-test-token",
    )
    source_face = FaceRecognitionService(
        replace(FaceSettings(), profile_database_path=str(tmp_path / "source.sqlite3"))
    )
    destination_face = FaceRecognitionService(
        replace(FaceSettings(), profile_database_path=str(tmp_path / "destination.sqlite3"))
    )
    source_profile = source_face.store.create_profile(
        "Hamza",
        [np.array([0.2, 0.8, 0.1], dtype=np.float32)],
        [1.0],
    )
    source = IdentitySyncAgent(
        config,
        DeviceIdentity(str(uuid.uuid4()), "Source"),
        shared_client,
        source_face,
    )
    destination = IdentitySyncAgent(
        config,
        DeviceIdentity(str(uuid.uuid4()), "Destination"),
        shared_client,
        destination_face,
    )
    try:
        source.sync_once()
        destination.sync_once()
        profiles = destination_face.store.list_profiles()
        assert len(profiles) == 1
        assert profiles[0].id == source_profile.id
        matched, score = destination_face.matcher.match(
            np.array([0.2, 0.8, 0.1], dtype=np.float32)
        )
        assert matched and matched.id == source_profile.id
        assert score > 0.99
    finally:
        source_face.store.close()
        destination_face.store.close()
