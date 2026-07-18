from __future__ import annotations

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from desktop_overlay.interaction import DragController, InteractionSnapshot
from desktop_overlay.state import OverlayState
from temporary_transfer.client import (
    DownloadCancelled,
    TemporaryUploadClient,
    UploadCancelled,
)
from temporary_transfer.config import TransferConfig
from temporary_transfer.device import DeviceIdentity
from temporary_transfer.selection import (
    SelectedFile,
    ShellDestinationResolver,
    ShellSelectionResolver,
)


@dataclass(frozen=True)
class EdgeSignal:
    edge: str | None
    progress: float
    triggered: bool


@dataclass(frozen=True)
class TransferSnapshot:
    phase: str = "idle"
    direction: str | None = None
    edge: str | None = None
    edge_progress: float = 0.0
    upload_progress: float = 0.0
    file_name: str | None = None
    transferred_bytes: int = 0
    total_bytes: int = 0
    transfer_id: str | None = None
    actor_profile_id: str | None = None
    local_profile_id: str | None = None
    source_device_name: str | None = None
    destination_path: str | None = None
    anchor_cursor: tuple[float, float] | None = None
    message: str | None = None
    updated_ms: int = 0


class EdgeIntentDetector:
    def __init__(self, config: TransferConfig) -> None:
        self.config = config
        self._edge: str | None = None
        self._started_ms: int | None = None
        self._last_outward_ms: int | None = None
        self._previous: tuple[float, float] | None = None
        self._triggered = False

    def update(
        self,
        dragging: bool,
        cursor: tuple[float, float] | None,
        timestamp_ms: int,
    ) -> EdgeSignal:
        if not dragging or cursor is None:
            self.reset()
            return EdgeSignal(None, 0.0, False)

        edge, distance = _nearest_edge(cursor, self.config.edge_zone)
        if edge is None:
            self._edge = None
            self._started_ms = None
            self._last_outward_ms = None
            self._previous = cursor
            return EdgeSignal(None, 0.0, False)
        if edge != self._edge:
            self._edge = edge
            self._started_ms = None
            self._last_outward_ms = None

        outward = self._previous is not None and _outward_delta(edge, self._previous, cursor) >= 0.0015
        overshoot = _edge_overshoot(edge, cursor) >= self.config.edge_overshoot
        if outward or overshoot:
            self._last_outward_ms = timestamp_ms
            if self._started_ms is None:
                self._started_ms = timestamp_ms

        intent_alive = (
            self._started_ms is not None
            and self._last_outward_ms is not None
            and timestamp_ms - self._last_outward_ms <= self.config.edge_motion_grace_ms
        )
        proximity = max(0.0, min(1.0, 1.0 - distance / self.config.edge_zone)) * 0.2
        progress = proximity
        if intent_alive:
            started_ms = self._started_ms if self._started_ms is not None else timestamp_ms
            elapsed = timestamp_ms - started_ms
            progress = max(proximity, min(1.0, elapsed / max(self.config.edge_confirmation_ms, 1)))
            if progress >= 1.0:
                self._triggered = True
        self._previous = cursor
        return EdgeSignal(edge, progress, self._triggered)

    def reset(self) -> None:
        self._edge = None
        self._started_ms = None
        self._last_outward_ms = None
        self._previous = None
        self._triggered = False


class TransferCoordinator:
    def __init__(
        self,
        config: TransferConfig,
        interaction: DragController,
        resolver: ShellSelectionResolver,
        uploader: TemporaryUploadClient,
        attach_holding: Callable[[str, str], None],
        *,
        device: DeviceIdentity | None = None,
        destination_resolver: ShellDestinationResolver | None = None,
        clear_holding: Callable[[str], object] | None = None,
        identity_keys: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.config = config
        self.interaction = interaction
        self.resolver = resolver
        self.uploader = uploader
        self.attach_holding = attach_holding
        self.clear_holding = clear_holding or (lambda _: None)
        self.identity_keys = identity_keys or (lambda profile_id: [profile_id])
        self.device = device or DeviceIdentity("00000000-0000-0000-0000-000000000000", "Local device")
        self.destination_resolver = destination_resolver
        self.detector = EdgeIntentDetector(config)
        self._snapshot = TransferSnapshot()
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="spatial-transfer")
        self._cancel = threading.Event()
        self._stopped = False
        self._current_profile_id: str | None = None
        self._lookup_inflight = False
        self._next_lookup_ms = 0
        self._status_inflight = False
        self._next_status_ms = 0

    def prepare(self, state: OverlayState, timestamp_ms: int) -> None:
        profile_id = state.identity_profile_id
        with self._lock:
            changed_identity = profile_id != self._current_profile_id
            old_profile_id = self._current_profile_id
            self._current_profile_id = profile_id
            if changed_identity:
                self._next_lookup_ms = 0
            current = self._snapshot

        if changed_identity and current.direction == "incoming" and current.phase in {"checking", "incoming"}:
            if old_profile_id:
                self.clear_holding(old_profile_id)
            self._set_snapshot(TransferSnapshot())
            current = self.snapshot()

        outbound_busy = current.direction == "outbound" and current.phase not in {
            "idle",
            "error",
            "cancelled",
        }
        receiving_busy = current.direction == "incoming" and current.phase in {
            "claiming",
            "downloading",
            "received",
        }
        if profile_id and not outbound_busy and not receiving_busy and timestamp_ms >= self._next_lookup_ms:
            self._schedule_lookup(profile_id, timestamp_ms, show_check=changed_identity)

        current = self.snapshot()
        capture = current.direction == "incoming" and current.phase in {
            "checking",
            "incoming",
            "claiming",
            "downloading",
            "received",
        }
        self.interaction.set_external_capture(capture)

    def update(
        self,
        state: OverlayState,
        interaction: InteractionSnapshot,
        timestamp_ms: int,
    ) -> TransferSnapshot:
        current = self.snapshot()
        if current.direction == "incoming":
            return self._update_incoming(current, state, interaction, timestamp_ms)

        if state.gesture_event == "drop_confirmed" and current.phase in {
            "resolving",
            "uploading",
            "ready",
            "holding",
        }:
            self.cancel("Transfer cancelled")
            return self.snapshot()

        if current.phase in {"resolving", "uploading"}:
            return current
        if current.phase == "ready" and timestamp_ms - current.updated_ms >= 900:
            self._set_snapshot(replace(current, phase="holding", updated_ms=timestamp_ms))
            return self.snapshot()
        if current.phase == "holding":
            self._schedule_outbound_status(current, timestamp_ms)
            return current
        if current.phase == "delivered":
            if timestamp_ms - current.updated_ms >= 1800:
                self._set_snapshot(TransferSnapshot())
            return self.snapshot()
        if current.phase in {"error", "cancelled"}:
            if not state.held and timestamp_ms - current.updated_ms >= 1800:
                self._set_snapshot(TransferSnapshot())
            return self.snapshot()

        signal = self.detector.update(
            interaction.mode == "dragging",
            interaction.edge_cursor,
            timestamp_ms,
        )
        if not signal.triggered:
            phase = "edge_arming" if signal.edge and signal.progress > 0 else "idle"
            self._set_snapshot(
                TransferSnapshot(
                    phase=phase,
                    direction="outbound" if phase != "idle" else None,
                    edge=signal.edge,
                    edge_progress=signal.progress,
                    updated_ms=timestamp_ms,
                )
            )
            return self.snapshot()

        source_hwnd = interaction.source_hwnd
        edge = signal.edge
        self.interaction.handoff_to_transfer()
        self.detector.reset()
        if not state.identity_profile_id:
            self._set_snapshot(
                TransferSnapshot(
                    phase="error",
                    direction="outbound",
                    edge=edge,
                    message="Recognized identity required",
                    updated_ms=timestamp_ms,
                )
            )
            return self.snapshot()

        self._cancel.clear()
        self._set_snapshot(
            TransferSnapshot(
                phase="resolving",
                direction="outbound",
                edge=edge,
                edge_progress=1.0,
                actor_profile_id=state.identity_profile_id,
                local_profile_id=state.identity_profile_id,
                message="Resolving selected file",
                updated_ms=timestamp_ms,
            )
        )
        self._executor.submit(
            self._resolve_and_upload,
            source_hwnd,
            edge,
            state.identity_profile_id,
            state.identity_name or "Recognized user",
        )
        return self.snapshot()

    def snapshot(self) -> TransferSnapshot:
        with self._lock:
            return self._snapshot

    def cancel(self, message: str = "Transfer cancelled") -> None:
        self._cancel.set()
        current = self.snapshot()
        if current.transfer_id and current.direction == "outbound":
            self._executor.submit(self.uploader.delete, current.transfer_id)
        self._set_snapshot(
            replace(current, phase="cancelled", message=message, updated_ms=_now_ms())
        )

    def stop(self) -> None:
        self._stopped = True
        self._cancel.set()
        self.interaction.set_external_capture(False)
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _update_incoming(
        self,
        current: TransferSnapshot,
        state: OverlayState,
        interaction: InteractionSnapshot,
        timestamp_ms: int,
    ) -> TransferSnapshot:
        if current.phase in {"checking", "claiming", "downloading"}:
            return current
        if current.phase == "incoming":
            if state.gesture_event != "drop_confirmed" or interaction.mode != "remote_dropped":
                return current
            if not interaction.enabled or not state.identity_profile_id:
                return current
            identity_keys = self.identity_keys(state.identity_profile_id)
            if current.actor_profile_id not in identity_keys:
                self._set_snapshot(
                    replace(
                        current,
                        phase="error",
                        message="Identity changed before release",
                        updated_ms=timestamp_ms,
                    )
                )
                return self.snapshot()
            cursor = interaction.cursor_override or state.cursor or current.anchor_cursor
            if cursor is None:
                return current
            if self.destination_resolver is None:
                self._set_snapshot(
                    replace(
                        current,
                        phase="error",
                        message="Destination resolver is unavailable",
                        anchor_cursor=cursor,
                        updated_ms=timestamp_ms,
                    )
                )
                return self.snapshot()
            point = self.interaction.backend.screen_point(cursor)
            target_hwnd = self.interaction.backend.window_at(point)
            self._cancel.clear()
            self._set_snapshot(
                replace(
                    current,
                    phase="claiming",
                    anchor_cursor=cursor,
                    message="Securing destination",
                    updated_ms=timestamp_ms,
                )
            )
            self._executor.submit(self._receive_transfer, current, target_hwnd, cursor)
            return self.snapshot()
        if current.phase == "received":
            if not state.held and timestamp_ms - current.updated_ms >= 1800:
                self._set_snapshot(TransferSnapshot())
            return self.snapshot()
        if current.phase in {"error", "cancelled"}:
            if not state.held and timestamp_ms - current.updated_ms >= 2200:
                self._set_snapshot(TransferSnapshot())
            return self.snapshot()
        return current

    def _schedule_lookup(self, profile_id: str, timestamp_ms: int, show_check: bool) -> None:
        with self._lock:
            if self._lookup_inflight or self._stopped:
                return
            self._lookup_inflight = True
            self._next_lookup_ms = timestamp_ms + self.config.remote_poll_ms
            current = self._snapshot
            if show_check and current.phase == "idle":
                self._snapshot = TransferSnapshot(
                    phase="checking",
                    direction="incoming",
                    local_profile_id=profile_id,
                    message="Checking carried objects",
                    updated_ms=timestamp_ms,
                )
        self._executor.submit(self._lookup_remote_holding, profile_id)

    def _lookup_remote_holding(self, local_profile_id: str) -> None:
        result: dict[str, object] | None = None
        error: str | None = None
        try:
            result = self.uploader.lookup_holding(
                self.identity_keys(local_profile_id),
                exclude_device_id=self.device.id,
            )
        except Exception as exc:
            error = str(exc) or "Shared transfer backend is unavailable"

        attach: tuple[str, str] | None = None
        clear = False
        with self._lock:
            self._lookup_inflight = False
            if self._stopped or self._current_profile_id != local_profile_id:
                return
            current = self._snapshot
            if current.direction == "outbound" and current.phase != "idle":
                return
            if error:
                if current.phase == "checking":
                    self._snapshot = TransferSnapshot(
                        phase="error",
                        direction="incoming",
                        local_profile_id=local_profile_id,
                        message=error,
                        updated_ms=_now_ms(),
                    )
                return
            if result:
                file_name = str(result.get("original_name") or "Carried file")
                self._snapshot = TransferSnapshot(
                    phase="incoming",
                    direction="incoming",
                    file_name=file_name,
                    total_bytes=int(result.get("size_bytes") or 0),
                    transfer_id=str(result["id"]),
                    actor_profile_id=str(result.get("matched_profile_id") or result["actor_profile_id"]),
                    local_profile_id=local_profile_id,
                    source_device_name=str(result.get("source_device_name") or "another device"),
                    message="File attached to your hand",
                    updated_ms=_now_ms(),
                )
                attach = (local_profile_id, file_name)
            elif current.phase in {"checking", "incoming"}:
                clear = current.phase == "incoming"
                self._snapshot = TransferSnapshot()
        if attach:
            self.attach_holding(*attach)
        elif clear:
            self.clear_holding(local_profile_id)

    def _schedule_outbound_status(
        self,
        current: TransferSnapshot,
        timestamp_ms: int,
    ) -> None:
        if not current.transfer_id or timestamp_ms < self._next_status_ms:
            return
        with self._lock:
            if self._status_inflight or self._stopped:
                return
            self._status_inflight = True
            self._next_status_ms = timestamp_ms + max(self.config.remote_poll_ms, 250)
        self._executor.submit(self._refresh_outbound_status, current.transfer_id)

    def _refresh_outbound_status(self, transfer_id: str) -> None:
        metadata: dict[str, object] | None = None
        failed = False
        try:
            metadata = self.uploader.metadata(transfer_id)
        except Exception:
            failed = True
        clear_profile_id: str | None = None
        with self._lock:
            self._status_inflight = False
            current = self._snapshot
            if self._stopped or current.transfer_id != transfer_id or current.phase != "holding":
                return
            if failed:
                return
            if metadata and metadata.get("status") == "completed":
                destination_name = str(metadata.get("destination_device_name") or "destination")
                clear_profile_id = current.local_profile_id
                self._snapshot = replace(
                    current,
                    phase="delivered",
                    message=f"Delivered to {destination_name}",
                    updated_ms=_now_ms(),
                )
            elif metadata is None:
                clear_profile_id = current.local_profile_id
                self._snapshot = replace(
                    current,
                    phase="cancelled",
                    message="Transfer expired",
                    updated_ms=_now_ms(),
                )
        if clear_profile_id:
            self.clear_holding(clear_profile_id)

    def _resolve_and_upload(
        self,
        source_hwnd: int | None,
        edge: str | None,
        profile_id: str,
        display_name: str,
    ) -> None:
        try:
            selected = self.resolver.resolve(source_hwnd)
            if selected.size_bytes > self.config.max_file_bytes:
                raise ValueError("File exceeds temporary upload limit")
            self._set_snapshot(
                TransferSnapshot(
                    phase="uploading",
                    direction="outbound",
                    edge=edge,
                    edge_progress=1.0,
                    file_name=selected.name,
                    total_bytes=selected.size_bytes,
                    actor_profile_id=profile_id,
                    local_profile_id=profile_id,
                    message="Uploading temporarily",
                    updated_ms=_now_ms(),
                )
            )
            result = self.uploader.upload(
                selected,
                profile_id,
                display_name,
                self.device,
                lambda sent, total: self._upload_progress(edge, selected, profile_id, sent, total),
                self._cancel,
            )
            if self._cancel.is_set() or self._stopped:
                if result.get("id"):
                    self.uploader.delete(str(result["id"]))
                return
            self.attach_holding(profile_id, selected.name)
            self._set_snapshot(
                TransferSnapshot(
                    phase="ready",
                    direction="outbound",
                    edge=edge,
                    edge_progress=1.0,
                    upload_progress=1.0,
                    file_name=selected.name,
                    transferred_bytes=selected.size_bytes,
                    total_bytes=selected.size_bytes,
                    transfer_id=str(result["id"]),
                    actor_profile_id=profile_id,
                    local_profile_id=profile_id,
                    message="File ready to carry",
                    updated_ms=_now_ms(),
                )
            )
        except UploadCancelled:
            if not self._stopped:
                self._set_snapshot(
                    TransferSnapshot(
                        phase="cancelled",
                        direction="outbound",
                        edge=edge,
                        message="Transfer cancelled",
                        updated_ms=_now_ms(),
                    )
                )
        except Exception as exc:
            if not self._stopped:
                self._set_snapshot(
                    TransferSnapshot(
                        phase="error",
                        direction="outbound",
                        edge=edge,
                        message=str(exc) or "Temporary upload failed",
                        updated_ms=_now_ms(),
                    )
                )

    def _receive_transfer(
        self,
        incoming: TransferSnapshot,
        target_hwnd: int | None,
        cursor: tuple[float, float],
    ) -> None:
        claim_token: str | None = None
        destination: Path | None = None
        try:
            assert self.destination_resolver is not None
            destination_dir = self.destination_resolver.resolve_directory(target_hwnd)
            required = incoming.total_bytes + min(64 * 1024 * 1024, incoming.total_bytes)
            if shutil.disk_usage(destination_dir).free < required:
                raise RuntimeError("The destination does not have enough free space")
            claim = self.uploader.claim(
                str(incoming.transfer_id),
                str(incoming.actor_profile_id),
                self.device,
            )
            claim_token = str(claim["claim_token"])
            self._set_snapshot(
                replace(
                    incoming,
                    phase="downloading",
                    upload_progress=0.0,
                    transferred_bytes=0,
                    anchor_cursor=cursor,
                    message="Receiving file",
                    updated_ms=_now_ms(),
                )
            )
            destination = self.uploader.download(
                claim,
                claim_token,
                self.device,
                destination_dir,
                lambda received, total: self._download_progress(
                    incoming,
                    cursor,
                    received,
                    total,
                ),
                self._cancel,
            )
            self.uploader.complete(str(incoming.transfer_id), claim_token, self.device)
            claim_token = None
            if incoming.local_profile_id:
                self.clear_holding(incoming.local_profile_id)
            self._set_snapshot(
                replace(
                    incoming,
                    phase="received",
                    upload_progress=1.0,
                    transferred_bytes=incoming.total_bytes,
                    destination_path=str(destination),
                    anchor_cursor=cursor,
                    message="File received",
                    updated_ms=_now_ms(),
                )
            )
        except DownloadCancelled:
            if not self._stopped:
                self._set_snapshot(
                    replace(
                        incoming,
                        phase="cancelled",
                        anchor_cursor=cursor,
                        message="Receive cancelled",
                        updated_ms=_now_ms(),
                    )
                )
        except Exception as exc:
            if not self._stopped:
                detail = str(exc) or "Could not receive the carried file"
                if destination is not None:
                    detail = f"Saved locally; cloud completion failed: {destination.name}"
                self._set_snapshot(
                    replace(
                        incoming,
                        phase="error",
                        destination_path=str(destination) if destination else None,
                        anchor_cursor=cursor,
                        message=detail,
                        updated_ms=_now_ms(),
                    )
                )
        finally:
            if claim_token:
                self.uploader.release_claim(str(incoming.transfer_id), claim_token, self.device)

    def _upload_progress(
        self,
        edge: str | None,
        selected: SelectedFile,
        profile_id: str,
        sent: int,
        total: int,
    ) -> None:
        progress = sent / total if total else 1.0
        self._set_snapshot(
            TransferSnapshot(
                phase="uploading",
                direction="outbound",
                edge=edge,
                edge_progress=1.0,
                upload_progress=max(0.0, min(1.0, progress)),
                file_name=selected.name,
                transferred_bytes=sent,
                total_bytes=total,
                actor_profile_id=profile_id,
                local_profile_id=profile_id,
                message="Uploading temporarily",
                updated_ms=_now_ms(),
            )
        )

    def _download_progress(
        self,
        incoming: TransferSnapshot,
        cursor: tuple[float, float],
        received: int,
        total: int,
    ) -> None:
        progress = received / total if total else 1.0
        self._set_snapshot(
            replace(
                incoming,
                phase="downloading",
                upload_progress=max(0.0, min(1.0, progress)),
                transferred_bytes=received,
                total_bytes=total,
                anchor_cursor=cursor,
                message="Receiving file",
                updated_ms=_now_ms(),
            )
        )

    def _set_snapshot(self, snapshot: TransferSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot


def _nearest_edge(cursor: tuple[float, float], zone: float) -> tuple[str | None, float]:
    x, y = cursor
    distances = {"left": x, "right": 1.0 - x, "top": y, "bottom": 1.0 - y}
    edge = min(distances, key=distances.get)
    distance = distances[edge]
    return (edge, max(0.0, distance)) if distance <= zone else (None, distance)


def _outward_delta(edge: str, previous: tuple[float, float], current: tuple[float, float]) -> float:
    if edge == "left":
        return previous[0] - current[0]
    if edge == "right":
        return current[0] - previous[0]
    if edge == "top":
        return previous[1] - current[1]
    return current[1] - previous[1]


def _edge_overshoot(edge: str, cursor: tuple[float, float]) -> float:
    if edge == "left":
        return -cursor[0]
    if edge == "right":
        return cursor[0] - 1.0
    if edge == "top":
        return -cursor[1]
    return cursor[1] - 1.0


def _now_ms() -> int:
    return time.monotonic_ns() // 1_000_000
