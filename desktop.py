from __future__ import annotations

import signal
import sys

from PySide6.QtCore import QLockFile, QStandardPaths, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from camera.camera_manager import PipelineService
from config.settings import AppSettings
from desktop_overlay.interaction import DragController, Win32PointerBackend
from desktop_overlay.window import CursorOverlay, OverlayTray
from temporary_transfer.backend import LocalTransferServer
from temporary_transfer.client import TemporaryUploadClient
from temporary_transfer.config import TransferConfig
from temporary_transfer.coordinator import TransferCoordinator
from temporary_transfer.device import load_device_identity
from temporary_transfer.identity_sync import IdentitySyncAgent
from temporary_transfer.selection import ShellDestinationResolver, ShellSelectionResolver


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Spatial Desktop")
    app.setOrganizationName("Spatial Desktop")
    app.setQuitOnLastWindowClosed(False)

    lock_path = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.TempLocation)
    lock = QLockFile(f"{lock_path}/spatial-desktop-overlay.lock")
    lock.setStaleLockTime(0)
    if not lock.tryLock(100):
        QMessageBox.information(None, "Spatial Desktop", "The desktop overlay is already running.")
        return 1

    try:
        transfer_config = TransferConfig.from_environment()
    except ValueError as exc:
        QMessageBox.critical(None, "Spatial Desktop", str(exc))
        lock.unlock()
        return 1

    service = PipelineService(AppSettings())
    device = load_device_identity()
    transfer_client = TemporaryUploadClient(transfer_config)
    transfer_server = LocalTransferServer(transfer_config) if transfer_config.uses_embedded_backend else None
    identity_sync: IdentitySyncAgent | None = None
    try:
        if transfer_server:
            transfer_server.start()
        transfer_client.register_device(device)
        service.start()
        if transfer_config.profile_sync_enabled:
            identity_sync = IdentitySyncAgent(
                transfer_config,
                device,
                transfer_client,
                service.pipeline.face,
            )
            identity_sync.sync_once()
        if identity_sync:
            identity_sync.start()
    except Exception as exc:
        if identity_sync:
            identity_sync.stop()
        service.stop()
        if transfer_server:
            transfer_server.stop()
        QMessageBox.critical(None, "Spatial Desktop", str(exc) or "Spatial Desktop could not start")
        lock.unlock()
        return 1

    interaction = DragController(Win32PointerBackend())
    transfer = TransferCoordinator(
        transfer_config,
        interaction,
        ShellSelectionResolver(),
        transfer_client,
        lambda profile_id, label: service.pipeline.attach_uploaded_object(profile_id, label),
        device=device,
        destination_resolver=ShellDestinationResolver(),
        clear_holding=lambda profile_id: service.pipeline.clear_uploaded_object(profile_id),
        identity_keys=lambda profile_id: service.pipeline.shared_profile_ids(profile_id),
    )
    overlay = CursorOverlay(lambda: service.pipeline.telemetry(), interaction, transfer)

    stopping = False

    def shutdown() -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        if identity_sync:
            identity_sync.stop()
        transfer.stop()
        interaction.stop()
        overlay.hide()
        service.stop()
        if transfer_server:
            transfer_server.stop()
        lock.unlock()
        app.quit()

    tray = OverlayTray(overlay, interaction, shutdown)
    tray.show()
    overlay.show()

    signal.signal(signal.SIGINT, lambda *_: shutdown())
    signal.signal(signal.SIGTERM, lambda *_: shutdown())
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(500)

    exit_code = app.exec()
    shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
