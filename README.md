# Spatial Desktop

Spatial Desktop is a Windows virtual clipboard controlled by face identity and hand gestures. It tracks the index fingertip with MediaPipe, recognizes enrolled users with YuNet and SFace, turns a confirmed pinch into a guarded Desktop/Explorer drag, uploads a file when it is intentionally pushed through a screen border, and lets the same person release it onto another enrolled computer.

## Local Run

Run the browser-independent overlay:

```powershell
.\run_overlay.ps1
```

The PySide6 overlay is transparent, borderless, topmost, click-through, restricted to the primary monitor, and refreshed every `33 ms`. Its notification-area menu can hide the overlay, disable gesture dragging, or stop the process cleanly.

For face enrollment and parameter tuning, stop the overlay and run:

```powershell
.\run.ps1
```

Open `http://127.0.0.1:8765`. The browser is a development console; the perception and identity pipeline remains in Python. Do not run both entry points together because only one process can own the camera.

## Two Computers

Both computers must be able to reach one shared transfer URL and must use the same strong token. For a trusted private LAN, the source computer can host the embedded service.

On the source computer, replace the example IP with that computer's LAN address:

```powershell
$env:SPATIAL_TRANSFER_MODE = "host"
$env:SPATIAL_TRANSFER_URL = "http://192.168.1.20:8766"
$env:SPATIAL_TRANSFER_TOKEN = "replace-with-the-same-long-random-secret"
$env:SPATIAL_DEVICE_NAME = "Source laptop"
.\run_overlay.ps1
```

On every destination computer:

```powershell
$env:SPATIAL_TRANSFER_MODE = "client"
$env:SPATIAL_TRANSFER_URL = "http://192.168.1.20:8766"
$env:SPATIAL_TRANSFER_TOKEN = "replace-with-the-same-long-random-secret"
$env:SPATIAL_DEVICE_NAME = "Destination laptop"
.\run_overlay.ps1
```

The host binds the transfer service to `0.0.0.0:8766`; Windows Firewall must permit inbound TCP `8766` on the intended private network. Use an HTTPS URL and a properly secured deployment for cloud or untrusted-network use. Plain HTTP does not protect file contents or bearer credentials in transit.

Enroll the person on one installation first. In shared mode, clients exchange an AES-GCM encrypted normalized SFace centroid, never camera frames. If that person was enrolled separately on another installation, high-confidence duplicate matching creates an identity alias so both profile IDs resolve to the same person's active object.

## Transfer Workflow

1. Select one regular file in Windows Desktop or File Explorer.
2. Pinch and move it through any primary-monitor border with continued outward pressure for about `160 ms`.
3. The native drag is cancelled safely and the exact selected Shell path is streamed to temporary shared storage.
4. Keep the virtual pinch and move to any configured destination computer.
5. That computer recognizes the same profile, checks only that profile's active holding session, and attaches the filename to the virtual fingertip.
6. Open the pinch over an Explorer window to place the file in that folder, or elsewhere to place it on the Windows Desktop.
7. The destination exclusively claims the transfer, streams to a partial file, verifies the declared size and SHA-256, commits with a collision-safe filename, and marks the cloud payload complete.

The receiving path never moves the real Windows mouse. Native input is suppressed while the remote object is attached, so normal mouse use is not disturbed. The overlay shows incoming carry, destination claim, download progress, success ripple, and error states.

## Gesture Behavior

Pinch recognition uses a three-frame rolling median, hysteresis between `0.34` and `0.50`, a `100 ms` grab confirmation, a `140 ms` release confirmation, and a hover-point clutch. Hand loss never creates an implicit drop. Native dragging has emergency mouse-button release on prolonged hand loss, disabling, overlay hiding, and shutdown.

## Transfer Guarantees

- Stable per-Windows-installation device IDs and explicit device registration.
- Bearer authentication on all profile, device, holding, transfer, claim, and content routes.
- One active temporary object per exact profile ID.
- Exclusive destination claim with a `90 s` stale-claim timeout.
- UUID-isolated storage, streamed I/O, a `2 GiB` default limit, and `15 min` expiry.
- Exact byte count and SHA-256 verification before destination completion.
- Atomic partial-file workflow and collision-safe names such as `file (1).ext`.
- Encrypted synchronized face centroids when host/client mode is enabled.

The current shared backend is a single FastAPI process with filesystem storage. It supports real multi-device transfer but is not horizontally distributed. Redis/PostgreSQL, cloud object storage, WebSocket push, liveness detection, per-device certificates, audit logs, folders, and multi-file selection remain production work.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite includes perception, gesture, identity aliasing, native-input safety, edge intent, authenticated API behavior, exclusive claims, receiving-state transitions, and a real Uvicorn two-device HTTP round trip.
