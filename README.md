# Spatial Desktop

**A Windows overlay that lets you pinch a file, push it off the edge of the screen, and drop it on another enrolled computer that recognises your face.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-5C3EE8?logo=opencv&logoColor=white)
![PySide6](https://img.shields.io/badge/PySide6-overlay-41CD52?logo=qt&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-transfer%20service-009688?logo=fastapi&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6)

**Contents:** [Why](#why-this-exists) · [Features](#what-it-does) · [Architecture](#architecture) · [Vision pipeline](#vision-pipeline) · [Communication](#how-the-components-communicate) · [Stack](#tech-stack) · [Decisions](#engineering-decisions-worth-noting) · [Setup](#getting-started) · [Testing](#testing) · [Status](#status-and-limitations)

## Why this exists

Moving one file between two nearby computers usually means a USB stick, a chat message or a cloud folder. Spatial Desktop is a proof of concept for a more physical alternative: a virtual clipboard that belongs to a person rather than a machine. A webcam tracks the hand, face recognition decides whose clipboard it is, and a small HTTP service holds the file while the person walks over.

## What it does

- Draws a transparent, click-through cursor that follows the index fingertip.
- Turns a confirmed pinch into a real Windows drag on the Desktop or in File Explorer.
- Detects a deliberate push through a screen border and uploads the one selected file.
- Links the carried file to the recognised face profile, so different people can carry different files.
- Shows the waiting file on another enrolled computer and saves it where the pinch is released.
- Verifies size and SHA-256 before the file appears at its destination.
- Includes a browser console for face enrolment, calibration and live tuning.

## Architecture

```mermaid
flowchart TB
    CAM["Webcam"]
    subgraph PC["desktop.py process"]
        PIPE["CameraPipeline thread"]
        HAND["MediaPipeHandTracker<br/>and GestureEngine"]
        FACE["FaceRecognitionService thread"]
        TEL["Telemetry snapshot"]
        OVER["CursorOverlay<br/>Qt main thread"]
        DRAG["DragController"]
        COORD["TransferCoordinator<br/>2 worker threads"]
        SYNC["Identity sync thread"]
        DB[("SQLite profiles")]
    end
    WIN["Windows input and Shell"]
    API["FastAPI transfer service<br/>port 8766"]
    STORE[("Temporary files<br/>and JSON manifests")]
    OTHER["Another computer<br/>running desktop.py"]

    CAM --> PIPE
    PIPE --> HAND
    PIPE -->|"queue of one frame"| FACE
    FACE <--> DB
    HAND --> TEL
    FACE --> TEL
    TEL -->|"polled every 33 ms"| OVER
    OVER --> DRAG
    OVER --> COORD
    DRAG --> WIN
    COORD --> WIN
    COORD <-->|"HTTP"| API
    SYNC <-->|"encrypted profiles over HTTP"| API
    SYNC --> DB
    API --> STORE
    OTHER <-->|"HTTP"| API
```

There are two entry points. [`desktop.py`](desktop.py) runs the overlay and file transfer. [`app.py`](app.py) runs the browser console on port 8765. Both own the camera, so run only one at a time.

## Vision pipeline

**Hands**

1. OpenCV captures 640 × 480 frames at a 30 FPS target and mirrors them.
2. MediaPipe Hand Landmarker returns 21 landmarks in video mode on the CPU.
3. A One Euro filter smooths the index fingertip, and `CursorMapper` maps it to the screen using a region of interest or a four-corner calibration.
4. Pinch distance passes through a three-frame rolling median.
5. `GestureEngine` applies two thresholds: a pinch starts at 0.34 and releases at 0.50. A grab must last 100 ms and a release 140 ms.

**Faces**

1. Every second frame is offered to a separate thread.
2. YuNet detects faces, and the largest confident face becomes the primary one.
3. SFace produces an embedding, which is compared with stored profile averages by cosine similarity (threshold 0.42).
4. `IdentityStabilizer` requires two matching results, keeps an identity through a 1.2-second loss, and resists switching between people.

Enrolment averages five samples that pass size and sharpness checks. Profiles are kept in a local SQLite database, and camera frames are not saved.

## How the components communicate

There are no AI agents here. The vision models run inside a fixed pipeline, and the rest is ordinary code. (`IdentitySyncAgent` in the source is a background synchronisation thread.)

| Component | Job | Receives | Produces | Hands off to |
| --- | --- | --- | --- | --- |
| [`CameraPipeline`](camera/camera_manager.py) | Main vision loop | Camera frames | Telemetry dictionary, JPEG preview | Overlay or web console |
| [`GestureEngine`](hand_tracking/gesture_engine.py) | Pinch state machine | `HandObservation` | `GestureSnapshot`, for example `grab_confirmed` | `HoldingManager`, telemetry |
| [`FaceRecognitionService`](face_recognition/service.py) | Detect and identify | Latest frame | `Identity` and face snapshot | Pipeline |
| [`HoldingManager`](identity/holding_manager.py) | Link held object to a profile | Gesture event, identity | `holding_sessions` row | Telemetry |
| [`CursorOverlay`](desktop_overlay/window.py) | Draw and coordinate | Telemetry | `OverlayState` | Drag controller, coordinator |
| [`DragController`](desktop_overlay/interaction.py) | Guarded mouse drag | `OverlayState` | Windows input, `InteractionSnapshot` | Coordinator |
| [`TransferCoordinator`](temporary_transfer/coordinator.py) | Send and receive states | Overlay and drag state | `TransferSnapshot`, HTTP jobs | Transfer client |
| [Transfer service](temporary_transfer/backend.py) | Hold files and grant claims | HTTP requests | Payload and `manifest.json` | Destination computer |

### Inside one computer

- **Shared snapshot.** The camera thread publishes telemetry under a `threading.Condition`. The Qt timer copies it every 33 ms, so drawing never waits for inference.
- **Latest frame wins.** The face thread reads a `queue.Queue(maxsize=1)`. A full queue drops the old frame, which keeps identity checks current instead of building a backlog.
- **Background transfers.** Shell lookup, upload, polling and download run in a two-worker `ThreadPoolExecutor`. Results return through a locked, immutable `TransferSnapshot`.
- **Browser console.** [`app.py`](app.py) sends telemetry as server-sent events every 100 ms and the preview as MJPEG.

### Between computers

Computers communicate only through the transfer service. Each one polls for files held by the recognised profile, every 250 ms by default.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/devices/register` | Announce a computer |
| `PUT` and `GET /api/identity-profiles` | Exchange encrypted face profiles (`PUT` takes a profile ID in the path) |
| `POST /api/transfers` | Stream a file into temporary storage |
| `GET /api/holding/{profile_id}` | Find the file a person is carrying |
| `POST /api/transfers/{id}/claim` | Reserve the file for one destination |
| `GET /api/transfers/{id}/content` | Download with the claim token |
| `POST /api/transfers/{id}/complete` or `/release-claim` | Finish, or return it to `holding` |

```mermaid
sequenceDiagram
    actor Person
    participant A as Source computer
    participant S as Transfer service
    participant B as Destination computer

    Person->>A: Pinch selected file and push past the edge
    A->>A: Confirm 160 ms of outward movement
    A->>A: Cancel native drag and read the Shell selection
    A->>S: POST /api/transfers with file and profile ID
    S-->>A: Manifest with status holding
    Person->>B: Walk over and face the camera
    B->>B: Recognise the profile
    B->>S: GET /api/holding/profile_id
    S-->>B: File name, size and source device
    Person->>B: Pinch, then release over a folder
    B->>S: POST claim
    S-->>B: One-time claim token
    B->>S: GET content with claim headers
    B->>B: Check size and SHA-256, then commit the file
    B->>S: POST complete
    S->>S: Delete the payload
    A->>S: Poll metadata
    S-->>A: completed
```

### Failure handling

- Losing sight of the hand never counts as a drop. During a native drag, 900 ms without a hand releases the mouse button.
- Only one destination can hold a claim. A stale claim returns to `holding` after 90 seconds.
- Uploads and completion calls are retried once after a connection error.
- Downloads go to a partial file first. Name clashes become `file (1).ext`.
- Transfers expire after 15 minutes, and a new upload replaces that person's previous one.
- Releasing the pinch in view of the source camera cancels the outgoing transfer.

## Tech stack

| Layer | Technology | Used for |
| --- | --- | --- |
| Hand tracking | MediaPipe Tasks | 21-point hand landmarks |
| Face recognition | OpenCV YuNet and SFace | Detection and embeddings |
| Camera and drawing | OpenCV, NumPy | Capture, smoothing inputs, preview |
| Overlay | PySide6 | Transparent window and tray menu |
| Windows integration | `ctypes`, pywin32 | Mouse input and Explorer selection |
| Services | FastAPI, Uvicorn | Transfer API and browser console |
| HTTP client | httpx | Streaming uploads and downloads |
| Storage | SQLite, JSON files | Profiles, manifests, devices |
| Profile encryption | `cryptography` (AES-GCM) | Face profiles sent between computers |
| Console | HTML, CSS, JavaScript | Enrolment and tuning |

## Engineering decisions worth noting

1. **Two thresholds and timed confirmation.** Separate start and release distances stop a trembling pinch from flickering between grab and drop.
2. **Relative "clutch" movement.** The cursor locks to the point where the pinch began, so closing the fingers does not shift the target off the file.
3. **Intent, not proximity, at the edge.** Being near a border is not enough. The hand must keep pushing outward, and moving along the edge does not trigger an upload.
4. **Claim, verify, complete.** The service keeps the payload until the destination confirms a verified copy, which avoids losing the file if a download fails.
5. **Share embeddings, not images.** Computers exchange an encrypted average embedding. Matching profiles enrolled separately are joined through an alias table.

## Project structure

```text
app.py                  Browser console (port 8765)
desktop.py              Overlay and transfer entry point
camera/                 Capture loop and telemetry
hand_tracking/          MediaPipe wrapper, filters, calibration, gestures
face_recognition/       Detection, matching, SQLite profile store
identity/               Links held objects to profiles
desktop_overlay/        Qt window, overlay state, Windows drag control
temporary_transfer/     Service, client, coordinator, identity sync
config/settings.py      Vision and gesture settings
web/static/             Browser console
tests/                  Pytest suites
run.ps1, run_overlay.ps1
```

## Getting started

### Prerequisites

- Windows 10 or 11 with a webcam
- Python 3.10 or newer, in a version supported by MediaPipe 0.10
- Internet access on the first run, to install packages and download the two face models

### 1. Enrol a face

```powershell
git clone https://github.com/Hamza-khan0/desktop-client.git
cd desktop-client
.\run.ps1
```

The script creates `.venv`, installs the requirements and starts the console. Open `http://127.0.0.1:8765`, enter a name and choose **Enroll**. Then stop it with `Ctrl+C`.

### 2. Run the overlay

```powershell
.\run_overlay.ps1
```

Use the tray icon to hide the cursor, disable pinch dragging or quit.

### 3. Connect two computers

On the computer that hosts the transfer service (replace the example address and token):

```powershell
$env:SPATIAL_TRANSFER_MODE = "host"
$env:SPATIAL_TRANSFER_URL = "http://192.168.1.20:8766"
$env:SPATIAL_TRANSFER_TOKEN = "replace-with-a-long-random-secret"
$env:SPATIAL_DEVICE_NAME = "Source laptop"
.\run_overlay.ps1
```

On each other computer, use the same URL and token, a different device name, and `SPATIAL_TRANSFER_MODE = "client"`. The host's firewall must allow inbound TCP 8766 on the private network.

### Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `SPATIAL_TRANSFER_MODE` | `local`, `host` or `client` | `local` |
| `SPATIAL_TRANSFER_URL` | Transfer service address | `http://127.0.0.1:8766` |
| `SPATIAL_TRANSFER_TOKEN` | Shared secret, at least 16 characters | Required for `host` and `client` |
| `SPATIAL_DEVICE_NAME` | Name shown to other computers | Windows computer name |
| `SPATIAL_TRANSFER_BIND_HOST`, `SPATIAL_TRANSFER_BIND_PORT` | Listening address | Loopback, or all interfaces in `host`; port from the URL |
| `SPATIAL_TRANSFER_STORAGE` | Temporary file directory | `data/temporary_uploads` |
| `SPATIAL_TRANSFER_TTL_SECONDS` | Transfer lifetime | `900` |
| `SPATIAL_TRANSFER_CLAIM_TTL_SECONDS` | Claim lifetime | `90` |
| `SPATIAL_TRANSFER_MAX_BYTES` | Maximum file size | 2 GiB |
| `SPATIAL_TRANSFER_POLL_MS` | Polling interval | `250` |
| `SPATIAL_PROFILE_SYNC_SECONDS` | Profile sync interval | `10` |

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suites cover filters, gestures, drag safety, edge intent, identity matching, encrypted profile sync, exclusive claims and a two-device HTTP round trip against a real Uvicorn server. They do not exercise a live camera or measure recognition accuracy.

## Status and limitations

This is a proof of concept, not a secure file-sharing product.

- **Face recognition is convenience, not security.** There is no liveness detection, so a photograph may be accepted. No accuracy evaluation is included.
- **Use a trusted private network.** Plain HTTP exposes file contents and the token. The profile encryption key is derived from that same token, so use HTTPS on any other network.
- **Biometric data is stored locally.** Face embeddings in the SQLite database are not encrypted at rest. Enrol people only with their consent, and keep `data/` out of version control.
- **One regular file at a time.** Folders and multiple selection are not supported, and only the primary monitor is used.
- **Slow transfers can outlive a claim.** Claims are not renewed, so a download longer than 90 seconds may save the file but fail to mark it complete.
- **Gesture events are sampled, not queued.** An event lasts one camera frame, so a delayed interface tick can miss it.
- **Single-process service.** Storage is the local filesystem, with no replication or push notifications.
