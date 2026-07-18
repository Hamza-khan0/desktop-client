from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from camera.camera_manager import PipelineService
from config.settings import AppSettings, ROOT_DIR


settings = AppSettings()
service = PipelineService(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start()
    yield
    service.stop()


app = FastAPI(title="Spatial Hand Tracker", version="0.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT_DIR / "web" / "static"), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(ROOT_DIR / "web" / "static" / "index.html")


@app.get("/api/health")
async def health() -> JSONResponse:
    telemetry = service.pipeline.telemetry()
    status_code = 200 if telemetry["status"] != "error" else 503
    return JSONResponse({"ok": status_code == 200, **telemetry}, status_code=status_code)


@app.get("/api/config")
async def get_config() -> dict[str, object]:
    return settings.public_dict()


@app.patch("/api/config")
async def update_config(patch: dict = Body(...)) -> dict[str, object]:
    original = settings.public_dict()
    try:
        changed = settings.update(patch)
    except (TypeError, ValueError) as exc:
        settings.update(original)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    restart_sections = {"camera", "mediapipe", "face"}
    if changed & restart_sections:
        service.restart()
    return {"config": settings.public_dict(), "restarted": bool(changed & restart_sections)}


@app.get("/api/status")
async def status() -> dict[str, object]:
    return service.pipeline.telemetry()


@app.post("/api/gesture/reset")
async def reset_gesture() -> dict[str, bool]:
    service.pipeline.reset_gesture()
    return {"ok": True}


@app.get("/api/profiles")
async def list_profiles() -> list[dict[str, object]]:
    return service.pipeline.list_profiles()


@app.post("/api/profiles/enroll")
async def enroll_profile(payload: dict = Body(...)) -> dict[str, object]:
    try:
        return service.pipeline.start_face_enrollment(str(payload.get("display_name", "")))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/profiles/enroll/cancel")
async def cancel_enrollment() -> dict[str, object]:
    return service.pipeline.cancel_face_enrollment()


@app.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str) -> dict[str, bool]:
    if not service.pipeline.delete_profile(profile_id):
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"deleted": True}


@app.post("/api/holding/stage")
async def stage_holding_object(payload: dict = Body(...)) -> dict[str, object]:
    try:
        return service.pipeline.stage_object(str(payload.get("object_label", "")))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/calibration/capture/{corner}")
async def capture_calibration(corner: str) -> dict[str, object]:
    try:
        return service.pipeline.capture_calibration(corner)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/calibration/reset")
async def reset_calibration() -> dict[str, object]:
    return service.pipeline.reset_calibration()


@app.get("/api/events")
async def events() -> StreamingResponse:
    async def generate():
        while True:
            try:
                payload = service.pipeline.telemetry()
            except RuntimeError:
                payload = {"status": "restarting", "error": None}
            yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
            await asyncio.sleep(0.10)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/stream")
async def stream() -> StreamingResponse:
    async def generate():
        frame_number = -1
        while True:
            try:
                pipeline = service.pipeline
                frame_number, jpeg = await asyncio.to_thread(pipeline.latest_jpeg, frame_number, 1.0)
            except RuntimeError:
                await asyncio.sleep(0.1)
                continue
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=False)
