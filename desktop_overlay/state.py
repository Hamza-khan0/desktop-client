from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OverlayState:
    pipeline_status: str
    error: str | None
    cursor: tuple[float, float] | None
    unclamped_cursor: tuple[float, float] | None
    hand_visible: bool
    gesture_state: str
    gesture_event: str | None
    gesture_progress: float
    held: bool
    identity_name: str | None
    identity_profile_id: str | None
    identity_status: str
    identity_similarity: float
    holding_label: str | None
    pending_identity: bool

    @classmethod
    def from_telemetry(cls, telemetry: dict[str, Any]) -> "OverlayState":
        primary = telemetry.get("primary_hand") or {}
        gesture = telemetry.get("gesture") or {}
        face = telemetry.get("face") or {}
        identity = face.get("identity") or {}
        holding = telemetry.get("holding") or {}

        raw_cursor = primary.get("cursor")
        cursor = None
        if isinstance(raw_cursor, (list, tuple)) and len(raw_cursor) >= 2:
            cursor = (_unit_float(raw_cursor[0]), _unit_float(raw_cursor[1]))
        raw_unclamped = primary.get("unclamped_cursor")
        unclamped_cursor = None
        if isinstance(raw_unclamped, (list, tuple)) and len(raw_unclamped) >= 2:
            unclamped_cursor = (_finite_float(raw_unclamped[0]), _finite_float(raw_unclamped[1]))

        return cls(
            pipeline_status=str(telemetry.get("status") or "starting"),
            error=str(telemetry["error"]) if telemetry.get("error") else None,
            cursor=cursor,
            unclamped_cursor=unclamped_cursor,
            hand_visible=bool(gesture.get("hand_visible") and cursor is not None),
            gesture_state=str(gesture.get("state") or "no_hand"),
            gesture_event=str(gesture["event"]) if gesture.get("event") else None,
            gesture_progress=_unit_float(gesture.get("progress", 0.0)),
            held=bool(gesture.get("held")),
            identity_name=str(identity["display_name"]) if identity.get("display_name") else None,
            identity_profile_id=str(identity["profile_id"]) if identity.get("profile_id") else None,
            identity_status=str(identity.get("status") or face.get("status") or "unknown"),
            identity_similarity=_unit_float(identity.get("similarity", 0.0)),
            holding_label=(
                str(holding.get("recognized_holding") or identity.get("holding_object"))
                if holding.get("recognized_holding") or identity.get("holding_object")
                else None
            ),
            pending_identity=bool(holding.get("pending_identity")),
        )


def cursor_pixel(cursor: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("Overlay dimensions must be positive")
    x = round(_unit_float(cursor[0]) * (width - 1))
    y = round(_unit_float(cursor[1]) * (height - 1))
    return x, y


def _unit_float(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _finite_float(value: object) -> float:
    try:
        number = float(value)
        return number if number == number and abs(number) != float("inf") else 0.0
    except (TypeError, ValueError):
        return 0.0
