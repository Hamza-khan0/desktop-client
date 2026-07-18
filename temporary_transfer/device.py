from __future__ import annotations

import json
import os
import platform
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from config.settings import ROOT_DIR


_DEVICE_NAMESPACE = uuid.UUID("9ad84247-c870-47b8-a431-721aef3f7b59")


@dataclass(frozen=True)
class DeviceIdentity:
    id: str
    name: str

    def payload(self) -> dict[str, str]:
        return asdict(self)


def load_device_identity(data_dir: Path | None = None) -> DeviceIdentity:
    name = os.getenv("SPATIAL_DEVICE_NAME", "").strip() or platform.node() or "Windows device"
    machine_key = _windows_machine_guid()
    if machine_key:
        return DeviceIdentity(str(uuid.uuid5(_DEVICE_NAMESPACE, machine_key)), name[:80])

    path = (data_dir or ROOT_DIR / "data") / "device.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return DeviceIdentity(str(uuid.UUID(str(payload["id"]))), name[:80])
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
        identity = DeviceIdentity(str(uuid.uuid4()), name[:80])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(identity.payload(), indent=2), encoding="utf-8")
        os.replace(temporary, path)
        return identity


def _windows_machine_guid() -> str | None:
    try:
        import winreg

        access = winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            access,
        ) as key:
            value, _ = winreg.QueryValueEx(key, "MachineGuid")
        return str(value).strip() or None
    except (ImportError, OSError):
        return None
