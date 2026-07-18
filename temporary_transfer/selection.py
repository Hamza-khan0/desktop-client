from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

import pythoncom
import win32com.client


@dataclass(frozen=True)
class SelectedFile:
    path: Path
    name: str
    size_bytes: int
    content_type: str
    modified_at: float


class SelectionError(RuntimeError):
    pass


class ShellSelectionResolver:
    """Resolves one selected regular file from the source Explorer/Desktop view."""

    def resolve(self, source_hwnd: int | None) -> SelectedFile:
        pythoncom.CoInitialize()
        try:
            views = self._shell_views()
            matching = [view for hwnd, view in views if source_hwnd and hwnd == source_hwnd]
            ordered = matching + [view for hwnd, view in views if view not in matching]
            selections: list[Path] = []
            for view in ordered:
                paths = self._selected_paths(view)
                if paths:
                    selections = paths
                    break
            if not selections:
                raise SelectionError("No selected Explorer or Desktop file was found")
            unique = list(dict.fromkeys(selections))
            if len(unique) != 1:
                raise SelectionError("Select exactly one file before carrying it out")
            path = unique[0]
            if not path.exists():
                raise SelectionError("The selected file no longer exists")
            if not path.is_file():
                raise SelectionError("Folder upload is not supported yet")
            try:
                stat = path.stat()
                with path.open("rb"):
                    pass
            except OSError as exc:
                raise SelectionError("The selected file is not readable") from exc
            return SelectedFile(
                path=path,
                name=path.name,
                size_bytes=stat.st_size,
                content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                modified_at=stat.st_mtime,
            )
        finally:
            pythoncom.CoUninitialize()

    @staticmethod
    def _selected_paths(view: object) -> list[Path]:
        try:
            selected = view.Document.SelectedItems()
            return [Path(str(selected.Item(index).Path)) for index in range(selected.Count) if selected.Item(index).Path]
        except Exception:
            return []

    @staticmethod
    def _shell_views() -> list[tuple[int, object]]:
        windows = win32com.client.Dispatch("Shell.Application").Windows()
        views: list[tuple[int, object]] = []
        for index in range(windows.Count):
            try:
                view = windows.Item(index)
                views.append((int(view.HWND), view))
            except Exception:
                continue
        try:
            desktop = windows.FindWindowSW(None, None, 8, 0, 1)
            views.insert(0, (int(desktop.HWND), desktop))
        except Exception:
            pass
        return views


class ShellDestinationResolver:
    """Resolves a drop target to an Explorer folder, with Desktop as fallback."""

    def resolve_directory(self, target_hwnd: int | None) -> Path:
        pythoncom.CoInitialize()
        try:
            views = ShellSelectionResolver._shell_views()
            matching = [view for hwnd, view in views if target_hwnd and hwnd == target_hwnd]
            for view in matching:
                path = self._folder_path(view)
                if path is not None:
                    return path

            shell = win32com.client.Dispatch("Shell.Application")
            desktop = shell.NameSpace(0)
            path = Path(str(desktop.Self.Path)) if desktop and desktop.Self.Path else Path.home() / "Desktop"
            if path.is_dir():
                return path
            raise SelectionError("The destination Desktop folder is unavailable")
        finally:
            pythoncom.CoUninitialize()

    @staticmethod
    def _folder_path(view: object) -> Path | None:
        try:
            value = view.Document.Folder.Self.Path
            path = Path(str(value))
            return path if path.is_dir() else None
        except Exception:
            return None
