"""Chunked, resumable uploads kept in a private temporary folder."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path, PurePosixPath
from typing import Any

from starlette.requests import ClientDisconnect

from limbo_ghost.data.formats import MAX_TOTAL_BYTES

MAX_FILES: int = 2000
KEEP_S: int = 24 * 3600
_ID = re.compile(r"[0-9a-f]{32}")
_BAD = re.compile(r'[<>:"|?*\x00-\x1f]')


class UploadError(ValueError):
    """A refused upload step; carries the HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def safe_name(name: str) -> str:
    """Return a relative path that cannot leave the upload folder."""
    parts = [_BAD.sub("_", p).strip().rstrip(". ") for p in
             PurePosixPath(name.replace("\\", "/")).parts]
    parts = [p[-150:] for p in parts if p and p not in {"..", "/"}]
    if not parts:
        raise UploadError(400, "Dosya adı geçersiz.")
    return "/".join(parts[-6:])


class UploadStore:
    """Files arrive in pieces; an interrupted upload continues where it stopped."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(tempfile.gettempdir()) / "limbo_ghost_uploads"

    def _folder(self, key: str) -> Path:
        folder = self.root / key
        if not _ID.fullmatch(key) or not (folder / "plan.json").is_file():
            raise UploadError(404, "Yükleme bulunamadı; dosyayı yeniden seç.")
        return folder

    def _plan(self, key: str) -> tuple[Path, list[dict[str, Any]]]:
        folder = self._folder(key)
        return folder, json.loads((folder / "plan.json").read_text(encoding="utf-8"))

    def clean(self) -> None:
        """Remove uploads that nobody continued for a day."""
        if not self.root.is_dir():
            return
        for folder in self.root.iterdir():
            plan = folder / "plan.json"
            if _ID.fullmatch(folder.name) and plan.is_file() and (
                time.time() - max(p.stat().st_mtime for p in folder.rglob("*")) > KEEP_S
            ):
                shutil.rmtree(folder, ignore_errors=True)

    def create(self, files: list[tuple[str, int]]) -> str:
        """Reserve a place for files given as ``(name, size)``."""
        total = sum(size for _, size in files)
        if not files or len(files) > MAX_FILES or any(size < 0 for _, size in files):
            raise UploadError(400, "Dosya listesi geçersiz.")
        if total > MAX_TOTAL_BYTES:
            raise UploadError(413, "Dosyalar çok büyük (toplam en fazla 10 GB).")
        names = [safe_name(name) for name, _ in files]
        if len({n.lower() for n in names}) != len(names):
            raise UploadError(400, "Aynı adlı iki dosya var.")
        self.clean()
        self.root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.root).free < total + 256 * 1024**2:
            raise UploadError(507, "Sunucuda bu yükleme için yeterli disk alanı yok.")
        key = secrets.token_hex(16)
        folder = self.root / key
        for name in names:
            path = folder / "files" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        plan = [{"name": n, "size": s} for n, (_, s) in zip(names, files, strict=True)]
        (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        return key

    def received(self, key: str) -> list[int]:
        """Bytes stored so far, per file."""
        folder, plan = self._plan(key)
        return [(folder / "files" / f["name"]).stat().st_size for f in plan]

    async def append(self, key: str, index: int, offset: int, body: AsyncIterator[bytes]) -> int:
        """Add a piece at ``offset`` and return the new length of the file."""
        folder, plan = self._plan(key)
        if not 0 <= index < len(plan):
            raise UploadError(404, "Dosya bulunamadı.")
        path, size = folder / "files" / plan[index]["name"], plan[index]["size"]
        if offset != path.stat().st_size:
            raise UploadError(409, "Parça sırası uyuşmuyor.")
        with path.open("ab") as f:
            try:
                async for piece in body:
                    if f.tell() + len(piece) > size:
                        raise UploadError(413, "Parça, bildirilen dosya boyutunu aşıyor.")
                    f.write(piece)
            except ClientDisconnect:  # what arrived is kept; the client resumes from there
                raise UploadError(499, "Bağlantı koptu.") from None
        return path.stat().st_size

    def finished(self, key: str) -> tuple[Path, list[str]]:
        """Return the folder and names once every byte has arrived."""
        folder, plan = self._plan(key)
        if self.received(key) != [f["size"] for f in plan]:
            raise UploadError(409, "Yükleme henüz tamamlanmadı.")
        return folder / "files", [f["name"] for f in plan]

    def drop(self, key: str) -> None:
        """Delete an upload."""
        shutil.rmtree(self._folder(key), ignore_errors=True)
