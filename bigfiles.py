"""Собственное временное хранилище больших файлов для «Вика 360» (152-ФЗ).

Заменяет зарубежный filebin.net: файлы не покидают сервер, где размещён сайт.
Хранение — на диске самого сервера (для постоянного доступа нужен хостинг
в РФ с сохраняемым диском; на бессерверной функции файл живёт только в рамках
одного инстанса). Срок жизни ссылки ограничен TTL, после чего файл удаляется.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

MAX_SIZE = 100 * 1024 * 1024  # 100 МБ
TTL_SECONDS = 5 * 24 * 3600   # 5 дней
TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def storage_dir() -> Path:
    custom = os.environ.get("VIKA_BIGFILES_DIR")
    path = Path(custom) if custom else Path(tempfile.gettempdir()) / "vika360_bigfiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_name(name: str) -> str:
    """Очищает имя файла от путей и управляющих символов."""
    clean = str(name or "").replace("\\", "/").split("/")[-1].strip()
    clean = CTRL_RE.sub("", clean)
    return clean[:120] or "файл"


def prune() -> None:
    """Удаляет просроченные файлы и их метаданные."""
    now = time.time()
    folder = storage_dir()
    for meta in folder.glob("*.json"):
        try:
            created = float(json.loads(meta.read_text(encoding="utf-8")).get("created", 0))
        except (OSError, ValueError):
            meta.unlink(missing_ok=True)
            (folder / (meta.stem + ".bin")).unlink(missing_ok=True)
            continue
        if now - created > TTL_SECONDS:
            meta.unlink(missing_ok=True)
            (folder / (meta.stem + ".bin")).unlink(missing_ok=True)


def store(name: str, data: bytes) -> tuple[str, int]:
    """Сохраняет файл и возвращает (токен, срок жизни в секундах)."""
    if not data or len(data) > MAX_SIZE:
        raise ValueError(f"Размер файла должен быть от 1 байта до {MAX_SIZE // (1024 * 1024)} МБ.")
    prune()
    folder = storage_dir()
    token = secrets.token_hex(16)
    tmp = folder / (token + ".part")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, folder / (token + ".bin"))
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    meta = {"name": safe_name(name), "created": time.time(), "size": len(data)}
    (folder / (token + ".json")).write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return token, TTL_SECONDS


def read(token: str) -> tuple[str, bytes] | None:
    """Возвращает (имя, содержимое) по токену или None, если ссылка истекла."""
    if not TOKEN_RE.match(str(token or "")):
        return None
    folder = storage_dir()
    meta_path = folder / (token + ".json")
    file_path = folder / (token + ".bin")
    if not meta_path.is_file() or not file_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        created = float(meta.get("created", 0))
    except (OSError, ValueError):
        return None
    if time.time() - created > TTL_SECONDS:
        meta_path.unlink(missing_ok=True)
        file_path.unlink(missing_ok=True)
        return None
    try:
        return safe_name(str(meta.get("name", ""))), file_path.read_bytes()
    except OSError:
        return None


def content_disposition(name: str) -> str:
    """Заголовок Content-Disposition с поддержкой кириллических имён."""
    ascii_name = name.encode("ascii", "ignore").decode("ascii").replace('"', "") or "file"
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(name)}'


def cleanup_all() -> None:
    """Удаляет всё временное хранилище (для тестов и обслуживания)."""
    folder = storage_dir()
    for entry in folder.iterdir():
        if entry.is_file():
            entry.unlink(missing_ok=True)
        elif entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
