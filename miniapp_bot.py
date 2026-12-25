"""Бэкенд Telegram Mini App «Вика 360»: уведомления и напоминания.

Данные (подписка на уведомления и запланированные мероприятия) хранятся в
Upstash Redis через REST API — переменные UPSTASH_REDIS_REST_URL и
UPSTASH_REDIS_REST_TOKEN. Локально без них используется временный JSON-файл.

Авторизация запросов: подпись Telegram WebApp initData (HMAC-SHA256).
Запуск рассылки: /api/notify вызывается планировщиком раз в минуту,
доступ защищён секретом, производным от TELEGRAM_BOT_TOKEN (или CRON_SECRET).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import requests

from . import telegram_bot

REDIS_URL = os.environ.get("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
REDIS_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
CRON_SECRET_ENV = os.environ.get("CRON_SECRET", "").strip()
STATE_KEY = "vika360:miniapp:state"
LOCAL_STATE = Path(tempfile.gettempdir()) / "vika360_miniapp_state.json"
MAX_REMINDERS_PER_USER = 30


class StorageError(RuntimeError):
    """Хранилище не настроено или недоступно."""


class AuthError(ValueError):
    """Недействительная подпись initData."""


def storage_ready() -> bool:
    return bool(REDIS_URL and REDIS_TOKEN)


def _redis(command: list[str]) -> Any:
    try:
        r = requests.post(
            REDIS_URL,
            json=command,
            headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
            timeout=10,
        )
        data = r.json() if r.content else {}
    except Exception as exc:  # noqa: BLE001
        raise StorageError("Не удалось обратиться к хранилищу: " + type(exc).__name__) from exc
    if not isinstance(data, dict) or "result" not in data:
        raise StorageError("Ошибка хранилища: " + str(data.get("error") or r.status_code))
    return data["result"]


def load_state() -> dict[str, Any]:
    raw: Any
    if storage_ready():
        raw = _redis(["GET", STATE_KEY])
    else:
        try:
            raw = LOCAL_STATE.read_text(encoding="utf-8")
        except OSError:
            return {"users": {}}
    if not raw:
        return {"users": {}}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        state = json.loads(raw)
    except ValueError as exc:
        raise StorageError("Повреждённые данные хранилища") from exc
    if not isinstance(state, dict) or not isinstance(state.get("users"), dict):
        return {"users": {}}
    return state


def save_state(state: dict[str, Any]) -> None:
    raw = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if storage_ready():
        _redis(["SET", STATE_KEY, raw])
    else:
        LOCAL_STATE.write_text(raw, encoding="utf-8")


def cron_secret() -> str:
    if CRON_SECRET_ENV:
        return CRON_SECRET_ENV
    token = telegram_bot.BOT_TOKEN
    if not token:
        return ""
    return hashlib.sha256(("vika360-cron:" + token).encode("utf-8")).hexdigest()[:32]


def cron_ok(provided: str | None) -> bool:
    expected = cron_secret()
    return bool(expected) and bool(provided) and hmac.compare_digest(str(provided), expected)


def verify_init_data(init_data: str | None) -> dict[str, Any]:
    """Проверяет подпись Telegram WebApp initData и возвращает user."""
    if not init_data or not telegram_bot.BOT_TOKEN:
        raise AuthError("Нет данных Telegram.")
    try:
        pairs = parse_qsl(init_data, keep_blank_values=True)
    except ValueError as exc:
        raise AuthError("Некорректные данные Telegram.") from exc
    data = dict(pairs)
    received = data.get("hash", "")
    if not received:
        raise AuthError("Отсутствует подпись Telegram.")
    check_string = "\n".join(
        f"{k}={v}" for k, v in sorted(pairs) if k != "hash"
    )
    secret_key = hmac.new(b"WebAppData", telegram_bot.BOT_TOKEN.encode("utf-8"), hashlib.sha256).digest()
    expected = hmac.new(secret_key, check_string.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received):
        raise AuthError("Подпись Telegram не прошла проверку.")
    try:
        user = json.loads(data.get("user") or "{}")
    except ValueError as exc:
        raise AuthError("Некорректный профиль пользователя.") from exc
    if not isinstance(user, dict) or not user.get("id"):
        raise AuthError("Не удалось определить пользователя.")
    return user


def _user_record(state: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    uid = str(user["id"])
    users = state.setdefault("users", {})
    rec = users.get(uid)
    if not isinstance(rec, dict):
        rec = {"chat_id": uid, "notify": False, "name": "", "reminders": []}
        users[uid] = rec
    name = " ".join(
        str(user.get(k) or "").strip() for k in ("first_name", "last_name")
    ).strip()
    if name:
        rec["name"] = name
    rec["chat_id"] = user.get("chat_id") or rec.get("chat_id") or uid
    if not isinstance(rec.get("reminders"), list):
        rec["reminders"] = []
    return rec


def public_state(user: dict[str, Any]) -> dict[str, Any]:
    state = load_state()
    rec = _user_record(state, user)
    now = time.time()
    reminders = []
    for item in rec["reminders"]:
        if not isinstance(item, dict):
            continue
        reminders.append({
            "id": str(item.get("id") or ""),
            "title": str(item.get("title") or ""),
            "due_at": int(item.get("due_at") or 0),
            "in_seconds": max(0, int(item.get("due_at") or 0) - int(now)),
        })
    reminders.sort(key=lambda x: x["due_at"])
    return {
        "notify": bool(rec.get("notify")),
        "name": rec.get("name") or "",
        "server_time": int(now),
        "storage": "cloud" if storage_ready() else "local",
        "reminders": reminders,
    }


def set_notify(user: dict[str, Any], enabled: bool) -> dict[str, Any]:
    state = load_state()
    rec = _user_record(state, user)
    rec["notify"] = bool(enabled)
    rec["chat_id"] = user.get("chat_id") or rec.get("chat_id")
    save_state(state)
    return public_state(user)


def add_reminder(
    user: dict[str, Any],
    title: str,
    days: int,
    hours: int,
    minutes: int,
    notify: bool | None = None,
) -> dict[str, Any]:
    title = (title or "").strip()[:160]
    if not title:
        raise ValueError("Введите название мероприятия.")
    offset = days * 86400 + hours * 3600 + minutes * 60
    if offset < 60:
        raise ValueError("Укажите время хотя бы 1 минута.")
    if offset > 365 * 86400:
        raise ValueError("Можно запланировать не дальше чем на год вперёд.")

    state = load_state()
    rec = _user_record(state, user)
    if notify is not None:
        rec["notify"] = bool(notify)
    if len(rec["reminders"]) >= MAX_REMINDERS_PER_USER:
        raise ValueError("Слишком много мероприятий — удалите старые.")
    item = {
        "id": uuid.uuid4().hex[:10],
        "title": title,
        "due_at": int(time.time()) + offset,
        "created_at": int(time.time()),
    }
    rec["reminders"].append(item)
    save_state(state)
    return {"reminder": item, **public_state(user)}


def delete_reminder(user: dict[str, Any], rid: str) -> dict[str, Any]:
    state = load_state()
    rec = _user_record(state, user)
    before = len(rec["reminders"])
    rec["reminders"] = [r for r in rec["reminders"] if str(r.get("id")) != str(rid)]
    if len(rec["reminders"]) == before:
        raise ValueError("Мероприятие не найдено.")
    save_state(state)
    return public_state(user)


def notify_due(now: float | None = None) -> dict[str, Any]:
    """Отправляет от бота сообщения по наступившим мероприятиям."""
    if not telegram_bot.configured():
        raise StorageError("TELEGRAM_BOT_TOKEN is not configured")
    now = time.time() if now is None else now
    state = load_state()
    sent = 0
    errors = 0
    changed = False
    for uid, rec in list(state.get("users", {}).items()):
        if not isinstance(rec, dict) or not rec.get("notify"):
            continue
        due = [
            r for r in rec.get("reminders", [])
            if isinstance(r, dict) and int(r.get("due_at") or 0) <= now
        ]
        if not due:
            continue
        chat_id = rec.get("chat_id") or uid
        for item in due:
            text = (
                "⏰ Напоминание от Вика 360\n\n"
                f"Мероприятие: {item.get('title', 'Без названия')}\n"
                "Оно начинается сейчас.\n\n"
                "Открыть Вика 360: /app"
            )
            telegram_bot.send_message(chat_id, text)
            sent += 1
        rec["reminders"] = [
            r for r in rec.get("reminders", [])
            if not (isinstance(r, dict) and int(r.get("due_at") or 0) <= now)
        ]
        changed = True
    if changed:
        save_state(state)
    return {"ok": True, "sent": sent, "errors": errors, "checked_at": int(now)}
