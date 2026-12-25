"""Telegram-бот Вики AI.

Работает через webhook (без постоянного процесса): Telegram вызывает
/api/telegram на Vercel, функция отвечает пользователю через Bot API.
Токен берётся только из переменной окружения TELEGRAM_BOT_TOKEN.
"""

from __future__ import annotations

import os
import re
from typing import Any

import requests

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
WEBHOOK_SECRET = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()
API = "https://api.telegram.org"
MAX_TG = 3900
TIMEOUT = 25
MINIAPP_URL = "https://vikaai.duckdns.org/miniapp"


def configured() -> bool:
    return bool(BOT_TOKEN)


def secret_ok(header_value: str | None) -> bool:
    # If no secret configured, accept (token is still needed to send). Prefer secret.
    if not WEBHOOK_SECRET:
        return True
    return (header_value or "") == WEBHOOK_SECRET


def _api(method: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not BOT_TOKEN:
        return {"ok": False, "error": "TELEGRAM_BOT_TOKEN is not set"}
    url = f"{API}/bot{BOT_TOKEN}/{method}"
    try:
        r = requests.post(url, json=payload, timeout=TIMEOUT)
        data = r.json() if r.content else {}
        if not isinstance(data, dict):
            return {"ok": False, "status": r.status_code}
        data.setdefault("status", r.status_code)
        return data
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": type(exc).__name__}


def send_message(
    chat_id: int | str,
    text: str,
    reply_to: int | None = None,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    text = (text or "").strip() or "Пустой ответ."
    chunks = [text[i:i + MAX_TG] for i in range(0, len(text), MAX_TG)] or [text]
    for i, chunk in enumerate(chunks[:6]):
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "text": chunk,
            "disable_web_page_preview": False,
        }
        if i == 0 and reply_to:
            payload["reply_to_message_id"] = reply_to
        if i == 0 and reply_markup:
            payload["reply_markup"] = reply_markup
        _api("sendMessage", payload)


def send_chat_action(chat_id: int | str, action: str = "typing") -> None:
    _api("sendChatAction", {"chat_id": chat_id, "action": action})


def miniapp_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [[
            {"text": "Открыть Вика 360", "web_app": {"url": MINIAPP_URL}}
        ]]
    }


def set_menu_button(chat_id: int | str) -> None:
    """Добавляет кнопку «Вика 360» в меню чата с ботом."""
    _api("setChatMenuButton", {
        "chat_id": chat_id,
        "menu_button": {
            "type": "web_app",
            "text": "Вика 360",
            "web_app": {"url": MINIAPP_URL},
        },
    })


def setup_bot(chat_id: int | str | None = None) -> dict[str, Any]:
    """Регистрирует команды и (если задан chat_id) кнопку меню Mini App."""
    commands = {"commands": [
        {"command": "start", "description": "Начать общение с Викой"},
        {"command": "app", "description": "Открыть Вика 360 (мини-приложение)"},
        {"command": "help", "description": "Помощь"},
        {"command": "about", "description": "О Вике"},
    ]}
    res = _api("setMyCommands", commands)
    if chat_id:
        set_menu_button(chat_id)
    return res


def _clean(text: str) -> str:
    # Telegram plain text: keep it readable, remove excessive blank lines.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def format_answer(result: dict[str, Any]) -> str:
    answer = _clean(str(result.get("answer") or ""))
    sources = result.get("sources") or []
    lines = [answer] if answer else ["Не удалось получить ответ."]
    if sources:
        seen = set()
        src_lines = []
        for i, s in enumerate(sources, 1):
            if not isinstance(s, dict):
                continue
            url = str(s.get("url") or "").strip()
            title = str(s.get("title") or "Источник").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            src_lines.append(f"[{i}] {title}: {url}")
            if len(src_lines) >= 5:
                break
        if src_lines:
            lines.append("")
            lines.append("Источники:")
            lines.extend(src_lines)
    return "\n".join(lines).strip()


START_TEXT = (
    "Привет! Я Вика AI — русский ИИ-ассистент.\n\n"
    "Напишите мне любой вопрос или просто сообщение — отвечу в этом чате.\n"
    "Когда есть проверяемые источники, добавлю ссылки.\n\n"
    "Вика 360: поставьте напоминание через нужное число дней, часов или минут — "
    "я напомню вам сообщением в этом чате. Откройте «Вика 360» в меню чата или кнопкой ниже.\n\n"
    "Команды:\n"
    "/app — открыть Вика 360\n"
    "/help — помощь\n"
    "/about — о Вике"
)

HELP_TEXT = (
    "Как пользоваться:\n"
    "• Просто напишите вопрос или сообщение.\n"
    "• Я могу отвечать на любые темы и вести разговор.\n"
    "• Если использую интернет-источники, приложу ссылки.\n"
    "• В «Вика 360» можно поставить напоминание через нужное число дней, часов и минут — "
    "я пришлю сообщение сам.\n\n"
    "Сайт: https://vikaai.duckdns.org/chat"
)

ABOUT_TEXT = (
    "Вика AI 2.0 — бесплатный русский ИИ-ассистент.\n"
    "Сайт: https://vikaai.duckdns.org\n"
    "Чат: https://vikaai.duckdns.org/chat"
)


def handle_update(update: dict[str, Any], ask_fn) -> dict[str, Any]:
    """Process one Telegram update. ask_fn(question, history)->result dict."""
    if not isinstance(update, dict):
        return {"ok": False, "error": "bad update"}

    message = update.get("message") or update.get("edited_message") or {}
    if not isinstance(message, dict):
        return {"ok": True, "skipped": "no message"}

    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    text = str(message.get("text") or "").strip()
    msg_id = message.get("message_id")
    if not chat_id or not text:
        return {"ok": True, "skipped": "no text"}

    if text.startswith("/start"):
        set_menu_button(chat_id)
        send_message(chat_id, START_TEXT, reply_to=msg_id, reply_markup=miniapp_keyboard())
        return {"ok": True, "action": "start"}
    if text.startswith("/app") or text.startswith("/360"):
        send_message(
            chat_id,
            "Откройте Вика 360 — поставьте напоминание, и я пришлю сообщение в этот чат в нужное время.",
            reply_to=msg_id,
            reply_markup=miniapp_keyboard(),
        )
        return {"ok": True, "action": "miniapp"}
    if text.startswith("/help"):
        send_message(chat_id, HELP_TEXT, reply_to=msg_id)
        return {"ok": True, "action": "help"}
    if text.startswith("/about"):
        send_message(chat_id, ABOUT_TEXT, reply_to=msg_id)
        return {"ok": True, "action": "about"}

    # Strip bot mention like /ask@vika_bot
    text = re.sub(r"^/[a-zA-Z0-9_@]+\s*", "", text).strip() or text

    send_chat_action(chat_id, "typing")
    try:
        result = ask_fn(text)
    except Exception as exc:  # noqa: BLE001
        send_message(chat_id, f"Не удалось ответить ({type(exc).__name__}). Попробуйте ещё раз.", reply_to=msg_id)
        return {"ok": False, "error": type(exc).__name__}

    if not isinstance(result, dict):
        result = {"answer": str(result)}

    err = result.get("error")
    if err and not result.get("answer"):
        send_message(chat_id, f"Ошибка: {err}", reply_to=msg_id)
        return {"ok": False, "error": str(err)}

    send_message(chat_id, format_answer(result), reply_to=msg_id)
    return {"ok": True, "action": "answer"}
