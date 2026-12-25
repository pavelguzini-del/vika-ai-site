"""Бесплатные LLM для «Вики 2.0»: формулируют ответ и ведут диалог.

Основной канал — открытая модель Gemma 4 на сервере llm7.io (`gemma4:31b`):
она говорит по-русски, не требует ключа и ничего не скачивает на компьютер.
Запасной канал — Pollinations (`openai-fast`); у него лимит около одного
запроса в 45 секунд на IP. Клиенты сами выдерживают кулдаун и разбирают
`Retry-After`, поэтому при лимите ответ тихо переходит на следующий канал
или на extractive-фолбэк, не показывая ошибку пользователю.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Sequence

import requests

DEFAULT_URL = "https://text.pollinations.ai/openai"
DEFAULT_MODEL = "openai-fast"
DEFAULT_REFERRER = "vikaai.ru"
DEFAULT_COOLDOWN = 45.0

LLM7_URL = "https://api.llm7.io/v1/chat/completions"
LLM7_MODEL = "gemma4:31b"
LLM7_COOLDOWN = 30.0

MIN_COOLDOWN = 3.0
MAX_COOLDOWN = 300.0

RETRY_RE = re.compile(
    r"(?:retry[\s_-]*after|повторите?\s+через)\D{0,12}(\d+(?:[.,]\d+)?)\s*"
    r"(ms|мс|s|sec|secs|seconds|сек|секунд)?",
    re.IGNORECASE,
)

PERSONA = (
    "Ты — Вика 2.0, дружелюбный и смелый искусственный интеллект проекта "
    "vikaai.ru. Ты умеешь искать факты в Википедии и в интернете, читать "
    "найденные страницы и объяснять сложное простыми словами."
)

# Режим с источниками: нейросеть формулирует текст строго по найденным фрагментам.
SYSTEM_PROMPT = (
    PERSONA
    + " Отвечай на русском языке (или на языке вопроса), живым и понятным текстом. "
    "Опирайся только на фрагменты источников, которые даны ниже: не добавляй "
    "факты, которых в них нет. Ссылайся на источники в квадратных скобках, "
    "например [1] или [2][3]. Если во фрагментах нет прямого ответа, честно "
    "скажи об этом и приведи самое близкое по смыслу. Не пересказывай задание "
    "и не пиши «согласно фрагментам». Объём — 2–5 предложений, без маркированных "
    "списков."
)

# Разговорный режим: пользователь хочет поговорить или источников нет.
CHAT_SYSTEM_PROMPT = (
    PERSONA
    + " Отвечай по своим знаниям, без ссылок. Можешь обсуждать любые темы: "
    "науку, историю, культуру, быт, творчество, программирование, чувства и "
    "советы. Будь естественной и поддерживай диалог, учитывай предыдущие реплики. "
    "Если пользователь просто хочет поговорить — отвечай тепло и по делу, без "
    "поисковых формальностей. Если вопрос относился к прошлому разговору, отвечай "
    "на него, а не пересказывай всё заново. Не выдумывай точные даты, цифры и "
    "цитаты — если не уверена, скажи прямо. Никогда не говори, что ты языковая "
    "модель, чат-бот ИИ или что у тебя нет доступа к поиску. Не задавай "
    "уточняющих вопросов: дай самый полезный ответ сам. Отвечай 2–5 предложениями, "
    "без маркированных списков."
)

# Совместимость: раньше использовался для уточняющих вопросов.
CLARIFY_SYSTEM_PROMPT = CHAT_SYSTEM_PROMPT

CHAT_MARKER = "Без источников — отвечаю по знаниям модели.\n\n"


def parse_retry_after(value: str | float | int | None) -> float | None:
    """Достаёт паузу из `Retry-After: 45`, «Retry after 45 seconds» и т. п."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            seconds = float(text.replace(",", "."))
        except ValueError:
            match = RETRY_RE.search(text)
            if not match:
                return None
            seconds = float(match.group(1).replace(",", "."))
            unit = (match.group(2) or "s").lower()
            if unit in ("ms", "мс"):
                seconds /= 1000.0
    return max(MIN_COOLDOWN, min(seconds, MAX_COOLDOWN))


class FreeLLM:
    """Клиент бесплатной LLM с кулдауном вместо исключений."""

    def __init__(
        self,
        model: str | None = None,
        url: str | None = None,
        referrer: str | None = None,
        timeout: float = 45.0,
        cooldown: float = DEFAULT_COOLDOWN,
        session: requests.Session | None = None,
        provider: str = "pollinations",
        use_referrer: bool = True,
    ) -> None:
        self.model = model or os.getenv("VIKA_LLM_MODEL") or DEFAULT_MODEL
        self.url = url or os.getenv("VIKA_LLM_URL") or DEFAULT_URL
        self.referrer = referrer or os.getenv("VIKA_LLM_REFERRER") or DEFAULT_REFERRER
        self.provider = provider
        self.use_referrer = use_referrer
        self.timeout = timeout
        self.cooldown = cooldown
        self.name = f"LLM ({self.model})"
        self._session = session or requests.Session()
        self._lock = threading.Lock()
        self._ready_at = 0.0
        self.last_error = ""

    # ------------------------------------------------------------------ статус
    @property
    def available(self) -> bool:
        with self._lock:
            return time.monotonic() >= self._ready_at

    @property
    def wait_seconds(self) -> float:
        with self._lock:
            return max(0.0, self._ready_at - time.monotonic())

    def status(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "available": self.available,
            "wait_seconds": round(self.wait_seconds, 1),
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------ запрос
    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 700,
        temperature: float = 0.35,
        history: Sequence[tuple[str, str]] = (),
    ) -> str | None:
        """Возвращает текст ответа или None, если LLM сейчас недоступна.

        `history` — предыдущие реплики в формате `(роль, текст)`; они помогают
        модели понимать уточняющие вопросы («а почему?», «а кто её создал?»).
        """
        with self._lock:
            if time.monotonic() < self._ready_at:
                return None

        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for role, text in list(history)[-6:]:
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": user})
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        params = {"referrer": self.referrer} if self.use_referrer else None
        try:
            resp = self._session.post(
                self.url,
                params=params,
                json=payload,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": "VikaAI/2.0 (+https://vikaai.ru)",
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            return None

        if resp.status_code in (401, 402, 403, 429):
            wait = parse_retry_after(resp.headers.get("Retry-After"))
            if wait is None:
                wait = parse_retry_after(resp.text[:4000])
            self._block(wait or self.cooldown, f"HTTP {resp.status_code}")
            return None

        if resp.status_code >= 400:
            self.last_error = f"HTTP {resp.status_code}"
            return None

        try:
            data = resp.json()
        except ValueError:
            self.last_error = "ответ не JSON"
            return None

        text = _extract_text(data)
        if not text:
            self.last_error = "пустой ответ модели"
            return None

        # Успешный запрос тоже расходует бесплатный лимит — выдерживаем паузу.
        self._block(self.cooldown, "")
        self.last_error = ""
        return text

    def _block(self, seconds: float, reason: str) -> None:
        with self._lock:
            self._ready_at = max(self._ready_at, time.monotonic() + seconds)
        if reason:
            self.last_error = reason


def _extract_text(data: object) -> str:
    """Достаёт content из OpenAI-совместимого ответа (dict или list)."""
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return _clean(content)
            if isinstance(choice.get("text"), str):
                return _clean(choice["text"])
    if isinstance(data.get("text"), str):
        return _clean(data["text"])
    return ""


def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*(?:Ответ|Answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    # Модель иногда добавляет служебный список источников — он дублирует UI.
    text = re.split(r"\n\s*(?:Источники|Sources)\s*:", text, maxsplit=1)[0]
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class MultiFreeLLM:
    """Цепочка безключевых моделей: основная Gemma 4, запасная Pollinations.

    Если основной канал на кулдауне или вернул ошибку, запрос уходит к
    следующему. Оба канала работают без ключа и без скачивания моделей.
    """

    def __init__(self, clients: Sequence[FreeLLM]) -> None:
        self.clients = list(clients)
        if not self.clients:
            raise ValueError("Нужен хотя бы один LLM-клиент.")
        primary = self.clients[0]
        self.name = primary.name
        self.model = primary.model
        self.provider = primary.provider

    @property
    def available(self) -> bool:
        return any(client.available for client in self.clients)

    @property
    def wait_seconds(self) -> float:
        return min(client.wait_seconds for client in self.clients)

    @property
    def last_error(self) -> str:
        return next(
            (client.last_error for client in self.clients if client.last_error), ""
        )

    def status(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "available": self.available,
            "wait_seconds": round(self.wait_seconds, 1),
            "last_error": self.last_error,
            "providers": [client.status() for client in self.clients],
        }

    def complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 700,
        temperature: float = 0.35,
        history: Sequence[tuple[str, str]] = (),
    ) -> str | None:
        for client in self.clients:
            if not client.available:
                continue
            try:
                text = client.complete(
                    system, user, max_tokens=max_tokens,
                    temperature=temperature, history=history,
                )
            except Exception:  # noqa: BLE001 — переходим к запасному каналу
                client.last_error = "сбой запроса"
                continue
            if text:
                self.name = client.name
                self.model = client.model
                self.provider = client.provider
                return text
        return None


def build_free_llm() -> MultiFreeLLM:
    """Собирает рабочую цепочку моделей без ключей и без локальных весов."""
    primary = FreeLLM(
        model=os.getenv("VIKA_LLM7_MODEL") or LLM7_MODEL,
        url=os.getenv("VIKA_LLM7_URL") or LLM7_URL,
        timeout=45.0,
        cooldown=LLM7_COOLDOWN,
        provider="llm7",
        use_referrer=False,
    )
    fallback = FreeLLM(provider="pollinations")
    return MultiFreeLLM([primary, fallback])

