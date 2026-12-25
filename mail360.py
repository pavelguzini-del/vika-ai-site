"""Вика 360: настоящая почта, краткий пересказ и контекст писем.

Никаких ключей и секретов в модуле нет: адрес и пароль приложения приходят
в запросе и живут только в памяти одного вызова функции.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import email as email_lib
import hashlib
import html as html_lib
import imaplib
import re
import smtplib
import socket
from email import policy
from email.header import decode_header
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any

from wiki_neuro.llm import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    LLM7_MODEL,
    LLM7_URL,
    FreeLLM,
    MultiFreeLLM,
)

IMAP_PORT = 993
SMTP_PORT = 465
SMTP_PORT_STARTTLS = 587

# Пресеты для популярных почт. Для остальных пробуем imap./smtp.<домен>.
_MAIL_PRESETS = {
    "yandex.ru":  {"imap": "imap.yandex.ru", "smtp": "smtp.yandex.ru"},
    "ya.ru":      {"imap": "imap.yandex.ru", "smtp": "smtp.yandex.ru"},
    "yandex.com": {"imap": "imap.yandex.com", "smtp": "smtp.yandex.com"},
    "narod.ru":   {"imap": "imap.yandex.ru", "smtp": "smtp.yandex.ru"},
    "gmail.com":  {"imap": "imap.gmail.com", "smtp": "smtp.gmail.com"},
    "googlemail.com": {"imap": "imap.gmail.com", "smtp": "smtp.gmail.com"},
    "mail.ru":    {"imap": "imap.mail.ru", "smtp": "smtp.mail.ru"},
    "inbox.ru":   {"imap": "imap.mail.ru", "smtp": "smtp.mail.ru"},
    "list.ru":    {"imap": "imap.mail.ru", "smtp": "smtp.mail.ru"},
    "bk.ru":      {"imap": "imap.mail.ru", "smtp": "smtp.mail.ru"},
    "internet.ru":{"imap": "imap.mail.ru", "smtp": "smtp.mail.ru"},
    "rambler.ru": {"imap": "imap.rambler.ru", "smtp": "smtp.rambler.ru"},
    "outlook.com":{"imap": "outlook.office365.com", "smtp": "smtp.office365.com", "smtp_port": 587},
    "hotmail.com":{"imap": "outlook.office365.com", "smtp": "smtp.office365.com", "smtp_port": 587},
    "live.com":   {"imap": "outlook.office365.com", "smtp": "smtp.office365.com", "smtp_port": 587},
    "icloud.com": {"imap": "imap.mail.me.com", "smtp": "smtp.mail.me.com", "smtp_port": 587},
    "me.com":     {"imap": "imap.mail.me.com", "smtp": "smtp.mail.me.com", "smtp_port": 587},
    "mac.com":    {"imap": "imap.mail.me.com", "smtp": "smtp.mail.me.com", "smtp_port": 587},
    "yahoo.com":  {"imap": "imap.mail.yahoo.com", "smtp": "smtp.mail.yahoo.com"},
}
# Vercel ограничивает тело запроса 4,5 МБ, поэтому с запасом берём 3 МБ
# на вложения: base64 увеличивает объём примерно в полтора раза.
MAX_ATTACHMENT = 2 * 1024 * 1024
MAX_TOTAL_ATTACHMENTS = 3 * 1024 * 1024
VERSION = "1.0.1.2"

# Порог уверенности, ниже которого событие не добавляется автоматически.
# Должен совпадать с порогом в 360.html (autoAdd).
AUTO_CONFIDENCE = 0.7

_MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
    "январь": 1, "февраль": 2, "март": 3, "апрель": 4, "май": 5, "июнь": 6,
    "июль": 7, "август": 8, "сентябрь": 9, "октябрь": 10, "ноябрь": 11, "декабрь": 12,
}
# Винительный падеж для формулировок «в среду», «в пятницу» и т. п.
_WEEKDAYS = {"понедельник": 0, "вторник": 1, "среду": 2, "четверг": 3,
             "пятницу": 4, "субботу": 5, "воскресенье": 6}
_WEEKDAY_SHORT = {"пн": 0, "вт": 1, "ср": 2, "чт": 3, "пт": 4, "сб": 5, "вс": 6}
_NUM_WORDS = {
    "один": 1, "одна": 1, "одного": 1, "два": 2, "две": 2, "двух": 2,
    "три": 3, "трёх": 3, "трех": 3, "четыре": 4, "четырёх": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
}

# Три короткие строки без вступлений: суть, дата/место, действие.
_SYSTEM = (
    "Три короткие строки о письме, без вступлений и нумерации.\n"
    "До 25 слов в каждой: суть, дата/время/место, что нужно сделать.\n"
    "Не задавай вопросов и не придумывай даты, имена и факты, которых нет в письме."
)

# Кэш пересказов в памяти одного инстанса функции + подсказка из браузера.
# Ключ — SHA-256 от темы и текста письма; секреты и пароли в ключ не попадают.
_SUMMARY_CACHE: dict[str, str] = {}
_SUMMARY_CACHE_MAX = 200

_LLM: Any = None


def _llm():
    """Отдельная цепочка для писем: без 30-секундного кулдауна между вызовами.

    Основная цепочка чата намеренно делает паузу после каждого ответа, чтобы
    не сжечь бесплатный лимит. Здесь за один запрос пересказывается до 8 писем,
    поэтому пауза сокращена до одной секунды.
    """
    global _LLM
    if _LLM is None:
        primary = FreeLLM(
            model=LLM7_MODEL, url=LLM7_URL, timeout=20,
            cooldown=1.0, provider="llm7", use_referrer=False,
        )
        fallback = FreeLLM(
            model=DEFAULT_MODEL, url=DEFAULT_URL, timeout=20,
            cooldown=1.0, provider="pollinations",
        )
        _LLM = MultiFreeLLM([primary, fallback])
    return _LLM


def _decode(value: str | None) -> str:
    if not value:
        return ""
    out = []
    for chunk, enc in decode_header(str(value)):
        if isinstance(chunk, bytes):
            try:
                out.append(chunk.decode(enc or "utf-8", "replace"))
            except LookupError:
                out.append(chunk.decode("utf-8", "replace"))
        else:
            out.append(str(chunk))
    return "".join(out).strip()


def _body(msg: email_lib.message.Message) -> str:
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() != "text/plain":
                continue
            payload = part.get_payload(decode=True)
            if payload:
                charset = part.get_content_charset() or "utf-8"
                try:
                    parts.append(payload.decode(charset, "replace"))
                except LookupError:
                    parts.append(payload.decode("utf-8", "replace"))
            if parts:
                break
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            try:
                parts.append(payload.decode(charset, "replace"))
            except LookupError:
                parts.append(payload.decode("utf-8", "replace"))
    text = "\n".join(parts)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _html_parts(msg: email_lib.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() != "text/html":
                continue
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, "replace")
            except LookupError:
                return payload.decode("utf-8", "replace")
        return ""
    if msg.get_content_type() != "text/html":
        return ""
    payload = msg.get_payload(decode=True)
    if not payload:
        return ""
    charset = msg.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, "replace")
    except LookupError:
        return payload.decode("utf-8", "replace")


def _html_to_text(raw: str) -> str:
    s = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>", " ", raw or "")
    s = re.sub(r"(?i)<br\s*/?>|</(?:p|div|tr|li|h[1-6]|table)\s*>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = html_lib.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def _clean_html(raw: str) -> str:
    """Отдаём HTML почти как есть: пользователь попросил выполнять скрипты.

    Безопасность обеспечивает браузерный iframe с sandbox="allow-scripts":
    у контента из письма будет собственный источник, и он не сможет прочитать
    DOM родительской страницы или сохранённые настройки.
    """
    return (raw or "")[:80000].strip()


def _incoming_attachments(msg: email_lib.message.Message) -> list[dict]:
    out = []
    if not msg.is_multipart():
        return out
    for part in msg.walk():
        if part.get_content_disposition() != "attachment":
            continue
        name = _decode(part.get_filename()) or "вложение"
        payload = part.get_payload(decode=True) or b""
        out.append({"name": name, "size": len(payload)})
    return out[:20]


def _summary_hash(subject: str, body: str) -> str:
    """Стабильный хэш письма для кэша пересказов (браузер и сервер считают одинаково)."""
    s = re.sub(r"\r\n?", "\n", subject or "").strip()
    b = re.sub(r"\r\n?", "\n", body or "").strip()[:6000]
    norm = s + "\n" + b
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _trim_words(line: str, limit: int = 25) -> str:
    words = line.split()
    if len(words) <= limit:
        return line
    return " ".join(words[:limit]) + "…"


def _heuristic_summary(text: str) -> str:
    """Резервный пересказ: три короткие строки, если обе LLM недоступны."""
    clean = re.sub(r"\s+", " ", text).strip()
    # Не разрываем адреса и сокращения вида «ул. Рубинштейна».
    for abbr in ("ул.", "г.", "д.", "кв.", "стр.", "т. д.", "т.д."):
        clean = clean.replace(abbr, abbr.replace(".", "·"))
    sentences = [s.strip().replace("·", ".") for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]
    if not sentences:
        return "Письмо без текста: возможно, оно содержит только вложения."
    keys = re.compile(
        r"встреч|созвон|дедлайн|срок|до \d|отчёт|прошу|просьба|подтверд|"
        r"завтра|послезавтра|сегодня|через \d|через [а-яё]+ дня|"
        r"январ|феврал|март|апрел|май|июн|июл|август|сентябр|октябр|ноябр|декабр",
        re.I,
    )
    scored = sorted(sentences, key=lambda s: (bool(keys.search(s)), len(s)), reverse=True)
    chosen = scored[:3]
    chosen.sort(key=lambda s: sentences.index(s))
    lines = [_trim_words(re.sub(r"^[•\-*\d.)\s]+", "", s), 25)[:230] for s in chosen]
    while len(lines) < 3 and len(lines) < len(sentences):
        extra = next((s for s in sentences if s not in chosen), None)
        if not extra:
            break
        chosen.append(extra)
        lines.append(_trim_words(re.sub(r"^[•\-*\d.)\s]+", "", extra), 25)[:230])
    return "\n".join(lines)


def _clean_summary(answer: str) -> str:
    answer = re.sub(r"^\s*(?:Кратко|Пересказ|Итог)\s*:\s*", "", answer, flags=re.I)
    answer = re.sub(r"^\s*(?:[•\-*]|(?:\d+[.)]))\s*", "", answer, flags=re.M)
    lines = [_trim_words(line.strip(), 25) for line in answer.splitlines() if line.strip()]
    if len(lines) < 3:
        expanded: list[str] = []
        for line in lines:
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", line) if p.strip()]
            expanded.extend(parts if len(parts) > 1 else [line])
        lines = [_trim_words(p, 25) for p in expanded]
    if not lines:
        return ""
    return "\n".join(lines[:3])[:900]


def summarize_with_source(text: str, digest: str | None = None,
                          browser_cache: dict[str, str] | None = None) -> tuple[str, str]:
    """Возвращает (пересказ, источник) с кэшем по хэшу письма.

    Источник: browser-cache, server-cache, model или fallback.
    """
    clean = re.sub(r"\s+", " ", text).strip()[:3000]
    if not clean:
        return "Письмо без текста: возможно, оно содержит только вложения.", "fallback"

    digest = digest or hashlib.sha256(clean.encode("utf-8")).hexdigest()
    if browser_cache:
        cached = browser_cache.get(digest)
        if isinstance(cached, str) and cached.strip():
            return _clean_summary(cached) or cached.strip()[:900], "browser-cache"
    cached = _SUMMARY_CACHE.get(digest)
    if cached:
        return cached, "server-cache"

    answer = None
    try:
        answer = _llm().complete(_SYSTEM, "Письмо:\n" + clean,
                                 max_tokens=240, temperature=0.2)
    except Exception:  # noqa: BLE001 — всегда есть локальный пересказ
        answer = None
    result = _clean_summary(answer) if answer else ""
    source = "model" if result else "fallback"
    if not result:
        result = _heuristic_summary(clean)
    if len(_SUMMARY_CACHE) >= _SUMMARY_CACHE_MAX:
        _SUMMARY_CACHE.clear()
    _SUMMARY_CACHE[digest] = result
    return result, source


def summarize(text: str) -> str:
    return summarize_with_source(text)[0]


def _roll_year(result: dt.date, now: dt.datetime) -> dt.date:
    """Для даты без года: если дата давно прошла, presumed — следующий год."""
    if result < now.date() - dt.timedelta(days=60):
        try:
            return result.replace(year=result.year + 1)
        except ValueError:  # 29 февраля
            return result
    return result


def _parse_date_detail(text: str, now: dt.datetime) -> tuple[str, float]:
    """Разбирает русские даты и возвращает (ISO-дата, уверенность формата)."""
    low = text.lower()

    # Явная дата с годом: 22.12.2026, 22/12/26, 2026-12-22.
    m = re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", low)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat(), 0.98
        except ValueError:
            pass

    # «22 декабря 2026», «22 декабря».
    m = re.search(r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")(?:\s+(\d{4}))?", low)
    if m:
        day = int(m.group(1))
        month = _MONTHS[m.group(2)]
        year = int(m.group(3)) if m.group(3) else now.year
        try:
            result = dt.date(year, month, day)
            if not m.group(3):
                result = _roll_year(result, now)
            return result.isoformat(), 0.92
        except ValueError:
            pass

    # «22.12», «22/12», «22.12.26» — день первый, как принято в русском.
    # Не путаем с временем вида 09.12: после точки/слэша не должно быть «:».
    for m in re.finditer(r"(?<![\d:])(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?(?!\s*[:]\d)", low):
        day, month = int(m.group(1)), int(m.group(2))
        if not (1 <= month <= 12) or not (1 <= day <= 31):
            continue
        year = int(m.group(3)) if m.group(3) else now.year
        if year < 100:
            year += 2000
        try:
            result = dt.date(year, month, day)
            if not m.group(3):
                result = _roll_year(result, now)
            return result.isoformat(), 0.88
        except ValueError:
            continue

    # «через два дня», «через 2 дня», «через две недели», «через неделю».
    if re.search(r"\bчерез\s+недел(?:ю|и|ь)\b", low):
        return (now.date() + dt.timedelta(days=7)).isoformat(), 0.86
    m = re.search(
        r"\bчерез\s+(?:(\d{1,2})|(" + "|".join(_NUM_WORDS) + r")|пару)\s*"
        r"(дн(?:я|ей|ь)|суток|недел(?:ю|и|ь))?",
        low,
    )
    if m:
        raw = m.group(1) or m.group(2)
        amount = int(raw) if raw and raw.isdigit() else (2 if raw == "пару" else _NUM_WORDS[raw])
        if m.group(3) and m.group(3).startswith("недел"):
            amount *= 7
        return (now.date() + dt.timedelta(days=amount)).isoformat(), 0.86

    if re.search(r"\bпослезавтра\b", low):
        return (now.date() + dt.timedelta(days=2)).isoformat(), 0.88
    if re.search(r"\bзавтра\b", low):
        return (now.date() + dt.timedelta(days=1)).isoformat(), 0.88
    if re.search(r"\bсегодня\b", low):
        return now.date().isoformat(), 0.88

    # «в среду», «в пятницу», «в понедельник», короткие «в ср».
    m = re.search(r"\b(?:в|во)\s+(" + "|".join(_WEEKDAYS) + r")\b", low)
    if not m:
        m = re.search(r"\b(?:в|во)\s+(" + "|".join(_WEEKDAY_SHORT) + r")\b", low)
    if m:
        word = m.group(1)
        target = _WEEKDAYS.get(word, _WEEKDAY_SHORT.get(word))
        if target is not None:
            delta = (target - now.weekday()) % 7 or 7
            if re.search(r"\bследующ\w+\s+недел", low):
                delta += 7 if delta < 7 else 0
            return (now.date() + dt.timedelta(days=delta)).isoformat(), 0.84

    return "", 0.0


def _parse_date(text: str, now: dt.datetime) -> str:
    return _parse_date_detail(text, now)[0]


def extract_context(subject: str, body: str, from_addr: str,
                    now: dt.datetime | None = None) -> dict:
    text = (subject or "") + "\n" + (body or "")
    low = text.lower()
    now = now or dt.datetime.now()

    date_iso, date_conf = _parse_date_detail(text, now)
    times = re.findall(r"\b(\d{1,2}):(\d{2})\b", text)
    if not times:
        times = re.findall(r"\b(?:в|во|к|с)\s+(\d{1,2})\.(\d{2})\b", low)
    valid_times = [(int(h), int(m)) for h, m in times
                   if int(h) <= 23 and int(m) <= 59]
    time_str = "%02d:%02d" % valid_times[0] if valid_times else ""

    place = ""
    skip_place = set(_WEEKDAYS) | set(_WEEKDAY_SHORT) | set(_NUM_WORDS) | {
        "послезавтра", "завтра", "сегодня", "понедельник", "вторник", "среда",
        "четверг", "пятница", "суббота", "воскресенье",
    }
    for pm in re.finditer(r"\b(?:в|во)\s+([А-Яа-яЁё][а-яёЁА-Я-]{2,55})\b", text):
        candidate = pm.group(1).strip()
        first_word = candidate.split()[0].lower()
        if first_word in skip_place:
            continue
        place = candidate
        break

    emails = re.findall(r"[\w.+-]+@[\w-]+\.[A-Za-zА-Яа-я]{2,}", text + " " + from_addr)
    names = re.findall(r"\b([А-ЯЁ][а-яё]{2,}\s+[А-ЯЁ][а-яё]{2,})\b", body or "")
    participants = []
    for item in emails + names:
        item = item.strip()
        if item and item.lower() not in [p.lower() for p in participants]:
            participants.append(item)
        if len(participants) >= 6:
            break

    if re.search(r"встреч|созвон|встретимся|приглаша|встречаемся|совещани|"
                 r"собрани|планерк|семинар|вебинар|брифинг|мероприяти", low):
        intent = "встреча"
    elif re.search(r"дедлайн|срок|отчёт|до \d{1,2}|оплат|сдать|переслат", low):
        intent = "задача"
    else:
        intent = "информация"

    if date_iso and time_str:
        confidence = max(0.95, date_conf)
    elif date_iso:
        confidence = date_conf
    else:
        confidence = 0.35
    if intent == "информация":
        confidence = min(confidence, 0.45)
    confidence = round(confidence, 2)

    return {
        "date": date_iso,
        "time": time_str,
        "place": place[:60],
        "participants": participants,
        "intent": intent,
        "confidence": round(confidence, 2),
        "title": (subject or "Событие из письма").strip()[:90],
        "note": re.sub(r"\s+", " ", body or "").strip()[:300],
    }


def fetch_messages(address: str, password: str, limit: int = 8,
                   summary_cache: dict[str, str] | None = None) -> list[dict]:
    """Читает настоящие письма по IMAP и разбирает их Викой."""
    address, domain = _email_parts(address)
    if not password or len(password) < 4:
        raise ValueError("Введите пароль от почты или пароль приложения.")
    limit = max(1, min(int(limit or 8), 20))
    preset = _MAIL_PRESETS.get(domain)
    imap_host = preset["imap"] if preset else f"imap.{domain}"

    try:
        client = imaplib.IMAP4_SSL(imap_host, IMAP_PORT, timeout=25)
    except (OSError, socket.timeout, imaplib.IMAP4.error) as exc:
        hint = "" if preset else f" Для {domain} сервер {imap_host} не ответил — возможно, у этой почты другой IMAP-адрес или IMAP выключен."
        raise ValueError("Не удалось соединиться с почтовым сервером: " + type(exc).__name__ + "." + hint) from exc

    try:
        try:
            client.login(address, password)
            client.select("INBOX")
            typ, data = client.search(None, "ALL")
            if typ != "OK":
                raise ValueError("Не удалось получить список писем.")
        except ValueError:
            raise
        except imaplib.IMAP4.error as exc:
            message = str(exc).lower()
            if "authenticationfailed" in message or "login failed" in message or "invalid" in message:
                raise ValueError("Проверьте адрес и пароль. Для Gmail, Яндекса и некоторых других почт нужен пароль приложения; также может быть выключен IMAP в настройках почты.") from exc
            raise ValueError("Ошибка авторизации в почте: " + str(exc)[:120]) from exc
        except socket.timeout as exc:
            raise ValueError("Почта не ответила вовремя. Повторите попытку.") from exc

        uids = (data[0].split() if data and data[0] else [])[-limit:][::-1]
        results = []
        for uid in uids:
            try:
                typ, raw = client.fetch(uid, "(RFC822)")
                if typ != "OK" or not raw or not raw[0]:
                    continue
                msg = BytesParser(policy=policy.compat32).parsebytes(raw[0][1])
                subject = _decode(msg.get("Subject"))
                sender = _decode(msg.get("From"))
                date_header = _decode(msg.get("Date"))
                html_raw = _html_parts(msg)
                plain = _body(msg)
                if not plain and html_raw:
                    plain = _html_to_text(html_raw)
                elif re.search(r"(?i)<\s*(?:html|body|div|p|br|span|table|tr|td|a\s+href|h[1-6]|ul|li)\b", plain or ""):
                    plain = _html_to_text(plain)
                body = plain[:6000]
                digest = _summary_hash(subject, body)
                summary, source = summarize_with_source(
                    body or subject,
                    digest=digest,
                    browser_cache=summary_cache,
                )
                results.append({
                    "uid": uid.decode("ascii", "replace"),
                    "from": sender or "Неизвестный отправитель",
                    "subject": subject or "(без темы)",
                    "date": date_header[:40],
                    "preview": re.sub(r"\s+", " ", body)[:220],
                    "summary": summary,
                    "summary_source": source,
                    "summary_hash": _summary_hash(subject, body),
                    "context": extract_context(subject, body, sender),
                    "full_text": plain[:30000],
                    "html": _clean_html(html_raw),
                    "attachments": _incoming_attachments(msg),
                })
            except Exception:  # noqa: BLE001 — одно битое письмо не ломает всю пачку
                continue
        return results
    finally:
        try:
            client.logout()
        except Exception:  # noqa: BLE001
            pass


_RECIPIENT_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def _email_parts(address: str) -> tuple[str, str]:
    address = (address or "").strip()
    if "@" not in address or address.count("@") != 1:
        raise ValueError("Введите корректный адрес почты.")
    local, domain = address.rsplit("@", 1)
    local = local.strip()
    domain = domain.strip().lower()
    if not local or not domain or "." not in domain or " " in address:
        raise ValueError("Введите корректный адрес почты.")
    return address, domain


def _resolve_hosts(address: str) -> tuple[str, str, int]:
    address, domain = _email_parts(address)
    preset = _MAIL_PRESETS.get(domain)
    if preset:
        return preset["imap"], preset["smtp"], int(preset.get("smtp_port", SMTP_PORT))
    return f"imap.{domain}", f"smtp.{domain}", SMTP_PORT


def _recipients(raw: Any) -> list[str]:
    items = [x.strip() for x in re.split(r"[,;\n]+", str(raw or "")) if x.strip()]
    if not items:
        raise ValueError("Укажите адрес получателя.")
    if len(items) > 20:
        raise ValueError("Можно указать не больше 20 получателей за раз.")
    for item in items:
        if not _RECIPIENT_RE.fullmatch(item):
            raise ValueError("Некорректный адрес получателя: " + item[:60])
    return items


def _attachments(raw: Any) -> list[tuple[str, bytes, str, str]]:
    items = raw if isinstance(raw, list) else []
    if len(items) > 10:
        raise ValueError("Можно прикрепить не больше 10 файлов.")
    files: list[tuple[str, bytes, str, str]] = []
    total = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "файл").replace("\\", "/").split("/")[-1].strip()[:120]
        name = re.sub(r"[\x00-\x1f]", "", name) or "файл"
        encoded = str(item.get("data") or "")
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Не удалось прочитать вложение «" + name + "».") from exc
        if not data:
            continue
        if len(data) > MAX_ATTACHMENT:
            raise ValueError("Файл «" + name + "» больше 2 МБ.")
        total += len(data)
        if total > MAX_TOTAL_ATTACHMENTS:
            raise ValueError("Вложения вместе больше 3 МБ — ограничение хостинга.")
        ctype = str(item.get("type") or "application/octet-stream").split(";")[0].strip().lower()
        maintype, _, subtype = ctype.partition("/")
        maintype = re.sub(r"[^a-z0-9]", "", maintype) or "application"
        subtype = re.sub(r"[^a-z0-9.+-]", "", subtype) or "octet-stream"
        files.append((name, data, maintype, subtype))
    return files


def send_message(address: str, password: str, to: str, subject: str, body: str,
                 attachments: Any = None) -> dict:
    """Отправляет настоящее письмо через SMTP выбранной почты."""
    address, domain = _email_parts(address)
    if not password:
        raise ValueError("Введите пароль от почты или пароль приложения.")
    _, smtp_host, smtp_port = _resolve_hosts(address)

    recipients = _recipients(to)
    clean_subject = re.sub(r"\s+", " ", str(subject or "")).strip()[:200] or "(без темы)"
    clean_body = str(body or "")[:20000]
    if not clean_body.strip():
        raise ValueError("Напишите текст письма.")
    files = _attachments(attachments)

    message = EmailMessage(policy=policy.SMTP)
    message["From"] = address
    message["To"] = ", ".join(recipients)
    message["Subject"] = clean_subject
    message.set_content(clean_body, subtype="plain", charset="utf-8")
    for name, data, maintype, subtype in files:
        message.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)

    preset = _MAIL_PRESETS.get(domain)
    ports = [smtp_port] if preset else [SMTP_PORT, SMTP_PORT_STARTTLS]
    last_exc: Exception | None = None
    refused = None
    sent = False
    for port in ports:
        try:
            if port == SMTP_PORT_STARTTLS:
                with smtplib.SMTP(smtp_host, port, timeout=30) as client:
                    client.ehlo()
                    client.starttls()
                    client.ehlo()
                    client.login(address, password)
                    refused = client.send_message(message, from_addr=address, to_addrs=recipients)
            else:
                with smtplib.SMTP_SSL(smtp_host, port, timeout=30) as client:
                    client.login(address, password)
                    refused = client.send_message(message, from_addr=address, to_addrs=recipients)
            sent = True
            break
        except smtplib.SMTPAuthenticationError as exc:
            raise ValueError("Проверьте адрес и пароль. Для Gmail, Яндекса и некоторых других почт нужен пароль приложения; также может быть выключена отправка в настройках.") from exc
        except smtplib.SMTPRecipientsRefused as exc:
            raise ValueError("Почта не приняла адрес получателя. Проверьте его.") from exc
        except (smtplib.SMTPException, OSError, socket.timeout) as exc:
            last_exc = exc
            continue
    if not sent:
        hint = "" if preset else f" Для {domain} пробовались {smtp_host}:465 и {smtp_host}:587."
        name = type(last_exc).__name__ if last_exc else "ошибка"
        raise ValueError("Не удалось отправить письмо: " + name + "." + hint)
    if refused:
        raise ValueError("Почта не приняла адреса: " + ", ".join(sorted(refused)) + ".")

    return {"to": recipients, "subject": clean_subject, "attachments": len(files)}
