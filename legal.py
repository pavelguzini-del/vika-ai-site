"""Правовые элементы сайта: реквизиты владельца, cookie-согласие, форма связи.

Общий для домашнего сервера (`web.py`) и сборки Vercel (`deploy/build_vercel.py`),
чтобы все страницы получали одинаковый баннер, подвал и проверку согласия.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
OWNER_CONFIG = HERE / "owner_info.json"
CONSENT_COMMON = HERE / "consent_common.html"
CONSENT_DOC = HERE / "consent.html"
CONSENT_PLACEHOLDER = "<!-- CONSENT_COMMON -->"
OWNER_PLACEHOLDER = "<!-- OWNER_INFO -->"
OWNER_DETAILS_PLACEHOLDER = "<!-- OWNER_DETAILS -->"
DEFAULT_EMAIL = "vikaai-ru@yandex.ru"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def load_owner_info() -> dict[str, str]:
    """Читает реквизиты из owner_info.json; пустые поля не подставляются."""
    data: dict[str, str] = {}
    try:
        raw = json.loads(OWNER_CONFIG.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data = {
                str(k): str(v).strip()
                for k, v in raw.items()
                if isinstance(v, (str, int, float))
            }
    except (OSError, ValueError):
        pass
    return {
        "owner": data.get("owner", ""),
        "address": data.get("address", ""),
        "inn": data.get("inn", ""),
        "email": data.get("email") or DEFAULT_EMAIL,
    }


def owner_footer_html() -> str:
    """Единый блок сведений о владельце (149-ФЗ) и ИНН (реестр РКН)."""
    info = load_owner_info()
    parts: list[str] = []
    if info["owner"]:
        parts.append("Владелец: " + html.escape(info["owner"]))
    if info["address"]:
        parts.append("Адрес: " + html.escape(info["address"]))
    if info["inn"]:
        parts.append("ИНН: " + html.escape(info["inn"]))
    email = html.escape(info["email"], quote=True)
    parts.append(f'<a href="mailto:{email}">{html.escape(info["email"])}</a>')
    parts.append('<a href="/privacy">Политика конфиденциальности</a>')
    parts.append('<a href="/consent">Согласие на обработку ПДн</a>')
    parts.append('<a href="/cookies">Cookie и настройки аналитики</a>')
    return '<div class="vika-owner" id="vika-owner">' + " · ".join(parts) + "</div>"


def consent_common_html() -> str:
    """Баннер согласия + отложенная загрузка Яндекс.Метрики + реквизиты."""
    text = CONSENT_COMMON.read_text(encoding="utf-8")
    return text.replace(OWNER_PLACEHOLDER, owner_footer_html())


def owner_details_html() -> str:
    """Реквизиты оператора внутри текста «Согласия на обработку ПДн»."""
    info = load_owner_info()
    rows: list[str] = []
    if info["owner"]:
        rows.append("<p class=\"owner\">Оператор: " + html.escape(info["owner"]) + "</p>")
    if info["address"]:
        rows.append("<p class=\"owner\">Адрес: " + html.escape(info["address"]) + "</p>")
    if info["inn"]:
        rows.append("<p class=\"owner\">ИНН: " + html.escape(info["inn"]) + "</p>")
    email = html.escape(info["email"], quote=True)
    rows.append(
        "<p class=\"owner\">Электронная почта: "
        + f'<a href="mailto:{email}">{html.escape(info["email"])}</a></p>'
    )
    return "\n      ".join(rows)


def consent_page_html() -> str:
    """Отдельный документ «Согласие на обработку персональных данных»."""
    text = CONSENT_DOC.read_text(encoding="utf-8")
    return (
        text.replace(OWNER_DETAILS_PLACEHOLDER, owner_details_html())
        .replace(CONSENT_PLACEHOLDER, consent_common_html())
    )


def render_page(name: str) -> str:
    """Отдаёт HTML страницы со вставленным общим блоком согласия и реквизитов."""
    text = (HERE / name).read_text(encoding="utf-8")
    return (
        text.replace(OWNER_DETAILS_PLACEHOLDER, owner_details_html())
        .replace(CONSENT_PLACEHOLDER, consent_common_html())
    )


def contact_mailto(data: dict[str, str]) -> str:
    """Ссылка для доставки проверенного обращения через почтовый клиент пользователя."""
    info = load_owner_info()
    subject = "Обращение с сайта Вика AI"
    if data.get("name"):
        subject += " — " + data["name"]
    lines = []
    if data.get("name"):
        lines.append("Имя: " + data["name"])
    lines.append("Email: " + data["email"])
    lines.append("")
    lines.append(data["message"])
    return (
        f"mailto:{quote(info['email'], safe='@')}"
        f"?subject={quote(subject)}&body={quote(chr(10).join(lines))}"
    )


def validate_contact(payload: dict) -> dict[str, str]:
    """Проверяет форму обратной связи; без согласия отправка запрещена."""
    if not isinstance(payload, dict):
        raise ValueError("Некорректный запрос.")

    consent = payload.get("consent")
    if consent is not True and str(consent).strip().lower() not in ("on", "true", "1", "yes"):
        raise ValueError("Поставьте отметку о согласии на обработку персональных данных.")

    email = str(payload.get("email", "")).strip()
    if not email or len(email) > 200 or not EMAIL_RE.match(email):
        raise ValueError("Укажите корректный адрес электронной почты.")

    message = str(payload.get("message", "")).strip()
    if not message:
        raise ValueError("Напишите сообщение.")
    if len(message) > 4000:
        raise ValueError("Сообщение слишком длинное (максимум 4000 символов).")

    name = str(payload.get("name", "")).strip()
    if len(name) > 120:
        raise ValueError("Имя слишком длинное (максимум 120 символов).")

    return {"name": name, "email": email, "message": message}
