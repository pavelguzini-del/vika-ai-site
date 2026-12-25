"""Разбор текста Википедии: ударения, разделы, предложения, чанки, токены."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .wiki_api import Page

HEADER_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1$")
WORD_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)
BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+(?=(?:[«\"(]?[А-ЯЁA-Z0-9]))")
# Сокращения, после которых точка не завершает предложение.
ABBREVIATIONS = {
    "др", "рус", "англ", "нем", "фр", "лат", "греч", "дореф", "им", "ул",
    "рис", "см", "ср", "напр", "проф", "акад", "тыс", "млн", "млрд", "ст",
    "стр", "гг", "вв", "ред", "пер", "изд", "т", "е", "д", "п", "г", "в",
    "н", "э", "с", "мл", "кг", "км",
}

# Служебные разделы Википедии, в которых нет знаний по теме.
EXCLUDED_SECTIONS = {
    "см. также", "ссылки", "литература", "примечания", "источники",
    "библиография", "содержание", "примечание", "notes", "references",
    "external links", "see also", "further reading", "bibliography",
    "sources", "citations", "footnotes",
}
EXCLUDED_PREFIXES = ("примечан", "ссылк", "литератур", "библиограф", "источник")


def is_service_section(title: str) -> bool:
    leaf = title.split("→")[-1].strip().lower()
    return leaf in EXCLUDED_SECTIONS or leaf.startswith(EXCLUDED_PREFIXES)


def strip_stress(text: str) -> str:
    """Убирает знаки ударения из текста Википедии (U+0301, U+0300)."""
    return text.replace("\u0301", "").replace("\u0300", "")


def split_sentences(text: str) -> list[str]:
    """Грубое, но устойчивое деление на предложения (в т.ч. для русского)."""
    text = strip_stress(text).replace("\r", " ")
    parts: list[str] = []
    for block in re.split(r"\n{2,}|\n", text):
        block = re.sub(r"\s+", " ", block).strip()
        if not block:
            continue
        parts.extend(_split_block(block))
    return parts


def _split_block(block: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    for match in BOUNDARY_RE.finditer(block):
        before = block[start : match.start()]
        tail = re.search(r"([A-Za-zА-Яа-яЁё]+)\.$", before)
        if tail:
            word = tail.group(1).lower()
            # Инициалы и сокращения («Л. Н. Толстой», «рус. дореф.»).
            if len(word) == 1 or word in ABBREVIATIONS:
                continue
        sentence = before.strip()
        if sentence:
            pieces.append(sentence)
        start = match.start()
    rest = block[start:].strip()
    if rest:
        pieces.append(rest)
    return pieces


@dataclass
class Chunk:
    """Фрагмент статьи — единица поиска и цитирования."""

    text: str
    title: str
    url: str
    section: str
    lang: str = "ru"

    @property
    def citation(self) -> str:
        return f"{self.title} — «{self.section}»"

    def as_context(self) -> str:
        return f"{self.text}"


@dataclass
class Section:
    title: str
    text: str


def parse_sections(text: str) -> list[Section]:
    """Делит вики-текст на разделы по заголовкам `== Название ==`."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    current = "Введение"

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(current, body))
        buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        match = HEADER_RE.match(stripped)
        if match:
            flush()
            level = len(match.group(1)) // 2 - 1
            name = strip_stress(match.group(2)).strip()
            stack = [(lvl, title) for lvl, title in stack if lvl < level]
            stack.append((level, name))
            current = " → ".join(title for _, title in stack)
            continue
        buf.append(line)

    flush()
    return sections


def make_chunks(
    pages: Iterable[Page],
    max_chars: int = 1100,
    overlap: int = 180,
    min_chars: int = 60,
) -> list[Chunk]:
    """Режет страницы на перекрывающиеся чанки, сохраняя раздел-источник."""
    chunks: list[Chunk] = []
    for page in pages:
        for section in parse_sections(page.text):
            if is_service_section(section.title):
                continue
            chunks.extend(
                _chunk_section(page, section, max_chars, overlap, min_chars)
            )
    return chunks


def _chunk_section(
    page: Page,
    section: Section,
    max_chars: int,
    overlap: int,
    min_chars: int,
) -> list[Chunk]:
    # Сначала дробим на абзацы, затем склеиваем их до нужного размера.
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", section.text) if p.strip()]
    if not paragraphs:
        paragraphs = [section.text.strip()]

    # Слишком длинный абзац режем по предложениям.
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        current = ""
        for sentence in split_sentences(para):
            if current and len(current) + len(sentence) + 1 > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    out: list[Chunk] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer}\n{piece}".strip() if buffer else piece
        if buffer and len(candidate) > max_chars:
            out.append(_make_chunk(buffer, page, section, min_chars))
            tail = _tail(buffer, overlap)
            buffer = f"{tail}\n{piece}".strip()
        else:
            buffer = candidate

    if buffer:
        out.append(_make_chunk(buffer, page, section, min_chars))

    return [c for c in out if c is not None]


def _tail(text: str, overlap: int) -> str:
    """Берёт последние ~overlap символов, по возможности с границы предложения."""
    if len(text) <= overlap:
        return text

    cut = len(text) - overlap
    window_start = max(0, cut - overlap)
    window = text[window_start:]
    boundaries = [window_start + m.end() for m in re.finditer(r"(?<=[.!?…])\s+", window)]

    # Ближайшая граница после начала перекрытия даёт аккуратный старт.
    for pos in boundaries:
        if pos >= cut:
            return text[pos:].strip()
    # Иначе — последняя граница перед ним, если перекрытие не раздувается.
    if boundaries and cut - boundaries[-1] <= overlap:
        return text[boundaries[-1]:].strip()

    tail = text[cut:]
    # Совсем без границ: хотя бы не начинаем с середины слова.
    space = tail.find(" ")
    if 0 <= space < 40:
        tail = tail[space + 1 :]
    return tail.strip()


def _make_chunk(
    text: str, page: Page, section: Section, min_chars: int
) -> Chunk | None:
    text = strip_stress(text).strip()
    if len(text) < min_chars:
        return None
    # Мусор из навигации и архивных ссылок.
    if text.count("http") >= 2 or "Wayback Machine" in text:
        return None
    return Chunk(text=text, title=page.title, url=page.url, section=section.title, lang=page.lang)


def words(text: str) -> list[str]:
    return WORD_RE.findall(strip_stress(text).lower())


def grams(text: str, n: int = 4) -> set[str]:
    """Символьные n-граммы слов — дешёвая замена стеммингу для русского."""
    result: set[str] = set()
    for word in words(text):
        if len(word) < 3:
            continue
        padded = f"^{word}$"
        for i in range(len(padded) - n + 1):
            result.add(padded[i : i + n])
    return result
