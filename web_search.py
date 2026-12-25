"""Поиск по интернету: Mwmbl/Bing, загрузка и очистка веб-страниц."""

from __future__ import annotations

import ipaddress
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests

from .retrieval import STOPWORDS
from .text import grams, words
from .wiki_api import USER_AGENT, Page

MWMBL_URL = "https://api.mwmbl.org/search"
BING_URL = "https://www.bing.com/search"
JINA_READER = "https://r.jina.ai/"
DEFAULT_TIMEOUT = 10.0
MAX_BYTES = 1_800_000
MAX_TEXT = 24_000

# Соцсети и видеохостинги почти всегда отдают заглушку без текста.
BLOCKED_HOSTS = {
    "youtube.com", "youtu.be", "instagram.com", "facebook.com", "fb.com",
    "twitter.com", "x.com", "tiktok.com", "vk.com", "ok.ru", "t.me",
    "telegram.me", "pinterest.com", "twitch.tv", "spotify.com",
    "apple.com", "music.apple.com", "google.com", "maps.google.com",
}

# Словари и переводчики: для вопроса «что такое…» они дают шум.
DICTIONARY_HOSTS = {
    "wiktionary.org", "ru.wiktionary.org", "en.wiktionary.org",
    "dic.academic.ru", "gufo.me", "kartaslov.ru", "reverso.net",
    "translate.yandex.ru", "slovaronline.com", "synonymonline.ru",
    "classes.ru", "gramota.ru",
}

SKIP_SUFFIXES = (
    ".pdf", ".zip", ".rar", ".7z", ".gz", ".exe", ".msi", ".apk",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".mp3", ".mp4", ".avi", ".mov", ".mkv", ".webm", ".wav",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
)

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "yclid", "gclid", "fbclid", "mc_cid", "mc_eid", "ref", "referrer",
    "_openstat", "from", "spm",
}

BOILERPLATE_RE = re.compile(
    r"^(?:читать также|читайте также|подпис|реклама|cookie|мы используем|"
    r"поделиться|комментари|смотрите также|related|advertisement|"
    r"все права защищены|©|copyright|наверх|вернуться наверх)\b",
    re.IGNORECASE,
)

QUESTION_WORDS = {
    "что", "кто", "как", "где", "когда", "почему", "зачем", "какой",
    "какая", "какое", "какие", "каких", "каком", "какую", "сколько",
    "такое", "такой", "такая", "расскажи", "расскажите", "объясни",
    "объясните", "ответь", "ответьте", "подскажи", "подскажите", "мне",
    "пожалуйста", "это", "ли", "же", "бы", "работает", "написал",
    "написала", "изобрёл", "изобрел", "создал", "создала", "является",
}


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    rank: int
    engine: str = ""


# --------------------------------------------------------------- разбор выдачи
def segments_text(value: object) -> str:
    """Mwmbl отдаёт заголовок и сниппет как строку или список фрагментов."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("value") or "")
    if isinstance(value, (list, tuple)):
        return "".join(segments_text(item) for item in value)
    return str(value)


def parse_mwmbl(payload: object) -> list[SearchResult]:
    if not isinstance(payload, list):
        return []
    out: list[SearchResult] = []
    for position, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        title = _clean_inline(segments_text(item.get("title")))
        snippet = _clean_inline(segments_text(item.get("extract")))
        out.append(SearchResult(title[:300], url, snippet[:500], position, "mwmbl"))
    return out


def parse_bing_rss(xml_text: str) -> list[SearchResult]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out: list[SearchResult] = []
    for position, item in enumerate(root.iter("item")):
        title = _clean_inline(item.findtext("title") or "")
        url = (item.findtext("link") or "").strip()
        snippet = _clean_inline(item.findtext("description") or "")
        if not url.startswith(("http://", "https://")):
            continue
        out.append(SearchResult(title[:300], url, snippet[:500], position, "bing"))
    return out


# ------------------------------------------------------------------ запросы
def keywords(question: str) -> str:
    text = re.sub(r"[«»\"'?!.,:;()\[\]{}]+", " ", question)
    kept = [
        word for word in text.split()
        if len(word) >= 2 and word.lower() not in QUESTION_WORDS
    ]
    return " ".join(kept).strip()


def search_queries(question: str) -> list[str]:
    question = _clean_inline(question)
    variants = [question] if question else []
    extra = keywords(question)
    if extra and extra.lower() != question.lower():
        variants.append(extra)
    return variants[:3]


class WebSearch:
    """Ищет в интернете через открытые API и умеет скачивать страницы."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT, max_results: int = 8) -> None:
        self.timeout = timeout
        self.max_results = max(1, max_results)

    # ------------------------------------------------------------------ поиск
    def search(self, question: str, limit: int | None = None) -> list[SearchResult]:
        limit = max(1, limit or self.max_results)
        collected: list[SearchResult] = []
        for query in search_queries(question):
            try:
                collected.extend(self._mwmbl(query))
            except Exception:
                pass
            if len(collected) >= limit * 3:
                break
        if len(_dedupe(collected)) < 4:
            for query in search_queries(question)[:2]:
                try:
                    collected.extend(self._bing(query))
                except Exception:
                    pass
        unique = _dedupe(collected)
        if not unique:
            return []
        return sorted(
            unique,
            key=lambda item: (_relevance(question, item), -item.rank),
            reverse=True,
        )[:limit]

    def _mwmbl(self, query: str) -> list[SearchResult]:
        resp = requests.get(
            MWMBL_URL,
            params={"s": query},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=(5, self.timeout),
        )
        resp.raise_for_status()
        return parse_mwmbl(resp.json())

    def _bing(self, query: str) -> list[SearchResult]:
        resp = requests.get(
            BING_URL,
            params={"q": query, "format": "rss", "count": "10"},
            headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml"},
            timeout=(5, min(self.timeout, 9.0)),
        )
        resp.raise_for_status()
        return parse_bing_rss(resp.text)

    # -------------------------------------------------------------- страницы
    def fetch_pages(
        self,
        results: Sequence[SearchResult],
        limit: int = 4,
    ) -> list[tuple[SearchResult, Page]]:
        chosen = [item for item in results if is_fetchable(item.url)][: max(0, limit) + 1]
        if not chosen:
            return []
        with ThreadPoolExecutor(max_workers=min(4, len(chosen))) as pool:
            pages = list(pool.map(self.fetch_page, chosen))
        out: list[tuple[SearchResult, Page]] = []
        for result, page in zip(chosen, pages):
            if page is not None:
                out.append((result, page))
            if len(out) >= limit:
                break
        return out

    def fetch_page(self, result: SearchResult) -> Page | None:
        direct = self._fetch_direct(result.url)
        page = direct
        if page is None or len(page.text) < 400:
            fallback = self._fetch_jina(result.url)
            if fallback is not None and (page is None or len(fallback.text) > len(page.text)):
                page = fallback
        if page is None:
            return None
        title = page.title or result.title or _host(result.url)
        snippet = result.snippet.strip()
        if snippet and snippet.lower() not in page.text.lower()[:2000]:
            page.text = f"{snippet}\n\n{page.text}"
        return Page(title=title[:300], url=page.url or result.url, text=page.text, lang="web")

    def _fetch_direct(self, url: str) -> Page | None:
        try:
            resp = requests.get(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8",
                    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.7",
                },
                timeout=(5, self.timeout),
                stream=True,
                allow_redirects=True,
            )
            resp.raise_for_status()
            # Редирект может увести на localhost/внутреннюю сеть — не ходим туда.
            if not is_public_url(resp.url):
                return None
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" not in ctype and "text/plain" not in ctype:
                return None

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(65536):
                total += len(chunk)
                if total > MAX_BYTES:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            if not raw:
                return None
            encoding = _guess_encoding(raw, ctype)
            body = raw.decode(encoding, "replace")
            if "html" in ctype:
                title, text = extract_html(body)
            else:
                title, text = "", _clean_inline(body)
            text = text[:MAX_TEXT].strip()
            if len(text) < 300:
                return None
            return Page(title=title, url=resp.url, text=text, lang="web")
        except (requests.RequestException, ValueError):
            return None

    def _fetch_jina(self, url: str) -> Page | None:
        try:
            resp = requests.get(
                JINA_READER + url,
                headers={"User-Agent": USER_AGENT, "Accept": "text/plain"},
                timeout=(6, 15),
            )
            resp.raise_for_status()
            text = resp.text
            if not text or "AuthenticationRequiredError" in text[:300]:
                return None
            title = ""
            match = re.search(r"^Title:\s*(.+)$", text, re.MULTILINE)
            if match:
                title = _clean_inline(match.group(1))
            marker = "Markdown Content:"
            if marker in text:
                text = text.split(marker, 1)[1]
            body = _clean_markdown(text)[:MAX_TEXT].strip()
            if len(body) < 300:
                return None
            return Page(title=title, url=url, text=body, lang="web")
        except (requests.RequestException, ValueError):
            return None


# ------------------------------------------------------------- HTML -> текст
class _TextExtractor(HTMLParser):
    SKIP = {
        "script", "style", "noscript", "template", "svg", "canvas", "iframe",
        "nav", "header", "footer", "aside", "form", "button", "select",
        "input", "label", "dialog",
    }
    BLOCK = {
        "p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "blockquote", "td", "th", "section", "article", "main", "pre", "dt",
        "dd",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.all_parts: list[str] = []
        self.main_parts: list[str] = []
        self.main_depth = 0
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs):  # noqa: ANN001
        tag = tag.lower()
        if tag == "title":
            self.in_title = True
        if tag in self.SKIP:
            self.skip += 1
        elif tag in ("article", "main") and self.skip == 0:
            self.main_depth += 1
        if tag in self.BLOCK:
            self._flush()

    def handle_startendtag(self, tag: str, attrs):  # noqa: ANN001
        self.handle_starttag(tag, attrs)
        if tag.lower() in self.SKIP and self.skip:
            self.skip -= 1
        elif tag.lower() in ("article", "main") and self.main_depth:
            self.main_depth -= 1

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag in self.BLOCK:
            self._flush()
        if tag in ("article", "main") and self.main_depth:
            self.main_depth -= 1
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self.in_title = False

    def handle_data(self, data: str):
        if self.in_title:
            self.title_parts.append(data)
            return
        if self.skip:
            return
        self._buffer.append(data)

    def close(self):
        self._flush()
        super().close()

    def _flush(self) -> None:
        text = _clean_inline(" ".join(self._buffer))
        self._buffer.clear()
        if not text:
            return
        self.all_parts.append(text)
        if self.main_depth:
            self.main_parts.append(text)


def extract_html(markup: str) -> tuple[str, str]:
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:
        pass
    title = _clean_inline(" ".join(parser.title_parts))
    all_text = _join_parts(parser.all_parts)
    main_text = _join_parts(parser.main_parts)
    body = main_text if len(main_text) >= 500 else all_text
    return title, body


def _join_parts(parts: Iterable[str]) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = _clean_inline(part)
        if len(text) < 12 or BOILERPLATE_RE.search(text):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return "\n\n".join(out)


def _clean_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"`{1,3}", "", text)
    lines = [_clean_inline(line) for line in text.splitlines()]
    lines = [line for line in lines if line and not BOILERPLATE_RE.search(line)]
    return "\n\n".join(lines)


def _clean_inline(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def _guess_encoding(raw: bytes, ctype: str) -> str:
    match = re.search(r"charset=([\w-]+)", ctype)
    if match:
        return match.group(1)
    head = raw[:5000].decode("ascii", "ignore")
    match = re.search(r"charset=[\"']?([\w-]+)", head, re.IGNORECASE)
    if match:
        return match.group(1)
    for encoding in ("utf-8", "cp1251"):
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "utf-8"


# ---------------------------------------------------------------- утилиты
def _relevance(question: str, result: SearchResult) -> float:
    q_words = {w for w in words(question) if len(w) > 2 and w not in STOPWORDS}
    if not q_words:
        return 0.0
    title = result.title.lower()
    snippet = result.snippet.lower()
    q_grams: set[str] = set()
    for word in q_words:
        q_grams |= grams(word)
    r_grams = grams(title + " " + snippet)
    if not q_grams:
        return 0.0
    coverage = len(q_grams & r_grams) / len(q_grams)
    title_bonus = sum(1 for word in q_words if word[:5] in title) / len(q_words)
    return 0.7 * coverage + 0.3 * title_bonus


def _dedupe(results: Sequence[SearchResult]) -> list[SearchResult]:
    out: list[SearchResult] = []
    seen: set[str] = set()
    for item in results:
        key = normalize_url(item.url)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def normalize_url(url: str) -> str:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ""
    host = parsed.hostname.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/") or "/"
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMS and not key.lower().startswith("utm_")
    ]
    return urlunparse((parsed.scheme, host, path, "", urlencode(query), ""))


def is_public_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local
        or ip.is_reserved or ip.is_multicast or ip.is_unspecified
    )


def is_fetchable(url: str) -> bool:
    if not is_public_url(url):
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if any(host == blocked or host.endswith("." + blocked) for blocked in BLOCKED_HOSTS):
        return False
    if host.endswith("wikipedia.org") or host.endswith("wikimedia.org"):
        return False
    if any(host == blocked or host.endswith("." + blocked) for blocked in DICTIONARY_HOSTS):
        return False
    if parsed.path.lower().endswith(SKIP_SUFFIXES):
        return False
    return True


def _host(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host
