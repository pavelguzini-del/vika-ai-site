"""Клиент MediaWiki API: поиск статей и загрузка текста с кэшем на диск."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import requests

API_URL = "https://{lang}.wikipedia.org/w/api.php"
# Википедия требует осмысленный User-Agent с контактом, иначе отвечает 429.
# Впишите свой контакт в переменную окружения WIKI_NEURO_USER_AGENT.
USER_AGENT = os.getenv(
    "WIKI_NEURO_USER_AGENT",
    "VikaAI/2.0 (https://vikaai.ru; contact@vikaai.ru) python-requests",
)
DEFAULT_CACHE = Path.home() / ".cache" / "wiki_neuro"
TAG_RE = re.compile(r"<[^>]+>")


class WikiError(RuntimeError):
    """Сеть или API Википедии недоступны."""


@dataclass
class Page:
    title: str
    url: str
    text: str
    lang: str

    @property
    def size(self) -> int:
        return len(self.text)


@dataclass
class Candidate:
    """Результат поиска: страница + сниппет Википедии + позиция в выдаче."""

    page: Page
    snippet: str
    rank: int


class WikipediaClient:
    def __init__(
        self,
        lang: str = "ru",
        cache_dir: str | Path | None = DEFAULT_CACHE,
        timeout: float = 25.0,
        retries: int = 3,
    ) -> None:
        self.lang = lang
        self.timeout = timeout
        self.retries = retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            (self.cache_dir / lang).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ сеть
    def _get(self, params: dict) -> dict:
        params = {"format": "json", "formatversion": "2", **params}
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = requests.get(
                    API_URL.format(lang=self.lang),
                    params=params,
                    headers=headers,
                    timeout=self.timeout,
                )
                if resp.status_code == 429:
                    wait = float(resp.headers.get("Retry-After", 5))
                    if attempt < self.retries:
                        time.sleep(min(wait, 15))
                        continue
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt < self.retries:
                    time.sleep(0.6 * attempt)
        hint = ""
        if isinstance(last, requests.HTTPError) and last.response is not None:
            if last.response.status_code == 429:
                hint = (
                    "\nПодсказка: Википедия ограничила запросы (429). "
                    "Подождите минуту и задайте свой User-Agent с контактом: "
                    "set WIKI_NEURO_USER_AGENT=..."
                )
        raise WikiError(
            f"Не удалось обратиться к {self.lang}.wikipedia.org: {last}{hint}"
        ) from last

    # --------------------------------------------------------------- поиск
    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Возвращает список статей-кандидатов: title, snippet, wordcount."""
        data = self._get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max(1, min(limit, 20)),
                "srprop": "snippet|wordcount",
            }
        )
        results = data.get("query", {}).get("search", [])
        out = []
        for item in results:
            snippet = TAG_RE.sub("", item.get("snippet", "")).strip()
            out.append(
                {
                    "title": item["title"],
                    "snippet": snippet,
                    "wordcount": item.get("wordcount", 0),
                }
            )
        return out

    # -------------------------------------------------------------- страница
    def _cache_path(self, title: str) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha1(f"{self.lang}:{title}".encode("utf-8")).hexdigest()
        return self.cache_dir / self.lang / f"{digest}.json"

    def page(self, title: str, use_cache: bool = True) -> Page | None:
        path = self._cache_path(title)
        if use_cache and path and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return Page(**raw)
            except (OSError, ValueError, TypeError):
                pass

        data = self._get(
            {
                "action": "query",
                "prop": "extracts|info",
                "inprop": "url",
                "explaintext": "1",
                "redirects": "1",
                "titles": title,
            }
        )
        pages = data.get("query", {}).get("pages", [])
        if not pages:
            return None
        info = pages[0]
        if info.get("missing") or not info.get("extract"):
            return None

        page = Page(
            title=info["title"],
            url=info.get("fullurl", ""),
            text=info["extract"],
            lang=self.lang,
        )
        if path:
            try:
                path.write_text(
                    json.dumps(page.__dict__, ensure_ascii=False), encoding="utf-8"
                )
            except OSError:
                pass
        return page

    # ------------------------------------------------------------- удобство
    def candidates_for(
        self, question: str, max_pages: int = 3, use_cache: bool = True
    ) -> list[Candidate]:
        """Ищет статьи по вопросу и возвращает страницы вместе со сниппетами."""
        hits = self.search(question, limit=max(max_pages * 2, 5))
        seen: set[str] = set()
        result: list[Candidate] = []
        for hit in hits:
            title = hit["title"]
            if title in seen:
                continue
            seen.add(title)
            try:
                page = self.page(title, use_cache=use_cache)
            except WikiError:
                continue  # одна статья не загрузилась — пробуем остальные
            if page and len(page.text) > 200:
                result.append(Candidate(page, hit.get("snippet", ""), len(result)))
            if len(result) >= max_pages:
                break
        if not result and hits:
            raise WikiError(
                "Википедия нашла статьи, но не отдала их текст. "
                "Скорее всего, сработало ограничение запросов — повторите через минуту."
            )
        return result

    def pages_for(
        self, question: str, max_pages: int = 3, use_cache: bool = True
    ) -> list[Page]:
        return [c.page for c in self.candidates_for(question, max_pages, use_cache)]

    def clear_cache(self) -> int:
        if not self.cache_dir:
            return 0
        removed = 0
        for file in (self.cache_dir / self.lang).glob("*.json"):
            try:
                file.unlink()
                removed += 1
            except OSError:
                pass
        return removed
