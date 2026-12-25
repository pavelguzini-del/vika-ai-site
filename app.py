"""Оркестратор «Вики 2.0»: вопрос -> Википедия + интернет -> чанки -> ответ."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .answer import Answer, Answerer, GenerativeAnswerer, build_answerer, compose_full_answer
from .llm import CHAT_MARKER, build_free_llm
from .retrieval import Hit, Retriever, build_retriever
from .text import Chunk, make_chunks
from .web_search import WebSearch, normalize_url
from .wiki_api import Candidate, Page, WikipediaClient

Progress = Callable[[str], None]

IDENTITY_RE = re.compile(
    r"^\s*(?:как\s+тебя\s+зовут|как\s+вас\s+зовут|кто\s+ты|ты\s+кто|"
    r"как\s+тво[её]\s+имя|как\s+тебе\s+имя|как\s+ваше\s+имя|"
    r"представься|расскажи\s+о\s+себе|кто\s+ты\s+такая|кто\s+ты\s+такой)\s*[?.!]*\s*$",
    re.IGNORECASE,
)
IDENTITY_ANSWER = (
    "Я Вика 2.0 — искусственный интеллект на Python. Ищу ответы в Википедии "
    "и на открытых сайтах, читаю найденные страницы и показываю источники, "
    "когда они есть. Могу просто поговорить на любую тему."
)

SMALLTALK_ANSWER = (
    "Привет! Я Вика 2.0. Рада тебя слышать. Могу поболтать или помочь с любым вопросом."
)

CHAT_FALLBACK = (
    "Я на связи. Могу поболтать, поддержать разговор или помочь разобраться в теме."
)

# Слова, из которых состоит неконкретный вопрос. Если в вопросе ничего,
# кроме них, нет — Вика просит уточнить тему вместо поиска.
VAGUE_WORDS = {
    "а", "ну", "да", "давай", "ещё", "еще", "что", "это", "этот", "эта", "эти",
    "как", "почему", "зачем", "кто", "где", "когда", "откуда", "какой", "какая",
    "какое", "какие", "расскажи", "расскажите", "объясни", "объясните",
    "подскажи", "подскажите", "помоги", "помогите", "интересно", "мне", "что-то",
    "чтонибудь", "что-нибудь", "нибудь", "things", "something", "tell", "what",
    "why", "how", "who", "help", "more", "about",
}
FOLLOWUP_RE = re.compile(
    r"^(?:а\s+)?(?:и\s+)?(?:ещё\s+|еще\s+)?(?:почему|зачем|как|кто|что|где|"
    r"когда|откуда|продолжи|продолжай|подробнее|дальше|а что|а как|а почему)\b",
    re.IGNORECASE,
)


@dataclass
class AskResult:
    question: str
    answer: Answer
    hits: list[Hit]
    pages: list[Page]
    chunks: list[Chunk] = field(default_factory=list)
    retriever: str = ""
    elapsed: float = 0.0
    clarification: bool = False
    conversational: bool = False
    search_question: str = ""

    @property
    def sources(self) -> list[Hit]:
        return self.answer.sources or self.hits[:1]


class WikiNeuro:
    """Нейросеть, которая отвечает на вопросы по Википедии и открытому интернету.

    Схема (RAG 2.0):
      1. параллельно: статьи Википедии + поиск по открытым сайтам;
      2. загрузка и очистка страниц, нарезка на перекрывающиеся фрагменты;
      3. нейросетевые эмбеддинги + BM25 -> самые релевантные фрагменты;
      4. бесплатная LLM формулирует связный ответ, extractive-QA — резерв.
    """

    def __init__(
        self,
        lang: str = "ru",
        neural: bool = True,
        max_pages: int = 3,
        top_k: int = 4,
        llm: bool = False,
        chunk_chars: int = 1100,
        cache_dir: str | Path | None = None,
        embed_model: str | None = None,
        qa_model: str | None = None,
        use_cache: bool = True,
        full_answer: bool = True,
        web: bool = True,
        free_llm: bool = True,
        max_web_pages: int = 3,
        web_timeout: float = 10.0,
    ) -> None:
        self.lang = lang
        self.neural = neural
        self.max_pages = max_pages
        self.top_k = top_k
        self.llm = llm
        self.chunk_chars = chunk_chars
        self.use_cache = use_cache
        self.full_answer = full_answer
        self.embed_model = embed_model
        self.qa_model = qa_model
        self.max_web_pages = max(0, max_web_pages)
        self.web_timeout = web_timeout
        self.client = WikipediaClient(lang=lang, cache_dir=cache_dir)
        self.web_search = (
            WebSearch(timeout=web_timeout, max_results=max(6, self.max_web_pages + 3))
            if web and self.max_web_pages > 0
            else None
        )
        self.llm_client = build_free_llm() if free_llm else None
        self._retriever: Retriever | None = None
        self._answerer: Answerer | None = None
        self._generative_answerer: GenerativeAnswerer | None = None

    # ------------------------------------------------------------------ движки
    def _engines(self) -> tuple[Retriever, Answerer]:
        if self._retriever is None:
            self._retriever = build_retriever(
                neural=self.neural, model_name=self.embed_model
            )
        if self._answerer is None:
            self._answerer = build_answerer(
                neural=self.neural,
                llm=self.llm,
                lang=self.lang,
                model=self.qa_model,
                free_client=self.llm_client,
            )
        return self._retriever, self._answerer

    # ------------------------------------------------------------------- вопрос
    def ask(
        self,
        question: str,
        on_step: Progress | None = None,
        history: Sequence[dict | tuple] = (),
    ) -> AskResult:
        question = question.strip()
        if not question:
            raise ValueError("Пустой вопрос.")

        started = time.perf_counter()
        turns = _normalize_history(history)

        if IDENTITY_RE.search(question):
            answer = Answer(IDENTITY_ANSWER, [], "личность Вики")
            return AskResult(
                question=question,
                answer=answer,
                hits=[],
                pages=[],
                chunks=[],
                retriever="личность",
                elapsed=time.perf_counter() - started,
            )

        # Приветствие и короткие реплики — разговор, без поиска по сайтам.
        if SMALLTALK_RE.match(question):
            return self._chat_result(
                question, turns, started, on_step, "разговорная реплика",
                fallback=SMALLTALK_ANSWER,
            )

        # Разговорная реплика без явного запроса информации: отвечаем, а не уточняем.
        if _is_chatty(question, turns):
            return self._chat_result(
                question, turns, started, on_step, "разговорный запрос"
            )

        # «А почему?», «а кто её создал?» — продолжаем предыдущую тему.
        search_question = _resolve_question(question, turns)
        if search_question != question:
            _say(on_step, f"уточняю по диалогу: «{search_question}»")

        _say(on_step, f"ищу в {self.lang}.wikipedia.org и в открытом интернете…")
        candidates, web_pages = self._collect(search_question)
        pages = _unique_pages([c.page for c in candidates] + web_pages)
        if not pages:
            return self._chat_result(
                question, turns, started, on_step, "источники не найдены"
            )
        _say(
            on_step,
            "нашла: " + ", ".join(f"«{p.title}»" for p in pages[:6]),
        )
        if web_pages:
            _say(on_step, f"веб-страниц прочитано: {len(web_pages)}")

        chunks = make_chunks(pages, max_chars=self.chunk_chars)
        if not chunks:
            return self._chat_result(
                question, turns, started, on_step, "текст страниц не извлечён"
            )
        _say(on_step, f"фрагментов для анализа: {len(chunks)}")

        retriever, answerer = self._engines()
        retriever.index(chunks)
        raw_hits = retriever.search(search_question, k=max(self.top_k + 4, 8))
        hits = self._augment(raw_hits, candidates, chunks)
        hits = self._ensure_web(hits, raw_hits)
        _say(
            on_step,
            f"поиск: {retriever.name}, отобрано фрагментов: {len(hits)}",
        )
        if not hits:
            return self._chat_result(
                question, turns, started, on_step, "релевантных фрагментов нет"
            )

        answer = answerer.answer(question, hits, history=turns)
        if answer is None:
            answer = Answer("Ответ не найден.", [], "—")
        elif self.full_answer:
            answer = compose_full_answer(question, answer, hits)

        elapsed = time.perf_counter() - started
        return AskResult(
            question=question,
            answer=answer,
            hits=hits,
            pages=pages,
            chunks=chunks,
            retriever=retriever.name,
            elapsed=elapsed,
            search_question=search_question,
        )

    # ------------------------------------------------------------- диалог
    def _generative(self) -> GenerativeAnswerer | None:
        if self.llm_client is None:
            return None
        if self._generative_answerer is None:
            self._generative_answerer = GenerativeAnswerer(self.llm_client)
        return self._generative_answerer

    def _clarify_result(
        self,
        question: str,
        turns: Sequence[tuple[str, str]],
        started: float,
        on_step: Progress | None,
    ) -> AskResult:
        # Режим без уточняющих вопросов: отвечаем сразу.
        return self._chat_result(
            question, turns, started, on_step, "расплывчатый вопрос"
        )

    def _chat_result(
        self,
        question: str,
        turns: Sequence[tuple[str, str]],
        started: float,
        on_step: Progress | None,
        reason: str,
        fallback: str = "",
    ) -> AskResult:
        """Источников нет — отвечаем знаниями модели, честно помечая это."""
        generative = self._generative()
        answer = (
            generative.chat_answer(question, turns) if generative is not None else None
        )
        if answer is None:
            text = fallback or CHAT_FALLBACK
            answer = Answer(
                CHAT_MARKER + text,
                [],
                "разговор без источников · запасной ответ Вики",
            )
            _say(on_step, f"{reason} — нейросеть на паузе, даю запасной ответ")
        else:
            _say(on_step, f"{reason} — отвечаю по знаниям модели")
        return AskResult(
            question=question,
            answer=answer,
            hits=[],
            pages=[],
            retriever="разговор",
            elapsed=time.perf_counter() - started,
            conversational=True,
            search_question=question,
        )

    # ------------------------------------------------------------- источники
    def _collect(self, question: str) -> tuple[list[Candidate], list[Page]]:
        """Параллельно опрашивает Википедию и открытый интернет.

        Сбой одного источника не должен ломать ответ: если Википедия
        недоступна, остаются веб-страницы, и наоборот.
        """
        candidates: list[Candidate] = []
        web_pages: list[Page] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            wiki_future = pool.submit(
                self.client.candidates_for,
                question,
                self.max_pages,
                self.use_cache,
            )
            web_future = (
                pool.submit(self._web_pages, question)
                if self.web_search is not None
                else None
            )
            try:
                candidates = wiki_future.result()
            except Exception:  # noqa: BLE001 — интернет может выручить
                candidates = []
            if web_future is not None:
                try:
                    web_pages = web_future.result()
                except Exception:  # noqa: BLE001 — Википедия уже есть
                    web_pages = []
        return candidates, web_pages

    def _web_pages(self, question: str) -> list[Page]:
        if self.web_search is None:
            return []
        results = self.web_search.search(
            question, limit=max(self.max_web_pages + 2, 4)
        )
        if not results:
            return []
        fetched = self.web_search.fetch_pages(results, limit=self.max_web_pages)
        pages = [page for _, page in fetched]
        if not pages:
            # Страницы не открылись (защита от ботов) — отвечаем по сниппетам.
            for item in results:
                if len(item.snippet) >= 90:
                    pages.append(
                        Page(
                            title=(item.title or item.url)[:300],
                            url=item.url,
                            text=item.snippet,
                            lang="web",
                        )
                    )
                if len(pages) >= 2:
                    break
        return pages

    def _ensure_web(self, hits: Sequence[Hit], raw_hits: Sequence[Hit]) -> list[Hit]:
        """Не даёт Википедии полностью вытеснить веб-источники из ответа."""
        if not hits:
            return list(hits)
        if any(hit.chunk.lang == "web" for hit in hits):
            return list(hits)
        web_hits = [hit for hit in raw_hits if hit.chunk.lang == "web"]
        if not web_hits:
            return list(hits)
        top = max((hit.score for hit in hits), default=1.0) or 1.0
        good = [hit for hit in web_hits if hit.score >= 0.30 * top][:2]
        if not good:
            return list(hits)
        merged = sorted(list(hits) + good, key=lambda hit: hit.score, reverse=True)
        unique: list[Hit] = []
        seen: set[str] = set()
        for hit in merged:
            key = hit.chunk.text[:120]
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
        return unique[: self.top_k + 2]

    # ------------------------------------------------------------------ утилиты
    def _augment(
        self,
        hits: Sequence[Hit],
        candidates: Sequence[Candidate],
        chunks: Sequence[Chunk],
    ) -> list[Hit]:
        """Добавляет вводные абзацы ведущих статей — в них часто и лежит ответ."""
        if not hits:
            return hits

        top = max(h.score for h in hits)
        leads: dict[str, Chunk] = {}
        for chunk in chunks:
            current = leads.get(chunk.title)
            if current is None or (chunk.section == "Введение" and current.section != "Введение"):
                leads[chunk.title] = chunk

        existing = {h.chunk.text for h in hits}
        extra: list[Hit] = []
        for cand in candidates[:2]:
            lead = leads.get(cand.page.title)
            if not lead or lead.text in existing:
                continue
            extra.append(Hit(round(top * (1.0 - 0.1 * cand.rank), 4), lead))
            existing.add(lead.text)

        if not extra:
            return list(hits)

        merged = sorted(list(hits) + extra, key=lambda h: h.score, reverse=True)
        limit = max(self.top_k, 6)
        unique: list[Hit] = []
        seen: set[str] = set()
        for hit in merged:
            key = hit.chunk.text[:120]
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
        return unique[:limit]

    def configure(
        self,
        *,
        lang: str | None = None,
        neural: bool | None = None,
        max_pages: int | None = None,
        top_k: int | None = None,
    ) -> None:
        """Меняет настройки без пересоздания приложения.

        Эмбеддинги и QA-модель не зависят от языка и числа статей, поэтому
        движки сбрасываются только при переключении нейросетевого режима.
        """
        if lang is not None and lang != self.lang:
            self.lang = lang
            self.client = WikipediaClient(
                lang=lang,
                cache_dir=self.client.cache_dir,
            )
        if neural is not None and neural != self.neural:
            self.neural = neural
            self.close()
        if max_pages is not None:
            self.max_pages = max(1, max_pages)
        if top_k is not None:
            self.top_k = max(1, top_k)

    def ask_many(self, questions: Sequence[str]) -> list[AskResult]:
        return [self.ask(q) for q in questions]

    def warmup(self) -> None:
        """Заранее загружает модели, чтобы первый вопрос не ждал."""
        try:
            retriever, answerer = self._engines()
            primary = getattr(answerer, "primary", answerer)
            model = getattr(primary, "model_name", primary.name)
            extra = ""
            if self.llm_client and self.llm_client.name not in model:
                extra = f" + {self.llm_client.name}"
            print(f"  · модели готовы: {retriever.name} + {model}{extra}")
        except Exception as exc:  # noqa: BLE001 — прогрев не должен ломать запуск
            print(f"  ! не удалось загрузить модели заранее: {type(exc).__name__}: {exc}")

    def describe(self) -> dict:
        """Краткое состояние для интерфейса."""
        return {
            "lang": self.lang,
            "neural": self.neural,
            "llm": self.llm,
            "web": self.web_search is not None,
            "free_llm": self.llm_client is not None,
            "llm_model": self.llm_client.model if self.llm_client else None,
            "llm_provider": (
                self.llm_client.provider if self.llm_client else None
            ),
            "llm_providers": (
                self.llm_client.status().get("providers", [])
                if self.llm_client
                else []
            ),
            "llm_available": (
                self.llm_client.available if self.llm_client else False
            ),
            "pages": self.max_pages,
            "top_k": self.top_k,
            "engine": self._answerer.name if self._answerer else None,
        }

    def close(self) -> None:
        self._retriever = None
        self._answerer = None


SMALLTALK_RE = re.compile(
    r"^(?:привет|приветик|здравствуй(?:те)?|добрый\s+(?:день|вечер|утро)|"
    r"хай|hi|hello|hey|спасибо|благодарю|пока|до\s+встречи|"
    r"как\s+дела|как\s+ты|как\s+поживаешь)\b",
    re.IGNORECASE,
)

CHAT_INTENT_RE = re.compile(
    r"\b(поговори(?:м|ть)?|поболта(?:ем|ть)?|болта(?:ем|ть)?|пообща(?:емся|ться)?|"
    r"расскажи\s+что-?нибудь|просто\s+поговори|мне\s+грустно|мне\s+скучно|"
    r"поддержи|успокой|дай\s+совет|посоветуй|как\s+мне\s+быть|"
    r"что\s+делаешь|ты\s+тут)\b",
    re.IGNORECASE,
)
INFO_INTENT_RE = re.compile(
    r"\b(что\s+такое|кто\s+такой|кто\s+такая|почему|зачем|когда|где|откуда|"
    r"сколько|какой|какая|какое|какие|как\s+работает|как\s+устроен\w*|"
    r"в\s+ч[её]м\s+разница|объясни|найди|покажи|источник\w*|"
    r"когда\s+изобрел\w*|кто\s+написал|кто\s+создал|кто\s+придумал|"
    r"что\s+нового|новости|курс|цена|стоит)\b",
    re.IGNORECASE,
)
QUESTION_MARK_RE = re.compile(r"[?？]")


def _normalize_history(history: Sequence[dict | tuple]) -> list[tuple[str, str]]:
    """Приводит историю из UI к парам `(role, text)` для модели."""
    turns: list[tuple[str, str]] = []
    for item in list(history)[-8:]:
        if isinstance(item, dict):
            role = str(item.get("role", "")).lower()
            text = item.get("text", item.get("content", ""))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            role, text = item
        else:
            continue
        if role not in ("user", "assistant") or not text:
            continue
        cleaned = str(text).strip()[:1200]
        if cleaned:
            turns.append((role, cleaned))
    return turns[-6:]


def _is_chatty(question: str, turns: Sequence[tuple[str, str]]) -> bool:
    """Понимает, хочет ли пользователь поговорить, а не получить справку."""
    text = question.strip()
    lowered = text.lower()
    if CHAT_INTENT_RE.search(lowered):
        return True
    if INFO_INTENT_RE.search(lowered):
        return False

    tokens = [word for word in re.findall(r"[a-zа-яё0-9]+", lowered) if len(word) > 1]
    significant = [word for word in tokens if word not in VAGUE_WORDS]

    # Короткая/расплывчатая реплика без явной темы — отвечаем по-человечески,
    # но не задаём уточняющих вопросов.
    if len(significant) <= 1:
        return True

    # Конкретная тема из нескольких слов — это скорее запрос информации.
    if len(significant) >= 2 and (QUESTION_MARK_RE.search(text) or len(text) >= 28):
        return False

    # Продолжение диалога без вопросительного/фактического маркера.
    if turns and not QUESTION_MARK_RE.search(text):
        return True
    return False


def _resolve_question(question: str, turns: Sequence[tuple[str, str]]) -> str:
    """Дополняет уточняющий вопрос предыдущей темой из диалога."""
    if not turns or SMALLTALK_RE.match(question.strip()):
        return question
    if not FOLLOWUP_RE.match(question.strip()):
        return question
    previous = ""
    for role, text in reversed(turns):
        if role == "user" and not _is_chatty(text, ()):
            previous = text
            break
    if not previous:
        return question
    extra = re.sub(r"^(?:а|и)\s+", "", question.strip(), flags=re.IGNORECASE)
    return f"{previous} {extra}".strip()[:500]


def _unique_pages(pages: Sequence[Page]) -> list[Page]:
    out: list[Page] = []
    seen: set[str] = set()
    for page in pages:
        key = normalize_url(page.url) or page.title.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(page)
    return out


def _say(callback: Progress | None, message: str) -> None:
    if callback is not None:
        callback(message)
