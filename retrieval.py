"""Поиск по фрагментам статей: нейросетевые эмбеддинги и BM25-фолбэк."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Protocol, Sequence

from .text import Chunk, strip_stress, words

DEFAULT_EMBED_MODEL = os.getenv(
    "WIKI_NEURO_EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

STOPWORDS = {
    "что", "кто", "как", "где", "когда", "почему", "зачем", "какой", "какая",
    "какие", "каких", "каком", "сколько", "это", "ли", "же", "бы", "или",
    "и", "в", "во", "на", "не", "ни", "но", "а", "о", "об", "от", "до", "по",
    "из", "за", "для", "с", "со", "к", "ко", "у", "при", "про", "над", "под",
    "the", "a", "an", "of", "in", "on", "is", "are", "was", "were", "what",
    "who", "how", "when", "where", "why", "which",
}


@dataclass
class Hit:
    score: float
    chunk: Chunk


class Retriever(Protocol):
    name: str

    def index(self, chunks: Sequence[Chunk]) -> None: ...
    def search(self, query: str, k: int = 4) -> list[Hit]: ...


# --------------------------------------------------------------------- лексика
class Bm25Retriever:
    """BM25 по словам и символьным n-граммам — надёжный офлайн-фолбэк."""

    name = "bm25"

    def __init__(self, ngram: int = 4, k1: float = 1.4, b: float = 0.72) -> None:
        self.ngram = ngram
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}
        self.counts: list[dict[str, int]] = []
        self.lengths: list[int] = []
        self.avgdl = 1.0
        self.order: dict[str, list[int]] = {}

    def _features(self, text: str) -> list[str]:
        feats: list[str] = []
        for word in words(text):
            if word in STOPWORDS or len(word) < 2:
                continue
            feats.append(f"w:{word}")
            if len(word) >= 4:
                padded = f"^{word}$"
                for i in range(len(padded) - self.ngram + 1):
                    feats.append(f"g:{padded[i : i + self.ngram]}")
        return feats

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        docs = [self._features(c.text) for c in self.chunks]
        n = max(len(docs), 1)

        df: dict[str, int] = {}
        self.counts = []
        self.lengths = []
        for doc in docs:
            counts: dict[str, int] = {}
            for term in doc:
                counts[term] = counts.get(term, 0) + 1
            self.counts.append(counts)
            self.lengths.append(len(doc))
            for term in counts:
                df[term] = df.get(term, 0) + 1

        self.avgdl = sum(self.lengths) / n if n else 1.0
        # BM25 idf, неотрицательный.
        self.idf = {
            t: math.log((n - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()
        }
        # Инвертированный индекс: терм -> номера чанков (ускоряет поиск).
        self.order = {}
        for idx, counts in enumerate(self.counts):
            for term in counts:
                self.order.setdefault(term, []).append(idx)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if not self.chunks:
            return []
        q_terms = {t for t in self._features(query) if t in self.idf}
        if not q_terms:
            return []

        scores: dict[int, float] = {}
        k1, b = self.k1, self.b
        for term in q_terms:
            idf = self.idf[term]
            for idx in self.order.get(term, ()):
                counts = self.counts[idx]
                freq = counts[term]
                dl = self.lengths[idx]
                denom = freq + k1 * (1.0 - b + b * dl / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * freq * (k1 + 1) / denom

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Hit(round(score, 4), self.chunks[idx]) for idx, score in ranked]


# Совместимость со старым названием.
TfidfRetriever = Bm25Retriever


# ------------------------------------------------------- нейросетевые эмбеддинги
class EmbeddingRetriever:
    """Semantic search на sentence-transformers (мультиязычная нейросеть)."""

    name = "embed"

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer  # тяжёлый импорт

        self.model_name = model_name or DEFAULT_EMBED_MODEL
        try:
            self.model = SentenceTransformer(
                self.model_name, device=device, local_files_only=True
            )
        except Exception:
            self.model = SentenceTransformer(self.model_name, device=device)
        self.chunks: list[Chunk] = []
        self.matrix = None

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self.matrix = None
            return
        self.matrix = self.model.encode(
            [c.text for c in self.chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=len(self.chunks) > 60,
            convert_to_numpy=True,
        )

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if self.matrix is None or not self.chunks:
            return []
        q = self.model.encode(
            [strip_stress(query)],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        scores = self.matrix @ q
        order = scores.argsort()[::-1][:k]
        return [Hit(float(scores[i]), self.chunks[i]) for i in order if scores[i] > 0]


# ------------------------------------------------------------------------ гибрид
class HybridRetriever:
    """Объединяет нейросетевой и лексический поиск (Reciprocal Rank Fusion)."""

    name = "hybrid"

    def __init__(self, neural: Retriever, lexical: Retriever, k_rrf: int = 60) -> None:
        self.neural = neural
        self.lexical = lexical
        self.k_rrf = k_rrf

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.neural.index(chunks)
        self.lexical.index(chunks)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        pool = max(k * 4, 20)
        fused: dict[tuple[str, str, str], tuple[float, Chunk]] = {}
        for retriever in (self.neural, self.lexical):
            for rank, hit in enumerate(retriever.search(query, pool)):
                key = (hit.chunk.title, hit.chunk.section, hit.chunk.text[:80])
                bonus = 1.0 / (self.k_rrf + rank + 1)
                prev = fused.get(key)
                fused[key] = (prev[0] + bonus if prev else bonus, hit.chunk)
        ranked = sorted(fused.values(), key=lambda item: item[0], reverse=True)[:k]
        top = ranked[0][0] if ranked else 1.0
        return [Hit(round(score / top, 4), chunk) for score, chunk in ranked]


# --------------------------------------------------------------------- фабрика
def build_retriever(neural: bool = True, model_name: str | None = None) -> Retriever:
    """Возвращает лучший доступный поисковик и печатает, что выбрано."""
    if not neural:
        return Bm25Retriever()

    try:
        embed = EmbeddingRetriever(model_name=model_name)
    except Exception as exc:  # ImportError, отсутствие модели, OOM и т.п.
        print(
            "  ! Нейросетевой режим недоступен "
            f"({type(exc).__name__}: {str(exc)[:120]}).\n"
            "  ! Использую BM25. Установите: pip install -r requirements-neural.txt"
        )
        return Bm25Retriever()

    return HybridRetriever(embed, Bm25Retriever())
