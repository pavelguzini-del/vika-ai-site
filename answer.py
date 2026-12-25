"""Формирование ответа: нейросетевая модель QA, LLM и эвристический фолбэк."""

from __future__ import annotations

import inspect
import math
import os
import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .llm import (
    CHAT_MARKER,
    CHAT_SYSTEM_PROMPT,
    CLARIFY_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)
from .retrieval import STOPWORDS, Hit
from .text import grams, split_sentences, strip_stress, words

RU_QA_MODEL = os.getenv("WIKI_NEURO_QA_MODEL", "timpal0l/mdeberta-v3-base-squad2")
MULTI_QA_MODEL = RU_QA_MODEL


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)
    engine: str = ""

    def cite_numbers(self) -> str:
        if not self.sources:
            return ""
        refs = ", ".join(f"[{i}]" for i in range(1, len(self.sources) + 1))
        return f"\n\nИсточники: {refs}"


class Answerer(Protocol):
    name: str

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None: ...


# ------------------------------------------------------------------ эвристика
CAUSAL_RE = re.compile(
    r"потому|по причине|из-за|вследствие|благодаря|так как|поскольку|"
    r"объясня|обусловл|поэтому|за счёт|связан",
    re.IGNORECASE,
)
DEFINITION_RE = re.compile(r"\s[—–]\s|\sэто\s|\sназыва", re.IGNORECASE)
WHY_RE = re.compile(r"почему|отчего|зачем|why", re.IGNORECASE)
WHEN_RE = re.compile(r"когда|в каком году|какого года|when|what year", re.IGNORECASE)
HOW_MUCH_RE = re.compile(
    r"сколько|как (?:долго|много|далеко|высоко|быстро|часто)|"
    r"how (?:many|much|long|far|fast|tall)",
    re.IGNORECASE,
)
WHERE_RE = re.compile(r"\bгде\b|\bкуда\b|\bоткуда\b|\bwhere\b", re.IGNORECASE)
AUTHOR_RE = re.compile(
    r"кто\s+(?:написал|создал|придумал|изобрёл|изобрел|разработал|основал|"
    r"сочинил|автор)|кто\s+(?:является\s+)?автор|"
    r"who\s+(?:wrote|invented|created|composed|discovered|founded|designed)",
    re.IGNORECASE,
)
# Предложения, которые начинаются с местоимения/связки и без контекста непонятны.
ANAPHORA_RE = re.compile(
    r"^(?:это|этот|эта|эти|он|она|оно|они|поэтому|благодаря этому|"
    r"таким образом|также|при этом|кроме того|однако|в результате|"
    r"в этих|в этом|в данной|в данном)\b",
    re.IGNORECASE,
)
AUTHOR_MARK_RE = re.compile(
    r"written by|написан|создан|является автором|by\s+[A-Z][a-z]+\s+[A-Z]"
)
# Предложение должно заканчиваться знаком завершения: обрезанные куски
# («…как и конечное состояние, то») в ответ не берём.
COMPLETE_END = (".", "!", "?", "…", "»", ")", '"', "”", "’")


def _is_complete_sentence(text: str) -> bool:
    return text.rstrip().endswith(COMPLETE_END)


class HeuristicAnswerer:
    """Без нейросети: выбирает предложение, максимально близкое к вопросу."""

    name = "поиск предложений"

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        if not hits:
            return None

        q_words = {
            w for w in words(question) if len(w) > 2 and w not in STOPWORDS
        }
        q_grams: set[str] = set()
        for word in q_words:
            q_grams |= grams(word)

        # Кандидаты: предложения из всех найденных фрагментов.
        candidates: list[tuple[Hit, int, str, set[str], set[str]]] = []
        for hit in hits:
            for idx, sentence in enumerate(split_sentences(hit.chunk.text)):
                if len(sentence) < 25 or not _is_complete_sentence(sentence):
                    continue
                candidates.append(
                    (hit, idx, sentence, grams(sentence), set(words(sentence)))
                )
        if not candidates:
            return None

        # На вопрос «почему» объяснение почти всегда содержит причинный оборот.
        # Если такие предложения есть, выбираем только среди них — иначе
        # побеждает простое упоминание темы без ответа.
        if WHY_RE.search(question):
            causal = [c for c in candidates if CAUSAL_RE.search(c[2])]
            if causal:
                candidates = causal

        idf = _idf_weights([c[3] for c in candidates])
        max_hit = max((h.score for h in hits), default=1.0) or 1.0

        wants_why = bool(WHY_RE.search(question))
        wants_number = bool(WHEN_RE.search(question) or HOW_MUCH_RE.search(question))
        wants_where = bool(WHERE_RE.search(question))
        wants_author = bool(AUTHOR_RE.search(question))
        wants_definition = bool(re.search(r"что такое|кто такой|кто такая|определение", question, re.I))

        best_score = -1.0
        best: tuple[Hit, int, str] | None = None

        for hit, idx, sentence, s_grams, s_words in candidates:
            score = 0.65 * _idf_similarity(q_grams, s_grams, idf)
            score += 0.25 * _idf_similarity(q_words, s_words, idf)
            # Чем выше фрагмент в поисковой выдаче, тем больше доверия.
            score += 0.35 * (hit.score / max_hit)

            if wants_why and CAUSAL_RE.search(sentence):
                score += 0.30
            if wants_number and re.search(r"\d", sentence):
                score += 0.20
            if wants_where and re.search(r"\b(в|на|под|около|недалеко)\b", sentence, re.I):
                score += 0.08
            if wants_definition and DEFINITION_RE.search(sentence):
                score += 0.18
                # Определение обычно начинается с самого термина:
                # «Энтропия — это…», «Телефон — устройство…».
                head = sentence.lower().lstrip("«\"(")[:60]
                if any(word in head for word in q_words):
                    score += 0.30
            if wants_author and (
                re.search(r"\s[—–]\s", sentence[:110]) or AUTHOR_MARK_RE.search(sentence)
            ):
                score += 0.50
            if ANAPHORA_RE.match(sentence):
                score -= 0.06
                if wants_why:
                    score -= 0.18
            if 40 <= len(sentence) <= 320:
                score += 0.04
            elif len(sentence) > 420:
                score -= 0.08
            if sentence.count("(") >= 2:
                score -= 0.03
            score += 0.04 / (1 + idx * 0.6)  # приоритет началу раздела

            if score > best_score:
                best_score = score
                best = (hit, idx, sentence)

        if best is None:
            return None

        hit, idx, sentence = best
        sentences = split_sentences(hit.chunk.text)
        text = sentence
        if ANAPHORA_RE.match(sentence) and idx > 0:
            text = f"{sentences[idx - 1]} {sentence}"
        elif idx + 1 < len(sentences):
            nxt = sentences[idx + 1]
            if (
                len(sentence) < 240
                and len(nxt) < 220
                and not nxt.endswith(":")
                and _is_complete_sentence(nxt)
            ):
                text = f"{sentence} {nxt}"

        text = strip_stress(text).strip()
        if best_score < 0.10:
            text = (
                "Точного ответа в найденных статьях не нашлось, "
                "но ближайший по теме фрагмент такой:\n" + text
            )
        return Answer(text, [hit], self.name)


def _idf_weights(sets: Sequence[set[str]]) -> dict[str, float]:
    """IDF по предложениям: редкие n-граммы весят больше частых."""
    n = max(len(sets), 1)
    df: dict[str, int] = {}
    for item in sets:
        for gram in item:
            df[gram] = df.get(gram, 0) + 1
    return {gram: math.log((n + 1) / (count + 0.5)) + 1.0 for gram, count in df.items()}


def _idf_similarity(query: set[str], target: set[str], idf: dict[str, float]) -> float:
    if not query:
        return 0.0
    total = sum(idf.get(g, 1.0) for g in query) or 1.0
    return sum(idf.get(g, 1.0) for g in query & target) / total


# --------------------------------------------------------- нейросеть (transformers)
class _QaEngine:
    """Extractive QA напрямую через AutoModelForQuestionAnswering.

    В transformers 5.x pipeline("question-answering") удалён, поэтому модель
    запускается вручную: токенизируем вопрос+контекст, берём логиты начала и
    конца ответа и переводим их обратно в символы исходного текста.
    """

    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        # Сначала пробуем локальный кэш: иначе проверка обновлений на HF Hub
        # может надолго зависнуть. Если модели нет — качаем её.
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=True, local_files_only=True
            )
            self.model = AutoModelForQuestionAnswering.from_pretrained(
                model_name, local_files_only=True
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()
        self._forward_args = set(
            inspect.signature(self.model.forward).parameters
        )

    def find(self, question: str, context: str, max_answer_len: int = 80) -> tuple[str, float]:
        tok = self.tokenizer
        encoded = tok(
            question,
            context,
            truncation="only_second",
            max_length=384,
            stride=96,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping")
        inputs = {
            key: value
            for key, value in encoded.items()
            if key in self._forward_args
        }
        with self.torch.no_grad():
            logits = self.model(**inputs)
        starts = logits.start_logits
        ends = logits.end_logits

        best_text, best_score = "", 0.0
        for i in range(starts.shape[0]):
            sequence_ids = encoded.sequence_ids(i)
            start_probs = starts[i].softmax(-1)
            end_probs = ends[i].softmax(-1)
            start_top = start_probs.topk(min(20, start_probs.shape[-1])).indices.tolist()
            end_top = end_probs.topk(min(20, end_probs.shape[-1])).indices.tolist()
            for s in start_top:
                if sequence_ids[s] != 1:
                    continue
                for e in end_top:
                    if sequence_ids[e] != 1 or e < s or e - s + 1 > max_answer_len:
                        continue
                    score = float((start_probs[s] * end_probs[e]) ** 0.5)
                    if score <= best_score:
                        continue
                    start_char = int(offsets[i][s][0])
                    end_char = int(offsets[i][e][1])
                    piece = strip_stress(context[start_char:end_char]).strip()
                    if piece:
                        best_text, best_score = piece, score
        return best_text, best_score


class NeuralAnswerer:
    """Extractive QA: мультиязычная/русская модель находит ответ внутри фрагмента."""

    def __init__(self, lang: str = "ru", model_name: str | None = None) -> None:
        self.name = "нейросеть (extractive QA)"
        self.model_name = model_name or (RU_QA_MODEL if lang == "ru" else MULTI_QA_MODEL)
        self.engine = _QaEngine(self.model_name)

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        scored: list[tuple[float, Hit, str]] = []
        last_error: Exception | None = None
        for hit in hits:
            try:
                text, score = self.engine.find(question, hit.chunk.text)
            except Exception as exc:
                last_error = exc
                continue
            if text and score > 0:
                scored.append((score, hit, text))

        if not scored:
            if last_error is not None:
                raise last_error
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        score, hit, text = scored[0]
        if score < 0.03:
            return None

        # Показываем ответ вместе с предложением-опорой (если оно не слишком длинное).
        support = _support_sentence(hit.chunk.text, text)
        if support and len(support) <= 420:
            body = support
        else:
            body = text
        engine = f"{self.name}, {self.model_name}"

        # На вопрос «почему» QA иногда выхватывает следствие, а не причину.
        # Тогда берём причинное предложение из тех же фрагментов. Ответ,
        # начинающийся с «Благодаря этому…», тоже бесполезен без контекста.
        if WHY_RE.search(question) and (
            not CAUSAL_RE.search(body) or ANAPHORA_RE.search(body)
        ):
            alt = HeuristicAnswerer().answer(question, hits)
            if (
                alt
                and CAUSAL_RE.search(alt.text)
                and not ANAPHORA_RE.match(alt.text)
            ):
                body = alt.text
                engine = f"{self.name} + выбор предложения, {self.model_name}"

        if len(body) > 600:
            body = body[:600].rsplit(" ", 1)[0] + "…"

        used = [h for s, h, _ in scored[:3]]
        return Answer(strip_stress(body), _dedupe(used), engine)


def _support_sentence(text: str, answer: str) -> str:
    needle = answer.lower()[:30]
    for sentence in split_sentences(text):
        if not needle or needle not in sentence.lower():
            continue
        # Фрагмент может начинаться с середины слова/предложения — такой не берём.
        if sentence[:1].isupper() or sentence[:1] in "«\"(0123456789":
            if _is_complete_sentence(sentence):
                return strip_stress(sentence)
    return ""


def _dedupe(hits: Sequence[Hit]) -> list[Hit]:
    """Убирает повторы: для ссылок важна статья (URL), а не её раздел."""
    seen: set[str | tuple[str, str]] = set()
    out: list[Hit] = []
    for hit in hits:
        key: str | tuple[str, str] = hit.chunk.url or (
            hit.chunk.title,
            hit.chunk.section,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


# ------------------------------------------------------- связный полный ответ
JUNK_SENTENCE_RE = re.compile(
    r"https?://|ISBN|Архивная копия|Wayback Machine|"
    r"^\s*(?:См\.|Ссылки|Литература|Примечания|Источники|Библиография)\b",
    re.IGNORECASE,
)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", strip_stress(text).lower()).strip()


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def compose_full_answer(
    question: str,
    answer: Answer,
    hits: Sequence[Hit],
    max_chars: int = 1400,
    max_extra: int = 4,
) -> Answer:
    """Достраивает короткий extractive-ответ до связного текста.

    Нейросеть-экстрактор часто возвращает одно предложение. Здесь к нему
    добавляются 2–4 предложения из тех же найденных статей: определение,
    контекст, причина или следствие. Ничего не придумывается — все фразы
    берутся из Википедии, поэтому ответ остаётся проверяемым.
    """
    body = strip_stress(answer.text).strip()
    if not body or not hits:
        return answer
    if body.startswith(("Ответ не найден", "Точного ответа")):
        return answer
    if answer.engine.startswith("LLM"):
        return answer  # LLM уже пишет связный текст

    seed_norm = _norm_text(body)
    seed_words = set(words(body)) if len(body) > 40 else set()

    q_words = {
        w for w in words(question) if len(w) > 2 and w not in STOPWORDS
    }
    q_grams: set[str] = set()
    for word in q_words:
        q_grams |= grams(word)

    wants_why = bool(WHY_RE.search(question))
    wants_definition = bool(
        re.search(r"что такое|кто такой|кто такая|определение", question, re.I)
    )
    used_keys = {
        (hit.chunk.title, hit.chunk.section) for hit in answer.sources
    }
    evidence: list[Hit] = list(answer.sources)
    max_hit = max((h.score for h in hits), default=1.0) or 1.0

    rows: list[dict] = []
    for rank, hit in enumerate(hits[:6]):
        for idx, sentence in enumerate(split_sentences(hit.chunk.text)):
            text = strip_stress(sentence).strip()
            if len(text) < 50 or len(text) > 400:
                continue
            # Фрагмент может начинаться с середины слова/предложения.
            if text[:1].islower():
                continue
            if not _is_complete_sentence(text):
                continue
            if JUNK_SENTENCE_RE.search(text):
                continue
            norm = _norm_text(text)
            if len(seed_norm) >= 30 and (
                norm == seed_norm or norm in seed_norm or seed_norm in norm
            ):
                continue

            sentence_words = set(words(text))
            if len(sentence_words) < 5:
                continue
            if seed_words and _jaccard(sentence_words, seed_words) > 0.62:
                continue

            rows.append(
                {
                    "text": text,
                    "hit": hit,
                    "rank": rank,
                    "idx": idx,
                    "grams": grams(text),
                    "words": sentence_words,
                    "key": (hit.chunk.title, hit.chunk.section),
                }
            )

    if not rows:
        return answer

    idf = _idf_weights([row["grams"] for row in rows])
    for row in rows:
        text = row["text"]
        score = 0.55 * _idf_similarity(q_grams, row["grams"], idf)
        score += 0.25 * _idf_similarity(q_words, row["words"], idf)
        score += 0.20 * (row["hit"].score / max_hit)
        if row["key"] in used_keys:
            score += 0.12
        if row["hit"].chunk.section in {"Введение", "Introduction", "Обзор"}:
            score += 0.05
        if wants_why and CAUSAL_RE.search(text):
            score += 0.12
        if wants_definition and DEFINITION_RE.search(text[:180]):
            score += 0.10
        if ANAPHORA_RE.match(text):
            score -= 0.20
        if len(text) > 320:
            score -= 0.05
        score += 0.03 / (1 + row["idx"] * 0.6)
        row["score"] = score

    selected: list[dict] = []
    per_title: dict[str, int] = {}
    for row in sorted(rows, key=lambda item: item["score"], reverse=True):
        if len(selected) >= max_extra:
            break
        if row["score"] < 0.24:
            continue
        # Не начинаем абзац с «Он…», «Поэтому…», «Также…».
        if ANAPHORA_RE.match(row["text"]):
            continue
        if per_title.get(row["hit"].chunk.title, 0) >= 2:
            continue
        if any(_jaccard(row["words"], other["words"]) > 0.55 for other in selected):
            continue
        selected.append(row)
        per_title[row["hit"].chunk.title] = per_title.get(row["hit"].chunk.title, 0) + 1

    # На вопрос «что такое…» ответ должен начинаться с определения, а не
    # с «Таким образом…» или «В этих областях…». Берём определение из тех же
    # найденных статей и ставим его перед ответом модели.
    if wants_definition and not (
        DEFINITION_RE.search(body[:220]) and not ANAPHORA_RE.match(body)
    ):
        for row in sorted(rows, key=lambda item: item["score"], reverse=True):
            text = row["text"]
            if ANAPHORA_RE.match(text):
                continue
            if not DEFINITION_RE.search(text[:220]):
                continue
            head = text.lower()[:80]
            if not any(word in head for word in q_words):
                continue
            norm = _norm_text(text)
            if norm in seed_norm or seed_norm in norm:
                break
            body = f"{text} {body}"
            evidence.append(row["hit"])
            selected = [item for item in selected if item is not row]
            break

    if not selected and body == strip_stress(answer.text).strip():
        return answer

    # Возвращаем предложения в порядок статей и разделов — так текст читается.
    ordered = sorted(selected, key=lambda item: (item["rank"], item["idx"]))
    extras = [row["text"] for row in ordered]
    evidence.extend(row["hit"] for row in ordered)

    # Не раздуваем ответ сверх разумного.
    while extras and len(body) + sum(len(extra) + 1 for extra in extras) > max_chars:
        extras.pop()

    paragraphs = [body]
    if extras:
        if len(body) < 350 and len(extras) <= 2:
            paragraphs[0] = f"{body} {' '.join(extras)}"
        else:
            for i in range(0, len(extras), 2):
                paragraphs.append(" ".join(extras[i : i + 2]))

    text = "\n\n".join(paragraphs).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip(" .,;:") + "…"

    return Answer(
        text,
        _dedupe(evidence),
        f"{answer.engine} + связный ответ",
    )


# ------------------------------------------------------------------------ LLM
def _attach_citations(text: str, hits: Sequence[Hit]) -> tuple[str, list[Hit]]:
    """Перенумеровывает цитаты по порядку появления и подбирает источники.

    В интерфейсе ссылки нумеруются с единицы, а модель может сослаться на
    пятый фрагмент. Чтобы номера в тексте совпадали со списком под ответом,
    цитаты сжимаются в порядке первого упоминания.
    """
    order: list[int] = []
    for match in re.findall(r"\[(\d+)\]", text):
        index = int(match)
        if 1 <= index <= len(hits) and index not in order:
            order.append(index)
    if not order:
        order = [1]
        text = text.rstrip() + " [1]"
    mapping = {old: new for new, old in enumerate(order, 1)}
    text = re.sub(
        r"\[(\d+)\]",
        lambda m: (
            f"[{mapping[int(m.group(1))]}]"
            if int(m.group(1)) in mapping
            else m.group(0)
        ),
        text,
    )
    return text, [hits[index - 1] for index in order]


class LLMAnswerer:
    """Генеративный ответ через любой OpenAI-совместимый API (опционально)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("WIKI_NEURO_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        if not self.api_key:
            raise RuntimeError(
                "LLM-режим требует ключ: задайте OPENAI_API_KEY (или WIKI_NEURO_API_KEY)."
            )
        self.base_url = (
            base_url
            or os.getenv("WIKI_NEURO_LLM_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.getenv("WIKI_NEURO_LLM_MODEL") or "gpt-4o-mini"
        self.name = f"LLM ({self.model})"

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        import requests

        if not hits:
            return None

        blocks = []
        for i, hit in enumerate(hits, 1):
            blocks.append(
                f"[{i}] Статья «{hit.chunk.title}», раздел «{hit.chunk.section}»:\n"
                f"{hit.chunk.text}"
            )

        system = (
            "Ты отвечаешь на вопросы строго по фрагментам Википедии, которые даны ниже. "
            "Не добавляй факты, которых нет во фрагментах. Отвечай на языке вопроса, "
            "кратко (2–5 предложений). Ссылайся на фрагменты в квадратных скобках, "
            "например [1] или [2]. Если ответа во фрагментах нет — прямо скажи это."
        )
        user = "Фрагменты:\n\n" + "\n\n".join(blocks) + f"\n\nВопрос: {question}"

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": 0.2,
                "max_tokens": 600,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        if not text:
            return None

        text, used = _attach_citations(text, hits)
        return Answer(text, used, self.name)


# --------------------------------------------------- бесплатная LLM (без ключей)
class GenerativeAnswerer:
    """Пишет связный ответ по найденным фрагментам через бесплатную LLM.

    Если клиент сейчас на кулдауне (у Pollinations лимит ~1 запрос в 45 с),
    `answer()` сразу возвращает None — вызывающая цепочка откатывается на
    extractive-ответ, и пользователь не видит ошибки.
    """

    def __init__(self, client) -> None:  # noqa: ANN001 — клиент с методом complete()
        self.client = client
        self.name = getattr(client, "name", "LLM")

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        if not hits or not getattr(self.client, "available", True):
            return None

        blocks: list[str] = []
        for i, hit in enumerate(hits[:5], 1):
            section = hit.chunk.section or "Веб-страница"
            blocks.append(
                f"[{i}] {hit.chunk.title} — {section} ({hit.chunk.url})\n"
                f"{hit.chunk.text[:1100]}"
            )
        user = (
            "Фрагменты источников:\n\n"
            + "\n\n".join(blocks)
            + f"\n\nВопрос: {question}\n\nОтвет:"
        )

        extra = {"history": history} if history else {}
        try:
            text = self.client.complete(SYSTEM_PROMPT, user, **extra)
        except Exception:
            return None
        if not text or len(text) < 25:
            return None

        # Перенумеровываем цитаты, чтобы номера в тексте совпадали со списком
        # ссылок в интерфейсе (там нумерация начинается с единицы).
        text, used = _attach_citations(text, hits)
        return Answer(strip_stress(text).strip(), used, self.name)

    def chat_answer(
        self,
        question: str,
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        """Разговор без источников: отвечает знаниями модели, с пометкой."""
        if not getattr(self.client, "available", True):
            return None

        extra = {"history": history} if history else {}
        try:
            text = self.client.complete(
                CHAT_SYSTEM_PROMPT,
                f"Вопрос пользователя: {question}\n\nОтвет:",
                max_tokens=500,
                temperature=0.4,
                **extra,
            )
        except Exception:
            return None
        if not text or len(text.strip()) < 15:
            return None

        text = strip_stress(text).strip()
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.IGNORECASE)
        # Пользователь просил: Вика не должна задавать уточняющих вопросов.
        text = re.sub(r"\s*\?+\s*$", ".", text).strip()
        text = re.sub(r"(?m)^(?:[^.\n!?]{0,180}\?)\s*$", "", text).strip()
        return Answer(
            CHAT_MARKER + text,
            [],
            f"разговор без источников · {self.name}",
        )

    def clarify(
        self,
        question: str,
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Формулирует уточняющий вопрос; модель может быть на кулдауне."""
        if not getattr(self.client, "available", True):
            return ""

        extra = {"history": history} if history else {}
        try:
            text = self.client.complete(
                CLARIFY_SYSTEM_PROMPT,
                f"Вопрос пользователя: {question}",
                max_tokens=120,
                temperature=0.4,
                **extra,
            )
        except Exception:
            return ""
        if not text:
            return ""

        text = strip_stress(text).strip().strip('"«»\'"')
        text = text.split("\n", 1)[0].strip()
        if len(text) > 160:
            text = text[:157].rsplit(" ", 1)[0] + "…"
        if not text.endswith("?"):
            text = text.rstrip(" .!") + "?"
        return text


# --------------------------------------------------------------------- сборка
class FallbackAnswerer:
    def __init__(self, primary: Answerer, fallback: Answerer) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = f"{primary.name} + фолбэк"

    def answer(
        self,
        question: str,
        hits: Sequence[Hit],
        history: Sequence[tuple[str, str]] = (),
    ) -> Answer | None:
        try:
            result = self.primary.answer(question, hits, history=history)
        except Exception as exc:
            print(f"  ! {self.primary.name} не сработал: {type(exc).__name__}: {exc}")
            result = None
        if result and result.text.strip():
            return result
        return self.fallback.answer(question, hits, history=history)


def build_answerer(
    neural: bool = True,
    llm: bool = False,
    lang: str = "ru",
    model: str | None = None,
    free_client=None,  # noqa: ANN001 — FreeLLM или None
) -> Answerer:
    heuristic = HeuristicAnswerer()
    base: Answerer

    neural_answerer: NeuralAnswerer | None = None
    if neural:
        try:
            neural_answerer = NeuralAnswerer(lang=lang, model_name=model)
        except Exception as exc:
            print(
                "  ! Нейросетевая QA-модель недоступна "
                f"({type(exc).__name__}: {str(exc)[:120]}).\n"
                "  ! Использую поиск предложений. Установите: pip install -r requirements-neural.txt"
            )

    if llm:
        try:
            base = FallbackAnswerer(LLMAnswerer(model=model), heuristic)
        except RuntimeError as exc:
            print(f"  ! {exc}")
            base = (
                FallbackAnswerer(neural_answerer, heuristic)
                if neural_answerer is not None
                else heuristic
            )
    elif neural_answerer is not None:
        base = FallbackAnswerer(neural_answerer, heuristic)
    else:
        base = heuristic

    # Бесплатная LLM — только формулировка; при лимите или сбое сразу
    # откатываемся на extractive-ответ, поэтому она стоит первой в цепочке.
    if free_client is not None:
        return FallbackAnswerer(GenerativeAnswerer(free_client), base)

    return base
