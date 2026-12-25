"""Modular two-stage gated cascade pipeline stub (ADR-01, ADR-03, FR-05, NFR-05).

Provides:
  - Abstract BaseModel.predict() interface so Model 1 and Model 2 are
    independently replaceable without editing the other model (NFR-05).
  - SHA256LRUCache storing predictions keyed strictly by SHA-256 hex digest of
    the exact UTF-8 input string, never storing raw input text (BR-04, SEC-01).
  - CascadePipeline enforcing FR-05 (sequential execution), BR-01 (code_switched
    iff both 'kk' and 'ru' tokens exist), and BR-02 (skip Model 2 when neither
    'kk' nor 'ru' tokens exist).
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from app.schemas import SentimentPrediction, TokenPrediction

# Kazakh-specific Cyrillic letters absent from standard Russian alphabet
KAZAKH_SPECIFIC_CHARS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Common Kazakh lexicon words that do not necessarily contain Kazakh-specific letters
COMMON_KAZAKH_WORDS = {
    "мен", "сен", "ол", "біз", "сіз", "олар", "бар", "жоқ", "керек", "жана",
    "жаксы", "жаман", "болды", "болады", "болса", "екен", "еді", "ал", "да",
    "де", "та", "те", "және", "бірақ", "үшін", "туралы", "бойынша", "сайын",
    "адам", "жыл", "ай", "күн", "уақыт", "жер", "ел", "қала", "мектеп", "оқу",
    "тамақ", "тамак", "ас", "шай", "дос", "достар", "ана", "ата", "бала",
    "жұмыс", "жумыс", "сабақ", "сабак", "кітап", "китап", "жаз", "жаздым",
    "көрдім", "алдым", "бердім", "бардым", "келді", "шықты", "отырмын",
    "күттім", "салем", "сәлем", "рахмет", "рақмет", "мына", "осы", "сол",
    "бұл", "бул", "бәрі", "бари", "кейде", "қазір", "ертең", "бүгін",
    "сосын", "енді", "сәл", "сал", "өте", "оте", "тым", "тек", "әлі", "али",
    "пайдалы", "керемет", "тамаша", "жылдам", "таза", "сапалы", "тыныш",
    "баяу", "нашар", "арзан", "жаңа", "ескі", "үлкен", "кіші",
}

KAZAKH_SUFFIXES = (
    "далы", "делі", "лар", "лер", "дар", "дер", "тар", "тер",
    "мын", "мін", "бын", "бін", "пын", "пін", "сың", "сің",
)
RUSSIAN_SPECIFIC_CHARS = set("ёъыэщцфчЁЪЫЭЩЦФЧ")

POSITIVE_LEXICON = {
    "жақсы", "керемет", "тамаша", "дәмді", "пайдалы", "түсінікті", "рақмет",
    "рахмет", "жылдам", "ыңғайлы", "таза", "сапалы", "крутая", "супер",
    "отличный", "отлично", "удобное", "удобная", "вкусный", "вежливый",
    "вежливая", "молодцы", "полезно", "хорошо", "нравится", "понравился",
    "понравилось", "бесценный", "уверенно", "четко", "быстро",
}

NEGATIVE_LEXICON = {
    "жаман", "баяу", "нашар", "кешігіп", "бүлінген", "ақсап", "қиын",
    "өкінішті", "ужас", "ужасная", "плохо", "медленное", "вылетает",
    "зависает", "пропадает", "ухудшилось", "треснутое", "скучное", "заедает",
    "невозможно", "отваливается", "минус", "проблема", "ошибка", "қате",
    "болмайды", "толмады",
}


class BaseNLPModel(ABC):
    """Common model adapter interface (NFR-05)."""

    model_version: str = "stub-v0.1"

    @abstractmethod
    def predict(self, text: str) -> Any:
        """Run inference on validated UTF-8 text."""


class TokenLIDCSModelStub(BaseNLPModel):
    """Week 4 deterministic token-level LID + CS stub prior to Week 5 XLM-R weights."""

    model_version = "week4-token-lid-cs-stub"

    def __init__(self) -> None:
        self.call_count: int = 0

    def predict(self, text: str) -> list[TokenPrediction]:
        self.call_count += 1
        raw_tokens = TOKEN_RE.findall(text)
        predictions: list[TokenPrediction] = []
        for tok in raw_tokens:
            lower = tok.lower()
            if not CYRILLIC_RE.search(tok):
                predictions.append(TokenPrediction(token=tok, label="other", confidence=0.98))
            elif any(ch in KAZAKH_SPECIFIC_CHARS for ch in tok):
                predictions.append(TokenPrediction(token=tok, label="kk", confidence=0.97))
            elif lower in COMMON_KAZAKH_WORDS or (
                len(lower) >= 5
                and lower.endswith(KAZAKH_SUFFIXES)
                and not any(ch in RUSSIAN_SPECIFIC_CHARS for ch in tok)
            ):
                predictions.append(TokenPrediction(token=tok, label="kk", confidence=0.92))
            else:
                predictions.append(TokenPrediction(token=tok, label="ru", confidence=0.91))
        return predictions


class SentimentModelStub(BaseNLPModel):
    """Week 4 deterministic sentence-level sentiment stub prior to Week 5 XLM-R weights."""

    model_version = "week4-sentiment-stub"

    def __init__(self) -> None:
        self.call_count: int = 0

    def predict(self, text: str) -> SentimentPrediction:
        self.call_count += 1
        words = {w.lower() for w in re.findall(r"\w+", text, re.UNICODE)}
        pos_hits = len(words & POSITIVE_LEXICON)
        neg_hits = len(words & NEGATIVE_LEXICON)
        if pos_hits > neg_hits:
            conf = min(0.95, 0.72 + 0.06 * pos_hits)
            return SentimentPrediction(label="positive", confidence=round(conf, 4))
        if neg_hits > pos_hits:
            conf = min(0.95, 0.72 + 0.06 * neg_hits)
            return SentimentPrediction(label="negative", confidence=round(conf, 4))
        return SentimentPrediction(label="neutral", confidence=0.76)


class SHA256LRUCache:
    """In-memory LRU cache keyed strictly by SHA-256 hex digest (BR-04, ADR-03, SEC-01)."""

    def __init__(self, max_entries: int = 1000) -> None:
        self.max_entries = max_entries
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @staticmethod
    def hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> dict[str, Any] | None:
        key = self.hash_text(text)
        value = self._store.get(key)
        if value is None:
            return None
        self._store.move_to_end(key)
        return deepcopy(value)

    def put(self, text: str, prediction_payload: dict[str, Any]) -> str:
        key = self.hash_text(text)
        self._store[key] = deepcopy(prediction_payload)
        self._store.move_to_end(key)
        if len(self._store) > self.max_entries:
            self._store.popitem(last=False)
        return key

    def __len__(self) -> int:
        return len(self._store)

    def keys(self) -> list[str]:
        return list(self._store.keys())


@dataclass
class CascadeResult:
    language: str
    code_switched: bool
    tokens: list[TokenPrediction]
    sentiment: SentimentPrediction | None
    status: str
    cached: bool


class CascadePipeline:
    """Sequential gated two-model cascade orchestrator (FR-05, BR-01, BR-02, BR-04)."""

    def __init__(
        self,
        token_model: BaseNLPModel | None = None,
        sentiment_model: BaseNLPModel | None = None,
        cache_max_entries: int = 1000,
    ) -> None:
        self.token_model: BaseNLPModel = token_model or TokenLIDCSModelStub()
        self.sentiment_model: BaseNLPModel = sentiment_model or SentimentModelStub()
        self.cache = SHA256LRUCache(max_entries=cache_max_entries)
        self.models_loaded: bool = True
        self.queue_depth: int = 0
        self.enqueued_jobs_count: int = 0

    def analyze(self, text: str) -> CascadeResult:
        """Execute cache lookup or gated sequential Model 1 -> Model 2 inference."""
        cached_payload = self.cache.get(text)
        if cached_payload is not None:
            return CascadeResult(
                language=cached_payload["language"],
                code_switched=cached_payload["code_switched"],
                tokens=[TokenPrediction(**t) for t in cached_payload["tokens"]],
                sentiment=(
                    SentimentPrediction(**cached_payload["sentiment"])
                    if cached_payload["sentiment"] is not None
                    else None
                ),
                status=cached_payload["status"],
                cached=True,
            )

        self.enqueued_jobs_count += 1
        # Stage 1: Token-level LID + CS
        tokens: list[TokenPrediction] = self.token_model.predict(text)
        has_kk = any(t.label == "kk" for t in tokens)
        has_ru = any(t.label == "ru" for t in tokens)

        # BR-01: code_switched == True iff >=1 'kk' token AND >=1 'ru' token
        code_switched = bool(has_kk and has_ru)
        if has_kk and has_ru:
            language = "mixed"
        elif has_kk:
            language = "kk"
        elif has_ru:
            language = "ru"
        else:
            language = "unsupported"

        # BR-02: Sentiment gating — skip Model 2 if zero 'kk' and zero 'ru' tokens
        if not has_kk and not has_ru:
            sentiment: SentimentPrediction | None = None
            status = "unsupported_language"
        else:
            sentiment = self.sentiment_model.predict(text)
            status = "ok"

        # Cache prediction objects only (never raw input text; BR-04, SEC-01)
        self.cache.put(
            text,
            {
                "language": language,
                "code_switched": code_switched,
                "tokens": [t.model_dump() for t in tokens],
                "sentiment": sentiment.model_dump() if sentiment is not None else None,
                "status": status,
            },
        )

        return CascadeResult(
            language=language,
            code_switched=code_switched,
            tokens=tokens,
            sentiment=sentiment,
            status=status,
            cached=False,
        )
