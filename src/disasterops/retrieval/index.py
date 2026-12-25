"""Hybrid retrieval over the knowledge base: BM25 and dense vectors, fused by rank."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "many", "much", "must", "of", "on", "or", "should",
    "the", "to", "we", "what", "when", "where", "which", "who", "will", "with"
})  # fmt: skip


@dataclass(frozen=True)
class Passage:
    id: str
    document: str
    title: str
    heading: str
    text: str
    kind: str
    source: str
    url: str
    project_authored: bool
    published: datetime
    incident: str | None = None
    facts: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    similarity: float
    lexical: float


def _stem(word: str) -> str:
    """Strip one common ending, so that "standing" and "stand" match."""
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word.removesuffix(ending)
    return word


def _tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


def read_passages(folder: Path) -> list[Passage]:
    """Split each document on its second-level headings; one passage per section."""
    passages = []
    for path in sorted(folder.glob("*.md")):
        _, front, body = path.read_text("utf-8").split("---\n", 2)
        meta = yaml.safe_load(front)
        published = meta["published"]
        if not isinstance(published, date):
            raise ValueError(f"{path.name}: published must be a date")
        for number, section in enumerate(re.split(r"^## ", body, flags=re.M)[1:], start=1):
            heading, _, text = section.partition("\n")
            passages.append(
                Passage(
                    id=f"{meta['id']}#{number}",
                    document=meta["id"],
                    title=meta["title"],
                    heading=heading.strip(),
                    text=" ".join(text.split()),
                    kind=meta["kind"],
                    source=meta["source"],
                    url=meta["url"] or "",
                    project_authored=bool(meta["project_authored"]),
                    published=datetime.combine(published, time(), tzinfo=UTC),
                    incident=meta.get("incident"),
                    facts=tuple((meta.get("facts") or {}).items()),
                )
            )
    return passages


class Embedder:
    """Mean-pooled MiniLM sentence vectors."""

    def __init__(self) -> None:
        def load(factory):
            # Prefer the local copy so a cached model never needs the network.
            try:
                return factory.from_pretrained(EMBEDDER, local_files_only=True)
            except OSError:
                return factory.from_pretrained(EMBEDDER)

        self.tokenizer, self.model = load(AutoTokenizer), load(AutoModel).eval()

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled, dim=1).numpy()


@lru_cache(maxsize=1)
def shared_embedder() -> Embedder:
    return Embedder()


class KnowledgeBase:
    # Below both limits a passage is treated as unrelated, so the caller can refuse to answer.
    MIN_SIMILARITY = 0.36
    MIN_LEXICAL = 0.34

    def __init__(self, folder: Path, embedder: Embedder | None = None):
        self.passages = read_passages(folder)
        self._embed = embedder or shared_embedder()
        texts = [f"{p.title}. {p.heading}. {p.text}" for p in self.passages]
        self._token_sets = [set(_tokens(t)) for t in texts]
        self._bm25 = BM25Okapi([_tokens(t) for t in texts])
        self._vectors = self._embed(texts)

    def official_reports(self, incident: str, as_of: datetime) -> list[Passage]:
        """Reports about this incident that were already public, newest first."""
        found = [p for p in self.passages if p.incident == incident and p.facts and p.published <= as_of]
        return sorted(found, key=lambda p: p.published, reverse=True)

    def closest(self, vector: np.ndarray, kinds: set[str]) -> float:
        """Similarity of the nearest passage of these kinds to an embedded question."""
        scores = self._vectors @ vector
        return float(max((scores[i] for i, p in enumerate(self.passages) if p.kind in kinds), default=0.0))

    def search(self, query: str, *, as_of: datetime, k: int = 4, kinds: set[str] | None = None) -> list[Hit]:
        """Best passages that existed at ``as_of``, so a replay never sees later reports.

        Standards and SOPs are treated as always in force; only event history is time-bound.
        """
        allowed = [
            i
            for i, p in enumerate(self.passages)
            if (p.kind != "history" or p.published <= as_of) and (kinds is None or p.kind in kinds)
        ]
        if not allowed:
            return []
        words = _tokens(query)
        lexical = self._bm25.get_scores(words)
        dense = self._vectors @ self._embed([query])[0]
        fused = np.zeros(len(self.passages))
        for scores in (lexical, dense):
            for rank, i in enumerate(sorted(allowed, key=lambda i: -scores[i])):
                fused[i] += 1 / (60 + rank)
        overlap = [len(set(words) & t) / max(1, len(set(words))) for t in self._token_sets]
        best = sorted(allowed, key=lambda i: -fused[i])[:k]
        return [
            Hit(self.passages[i], float(fused[i]), float(dense[i]), overlap[i])
            for i in best
            if dense[i] >= self.MIN_SIMILARITY
            or (overlap[i] >= self.MIN_LEXICAL and dense[i] >= self.MIN_SIMILARITY / 2)
        ]
