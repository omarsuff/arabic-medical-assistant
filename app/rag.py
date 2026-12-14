"""Retrieval over the hospital's medical knowledge base (RAG).

Each knowledge-base entry (one condition) is small, so one entry is one chunk.
Entries are embedded with a multilingual embedding model; an Arabic question
retrieves the matching entry even though most of the text is English.
Search is hybrid: semantic similarity plus a keyword-overlap boost (every entry
has Arabic keywords), which helps short or dialect questions such as
"حرقان في البول" that small embedding models can miss.

The vector index is a plain NumPy matrix cached in data/kb_index.npz. With a
few dozen entries this is faster and simpler than a vector database, and the
same interface would work with Chroma/pgvector if the dataset grew.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from .text_utils import tokens

log = logging.getLogger(__name__)

Embedder = Callable[[list[str]], np.ndarray]


class OpenAIEmbedder:
    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def __call__(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)


class LocalEmbedder:
    """Free multilingual embeddings computed on this machine (fastembed / ONNX, no GPU needed).

    The model is downloaded once (~120 MB) into the cache directory.
    """

    def __init__(self, model: str, cache_dir: Path | None = None):
        from fastembed import TextEmbedding  # imported lazily: only needed for local embeddings
        self.model = TextEmbedding(model, cache_dir=str(cache_dir) if cache_dir else None)

    def __call__(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)), dtype=np.float32)


_STOPWORDS = {
    "the", "and", "for", "with", "have", "has", "had", "what", "should", "can", "could", "are", "was",
    "been", "having", "from", "that", "this", "my", "not", "you", "your", "but", "about", "since", "days",
    "في", "من", "علي", "على", "عندي", "عند", "مع", "انا", "هل", "ما", "ماذا", "او", "لي", "بس", "ايه",
    "كده", "جدا", "اوي", "يوم", "ايام", "امبارح", "الصبح", "الصباح", "حاسس", "احس", "اشعر",
    # Generic words that appear in follow-ups ("what if it gets worse?") and match entries by chance.
    "how", "long", "will", "last", "get", "gets", "getting", "worse", "better", "take", "taking", "feel",
    "feeling", "please", "yes", "dangerous", "serious", "hospital", "doctor", "medicine", "need", "does",
    "did", "when", "why", "which", "who", "there", "they", "them", "very", "some", "any", "much", "more",
    "واحس", "وحاسس", "زاد", "لو", "طب", "دكتور", "مستشفى", "دواء", "خطير", "امتى", "ازاي", "قد",
}
# Too general to show that an entry is about the user's problem ("pain" matches "Ear pain").
_GENERIC_SYMPTOM_WORDS = {"pain", "pains", "ache", "aches", "hurt", "hurts", "الم", "وجع", "اوجاع", "مؤلم"}
LEXICAL_WEIGHT = 0.35
# Drop retrieved entries that score far below the best match, so weak, unrelated entries
# are neither shown to the model nor listed as sources.
RELATIVE_CUTOFF = 0.25


def _keywords(text: str) -> set[str]:
    out = set()
    for t in tokens(text):
        if len(t) < 3 or t in _STOPWORDS:
            continue
        out.add(t)
        if t.startswith("ال") and len(t) > 4:  # Arabic definite article
            out.add(t[2:])
        if t.startswith(("وال", "بال")) and len(t) > 5:
            out.add(t[3:])
    # Arabic possessive/attached suffixes: "صدري" (my chest) -> "صدر", "بطني" -> "بطن"
    for t in list(out):
        if t[-1:] in ("ي", "ه", "ك") and len(t) >= 4 and "\u0600" <= t[0] <= "\u06ff":
            out.add(t[:-1])
    return out


def _token_hit(q: str, vocab: set[str]) -> bool:
    if q in vocab:
        return True
    # tolerate light morphology: "headaches" ~ "headache", "سخن" ~ "سخونيه"
    return len(q) >= 4 and any(v.startswith(q) or (len(v) >= 4 and q.startswith(v)) for v in vocab)


def entry_to_text(entry: dict, spec_by_id: dict) -> str:
    spec = spec_by_id.get(entry["specialization_id"], {})
    return "\n".join([
        f"{entry['title_en']} / {entry['title_ar']}",
        f"Arabic keywords: {entry.get('keywords_ar', '')}",
        f"Symptoms: {entry['symptoms']}",
        f"Self-care: {entry['self_care']}",
        f"See a doctor if: {entry['see_doctor_if']}",
        f"Emergency signs: {entry['emergency_signs']}",
        f"Recommended specialty at our hospital: {spec.get('name_en', '')} / {spec.get('name_ar', '')}",
    ])


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class KnowledgeBase:
    def __init__(self, entries: list[dict], spec_by_id: dict, embedder: Embedder,
                 index_path: Path | None = None, cache_key: str = ""):
        self.entries = entries
        self.spec_by_id = spec_by_id
        self.embedder = embedder
        self.index_path = index_path
        self.texts = [entry_to_text(e, spec_by_id) for e in entries]
        self._fingerprint = hashlib.sha256(
            (cache_key + "\n".join(self.texts)).encode("utf-8")).hexdigest()
        self._matrix: np.ndarray | None = None
        self._vocab = [
            _keywords(" ".join([e["title_en"], e["title_ar"], e.get("keywords_ar", ""), e["symptoms"]]))
            for e in entries
        ]

    @classmethod
    def load(cls, kb_path: Path, spec_by_id: dict, embedder: Embedder,
             index_path: Path | None = None, cache_key: str = "") -> "KnowledgeBase":
        entries = json.loads(Path(kb_path).read_text(encoding="utf-8"))
        return cls(entries, spec_by_id, embedder, index_path, cache_key)

    # ---------- index ----------

    def build(self, force: bool = False) -> None:
        """Embed every entry, reusing the on-disk cache if the KB hasn't changed."""
        if self._matrix is not None and not force:
            return
        if not force and self.index_path and self.index_path.exists():
            cached = np.load(self.index_path, allow_pickle=False)
            if str(cached["fingerprint"]) == self._fingerprint:
                self._matrix = cached["matrix"]
                log.info("Loaded KB index from %s (%d entries)", self.index_path, len(self.entries))
                return
        log.info("Embedding %d knowledge-base entries...", len(self.texts))
        self._matrix = _normalize_rows(self.embedder(self.texts))
        if self.index_path:
            np.savez(self.index_path, matrix=self._matrix, fingerprint=np.array(self._fingerprint))

    # ---------- search ----------

    def search(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        if not query.strip():
            return []
        self.build()
        q = _normalize_rows(self.embedder([query]))[0]
        scores = self._matrix @ q + LEXICAL_WEIGHT * self._lexical_scores(query)
        top = np.argsort(-scores)[:k]
        best = float(scores[top[0]])
        return [(self.entries[i], float(scores[i])) for i in top if scores[i] >= best - RELATIVE_CUTOFF]

    def shares_keywords(self, query: str, entry: dict) -> bool:
        """Whether the entry contains at least one of the query's keywords."""
        vocab = self._vocab[self.entries.index(entry)]
        return any(_token_hit(t, vocab) for t in _keywords(query) - _GENERIC_SYMPTOM_WORDS)

    def _lexical_scores(self, query: str) -> np.ndarray:
        q = _keywords(query)
        if not q:
            return np.zeros(len(self.entries), dtype=np.float32)
        return np.array([sum(_token_hit(t, v) for t in q) / len(q) for v in self._vocab], dtype=np.float32)

    def format_context(self, results: list[tuple[dict, float]]) -> str:
        blocks = []
        for entry, _score in results:
            idx = self.entries.index(entry)
            blocks.append(f"[{entry['id']}]\n{self.texts[idx]}")
        return "\n\n".join(blocks)
