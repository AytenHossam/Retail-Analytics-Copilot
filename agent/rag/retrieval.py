""" TF-IDF retriever for local docs.

Chunks are created per paragraph to caputre all info. Each chunk ID
captures its original file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class RetrievedChunk:

    chunk_id: str
    text: str
    score: float
    source: str
    metadata: Dict[str, str]


class DocumentRetriever:

    def __init__(self, docs_dir: str | Path, min_chunk_chars: int = 60) -> None:
        self.docs_dir = Path(docs_dir)
        self.min_chunk_chars = min_chunk_chars
        self.vectorizer: TfidfVectorizer | None = None
        self.chunk_texts: List[str] = []
        self.chunk_ids: List[str] = []
        self.chunk_sources: List[str] = []
        self._tfidf_matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        chunks: List[str] = []
        chunk_ids: List[str] = []
        chunk_sources: List[str] = []

        for doc_path in sorted(self.docs_dir.glob("*.md")):
            text = doc_path.read_text(encoding="utf-8").strip()
            paragraphs = self._chunk_text(text)
            for idx, paragraph in enumerate(paragraphs):
                chunk_id = f"{doc_path.stem}::chunk{idx}"
                chunks.append(paragraph)
                chunk_ids.append(chunk_id)
                chunk_sources.append(doc_path.stem)

        if not chunks:
            raise ValueError(f"No markdown documents found in {self.docs_dir}")

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self._tfidf_matrix = self.vectorizer.fit_transform(chunks)
        self.chunk_texts = chunks
        self.chunk_ids = chunk_ids
        self.chunk_sources = chunk_sources

    def _chunk_text(self, text: str) -> List[str]:
        paragraphs: List[str] = []
        buffer: List[str] = []

        def flush_buffer() -> None:
            if not buffer:
                return
            paragraph = "\n".join(buffer).strip()
            if len(paragraph) >= self.min_chunk_chars or not paragraphs:
                paragraphs.append(paragraph)
            elif paragraphs:
                paragraphs[-1] = f"{paragraphs[-1]}\n{paragraph}"
            buffer.clear()

        for line in text.splitlines():
            if not line.strip():
                flush_buffer()
                continue
            buffer.append(line)
        flush_buffer()
        return paragraphs

    def retrieve(self, query: str, k: int = 3) -> List[RetrievedChunk]:
        if self.vectorizer is None or self._tfidf_matrix is None:
            raise RuntimeError("Retriever not initialized")
        query_vec = self.vectorizer.transform([query])
        scores = query_vec @ self._tfidf_matrix.T
        scores = scores.toarray().flatten()
        top_indices = np.argsort(scores)[::-1][:k]

        results: List[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=self.chunk_ids[idx],
                    text=self.chunk_texts[idx],
                    score=score,
                    source=self.chunk_sources[idx],
                    metadata={"rank": str(len(results) + 1)},
                )
            )
        return results

    def as_dicts(self, chunks: Sequence[RetrievedChunk]) -> List[Dict[str, str]]:
        return [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "score": chunk.score,
                "source": chunk.source,
            }
            for chunk in chunks
        ]

