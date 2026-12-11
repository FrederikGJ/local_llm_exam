"""Semantic search over the SQLite index that `python -m rag.ingest` builds."""

import json
import math
import sqlite3
import statistics
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from rag.embeddings import embed_texts


@dataclass(frozen=True)
class IndexedChunk:
    id: str
    source_file: str
    title: str
    page: int | None
    section: str | None
    source_url: str | None
    text: str
    vector: tuple[float, ...]  # Unit length, so cosine similarity is a dot product.


@dataclass(frozen=True)
class Hit:
    chunk: IndexedChunk
    score: float  # Cosine similarity between the question and the chunk.


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]  # Best first.
    top_score: float
    # Median score over every chunk: a per-question baseline. Some questions (short ones,
    # acronyms) score low against everything, others score high against everything.
    median_score: float

    @property
    def margin(self) -> float:
        return self.top_score - self.median_score


class IndexNotReady(RuntimeError):
    """The knowledge index is missing or unreadable."""


def unit(vector: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


class KnowledgeIndex:
    """Keeps the chunks in memory and reloads them when the database file changes."""

    def __init__(self, database: Path, ollama_url: str) -> None:
        self.database = database
        self.ollama_url = ollama_url
        self._lock = threading.Lock()
        self._stamp: int | None = None
        self._chunks: list[IndexedChunk] = []
        self.embedding_model = ""

    def _load(self) -> list[IndexedChunk]:
        try:
            stamp = self.database.stat().st_mtime_ns
        except OSError as error:
            raise IndexNotReady(
                f"No knowledge index at {self.database}. Build it with: python -m rag.ingest"
            ) from error
        with self._lock:
            if stamp != self._stamp:
                try:
                    read_only = f"{self.database.resolve().as_uri()}?mode=ro" #?mode=ro er at åbne SQLite i read only
                    with closing(sqlite3.connect(read_only, uri=True)) as connection:
                        model, = connection.execute("SELECT embedding_model FROM rag_index").fetchone()
                        rows = connection.execute(
                            "SELECT id, source_file, title, page, section, source_url, text, embedding"
                            " FROM rag_chunks ORDER BY id"
                        ).fetchall()
                except (sqlite3.Error, TypeError) as error:
                    raise IndexNotReady(f"Could not read the knowledge index {self.database}: {error}") from error
                if not rows:
                    raise IndexNotReady(f"The knowledge index {self.database} is empty. Run: python -m rag.ingest")
                self._chunks = [IndexedChunk(*row[:7], unit(json.loads(row[7]))) for row in rows]
                self.embedding_model = model
                self._stamp = stamp
            return self._chunks

    # stats bruges kun af health api kald 
    def stats(self) -> dict[str, object]:
        chunks = self._load()
        return {
            "chunks": len(chunks),
            "documents": len({chunk.source_file for chunk in chunks}),
            "embedding_model": self.embedding_model,
        }

    def search(self, question: str, top_k: int) -> SearchResult:
        chunks = self._load()
        query, = embed_texts([question], model=self.embedding_model, base_url=self.ollama_url)
        query = unit(query)
        scored = [Hit(chunk, sum(a * b for a, b in zip(query, chunk.vector, strict=True))) for chunk in chunks]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return SearchResult(
            hits=scored[:top_k],
            top_score=scored[0].score,
            median_score=statistics.median(hit.score for hit in scored),
        )
