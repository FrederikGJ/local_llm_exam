"""Retrieval: find de chunks i indekset, der ligner spørgsmålet mest.

Modulet måler kun. Det giver hvert chunk en score, men afgør ikke, om spørgsmålet skal besvares.
Den afgørelse træffer pipeline.py ud fra tallene herfra.

Indekset er SQLite-filen, som `python -m rag.ingest` bygger.
"""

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
    """Et chunk, som det ligger i indekset: teksten, oplysninger om kilden og vektoren."""

    id: str
    source_file: str
    title: str
    page: int | None
    section: str | None
    source_url: str | None
    text: str
    vector: tuple[float, ...]  # Har længden 1, så cosine similarity er et rent prikprodukt.


@dataclass(frozen=True)
class Hit:
    """Et chunk og dets score for ét spørgsmål."""

    chunk: IndexedChunk
    score: float  # Cosine similarity mellem spørgsmålet og chunket.


@dataclass(frozen=True)
class SearchResult:
    """Resultatet af én søgning."""

    hits: list[Hit]  # De bedste chunks, med det bedste først.
    top_score: float  # Scoren for det bedste chunk.
    # Medianen af scoren for alle chunks. Den er baseline for netop dette spørgsmål:
    # nogle spørgsmål (korte, forkortelser) scorer lavt mod alt, og andre scorer højt mod alt.
    median_score: float

    @property
    def margin(self) -> float:
        """Hvor meget det bedste chunk skiller sig ud fra et typisk chunk for dette spørgsmål."""
        return self.top_score - self.median_score


class IndexNotReady(RuntimeError):
    """Indekset mangler, er tomt eller kan ikke læses."""


def unit(vector: list[float]) -> tuple[float, ...]:
    """Skalér vektoren til længden 1. Retningen er den samme, og det er den, der bærer betydningen.

    Når to vektorer begge har længden 1, er cosine similarity mellem dem bare deres prikprodukt.
    """
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine similarity mellem to vektorer med længden 1, altså deres prikprodukt.

    Tallene ganges parvis og lægges sammen. 1 betyder præcis samme retning. Jo lavere tallet er,
    jo mindre har de to tekster med hinanden at gøre.
    """
    return sum(x * y for x, y in zip(a, b, strict=True))


def chunk_from_row(row: tuple) -> IndexedChunk:
    """Gør en række fra tabellen rag_chunks til et IndexedChunk.

    Vektoren ligger som JSON-tekst i databasen. Den skaleres til længden 1 her, én gang for alle,
    så det ikke skal gøres ved hver søgning.
    """
    *fields, embedding = row
    return IndexedChunk(*fields, unit(json.loads(embedding)))


class KnowledgeIndex:
    """Søgeindekset. Holder alle chunks i hukommelsen og læser dem igen, når databasefilen ændres."""

    def __init__(self, database: Path, ollama_url: str) -> None:
        self.database = database
        self.ollama_url = ollama_url
        # Læses fra indekset, fordi spørgsmål skal embeddes med samme model som chunksene.
        self.embedding_model = ""
        self._chunks: list[IndexedChunk] = []
        self._stamp: int | None = None  # Filens ændringstid, da den sidst blev læst.
        self._lock = threading.Lock()

    def _load(self) -> list[IndexedChunk]:
        """Alle chunks fra indekset. Databasen læses kun første gang, og når filen er ændret siden sidst."""
        stamp = self._file_stamp()
        # FastAPI behandler flere forespørgsler ad gangen i hver sin tråd. Låsen sikrer, at kun én af dem genindlæser.
        with self._lock:
            if stamp != self._stamp:
                model, rows = self._read_database()
                self._chunks = [chunk_from_row(row) for row in rows]
                self.embedding_model = model
                self._stamp = stamp
            return self._chunks

    def _file_stamp(self) -> int:
        """Tidspunktet, hvor databasefilen sidst blev ændret. Et nyt tidspunkt betyder et nyt indeks."""
        try:
            return self.database.stat().st_mtime_ns
        except OSError as error:
            raise IndexNotReady(
                f"No knowledge index at {self.database}. Build it with: python -m rag.ingest"
            ) from error

    def _read_database(self) -> tuple[str, list[tuple]]:
        """Læs embeddingmodellens navn og alle chunks fra SQLite-filen."""
        try:
            read_only = f"{self.database.resolve().as_uri()}?mode=ro"  # mode=ro: backenden må kun læse indekset.
            with closing(sqlite3.connect(read_only, uri=True)) as connection:
                model, = connection.execute("SELECT embedding_model FROM rag_index").fetchone()
                rows = connection.execute(
                    "SELECT id, source_file, title, page, section, source_url, text, embedding"
                    " FROM rag_chunks ORDER BY id"
                ).fetchall()
        except (sqlite3.Error, TypeError) as error:  # TypeError: rag_index er tom, så der er intet modelnavn.
            raise IndexNotReady(f"Could not read the knowledge index {self.database}: {error}") from error
        if not rows:
            raise IndexNotReady(f"The knowledge index {self.database} is empty. Run: python -m rag.ingest")
        return model, rows

    def stats(self) -> dict[str, object]:
        """Nøgletal om indekset. Bruges kun af /api/health."""
        chunks = self._load()
        return {
            "chunks": len(chunks),
            "documents": len({chunk.source_file for chunk in chunks}),
            "embedding_model": self.embedding_model,
        }

    def search(self, question: str, top_k: int) -> SearchResult:
        """Giv spørgsmålet en score mod hvert eneste chunk, og returnér de top_k bedste og medianen.

        Søgningen er brute force. Med få hundrede chunks er den hurtig nok, og medianen kræver
        alligevel en score for hvert chunk. Derfor er der ingen vektordatabase.
        """
        chunks = self._load()

        # 1. Spørgsmålet bliver til en vektor med samme model som chunksene.
        vector, = embed_texts([question], model=self.embedding_model, base_url=self.ollama_url)
        query = unit(vector)

        # 2. Hvert chunk får en score: cosine similarity mellem spørgsmålet og chunket.
        scored = [Hit(chunk, cosine_similarity(query, chunk.vector)) for chunk in chunks]

        # 3. Sortér med den højeste score først.
        scored.sort(key=lambda hit: hit.score, reverse=True)

        # 4. De top_k bedste går videre. Medianen af alle scores er spørgsmålets baseline.
        return SearchResult(
            hits=scored[:top_k],
            top_score=scored[0].score,
            median_score=statistics.median(hit.score for hit in scored),
        )
