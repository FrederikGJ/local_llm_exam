"""Indeksering: gør vidensbiblioteket til et søgeindeks i SQLite.

Køres én gang, og igen når teksterne i viden_bibliotek/ ændres. Forløbet står i main():

1. Læs hver .txt-fil, og del den op ved [PAGE N]-markørerne (read_chunks).
2. Del hver side i chunks på 180 ord, hvor to nabochunks deler 30 ord (chunk_text).
3. Hent en vektor for hvert chunk fra embeddingmodellen i Ollama (embed_in_batches).
4. Gem chunks, metadata og vektorer i SQLite (write_store).

Kørsel fra projektroden:

    python -m rag.ingest
    python -m rag.ingest --dry-run    # tæller kun chunks og kalder ikke Ollama
"""

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag

from rag.embeddings import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, embed_texts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "rag_appliaction" / "viden_bibliotek"
DEFAULT_DATABASE = ROOT / ".cache" / "rag" / "knowledge.sqlite3"

CHUNK_WORDS = 180  # Et chunk er højst så mange ord.
OVERLAP_WORDS = 30  # Så mange ord deler to nabochunks.
BATCH_SIZE = 16  # Så mange chunks sendes til embeddingmodellen i hvert kald.

# Markørerne i teksterne. scripts/pdf_to_txt.py sætter dem ind, når en PDF bliver til tekst.
PAGE_MARKER = re.compile(r"^\[PAGE (\d+)\][ \t]*$", re.MULTILINE)  # fx [PAGE 4]
SECTION_MARKER = re.compile(r"^\[(SECTION [^\]\n]+)\][ \t]*$", re.MULTILINE)  # fx [SECTION Housing]
DOCUMENT_END = re.compile(r"\n={8,}\nEND OF DOCUMENT\n=+\s*$")
DIVIDER = re.compile(r"^(?:={8,}|-{8,})[ \t]*$", re.MULTILINE)  # en linje, der kun er ===== eller -----
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
NO_TEXT_ON_PAGE = "(No extractable text on this page"

CREATE_INDEX_TABLE = """
    CREATE TABLE IF NOT EXISTS rag_index (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        embedding_model TEXT NOT NULL,
        dimensions INTEGER NOT NULL
    )
"""
CREATE_CHUNKS_TABLE = """
    CREATE TABLE IF NOT EXISTS rag_chunks (
        id TEXT PRIMARY KEY,
        source_file TEXT NOT NULL,
        title TEXT NOT NULL,
        page INTEGER,
        section TEXT,
        source_url TEXT,
        text TEXT NOT NULL,
        embedding TEXT NOT NULL
    )
"""


@dataclass(frozen=True)
class Chunk:
    """Et stykke tekst fra én side eller sektion, med det der skal til for at henvise til kilden."""

    # Entydigt navn: filen, sidens plads i filen og chunkets plads på siden, alle talt fra 0. Fx "pdf_guide.txt:3:0".
    id: str
    source_file: str
    title: str
    page: int | None  # Sidetallet i PDF'en. None, når teksten ikke er delt i sider.
    section: str | None  # Sektionens navn. None for PDF-guiderne, som er delt i sider.
    source_url: str | None  # Link til kilden, direkte til siden når det kan lade sig gøre.
    text: str

    @property
    def embedding_text(self) -> str:
        """Teksten, der sendes til embeddingmodellen.

        Titel og sektion står først, så vektoren også bærer, hvilket dokument chunket kommer fra.
        """
        return "\n".join(part for part in (self.title, self.section, self.text) if part)


@dataclass(frozen=True)
class DocumentPart:
    """Én side eller sektion i et dokument, før den deles i chunks."""

    position: int  # Pladsen i filen, talt fra 0. Indgår i chunkets id.
    page: int | None
    section: str | None
    body: str


# ---------- Trin 1 og 2: læs teksterne, og del dem i chunks ----------


def clean_text(raw: str) -> str:
    """Fjern slutmarkøren END OF DOCUMENT og usynlige kontroltegn fra filens tekst."""
    text = DOCUMENT_END.sub("", raw)
    return CONTROL_CHARACTERS.sub("", text)


def header_value(header: str, key: str) -> str | None:
    """Værdien fra en linje i filens header, fx »Source URL: https://...«.

    None, når linjen mangler, er tom eller kun indeholder en bindestreg.
    """
    match = re.search(rf"^{re.escape(key)}:[ \t]*([^\n]+)$", header, re.MULTILINE)
    value = match.group(1).strip() if match else ""
    return value if value and value != "-" else None


def split_document(text: str) -> tuple[str, list[DocumentPart]]:
    """Del teksten ved [PAGE N]-markørerne, eller ved [SECTION ...], når der ingen sider er.

    Returnerer headeren, som står før den første markør, og stykkerne i dokumentets rækkefølge.
    En tekst uden markører giver en tom header og ingen stykker.
    """
    pages = list(PAGE_MARKER.finditer(text))
    sections = [] if pages else list(SECTION_MARKER.finditer(text))
    markers = pages or sections
    if not markers:
        return "", []

    header = text[:markers[0].start()]
    parts = []
    for position, marker in enumerate(markers):
        # Et stykke går fra sin egen markør og frem til den næste markør, eller til tekstens slutning.
        is_last = position + 1 == len(markers)
        end = len(text) if is_last else markers[position + 1].start()
        parts.append(DocumentPart(
            position=position,
            page=int(marker.group(1)) if pages else None,
            section=marker.group(1) if sections else None,
            body=text[marker.end():end].strip(),
        ))
    return header, parts


def source_link(pdf_url: str | None, source_page: str | None, page: int | None) -> str | None:
    """Linket, som brugeren kan åbne kilden med. For en PDF peger det direkte på siden med #page=N."""
    if pdf_url and page is not None:
        return f"{urldefrag(pdf_url).url}#page={page}"
    return pdf_url or source_page


def chunk_text(text: str) -> Iterator[str]:
    """Del en tekst i chunks på højst CHUNK_WORDS ord, hvor to nabochunks deler OVERLAP_WORDS ord.

    Et vindue på 180 ord flyttes 150 ord ad gangen. De sidste 30 ord i ét chunk er derfor også
    de første 30 i det næste, så en sætning ved et skel som regel står samlet i et af dem.
    """
    words = DIVIDER.sub("", text).split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        end = start + CHUNK_WORDS
        yield " ".join(words[start:end])
        if end >= len(words):  # Vinduet nåede tekstens slutning, så der er ikke mere at dele.
            break


def read_chunks(path: Path, source_dir: Path) -> Iterator[Chunk]:
    """Læs én .txt-fil, og giv dens chunks ét ad gangen, hvert med titel, side og link til kilden.

    Et chunk går aldrig på tværs af to sider. Derfor kan et svar henvise til den præcise side.
    """
    source_file = path.relative_to(source_dir).as_posix()
    text = clean_text(path.read_text(encoding="utf-8-sig"))
    header, parts = split_document(text)
    title = header_value(header, "SOURCE DOCUMENT") or path.stem.replace("_", " ")
    pdf_url = header_value(header, "Source URL")
    source_page = header_value(header, "Source page")

    if not parts:
        # Ingen markører: hele filen deles som ét stykke, uden side, sektion og link.
        for index, content in enumerate(chunk_text(text)):
            yield Chunk(f"{source_file}:{index}", source_file, title, None, None, None, content)
        return

    for part in parts:
        if part.body.startswith(NO_TEXT_ON_PAGE):  # Fx en side, der kun er et billede.
            continue
        link = source_link(pdf_url, source_page, part.page)
        for index, content in enumerate(chunk_text(part.body)):
            chunk_id = f"{source_file}:{part.position}:{index}"
            yield Chunk(chunk_id, source_file, title, part.page, part.section, link, content)


# ---------- Trin 4: gem chunks og vektorer i SQLite ----------


def check_vectors(chunks: list[Chunk], vectors: list[list[float]]) -> int:
    """Stop, hvis der ikke er præcis én vektor pr. chunk, eller hvis vektorerne ikke er lige lange.

    Returnerer vektorernes længde, altså antallet af dimensioner.
    """
    dimensions = len(vectors[0])
    if len(chunks) != len(vectors) or any(len(vector) != dimensions for vector in vectors):
        raise RuntimeError("Embedding count or dimensions changed across batches.")
    return dimensions


def chunk_row(chunk: Chunk, vector: list[float]) -> tuple:
    """Én række til tabellen rag_chunks. Vektoren gemmes som JSON-tekst."""
    embedding = json.dumps(vector, separators=(",", ":"))
    return (
        chunk.id, chunk.source_file, chunk.title, chunk.page, chunk.section, chunk.source_url, chunk.text, embedding,
    )


def write_store(database: Path, chunks: list[Chunk], vectors: list[list[float]], model: str) -> None:
    """Gem alle chunks og deres vektorer i SQLite-filen.

    Et gammelt indeks erstattes helt, og det sker i én transaktion: går noget galt undervejs,
    står det gamle indeks urørt. Modellens navn gemmes også, fordi spørgsmålene senere skal
    embeddes med præcis den samme model som chunksene.
    """
    dimensions = check_vectors(chunks, vectors)
    rows = [chunk_row(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)]

    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(CREATE_INDEX_TABLE)
        connection.execute(CREATE_CHUNKS_TABLE)
        connection.execute("DELETE FROM rag_chunks")
        connection.executemany("INSERT INTO rag_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        connection.execute("INSERT OR REPLACE INTO rag_index VALUES (1, ?, ?)", (model, dimensions))


# ---------- Hele forløbet ----------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true", help="Count chunks without contacting Ollama.")
    return parser.parse_args()


def embed_in_batches(chunks: list[Chunk], model: str, ollama_url: str) -> list[list[float]]:
    """Trin 3: hent en vektor for hvert chunk fra Ollama, BATCH_SIZE chunks pr. kald.

    Vektorerne kommer tilbage i samme rækkefølge som chunksene.
    """
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        texts = [chunk.embedding_text for chunk in batch]
        vectors.extend(embed_texts(texts, model=model, base_url=ollama_url))
        print(f"Embeddings: {len(vectors)}/{len(chunks)}", flush=True)
    return vectors


def main() -> int:
    """Byg indekset: læs filerne, del dem i chunks, hent vektorerne, og gem det hele."""
    args = parse_arguments()
    try:
        files = sorted(args.source_dir.rglob("*.txt"))
        chunks = [chunk for path in files for chunk in read_chunks(path, args.source_dir)]
        if not chunks:
            raise RuntimeError(f"No indexable text in {args.source_dir}.")
        print(f"{len(files)} text files broken into {len(chunks)} chunks.", flush=True)
        if args.dry_run:
            return 0

        vectors = embed_in_batches(chunks, args.model, args.ollama_url)
        write_store(args.db, chunks, vectors, args.model)
        print(f"Saved {len(chunks)} vectors to {args.db}.")
    except (OSError, RuntimeError, UnicodeError, sqlite3.Error) as error:
        print(f"Ingestion failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
