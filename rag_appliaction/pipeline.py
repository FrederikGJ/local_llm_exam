"""From question to answer: retrieve, decide whether to answer, ask the LLM, attach the sources.

1. Embed the question and score it against every chunk (cosine similarity).
2. Relevant chunks are those whose score beats the question's median score by `min_margin`.
   None relevant: the question is out of scope if even the best score is low, otherwise no match.
3. The relevant chunks become numbered sources, one per document page or section.
4. The local LLM answers from the sources only, or replies NO_ANSWER (another no match).

With use_rag=False, steps 1-3 are skipped: the same LLM answers the bare question with SYSTEM_PROMPT_WITHOUT_RAG.
"""

import re
from typing import Literal

from rag.ingest import OVERLAP_WORDS

from . import llm
from .config import Settings
from .prompts import (
    NO_ANSWER, NO_MATCH_REPLY, OUT_OF_SCOPE_REPLY, SYSTEM_PROMPT, SYSTEM_PROMPT_WITHOUT_RAG, build_user_prompt,
)
from .retrieval import Hit, IndexedChunk, KnowledgeIndex, SearchResult
from .schemas import AnswerResponse, Retrieval, Source

CITATION = re.compile(r"\[(\d+)\]")


def retrieval_verdict(result: SearchResult, settings: Settings) -> Literal["relevant", "no_match", "out_of_scope"]:
    if result.margin >= settings.min_margin:
        return "relevant"
    return "out_of_scope" if result.top_score < settings.scope_min_score else "no_match"


def location(chunk: IndexedChunk) -> str:
    if chunk.page is not None:
        return f"Page {chunk.page}"
    if chunk.section:
        return chunk.section.replace("SECTION", "Section", 1)
    return "Whole document"


def chunk_number(chunk: IndexedChunk) -> int:
    return int(chunk.id.rsplit(":", 1)[1])


def merge_passages(chunks: list[IndexedChunk]) -> str:
    """Join chunks from one page or section in document order, without the words neighbours share."""
    chunks = sorted(chunks, key=chunk_number)
    parts = [chunks[0].text]
    for previous, chunk in zip(chunks, chunks[1:]):
        if chunk_number(chunk) == chunk_number(previous) + 1:
            parts[-1] += " " + " ".join(chunk.text.split()[OVERLAP_WORDS:])
        else:
            parts.append(chunk.text)
    return "\n[...]\n".join(parts)


def group_sources(hits: list[Hit]) -> list[Source]:
    """One numbered source per page or section, numbered by best score."""
    groups: dict[tuple[str, int | None, str | None], list[Hit]] = {}
    for hit in hits:
        groups.setdefault((hit.chunk.source_file, hit.chunk.page, hit.chunk.section), []).append(hit)
    sources = []
    for number, group in enumerate(groups.values(), start=1):
        best = group[0].chunk
        sources.append(Source(
            id=number,
            title=best.title,
            location=location(best),
            page=best.page,
            section=best.section,
            url=best.source_url,
            score=round(group[0].score, 4),
            text=merge_passages([hit.chunk for hit in group]),
        ))
    return sources


def drop_unknown_citations(answer: str, source_count: int) -> str:
    return CITATION.sub(lambda match: match[0] if 1 <= int(match[1]) <= source_count else "", answer)


class AnswerService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.index = KnowledgeIndex(settings.database, settings.ollama_url)

    def answer(self, question: str, use_rag: bool = True) -> AnswerResponse:
        settings = self.settings
        if not use_rag:
            return self.answer_without_rag(question)
        result = self.index.search(question, settings.top_k)
        retrieval = Retrieval(top_score=round(result.top_score, 4), median_score=round(result.median_score, 4))

        verdict = retrieval_verdict(result, settings)
        if verdict == "out_of_scope":
            return AnswerResponse(status="out_of_scope", answer=OUT_OF_SCOPE_REPLY, sources=[], retrieval=retrieval)
        if verdict == "no_match":
            return AnswerResponse(status="no_match", answer=NO_MATCH_REPLY, sources=[], retrieval=retrieval)

        relevant = [hit for hit in result.hits if hit.score - result.median_score >= settings.min_margin]
        sources = group_sources(relevant)
        prompt = build_user_prompt(question, [(s.id, f"{s.title} ({s.location})", s.text) for s in sources])
        reply = llm.chat(
            SYSTEM_PROMPT, prompt,
            model=settings.llm_model, base_url=settings.ollama_url, max_tokens=settings.max_answer_tokens,
        )
        if not reply or NO_ANSWER in reply:
            return AnswerResponse(status="no_match", answer=NO_MATCH_REPLY, sources=[], retrieval=retrieval)
        return AnswerResponse(
            status="answered",
            answer=drop_unknown_citations(reply, len(sources)),
            sources=sources,
            retrieval=retrieval,
        )

    def answer_without_rag(self, question: str) -> AnswerResponse:
        """Same model, settings and 4T's, but no retrieval, no sources and no grounding rules."""
        settings = self.settings
        reply = llm.chat(
            SYSTEM_PROMPT_WITHOUT_RAG, question,
            model=settings.llm_model, base_url=settings.ollama_url, max_tokens=settings.max_answer_tokens,
        )
        if not reply:
            return AnswerResponse(status="no_match", answer=NO_MATCH_REPLY, sources=[], retrieval=None)
        return AnswerResponse(status="answered", answer=reply, sources=[], retrieval=None)
