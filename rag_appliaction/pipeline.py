"""Fra spørgsmål til svar: søg, afgør om der skal svares, spørg sprogmodellen, og vedlæg kilderne.

Flowet står i AnswerService.answer():

1. Søg: spørgsmålet embeddes og får en cosine-score mod hvert chunk (retrieval.py).
2. Vurdér: skiller intet chunk sig ud, stopper vi her med et fast svar, og sprogmodellen
   bliver ikke kaldt (retrieval_verdict).
3. Kilder: de relevante chunks samles til nummererede kilder, én pr. side (group_sources).
4. Prompt: kilderne og spørgsmålet sættes sammen til brugerbeskeden (prompts.py).
5. Sprogmodel: modellen svarer ud fra kilderne alene, eller den skriver NO_ANSWER (llm.py).
6. Svar: svaret sendes tilbage sammen med kilderne.

Et spørgsmål kan altså blive afvist to steder: ved retrieval (trin 2), som er ren matematik,
og hos sprogmodellen (trin 5), som har læst kilderne.

Med use_rag=False springes trin 1 til 4 over, og samme model får det nøgne spørgsmål
(answer_without_rag). Det er baseline, der viser, hvad RAG tilføjer.

llm vælger, hvem der skriver svaret: "local" (rag-llm i Ollama, standard) eller "mistral"
(Mistrals API i skyen, til sammenligning). Alt andet er ens for de to, også retrieval og prompt.
"""

import re
from typing import Literal

from rag.ingest import OVERLAP_WORDS

from . import llm as llm_client
from .config import Settings
from .prompts import (
    NO_ANSWER, NO_MATCH_REPLY, OUT_OF_SCOPE_REPLY, SYSTEM_PROMPT, SYSTEM_PROMPT_WITHOUT_RAG, build_user_prompt,
)
from .retrieval import Hit, IndexedChunk, KnowledgeIndex, SearchResult
from .schemas import AnswerResponse, LlmChoice, Retrieval, Source

CITATION = re.compile(r"\[(\d+)\]")  # En henvisning til en kilde i svaret, fx [2].

# Det faste svar for hver af de to måder, et spørgsmål kan blive afvist på.
FIXED_REPLIES = {"no_match": NO_MATCH_REPLY, "out_of_scope": OUT_OF_SCOPE_REPLY}


# ---------- Trin 2: skal spørgsmålet videre til sprogmodellen? ----------


def retrieval_verdict(result: SearchResult, settings: Settings) -> Literal["relevant", "no_match", "out_of_scope"]:
    """Afgør ud fra tallene fra søgningen alene, om spørgsmålet skal videre til sprogmodellen.

    relevant:     det bedste chunk ligger mindst min_margin over medianen, så spørgsmålet går videre.
    out_of_scope: intet skiller sig ud, og selv den bedste score er lav. Spørgsmålet er uden for emnet.
    no_match:     intet skiller sig ud, men emnet ligner. Kilderne dækker bare ikke spørgsmålet.
    """
    if result.margin >= settings.min_margin:
        return "relevant"
    if result.top_score < settings.scope_min_score:
        return "out_of_scope"
    return "no_match"


# ---------- Trin 3: fra chunks til nummererede kilder ----------


def relevant_hits(result: SearchResult, settings: Settings) -> list[Hit]:
    """Returnerer de hits, hvis score ligger mindst min_margin over resultatets medianscore. Kun disse hits bruges som kilder."""
    return [hit for hit in result.hits if hit.score - result.median_score >= settings.min_margin]


def location(chunk: IndexedChunk) -> str:
    """Hvor i dokumentet chunket står, skrevet så brugeren kan læse det, fx »Page 4«."""
    if chunk.page is not None:
        return f"Page {chunk.page}"
    if chunk.section:
        return chunk.section.replace("SECTION", "Section", 1)
    return "Whole document"


def chunk_number(chunk: IndexedChunk) -> int:
    """Chunkets plads på sin side. Det er det sidste tal i id'et: »guide.txt:3:1« er chunk nr. 1 på siden."""
    return int(chunk.id.rsplit(":", 1)[1])


def merge_passages(chunks: list[IndexedChunk]) -> str:
    """Saml chunks fra samme side til én tekst, i den rækkefølge de står i dokumentet.

    To nabochunks deler OVERLAP_WORDS ord, og de fælles ord tages kun med én gang.
    Chunks, der ikke er naboer, adskilles med [...], så det er tydeligt, at der mangler tekst imellem.
    """
    chunks = sorted(chunks, key=chunk_number)
    passages = [chunks[0].text]
    for previous, chunk in zip(chunks, chunks[1:]):
        is_neighbour = chunk_number(chunk) == chunk_number(previous) + 1
        if is_neighbour:
            new_words = chunk.text.split()[OVERLAP_WORDS:]
            passages[-1] += " " + " ".join(new_words)
        else:
            passages.append(chunk.text)
    return "\n[...]\n".join(passages)


def group_sources(hits: list[Hit]) -> list[Source]:
    """Saml de relevante chunks til nummererede kilder, én pr. side eller sektion.

    hits er sorteret med den bedste score først. Siden med det bedste chunk bliver derfor
    kilde [1], og en kildes score er scoren for sidens bedste chunk.
    """
    hits_by_page: dict[tuple[str, int | None, str | None], list[Hit]] = {}
    for hit in hits:
        page_key = (hit.chunk.source_file, hit.chunk.page, hit.chunk.section)
        hits_by_page.setdefault(page_key, []).append(hit)

    sources = []
    for number, page_hits in enumerate(hits_by_page.values(), start=1):
        best = page_hits[0]
        sources.append(Source(
            id=number,
            title=best.chunk.title,
            location=location(best.chunk),
            page=best.chunk.page,
            section=best.chunk.section,
            url=best.chunk.source_url,
            score=round(best.score, 4),
            text=merge_passages([hit.chunk for hit in page_hits]),
        ))
    return sources


def prompt_sources(sources: list[Source]) -> list[tuple[int, str, str]]:
    """Kilderne, som prompten skal have dem: nummer, overskrift og tekst. Overskriften er fx »Guide (Page 4)«."""
    return [(source.id, f"{source.title} ({source.location})", source.text) for source in sources]


# ---------- Trin 6: svaret tilbage til brugeren ----------


def drop_unknown_citations(answer: str, source_count: int) -> str:
    """Fjern henvisninger til kilder, der ikke findes. Med to kilder bliver [1] og [2] stående, og [7] slettes."""
    def keep_or_drop(match: re.Match) -> str:
        number = int(match[1])
        return match[0] if 1 <= number <= source_count else ""

    return CITATION.sub(keep_or_drop, answer)


def refusal(
    status: Literal["no_match", "out_of_scope"], retrieval: Retrieval | None, llm_model: str | None,
) -> AnswerResponse:
    """Det faste svar uden kilder, når et spørgsmål afvises.

    llm_model er None, når afvisningen skete ved retrieval, og sprogmodellen derfor aldrig blev kaldt.
    """
    return AnswerResponse(
        status=status, answer=FIXED_REPLIES[status], sources=[], retrieval=retrieval, llm_model=llm_model,
    )


# ---------- Hele flowet ----------


class AnswerService:
    """Besvarer spørgsmål. Backenden opretter ét objekt ved start (api.py), og det holder indekset i hukommelsen."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.index = KnowledgeIndex(settings.database, settings.ollama_url)

    def answer(self, question: str, use_rag: bool = True, llm: LlmChoice = "local") -> AnswerResponse:
        """Besvar ét spørgsmål. Her står hele flowet fra spørgsmål til svar, trin for trin."""
        settings = self.settings
        if not use_rag:
            return self.answer_without_rag(question, llm)

        # 1. Søg: giv spørgsmålet en score mod hvert chunk, og behold de bedste.
        result = self.index.search(question, settings.top_k)
        retrieval = Retrieval(top_score=round(result.top_score, 4), median_score=round(result.median_score, 4))

        # 2. Vurdér: skiller intet chunk sig ud, stopper vi her. Sprogmodellen bliver ikke kaldt.
        verdict = retrieval_verdict(result, settings)
        if verdict != "relevant":
            return refusal(verdict, retrieval, llm_model=None)

        # 3. Kilder: de relevante chunks samles til nummererede kilder, én pr. side.
        sources = group_sources(relevant_hits(result, settings))

        # 4. Prompt: kilderne og spørgsmålet bliver til brugerbeskeden.
        prompt = build_user_prompt(question, prompt_sources(sources))

        # 5. Sprogmodel: den må kun bruge kilderne og skal skrive NO_ANSWER, når de ikke rækker.
        reply, model = llm_client.chat(SYSTEM_PROMPT, prompt, llm=llm, settings=settings)
        if not reply or NO_ANSWER in reply:
            return refusal("no_match", retrieval, llm_model=model)

        # 6. Svar: send svaret tilbage med de kilder, det bygger på.
        return AnswerResponse(
            status="answered",
            answer=drop_unknown_citations(reply, len(sources)),
            sources=sources,
            retrieval=retrieval,
            llm_model=model,
        )

    def answer_without_rag(self, question: str, llm: LlmChoice = "local") -> AnswerResponse:
        """Baseline uden RAG: samme model, samme indstillinger og samme 4T'er.

        Der er ingen retrieval, ingen kilder og ingen Grounding-regler, så forskellen til
        svaret med RAG skyldes dem.
        """
        reply, model = llm_client.chat(SYSTEM_PROMPT_WITHOUT_RAG, question, llm=llm, settings=self.settings)
        if not reply:
            return refusal("no_match", retrieval=None, llm_model=model)
        return AnswerResponse(status="answered", answer=reply, sources=[], retrieval=None, llm_model=model)
