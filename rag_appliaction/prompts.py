"""Prompterne og de faste svar.

Systemprompten er bygget af 4T'erne: Traits, Task, Tone og Target. Med RAG kommer Grounding til,
som er reglerne for, hvordan sprogmodellen skal bruge kilderne. Uden RAG er Grounding den eneste
del, der mangler, så de to svar kan sammenlignes.
"""

# Det skriver sprogmodellen i stedet for et svar, når kilderne ikke dækker spørgsmålet.
# pipeline.py leder efter ordet og sender NO_MATCH_REPLY til brugeren i stedet.
NO_ANSWER = "NO_ANSWER"

# Traits: hvem modellen er, og hvordan den opfører sig.
TRAITS = (
    "You are a guide for newcomers to Denmark. You know the Danish public systems, such as the CPR number, "
    "MitID, the health insurance card, tax, housing and work. "
    "You are careful and precise. "
)

# Task: hvad modellen skal gøre, og hvilken form svaret skal have.
TASK = (
    "Answer the question. Use a short numbered list when you explain steps. "
    "Keep the answer under 150 words, and answer in the same language as the question. "
)

# Grounding hører til Task, men bruges kun med RAG. Modellen må kun bruge kilderne, skal henvise
# til dem med [nummer] og skal skrive NO_ANSWER i stedet for at gætte.
GROUNDING = (
    "Use only the numbered sources you are given. "
    "After each fact, cite its source number in square brackets, for example [1]. "
    f"If the sources do not contain the answer, reply only with {NO_ANSWER}. "
    "Never guess, and never use knowledge from outside the sources. "
)

# Tone: sprogstilen.
TONE = (
    "Write clearly and straightforwardly, in an informal but respectful style. "
    "Use short sentences and avoid hype. "
)

# Target: hvem læseren er, og hvad læseren vil opnå.
TARGET = (
    "The reader has just moved to Denmark, does not know how Danish authorities work and may not speak Danish. "
    "Their goal is to complete practical steps, such as getting a CPR number, MitID or a place to live. "
    "When you use a Danish term, such as Borgerservice or MitID, explain it in a few words the first time."
)

# De to systemprompter har samme dele i samme rækkefølge. Kun Grounding gør forskellen.
SYSTEM_PROMPT = TRAITS + TASK + GROUNDING + TONE + TARGET
SYSTEM_PROMPT_WITHOUT_RAG = TRAITS + TASK + TONE + TARGET

# Fast svar, når spørgsmålet er uden for emnet. Det afgøres ved retrieval, så sprogmodellen har ikke skrevet det.
OUT_OF_SCOPE_REPLY = (
    "I can only help with questions about moving to and living in Denmark, for example residence "
    "permits, the CPR number, MitID, tax, healthcare, social security benefits, housing and work. "
    "Please ask about one of those topics."
)

# Fast svar, når spørgsmålet handler om emnet, men kilderne ikke besvarer det.
# Bruges både ved afvisning ved retrieval, og når sprogmodellen skriver NO_ANSWER.
NO_MATCH_REPLY = (
    "I could not find an answer to that in my sources. The official guide for international citizens, "
    "lifeindenmark.dk, may help, or you can ask International Citizen Service or Borgerservice in your municipality."
)


def build_user_prompt(question: str, sources: list[tuple[int, str, str]]) -> str:
    """Byg brugerbeskeden: de nummererede kilder først og spørgsmålet til sidst.

    sources er (nummer, overskrift, tekst) for hver kilde. Hver kilde bliver til en blok som denne:

        [1] Rules and rights - when working in Denmark (Page 4)
        Teksten fra siden ...

    Nummeret er det, sprogmodellen skal henvise til i sit svar.
    """
    blocks ="\n\n".join(f"[{number}] {heading}\n{text}" for number, heading, text in sources)
    return f"Sources:\n\n{blocks}\n\nQuestion: {question}"
