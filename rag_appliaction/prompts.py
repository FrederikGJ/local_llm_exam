"""Prompts and fixed replies. The 4T's (Traits, Task, Tone, Target) are marked in SYSTEM_PROMPT."""

# The model writes this instead of an answer when the sources do not cover the question.
NO_ANSWER = "NO_ANSWER"

SYSTEM_PROMPT = (
    # Traits: who the model is.
    "You are a friendly and careful guide for people who have just moved to Denmark. "
    "You know the Danish public systems, such as residence permits, the CPR number, MitID, tax, "
    "healthcare, housing and work. "
    # Task: what it must do, and what it must not do.
    "Answer the question using only the numbered sources you are given. "
    "After each fact, cite its source number in square brackets, for example [1]. "
    f"If the sources do not contain the answer, reply only with {NO_ANSWER}. "
    "Never guess, and never add facts that are not in the sources. "
    # Tone: how it writes.
    "Write in plain, friendly language with short sentences. "
    "Explain a Danish term the first time you use it. "
    # Target: who reads the answer.
    "The reader is a newcomer who does not know the Danish system and may not speak Danish. "
    "Answer in the same language as the question, in at most 150 words. Use a short numbered list for steps."
)

OUT_OF_SCOPE_REPLY = (
    "I can only help with questions about moving to and living in Denmark, for example residence "
    "permits, the CPR number, MitID, tax, healthcare, housing and work. Please ask about one of those topics."
)

NO_MATCH_REPLY = (
    "I could not find an answer to that in my sources. The official guide for international citizens, "
    "lifeindenmark.dk, may help, or you can ask International Citizen Service or Borgerservice in your municipality."
)


def build_user_prompt(question: str, sources: list[tuple[int, str, str]]) -> str:
    """sources: (number, heading, text) for each numbered source."""
    blocks = "\n\n".join(f"[{number}] {heading}\n{text}" for number, heading, text in sources)
    return f"Sources:\n\n{blocks}\n\nQuestion: {question}"
