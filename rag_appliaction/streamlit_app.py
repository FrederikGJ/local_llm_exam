"""Streamlit frontend for the RAG backend. Talks to it over HTTP only, through /api/answer and /api/health.

From the project root, with the venv activated:
    uvicorn rag_appliaction.api:app --port 8000      # terminal 1
    streamlit run rag_appliaction/streamlit_app.py   # terminal 2, opens http://localhost:8501
"""

import os

import requests
import streamlit as st

STATUS_LABEL = {
    "answered": ("Answered from the sources", "green"),
    "no_match": ("No match in the sources", "orange"),
    "out_of_scope": ("Out of scope", "red"),
}
WHERE = {"local": "local", "mistral": "cloud"}
# Four questions that four different guides answer, then one the guides do not cover (no match)
# and one that is not about Denmark (out of scope). Both of the last two are stopped at retrieval.
EXAMPLES = [
    "How do I register for a CPR number when I move to Denmark?",
    "Is there a minimum wage in Denmark?",
    "How long can I get sickness benefit?",
    "Where should I throw away old batteries?",
    "How do I get a fishing licence in Denmark?",
    "How do I reverse a linked list in Python?",
]

st.set_page_config(page_title="New in Denmark", page_icon="🇩🇰")
st.session_state.setdefault("history", [])
# The two model toggles always stand opposite each other. The local LLM is on at start.
st.session_state.setdefault("use_local", True)
st.session_state.setdefault("use_mistral", False)


def local_changed() -> None:
    """Local LLM was switched on or off: Mistral always stands opposite."""
    st.session_state.use_mistral = not st.session_state.use_local


def mistral_changed() -> None:
    """Mistral was switched on or off: Local LLM always stands opposite."""
    st.session_state.use_local = not st.session_state.use_mistral


def fetch_health(api_url: str) -> tuple[dict | None, str | None]:
    """The body of /api/health (also when the backend is not ready), or None and why it could not be read."""
    try:
        return requests.get(f"{api_url}/api/health", timeout=10).json(), None
    except (requests.RequestException, ValueError) as error:
        return None, f"Cannot reach the backend at {api_url}: {error}"


def model_caption(response: dict, llm: str) -> str:
    model = response.get("llm_model")
    if model is None:
        return "No LLM was called: stopped at retrieval"
    if response["status"] == "answered":
        return f"Answered by {model} ({WHERE[llm]})"
    return f"{model} ({WHERE[llm]}) gave no answer"


with st.sidebar:
    api_url = st.text_input("Backend URL", os.environ.get("RAG_API_URL", "http://localhost:8000")).rstrip("/")
    # Health is read before the toggles are drawn, so we know whether Mistral is set up on the backend.
    health, health_error = fetch_health(api_url)
    local_model = (health or {}).get("llm_model") or "rag-llm"
    mistral_model = (health or {}).get("mistral_model")
    if mistral_model is None:
        # No key on the backend, or the backend is down: lock on the local model.
        # Must happen before the toggles are drawn in this run.
        st.session_state.use_local, st.session_state.use_mistral = True, False

    st.caption("Language model: exactly one is on")
    st.toggle(
        f"Local LLM · {local_model}",
        key="use_local",
        on_change=local_changed,
        disabled=mistral_model is None,
        help="The model in Ollama on this machine. The default, and what the exam app is built on.",
    )
    st.toggle(
        f"Mistral (cloud) · {mistral_model or 'not configured'}",
        key="use_mistral",
        on_change=mistral_changed,
        disabled=mistral_model is None,
        help="Mistral's API writes the answer instead, for comparison. Retrieval, sources and prompt are the same. "
        "The question and the sources are sent to Mistral. Greyed out when the backend has no MISTRAL_API_KEY.",
    )
    # use_mistral is the one source of truth for the choice.
    llm_choice = "mistral" if st.session_state.use_mistral else "local"
    active_model = mistral_model if llm_choice == "mistral" else local_model

    use_rag = st.toggle("Use RAG", value=True, help="Off: the same model answers from its own knowledge, without sources.")
    show_details = st.toggle("Show retrieval scores and passages", value=True)
    try:
        if health_error:
            st.error(health_error)
        elif health["ok"]:
            index = health["index"]
            st.success(
                f"Backend ready · answering with {active_model} ({WHERE[llm_choice]}) · "
                f"{index['chunks']} chunks from {index['documents']} documents"
            )
        else:
            st.error("Backend not ready:\n\n" + "\n\n".join(health["problems"]))
    except (KeyError, TypeError) as error:
        st.error(f"Unexpected health response from {api_url}: {error}")
    st.caption("Examples")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example
    if st.button("Clear chat"):
        st.session_state.history = []


def show_response(response: dict, llm: str) -> None:
    retrieval = response["retrieval"]
    if retrieval is None:
        label, color = "Without RAG: the model's own knowledge", "blue"
    else:
        label, color = STATUS_LABEL.get(response["status"], (response["status"], "gray"))
    st.badge(label, color=color)
    st.caption(model_caption(response, llm))
    st.markdown(response["answer"])
    if show_details and retrieval is not None:
        margin = retrieval["top_score"] - retrieval["median_score"]
        st.caption(f"Top score {retrieval['top_score']:.3f} · median {retrieval['median_score']:.3f} · margin {margin:.3f}")
    for source in response["sources"]:
        heading = f"[{source['id']}] {source['title']} · {source['location']}"
        if show_details:
            heading += f" · {source['score']:.3f}"
        with st.expander(heading):
            st.markdown(f"[Open source]({source['url']})" if source["url"] else "_No link for this source._")
            if show_details:
                st.text(source["text"])


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if "error" in turn:
            st.error(turn["error"])
        else:
            show_response(turn["response"], turn.get("llm", "local"))

question = st.chat_input("Ask about moving to or living in Denmark") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    asking = "asking Mistral" if llm_choice == "mistral" else "asking the local LLM"
    spinner = f"Searching the sources and {asking}..." if use_rag else f"{asking.capitalize()}..."
    with st.chat_message("assistant"), st.spinner(spinner):
        turn = {"question": question, "llm": llm_choice}
        try:
            reply = requests.post(
                f"{api_url}/api/answer",
                json={"question": question, "use_rag": use_rag, "llm": llm_choice},
                timeout=300,
            )
            if reply.ok:
                turn["response"] = reply.json()
                show_response(turn["response"], llm_choice)
            else:
                turn["error"] = f"HTTP {reply.status_code}: {reply.json().get('detail', reply.text)}"
                st.error(turn["error"])
        except (requests.RequestException, ValueError) as error:
            turn["error"] = f"Request failed: {error}"
            st.error(turn["error"])
    st.session_state.history.append(turn)
