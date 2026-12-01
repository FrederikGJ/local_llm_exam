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

with st.sidebar:
    api_url = st.text_input("Backend URL", os.environ.get("RAG_API_URL", "http://localhost:8000")).rstrip("/")
    use_rag = st.toggle("Use RAG", value=True, help="Off: the same model answers from its own knowledge, without sources.")
    show_details = st.toggle("Show retrieval scores and passages", value=True)
    try:
        health = requests.get(f"{api_url}/api/health", timeout=10).json()
        if health["ok"]:
            index = health["index"]
            st.success(f"Backend ready · {health['llm_model']} · {index['chunks']} chunks from {index['documents']} documents")
        else:
            st.error("Backend not ready:\n\n" + "\n\n".join(health["problems"]))
    except (requests.RequestException, ValueError, KeyError) as error:
        st.error(f"Cannot reach the backend at {api_url}: {error}")
    st.caption("Examples")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example
    if st.button("Clear chat"):
        st.session_state.history = []


def show_response(response: dict) -> None:
    retrieval = response["retrieval"]
    if retrieval is None:
        label, color = "Without RAG: the model's own knowledge", "blue"
    else:
        label, color = STATUS_LABEL.get(response["status"], (response["status"], "gray"))
    st.badge(label, color=color)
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
            show_response(turn["response"])

question = st.chat_input("Ask about moving to or living in Denmark") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the sources and asking the local LLM..."):
        turn = {"question": question}
        try:
            reply = requests.post(f"{api_url}/api/answer", json={"question": question, "use_rag": use_rag}, timeout=300)
            if reply.ok:
                turn["response"] = reply.json()
                show_response(turn["response"])
            else:
                turn["error"] = f"HTTP {reply.status_code}: {reply.json().get('detail', reply.text)}"
                st.error(turn["error"])
        except (requests.RequestException, ValueError) as error:
            turn["error"] = f"Request failed: {error}"
            st.error(turn["error"])
    st.session_state.history.append(turn)
