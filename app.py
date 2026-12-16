"""
app.py — Demo UI for the Employee Handbook Q&A system.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import rag  # noqa: E402

st.set_page_config(page_title="Employee Handbook Q&A", page_icon="📘", layout="wide")

MODELS = {"minilm": "all-MiniLM-L6-v2", "bge": "bge-small-en-v1.5"}
available = [k for k in MODELS if (rag.INDEX_DIR / k / "index.faiss").exists()]
if not available:
    st.error("No index found. Run `python src/ingest.py` first.")
    st.stop()

EXAMPLES = [
    "How much is the night shift allowance?",
    "How early do I need to submit an international travel request?",
    "What class can a Senior Manager fly on international trips?",
    "Who is the presiding officer of the POSH committee?",
    "What is the company's stock price?",          # not in the handbook: should refuse
]

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    model_key = st.radio("Embedding model", available, format_func=lambda k: MODELS[k])
    k = st.slider("Chunks to retrieve (top-k)", 1, 8, rag.TOP_K)
    compare = st.checkbox("Compare retrieval of both models", value=len(available) == 2,
                          disabled=len(available) < 2)
    st.divider()
    n_chunks = len(rag.load_chunks())
    st.caption(f"Index: {n_chunks} chunks from 29 handbook sections · FAISS IndexFlatIP · "
               f"LLM: {rag.GROQ_MODEL} via Groq")

# ---------- Main ----------
st.title("📘 Employee Handbook Q&A")
st.caption("Answers come only from the Employee Handbook v2025-26, with the section and page they came from.")

if "query" not in st.session_state:
    st.session_state.query = ""

cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, use_container_width=True):
        st.session_state.query = ex

query = st.text_input("Ask a question about the handbook", key="query")

if query:
    with st.spinner("Searching the handbook and writing the answer..."):
        try:
            r = rag.generate(query, model_key, k)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

    st.subheader("Answer")
    if r["answer"].strip() == rag.NOT_FOUND:
        st.warning(r["answer"])
    else:
        st.success(r["answer"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Retrieval time", f"{r['retrieval_ms']:.0f} ms")
    m2.metric("Generation time", f"{r['generation_ms']:.0f} ms")
    m3.metric("Top match score", f"{r['retrieved'][0]['score']:.3f}" if r["retrieved"] else "-")

    st.markdown("**Sources:** " + " · ".join(r["sources"]))

    with st.expander(f"Retrieved chunks ({len(r['retrieved'])}) — what the LLM was given", expanded=False):
        for rank, c in enumerate(r["retrieved"], 1):
            st.markdown(f"**#{rank} · score {c['score']:.3f} · {c['section']} · p.{c['page_start']}**")
            st.progress(max(0.0, min(1.0, c["score"])))
            st.text(c["text"])

    if compare:
        st.subheader("Retrieval comparison")
        st.caption("Same question, same chunks, different embedding model. Retrieval only (no extra LLM call).")
        left, right = st.columns(2)
        for col, mk in zip((left, right), available):
            with col:
                st.markdown(f"**{MODELS[mk]}**")
                for c in rag.retrieve(query, mk, k):
                    st.write(f"`{c['score']:.3f}`  {c['section']} · p.{c['page_start']}")
