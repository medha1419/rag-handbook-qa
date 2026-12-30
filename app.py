"""
app.py — Demo UI for the Employee Handbook Q&A system.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import config                      # noqa: E402
from rag import RAGPipeline        # noqa: E402
from vector_store import VectorStore  # noqa: E402

st.set_page_config(page_title="Employee Handbook Q&A", page_icon="📘", layout="wide")

MODEL_LABELS = {"minilm": "all-MiniLM-L6-v2", "bge": "bge-small-en-v1.5"}
EXAMPLES = [
    "How much is the night shift allowance?",
    "How early do I need to submit an international travel request?",
    "What class can a Senior Manager fly on international trips?",
    "Who is the presiding officer of the POSH committee?",
    "What is the company's stock price?",          # not in the handbook: should refuse
]


@st.cache_resource
def get_pipeline(model_key):
    """One pipeline per model, created once and reused (index loaded from disk, model loaded once)."""
    return RAGPipeline(model_key)


available = [k for k in config.EMBED_MODELS if VectorStore(k).exists()]
if not available:
    st.error("No index found. Run `python src/ingest.py` first.")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    model_key = st.radio("Embedding model", available, format_func=lambda k: MODEL_LABELS.get(k, k))
    k = st.slider("Chunks to retrieve (top-k)", 1, 8, config.TOP_K)
    compare = st.checkbox("Compare retrieval of both models", value=len(available) == 2,
                          disabled=len(available) < 2)
    if st.button("Reload index from disk", help="Use after adding/deleting chunks with ingest.py"):
        st.cache_resource.clear()
    st.divider()
    pipe = get_pipeline(model_key)
    n_sections = len({c["section"] for c in pipe.store.chunks.values()})
    st.caption(f"Index: {len(pipe.store)} chunks from {n_sections} sections · FAISS IndexIDMap2(IndexFlatIP) "
               f"· LLM: {config.GROQ_MODEL} via Groq")

# ---------- Main ----------
st.title("📘 Employee Handbook Q&A")
st.caption("Answers come only from the Employee Handbook v2025-26, with the section and page they came from.")

if "query" not in st.session_state:
    st.session_state.query = ""

for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    if col.button(ex, use_container_width=True):
        st.session_state.query = ex

query = st.text_input("Ask a question about the handbook", key="query")

if query:
    with st.spinner("Searching the handbook and writing the answer..."):
        try:
            r = pipe.generate(query, k)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

    st.subheader("Answer")
    (st.warning if r["answer"].strip() == config.NOT_FOUND else st.success)(r["answer"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Retrieval time", f"{r['retrieval_ms']:.0f} ms")
    m2.metric("Generation time", f"{r['generation_ms']:.0f} ms")
    m3.metric("Top match score", f"{r['retrieved'][0]['score']:.3f}" if r["retrieved"] else "-")

    st.markdown("**Retrieved from:** " + " · ".join(r["sources"]))

    with st.expander(f"Retrieved chunks ({len(r['retrieved'])}) — what the LLM was given", expanded=False):
        for rank, c in enumerate(r["retrieved"], 1):
            tag = " · added by hand" if c.get("source") == "manual" else ""
            st.markdown(f"**#{rank} · score {c['score']:.3f} · {c['section']} · p.{c['page_start']}{tag}**")
            st.progress(max(0.0, min(1.0, c["score"])))
            st.text(c["text"])

    if compare:
        st.subheader("Retrieval comparison")
        st.caption("Same question, different embedding model. Retrieval only (no extra LLM call). "
                   "Scores are not comparable across models: compare the rankings.")
        for col, mk in zip(st.columns(2), available):
            with col:
                st.markdown(f"**{MODEL_LABELS.get(mk, mk)}**")
                for c in get_pipeline(mk).retrieve(query, k):
                    st.write(f"`{c['score']:.3f}`  {c['section']} · p.{c['page_start']}")
