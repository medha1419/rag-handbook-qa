"""
rag.py — Online query: question -> top-k chunks -> grounded answer.

Follows artifacts/architecture.md, "Sequence diagram":
  retrieval timer:   embed query -> FAISS search -> look up chunk text in chunks.json
  generation timer:  prompt (rule + chunks + question) -> Groq LLM -> answer

Usage:
    python src/rag.py "How much is the night shift allowance?"
    python src/rag.py "How early must I book international travel?" --model bge
"""
import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "index"

# ---------- Settings ----------
TOP_K = 4
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")   # see console.groq.com/docs/models
NOT_FOUND = "I couldn't find this in the employee handbook."

SYSTEM_PROMPT = f"""You are an HR assistant that answers employee questions about the company's Employee Handbook.

Rules:
1. Use ONLY the handbook excerpts provided. Do not use outside knowledge.
2. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND}"
3. Be short and specific: give the exact numbers, limits and conditions from the text.
   Treat common abbreviations as the same thing (e.g. "Sr." = "Senior", "VP" = "Vice President").
4. When you do answer, end with the source in brackets, e.g. [SHIFT POLICY, p.17]."""


def _load_env():
    """Read GROQ_API_KEY from a .env file in the project root, if there is one."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ---------- Load (cached: loaded once, reused for every question) ----------
@lru_cache(maxsize=None)
def load_chunks():
    return json.loads((INDEX_DIR / "chunks.json").read_text())


@lru_cache(maxsize=None)
def load_index(model_key):
    import faiss
    folder = INDEX_DIR / model_key
    if not (folder / "index.faiss").exists():
        raise FileNotFoundError(f"No index for '{model_key}'. Run: python src/ingest.py --model {model_key}")
    meta = json.loads((folder / "meta.json").read_text())
    return faiss.read_index(str(folder / "index.faiss")), meta


@lru_cache(maxsize=None)
def load_embedder(model_name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


# ---------- Retrieve ----------
def retrieve(query, model_key="minilm", k=TOP_K):
    """Returns the k most similar chunks, each with its cosine similarity score."""
    index, meta = load_index(model_key)
    model = load_embedder(meta["model_name"])
    # The query must be embedded with the SAME model that built the index.
    qvec = model.encode([meta["query_prefix"] + query], normalize_embeddings=True)
    scores, ids = index.search(np.asarray(qvec, dtype="float32"), k)
    chunks = load_chunks()
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]


# ---------- Generate ----------
def build_prompt(query, chunks):
    excerpts = "\n\n".join(f"Excerpt {n}:\n{c['text']}" for n, c in enumerate(chunks, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Handbook excerpts:\n\n{excerpts}\n\nQuestion: {query}"},
    ]


def call_llm(messages):
    _load_env()
    from groq import Groq
    client = Groq()   # reads GROQ_API_KEY from the environment
    # gpt-oss models "think" before answering; low effort keeps this lookup task fast.
    extra = {"reasoning_effort": "low"} if GROQ_MODEL.startswith("openai/gpt-oss") else {}
    resp = client.chat.completions.create(
        model=GROQ_MODEL, messages=messages, temperature=0, max_tokens=1024, extra_body=extra,
    )
    return resp.choices[0].message.content.strip()


def generate(query, model_key="minilm", k=TOP_K):
    """
    The full pipeline for one question. Returns:
      answer, sources, contexts (chunk texts, for Ragas later),
      retrieved (chunks with scores), retrieval_ms, generation_ms
    """
    # Load the index and the embedding model BEFORE starting the timer. Loading happens
    # once per run (seconds); the timer should measure only the search itself (milliseconds).
    _, meta = load_index(model_key)
    load_embedder(meta["model_name"])
    load_chunks()

    t0 = time.perf_counter()
    chunks = retrieve(query, model_key, k)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    answer = call_llm(build_prompt(query, chunks))
    generation_ms = (time.perf_counter() - t1) * 1000

    sources = []
    for c in chunks:
        pages = f"p.{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
        if (c["section"], pages) not in sources:
            sources.append((c["section"], pages))

    return {
        "query": query,
        "model": model_key,
        "answer": answer,
        "sources": [f"{s}, {p}" for s, p in sources],
        "contexts": [c["text"] for c in chunks],
        "retrieved": chunks,
        "retrieval_ms": round(retrieval_ms, 1),
        "generation_ms": round(generation_ms, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default="minilm", choices=["minilm", "bge"])
    ap.add_argument("-k", type=int, default=TOP_K)
    args = ap.parse_args()

    r = generate(args.query, args.model, args.k)
    print(f"\nQ: {r['query']}\n\nA: {r['answer']}\n")
    print("Retrieved chunks:")
    for c in r["retrieved"]:
        print(f"  {c['score']:.3f}  [{c['section']}] p.{c['page_start']}")
    print(f"\nRetrieval: {r['retrieval_ms']} ms | Generation: {r['generation_ms']} ms")
