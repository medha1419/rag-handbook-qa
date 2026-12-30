"""
rag.py — RAGPipeline: question -> top-k chunks -> grounded answer.

R  retrieve()      embed ONLY the question, search the saved FAISS index (nothing is re-embedded)
A  build_prompt()  rules + the retrieved chunks + the question
G  generate()      Groq LLM writes the answer; both steps are timed separately

Follows artifacts/architecture.md, "Sequence diagram".

Usage:
    python src/rag.py "How much is the night shift allowance?"
    python src/rag.py "How early must I book international travel?" --model bge
"""
import argparse
import os
import time

import config
from embedder import Embedder
from vector_store import VectorStore


class RAGPipeline:
    def __init__(self, model_key=config.DEFAULT_MODEL, top_k=config.TOP_K, index_dir=config.INDEX_DIR):
        self.model_key = model_key
        self.top_k = top_k
        self.store = VectorStore(model_key, index_dir).load()      # embeddings come from disk
        if not len(self.store):
            raise FileNotFoundError(f"No index for '{model_key}'. Run: python src/ingest.py --model {model_key}")
        self.embedder = Embedder(model_key)
        self._client = None

    # ---------- R: retrieve ----------
    def retrieve(self, query, k=None):
        """The k most similar chunks, best first, each with its cosine similarity 'score'."""
        return self.store.search(self.embedder.embed_query(query), k or self.top_k)

    # ---------- A: augment ----------
    @staticmethod
    def build_prompt(query, chunks):
        excerpts = "\n\n".join(f"Excerpt {n}:\n{c['text']}" for n, c in enumerate(chunks, 1))
        return [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": f"Handbook excerpts:\n\n{excerpts}\n\nQuestion: {query}"},
        ]

    # ---------- G: generate ----------
    def _llm(self):
        if self._client is None:
            self._load_env()
            from groq import Groq
            self._client = Groq()                 # reads GROQ_API_KEY from the environment
        return self._client

    @staticmethod
    def _load_env():
        """Read GROQ_API_KEY (and optional GROQ_MODEL) from .env in the project root."""
        if config.ENV_PATH.exists():
            for line in config.ENV_PATH.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    def call_llm(self, messages):
        model = os.getenv("GROQ_MODEL", config.GROQ_MODEL)
        extra = {"reasoning_effort": config.LLM_REASONING_EFFORT} if model.startswith("openai/gpt-oss") else {}
        resp = self._llm().chat.completions.create(
            model=model, messages=messages, temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS, extra_body=extra,
        )
        return resp.choices[0].message.content.strip()

    def warm_up(self):
        """Load the embedding model before timing (loading takes seconds, searching milliseconds)."""
        self.embedder.model

    def generate(self, query, k=None):
        """Full pipeline for one question. Returns answer, sources, contexts, retrieved chunks, timings."""
        self.warm_up()

        t0 = time.perf_counter()
        chunks = self.retrieve(query, k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        answer = self.call_llm(self.build_prompt(query, chunks))
        generation_ms = (time.perf_counter() - t1) * 1000

        sources = []
        for c in chunks:
            pages = f"p.{c['page_start']}" + (f"-{c['page_end']}" if c["page_end"] != c["page_start"] else "")
            if f"{c['section']}, {pages}" not in sources:
                sources.append(f"{c['section']}, {pages}")

        return {
            "query": query, "model": self.model_key, "answer": answer, "sources": sources,
            "contexts": [c["text"] for c in chunks],       # kept for Ragas evaluation (Phase 2)
            "retrieved": chunks,
            "retrieval_ms": round(retrieval_ms, 1), "generation_ms": round(generation_ms, 1),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.EMBED_MODELS))
    ap.add_argument("-k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    r = RAGPipeline(args.model, args.k).generate(args.query)
    print(f"\nQ: {r['query']}\n\nA: {r['answer']}\n")
    print("Retrieved chunks:")
    for c in r["retrieved"]:
        print(f"  {c['score']:.3f}  [{c['section']}] p.{c['page_start']}  (id {c['id']})")
    print(f"\nRetrieval: {r['retrieval_ms']} ms | Generation: {r['generation_ms']} ms")
