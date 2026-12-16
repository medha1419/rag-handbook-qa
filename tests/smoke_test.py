"""
smoke_test.py — Checks the whole pipeline end to end WITHOUT downloading models or
calling Groq: a simple word-hashing embedder stands in for the real model and a
fake LLM stands in for Groq. This tests the plumbing (loading, chunking, FAISS,
retrieval, timers, prompt, sources), not answer quality.

Run:  python tests/smoke_test.py
"""
import re
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import ingest  # noqa: E402
import rag     # noqa: E402


class HashingEmbedder:
    """Bag-of-words vector: each word adds 1 to one of 384 slots. Crude but deterministic."""
    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), 384), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) > 2:
                    out[i, zlib.crc32(w.encode()) % 384] += 1
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out


def main():
    tmp = Path(tempfile.mkdtemp())
    ingest.INDEX_DIR = rag.INDEX_DIR = tmp
    ingest.load_model = lambda name: HashingEmbedder()
    rag.load_embedder = lambda name: HashingEmbedder()
    rag.call_llm = lambda messages: f"FAKE ANSWER ({len(messages[1]['content'].split())} prompt words)"

    chunks, sections, headings = ingest.build_chunks()
    ingest.print_stats(chunks, sections, headings)
    assert len(headings) == 32, headings
    assert max(c["n_words"] for c in chunks) <= ingest.MAX_WORDS
    assert all(c["text"].startswith("[") for c in chunks), "every chunk must start with its section title"
    assert not any("I n t e r n a l" in c["text"] for c in chunks), "page header leaked into chunks"

    (tmp / "chunks.json").write_text(__import__("json").dumps(chunks))
    for key in ingest.EMBED_MODELS:
        ingest.save(ingest.build_index(ingest.embed_chunks(chunks, HashingEmbedder())), key)

    cases = {
        "How much is the night shift allowance?": "SHIFT POLICY",
        "How many weeks in advance must international travel be requested?": "EMPLOYEE TRAVEL AND EXPENSE POLICY",
    }
    for q, expected in cases.items():
        r = rag.generate(q, "minilm")
        got = [c["section"] for c in r["retrieved"]]
        print(f"\nQ: {q}\n   top-{len(got)}: {got}\n   sources: {r['sources']}\n"
              f"   retrieval {r['retrieval_ms']} ms | answer: {r['answer']}")
        assert expected in got, f"expected {expected} in top-k"
        assert r["retrieval_ms"] >= 0 and r["generation_ms"] >= 0 and len(r["contexts"]) == rag.TOP_K

    shutil.rmtree(tmp)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
