"""
smoke_test.py — End-to-end checks WITHOUT downloading models or calling Groq.

A word-hashing embedder stands in for the real model and a fake LLM stands in for Groq,
so this tests the plumbing (loading, chunking, persistence, add/delete, retrieval,
prompt, timers), not answer quality. Uses a temporary index folder, so your real
index/ is never touched.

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
import config                                   # noqa: E402
from embedder import Embedder                   # noqa: E402
from ingest import IngestionPipeline            # noqa: E402
from rag import RAGPipeline                     # noqa: E402
from vector_store import VectorStore            # noqa: E402


class HashingModel:
    """Bag-of-words vector: each word adds 1 to one of 384 slots. Crude but deterministic."""
    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), 384), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) > 2:
                    out[i, zlib.crc32(w.encode()) % 384] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def check(condition, message):
    print(("  PASS  " if condition else "  FAIL  ") + message)
    assert condition, message


def main():
    tmp = Path(tempfile.mkdtemp())
    Embedder._load_model = staticmethod(lambda name: HashingModel())
    RAGPipeline.call_llm = lambda self, messages: f"FAKE ANSWER ({len(messages[1]['content'].split())} prompt words)"
    ingest = IngestionPipeline(index_dir=tmp)

    print("1. Loading and chunking")
    chunks = ingest.build_chunks()
    check(len(chunks) > 100, f"{len(chunks)} chunks built")
    check(max(c["n_words"] for c in chunks) <= config.MAX_WORDS, f"no chunk over {config.MAX_WORDS} words")
    check(all(c["text"].startswith("[") for c in chunks), "every chunk starts with its section title")
    check(not any("I n t e r n a l" in c["text"] for c in chunks), "page header removed")
    check(len({c["id"] for c in chunks}) == len(chunks), "every chunk has a unique id")

    print("2. Embeddings are created once and stored")
    r1 = ingest.sync("minilm", chunks)
    check(r1["embedded"] == len(chunks), f"first sync embedded all {len(chunks)} chunks")
    check((tmp / "minilm" / "index.faiss").exists(), "index.faiss written to disk")
    r2 = ingest.sync("minilm", chunks)
    check(r2["embedded"] == 0 and r2["added"] == 0, "second sync embedded 0 chunks (nothing on the fly)")

    print("3. Persistence: a fresh process sees the same index")
    rag = RAGPipeline("minilm", index_dir=tmp)
    check(len(rag.store) == len(chunks), f"reloaded {len(rag.store)} vectors from disk")
    calls_before = rag.embedder.calls
    r = rag.generate("How much is the night shift allowance?")
    check("SHIFT POLICY" in [c["section"] for c in r["retrieved"]], "night-shift question retrieves SHIFT POLICY")
    check(rag.embedder.calls - calls_before == 1, "answering a question embeds only the question (1 text)")
    check(len(r["contexts"]) == config.TOP_K and r["retrieval_ms"] >= 0, "generate() returns contexts and timings")

    print("4. Adding a chunk")
    new_text = "Every employee gets a free mango smoothie in the cafeteria on Fridays."
    new_id = ingest.add_text(new_text, "CAFETERIA POLICY", page=0, model_keys=["minilm"])
    top = RAGPipeline("minilm", index_dir=tmp).retrieve("free mango smoothie Fridays cafeteria", 1)[0]
    check(top["id"] == new_id, "new chunk is retrieved right after adding")
    check(len(VectorStore("minilm", tmp).load()) == len(chunks) + 1, "index has one more vector on disk")
    r3 = ingest.sync("minilm", chunks)
    check(r3["deleted"] == 0 and new_id in VectorStore("minilm", tmp).load().ids(),
          "re-running sync keeps the hand-added chunk")

    print("5. Deleting a chunk")
    removed = ingest.delete_ids([new_id], model_keys=["minilm"])
    check(removed == {"minilm": 1}, "delete removed 1 vector")
    fresh = RAGPipeline("minilm", index_dir=tmp)
    check(new_id not in fresh.store.ids(), "deleted chunk is gone after reloading from disk")
    check(fresh.retrieve("free mango smoothie Fridays cafeteria", 1)[0]["id"] != new_id,
          "deleted chunk is no longer retrieved")
    check(len(fresh.store) == len(chunks), "index back to the original size")

    print("6. Handbook changes: only the changed chunks are embedded")
    r4 = ingest.sync("minilm", chunks[:-1])                      # pretend the last chunk was removed
    check(r4["deleted"] == 1 and r4["embedded"] == 0, "a removed chunk is deleted, nothing re-embedded")
    r5 = ingest.sync("minilm", chunks)                           # and put back
    check(r5["added"] == 1 and r5["embedded"] == 1, "a new chunk is the only one embedded")

    shutil.rmtree(tmp)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
