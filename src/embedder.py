"""
embedder.py — Embedder: text -> normalised vectors with one sentence-transformers model.

Each model is loaded from disk once per process and shared (class-level cache),
because loading takes seconds while encoding one query takes milliseconds.
"""
import numpy as np

import config


class Embedder:
    _models = {}                      # model name -> loaded model, shared by all instances

    def __init__(self, model_key=config.DEFAULT_MODEL):
        if model_key not in config.EMBED_MODELS:
            raise ValueError(f"Unknown model '{model_key}'. Choose from {list(config.EMBED_MODELS)}")
        self.model_key = model_key
        self.model_name, self.query_prefix = config.EMBED_MODELS[model_key]
        self.calls = 0                # number of texts embedded (used by tests to prove no re-embedding)

    @property
    def model(self):
        if self.model_name not in Embedder._models:
            Embedder._models[self.model_name] = self._load_model(self.model_name)
        return Embedder._models[self.model_name]

    @staticmethod
    def _load_model(name):
        from sentence_transformers import SentenceTransformer   # slow import: only when needed
        return SentenceTransformer(name)

    def embed_documents(self, texts):
        """Chunks -> (n, dim) float32. normalize_embeddings=True makes inner product = cosine."""
        self.calls += len(texts)
        vecs = self.model.encode(list(texts), batch_size=config.EMBED_BATCH_SIZE,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 32)
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, query):
        """One question -> (1, dim). bge gets its search instruction in front; MiniLM gets nothing."""
        self.calls += 1
        vec = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")
