"""
vector_store.py — VectorStore: a persistent FAISS index + chunk metadata for ONE embedding model.

On disk (index/<model_key>/):
  index.faiss   the vectors, each stored under its chunk's stable ID
  chunks.json   {id: chunk} — text, section, pages, source
  meta.json     which model built it, vector size, count

Why IndexIDMap2(IndexFlatIP):
  - IndexFlatIP   exact search: compares the query with every vector; with normalised
                  vectors the inner product is the cosine similarity.
  - IndexIDMap2   wraps it so each vector is stored under OUR id (the chunk's hash) instead
                  of its position. That makes add_with_ids() / remove_ids() possible, so
                  single chunks can be added or deleted without rebuilding the index.
Every add/delete is written to disk straight away (atomic write: temp file, then rename),
so the index survives restarts and a crash can't leave a half-written file.
"""
import json
import os

import faiss
import numpy as np

import config


class VectorStore:
    def __init__(self, model_key, index_dir=config.INDEX_DIR):
        self.model_key = model_key
        self.folder = index_dir / model_key
        self.index = None             # faiss.IndexIDMap2, created on the first add
        self.chunks = {}              # int id -> chunk dict

    # ---------- persistence ----------
    @property
    def _paths(self):
        return self.folder / "index.faiss", self.folder / "chunks.json", self.folder / "meta.json"

    def exists(self):
        return self._paths[0].exists()

    def load(self):
        """Load from disk if saved before; otherwise start empty. Returns self."""
        index_path, chunks_path, _ = self._paths
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
            self.chunks = {int(k): v for k, v in json.loads(chunks_path.read_text()).items()}
            if self.index.ntotal != len(self.chunks):
                raise RuntimeError(f"{self.folder}: index has {self.index.ntotal} vectors but "
                                   f"chunks.json has {len(self.chunks)} chunks. Rebuild with: "
                                   f"python src/ingest.py --rebuild")
        return self

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        index_path, chunks_path, meta_path = self._paths
        name, _ = config.EMBED_MODELS[self.model_key]
        meta = {"model_key": self.model_key, "model_name": name,
                "dim": self.index.d if self.index is not None else None, "n_vectors": len(self)}
        tmp = self.folder / "index.faiss.tmp"
        faiss.write_index(self.index, str(tmp))
        os.replace(tmp, index_path)                        # atomic: old file until new is complete
        for path, data in ((chunks_path, {str(k): v for k, v in self.chunks.items()}), (meta_path, meta)):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
            os.replace(tmp, path)

    # ---------- changes ----------
    def add(self, chunks, vectors):
        """Add chunks with their vectors (row i of vectors belongs to chunks[i]). Saves to disk."""
        if not chunks:
            return 0
        vectors = np.asarray(vectors, dtype="float32")
        if self.index is None:
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
        new = [(c, v) for c, v in zip(chunks, vectors) if c["id"] not in self.chunks]
        if new:
            ids = np.array([c["id"] for c, _ in new], dtype="int64")
            self.index.add_with_ids(np.stack([v for _, v in new]), ids)
            for c, _ in new:
                self.chunks[c["id"]] = c
            self.save()
        return len(new)

    def delete(self, ids):
        """Remove chunks by id. Saves to disk. Returns how many were removed."""
        ids = [int(i) for i in ids if int(i) in self.chunks]
        if not ids:
            return 0
        self.index.remove_ids(np.array(ids, dtype="int64"))
        for i in ids:
            del self.chunks[i]
        self.save()
        return len(ids)

    # ---------- search ----------
    def search(self, query_vector, k=config.TOP_K):
        """Returns the k closest chunks, best first, each with its cosine similarity 'score'."""
        if not len(self):
            return []
        scores, ids = self.index.search(np.asarray(query_vector, dtype="float32"), min(k, len(self)))
        return [{**self.chunks[int(i)], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i != -1]

    def ids(self):
        return set(self.chunks)

    def __len__(self):
        return 0 if self.index is None else self.index.ntotal
