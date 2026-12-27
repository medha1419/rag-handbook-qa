"""
ingest.py — Stage 2 of ingestion: clean pages -> chunks -> vectors -> FAISS.

Follows artifacts/architecture.md, "Chunking activity diagram":
  1. Split the cleaned text on the handbook's own table-of-contents headings.
  2. Section <= MAX_WORDS        -> one chunk.
     Section longer              -> split at numbered clauses (1., 4.1, a.) and pack
                                    consecutive clauses into chunks <= MAX_WORDS.
     A single clause too long    -> split it between lines (never mid-line, so a
                                    table row or sentence is never cut in half).
     Neighbouring chunks share up to OVERLAP_WORDS words of whole lines.
  3. Prefix every chunk with "[SECTION TITLE] p.N" so chunks with generic
     sub-headings ("Scope", "Deviation") still say which policy they belong to.
  4. Embed every chunk with each model in EMBED_MODELS and save one FAISS index per model.

Output:
  index/chunks.json              all chunks (text + section + pages), shared by both models
  index/<model_key>/index.faiss  one vector per chunk, same order as chunks.json
  index/<model_key>/meta.json    which model built it (read by rag.py)

Usage:
    python src/ingest.py                    # build indexes for all models
    python src/ingest.py --model minilm     # build one
    python src/ingest.py --chunks-only      # just print chunk statistics (no models needed)
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

from load_clean import DEFAULT_PDF, load_and_clean, read_toc_headings

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "index"

# ---------- Settings (change one line to run an experiment) ----------
MAX_WORDS = 180        # ~240 tokens: under MiniLM's 256-token limit, so nothing is cut off
OVERLAP_WORDS = 30     # repeated between neighbouring pieces of the same section

EMBED_MODELS = {
    # key: (Hugging Face model name, prefix added to QUERIES only)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    # bge models were trained with this instruction in front of search queries
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}

CLAUSE_START = re.compile(r"^\s*(\d+(\.\d+)*\.?|[a-z]\.)\s+\S")   # "1. ", "4.1 ", "a. "


# ---------- 1. Sections ----------
def split_sections(pages, headings):
    """
    Cut the handbook at its table-of-contents headings.
    Returns [{"title": "SHIFT POLICY", "lines": [(page, line), ...]}, ...]
    """
    wanted = {h.upper() for h in headings}
    sections = [{"title": "INTRODUCTION", "lines": []}]
    for p in pages:
        for line in p["text"].splitlines():
            s = line.strip()
            if s and s.isupper() and s.upper() in wanted:      # heading line, e.g. "SHIFT POLICY"
                sections.append({"title": s, "lines": []})
            elif s:
                sections[-1]["lines"].append((p["page"], s))
    return [s for s in sections if sum(len(l.split()) for _, l in s["lines"]) >= 15]


# ---------- 2. Chunks ----------
def _clauses(lines):
    """Group lines into clauses: a new clause starts at a line like '4.1 ...'.
    A clause is a list of lines; a line is a list of (word, page), so every chunk
    knows its pages. Lines are never split, so a table row always stays whole."""
    units, cur = [], []
    for page, line in lines:
        if CLAUSE_START.match(line) and cur:
            units.append(cur)
            cur = []
        words = [(w, page) for w in line.split()]
        # Safety net: a line longer than a whole chunk is split (none in this handbook; longest is 109 words).
        cur.extend(words[i:i + MAX_WORDS] for i in range(0, len(words), MAX_WORDS))
    if cur:
        units.append(cur)
    return units


def _flat(lines):
    return [wp for line in lines for wp in line]


def _overlap(lines):
    """The last whole lines of a chunk, up to OVERLAP_WORDS words, to repeat at the start of the next."""
    out = []
    for line in reversed(lines):
        if len(_flat(out)) + len(line) > OVERLAP_WORDS:
            break
        out.insert(0, line)
    return out


def chunk_section(section):
    """Returns a list of chunks, each a list of (word, page)."""
    clauses = _clauses(section["lines"])
    if len(_flat(l for c in clauses for l in c)) <= MAX_WORDS:   # short section -> keep whole
        return [_flat(l for c in clauses for l in c)]

    chunks, buf = [], []          # buf = lines of the chunk being built

    def flush():
        nonlocal buf
        chunks.append(_flat(buf))
        buf = _overlap(buf)       # carry whole lines into the next chunk

    for clause in clauses:
        # Whole clause fits next to what we have -> pack it (prefer cutting between clauses).
        if len(_flat(buf)) + len(_flat(clause)) <= MAX_WORDS:
            buf += clause
            continue
        if buf and len(_flat(clause)) <= MAX_WORDS:
            flush()
            if len(_flat(buf)) + len(_flat(clause)) > MAX_WORDS:
                buf = []
            buf += clause
            continue
        # Clause too long for one chunk -> add it line by line, cutting between lines.
        for line in clause:
            if buf and len(_flat(buf)) + len(line) > MAX_WORDS:
                flush()
                if len(_flat(buf)) + len(line) > MAX_WORDS:
                    buf = []
            buf.append(line)
    if buf and (not chunks or _flat(buf) != chunks[-1][-len(_flat(buf)):]):
        chunks.append(_flat(buf))
    return chunks


def build_chunks(pdf_path=DEFAULT_PDF):
    pages, _ = load_and_clean(pdf_path)
    headings = read_toc_headings(pdf_path)
    sections = split_sections(pages, headings)

    chunks = []
    for sec in sections:
        for words in chunk_section(sec):
            p0, p1 = words[0][1], words[-1][1]
            pages_label = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
            body = " ".join(w for w, _ in words)
            chunks.append({
                "id": len(chunks),
                "section": sec["title"],
                "page_start": p0,
                "page_end": p1,
                "n_words": len(words),
                "text": f"[{sec['title']}] {pages_label}\n{body}",   # this is what gets embedded
            })
    return chunks, sections, headings


# ---------- 3. Embeddings + FAISS ----------
def load_model(model_name):
    from sentence_transformers import SentenceTransformer   # imported here: slow, only needed for embedding
    return SentenceTransformer(model_name)


def embed_chunks(chunks, model):
    # normalize_embeddings=True -> every vector has length 1, so inner product == cosine similarity
    vecs = model.encode([c["text"] for c in chunks], batch_size=32,
                        normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(vecs, dtype="float32")


def build_index(vectors):
    import faiss
    index = faiss.IndexFlatIP(vectors.shape[1])   # exact search, inner product (= cosine here)
    index.add(vectors)
    return index


def save(index, model_key):
    import faiss
    out = INDEX_DIR / model_key
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    name, query_prefix = EMBED_MODELS[model_key]
    (out / "meta.json").write_text(json.dumps(
        {"model_key": model_key, "model_name": name, "query_prefix": query_prefix,
         "dim": index.d, "n_vectors": index.ntotal}, indent=2))


def print_stats(chunks, sections, headings):
    sizes = [c["n_words"] for c in chunks]
    print(f"TOC headings: {len(headings)} | sections with text: {len(sections)}")
    print(f"Chunks: {len(chunks)} | words per chunk: median {statistics.median(sizes)}, "
          f"min {min(sizes)}, max {max(sizes)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(EMBED_MODELS), help="build only this model's index")
    ap.add_argument("--chunks-only", action="store_true")
    args = ap.parse_args()

    chunks, sections, headings = build_chunks()
    print_stats(chunks, sections, headings)
    INDEX_DIR.mkdir(exist_ok=True)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    print(f"Saved {INDEX_DIR / 'chunks.json'}")

    if not args.chunks_only:
        for key in ([args.model] if args.model else EMBED_MODELS):
            print(f"\nEmbedding with {key} ({EMBED_MODELS[key][0]}) ...")
            vecs = embed_chunks(chunks, load_model(EMBED_MODELS[key][0]))
            save(build_index(vecs), key)
            print(f"Saved index/{key}/index.faiss  ({len(vecs)} vectors x {vecs.shape[1]} dims)")
