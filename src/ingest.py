"""
ingest.py — IngestionPipeline: handbook -> chunks -> vectors -> persistent FAISS index.

Embeddings are created ONCE and stored. sync() compares the chunks in the handbook with
the chunks already in the index (by their stable text-hash IDs):
  - new chunks       -> embedded and added
  - removed chunks   -> deleted from the index
  - unchanged chunks -> left alone, NOT embedded again
So the first run embeds everything, and running it again with the same handbook embeds 0.

Usage:
    python src/ingest.py                          # sync all models with the handbook
    python src/ingest.py --model minilm           # sync one model
    python src/ingest.py --rebuild                # delete the index and embed everything again
    python src/ingest.py chunks                   # only build and print chunk statistics

    python src/ingest.py list                     # list chunks in the index
    python src/ingest.py list --section "SHIFT POLICY"
    python src/ingest.py add --text "..." --section "TEST" --page 0     # add a chunk by hand
    python src/ingest.py delete --id 123456789                         # delete a chunk by id
"""
import argparse
import shutil
import statistics

import config
from chunker import Chunker, make_id
from embedder import Embedder
from loader import HandbookLoader
from vector_store import VectorStore


class IngestionPipeline:
    def __init__(self, index_dir=config.INDEX_DIR, pdf_path=config.PDF_PATH):
        self.index_dir = index_dir
        self.loader = HandbookLoader(pdf_path)
        self.chunker = Chunker()

    def build_chunks(self):
        pages, _ = self.loader.load()
        return self.chunker.chunk(pages, self.loader.toc_headings())

    def sync(self, model_key, chunks=None):
        """Make the index match the handbook. Returns counts of what changed."""
        chunks = self.build_chunks() if chunks is None else chunks
        store = VectorStore(model_key, self.index_dir).load()
        wanted = {c["id"]: c for c in chunks}
        in_index = {i for i, c in store.chunks.items() if c.get("source") == "handbook"}

        to_add = [wanted[i] for i in wanted if i not in store.ids()]
        to_delete = in_index - set(wanted)          # chunks no longer in the handbook (manual ones are kept)

        embedder = Embedder(model_key)
        vectors = embedder.embed_documents([c["text"] for c in to_add]) if to_add else []
        added = store.add(to_add, vectors)
        deleted = store.delete(to_delete)
        return {"model": model_key, "added": added, "deleted": deleted,
                "unchanged": len(wanted) - added, "embedded": embedder.calls, "total": len(store)}

    def add_text(self, text, section, page=0, model_keys=None):
        """Add one hand-written chunk to every model's index. Returns its id."""
        full = f"[{section.upper()}] p.{page}\n{text}"
        chunk = {"id": make_id(full), "section": section.upper(), "page_start": page,
                 "page_end": page, "n_words": len(text.split()), "source": "manual", "text": full}
        for key in model_keys or config.EMBED_MODELS:
            store = VectorStore(key, self.index_dir).load()
            store.add([chunk], Embedder(key).embed_documents([full]))
        return chunk["id"]

    def delete_ids(self, ids, model_keys=None):
        """Delete chunks by id from every model's index. Returns {model: number removed}."""
        return {key: VectorStore(key, self.index_dir).load().delete(ids)
                for key in model_keys or config.EMBED_MODELS}


def print_chunk_stats(chunks):
    sizes = [c["n_words"] for c in chunks]
    print(f"Sections: {len({c['section'] for c in chunks})} | Chunks: {len(chunks)} | "
          f"words per chunk: median {statistics.median(sizes)}, min {min(sizes)}, max {max(sizes)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build and manage the FAISS indexes.")
    ap.add_argument("--model", choices=list(config.EMBED_MODELS), help="only this model (default: all)")
    ap.add_argument("--rebuild", action="store_true", help="delete the index and embed everything again")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("chunks", help="build chunks and print statistics only")
    p_list = sub.add_parser("list", help="list chunks in the index")
    p_list.add_argument("--section")
    p_add = sub.add_parser("add", help="add a chunk by hand")
    p_add.add_argument("--text", required=True)
    p_add.add_argument("--section", required=True)
    p_add.add_argument("--page", type=int, default=0)
    p_del = sub.add_parser("delete", help="delete chunks by id")
    p_del.add_argument("--id", type=int, nargs="+", required=True)
    args = ap.parse_args()

    pipe = IngestionPipeline()
    models = [args.model] if args.model else list(config.EMBED_MODELS)

    if args.cmd == "chunks":
        print_chunk_stats(pipe.build_chunks())

    elif args.cmd == "list":
        store = VectorStore(models[0]).load()
        rows = [c for c in store.chunks.values() if not args.section or c["section"] == args.section.upper()]
        for c in sorted(rows, key=lambda c: (c["page_start"], c["section"])):
            print(f"{c['id']:>19}  p.{c['page_start']:<3} {c['source']:<8} {c['section'][:40]:<40} {c['n_words']} words")
        print(f"\n{len(rows)} of {len(store)} chunks in index/{models[0]}")

    elif args.cmd == "add":
        cid = pipe.add_text(args.text, args.section, args.page, models)
        print(f"Added chunk {cid} to {models}. Try: python src/rag.py \"<a question about it>\"")

    elif args.cmd == "delete":
        print("Deleted:", pipe.delete_ids(args.id, models))

    else:
        chunks = pipe.build_chunks()
        print_chunk_stats(chunks)
        for key in models:
            if args.rebuild:
                shutil.rmtree(config.INDEX_DIR / key, ignore_errors=True)
            r = pipe.sync(key, chunks)
            print(f"[{key}] added {r['added']}, deleted {r['deleted']}, unchanged {r['unchanged']} "
                  f"-> {r['total']} vectors in index/{key}/  (embedded {r['embedded']} texts this run)")
