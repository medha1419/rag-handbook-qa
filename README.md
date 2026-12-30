# Q&A on BOLD Employee Handbook — RAG pipeline

A Retrieval-Augmented Generation (RAG) system, built from scratch in Python, that answers employee questions using only the company's Employee Handbook, and says which section and page each answer came from.

> **Q:** How much is the night shift allowance?
> **A:** INR 1000 per shift for onsite shift working. [SHIFT POLICY, p.17]

## Architecture
Full design, four diagrams and every design decision: **[artifacts/architecture.md](artifacts/architecture.md)**

![Component diagram](artifacts/1_component_diagram.png)

| Stage | What it does | Tools |
|---|---|---|
| Load + clean | Page text, tables → sentences, remove repeated header / TOC / cover | PyMuPDF |
| Chunk | Split on the 32 TOC headings, then numbered clauses; ≤180 words, cut only between lines, ≤30-word overlap; every chunk prefixed with `[SECTION] p.N` → ~131 chunks | Python |
| Embed | Two models compared | `all-MiniLM-L6-v2`, `bge-small-en-v1.5` |
| Store + retrieve | Persistent index; vectors stored by chunk ID so chunks can be added/deleted; only new chunks are embedded; exact cosine search, top-k = 4 | FAISS `IndexIDMap2(IndexFlatIP)` |
| Generate | Answers only from the retrieved chunks, or says it isn't in the handbook | Groq, `openai/gpt-oss-20b` |
| Evaluate *(Phase 2)* | Context precision, faithfulness on 50 questions | Ragas, Gemini as judge |

## Run it

```bash
# 1. Set up
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Add the handbook (confidential: not in this repo) and your Groq key
cp /path/to/Employee_Hand_Book_V_2025-26_-_1.pdf data/handbook.pdf
cp .env.example .env          # then paste your key from https://console.groq.com/keys

# 3. Build the indexes (downloads both embedding models the first time)
python src/ingest.py              # embeds every chunk once and saves the index to index/
python src/ingest.py              # run again: "embedded 0" — nothing is re-embedded

# 4. Ask a question from the terminal...
python src/rag.py "How much is the night shift allowance?"

# ...or open the demo app
streamlit run app.py
```

Manage the index (changes are saved to disk immediately, for both models):
```bash
python src/ingest.py list --section "SHIFT POLICY"                       # see chunks and their ids
python src/ingest.py add --text "Employees get a free smoothie on Fridays." --section "Cafeteria"
python src/ingest.py delete --id <id>                                    # remove a chunk
python src/ingest.py --rebuild                                           # start the index from scratch
```
In the app, press **Reload index from disk** after adding or deleting.

All settings (chunk size, overlap, models, top-k, LLM, prompt) are in [`src/config.py`](src/config.py).

Offline check of the whole pipeline (no model downloads, no API key needed):
```bash
python tests/smoke_test.py
```

## Project structure
```
├── app.py                  Streamlit demo: answer, sources, retrieved chunks, timings, model comparison
├── src/
│   ├── config.py           every setting in one place
│   ├── loader.py           HandbookLoader: PDF → clean page text (tables converted, header/TOC/cover removed)
│   ├── chunker.py          Chunker: sections → chunks, each with a stable text-hash ID
│   ├── embedder.py         Embedder: text → normalised vectors (MiniLM or bge)
│   ├── vector_store.py     VectorStore: persistent FAISS index + chunk metadata; add / delete / search
│   ├── ingest.py           IngestionPipeline: sync the index with the handbook (embeds only new chunks); CLI
│   └── rag.py              RAGPipeline: retrieve() + build_prompt() + generate() with timers
├── tests/smoke_test.py     end-to-end checks: persistence, add/delete, no re-embedding, retrieval
├── artifacts/              architecture document and diagrams
└── data/                   handbook goes here (git-ignored)
```

## Data
The handbook is marked *internal use only, private & confidential*, so it is **not** in this repository. `.gitignore` also excludes everything derived from its text (`data/pages.json`, `index/`).

## Status
- [x] **Phase 0** — Architecture and diagrams
- [x] **Phase 1** — Ingestion, retrieval, grounded generation, demo app
- [ ] **Phase 2** — Evaluation: 50-question test set, Ragas scores, MiniLM vs bge comparison, latency plots
