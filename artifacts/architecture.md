# System Architecture — Q&A on BOLD Employee Handbook (RAG)

Source document: *Employee Handbook v2025-26* — 54 pages, ~17,800 words, 32 TOC entries (29 policy sections + 3 group titles), 6 pages with tables. After cleaning: 52 pages, ~17,250 words, ~131 chunks (the exact count can differ by a few between PyMuPDF versions).

| # | Diagram | Answers the question |
|---|---|---|
| 1 | Component diagram | What are the parts, and how does data flow through them? |
| 2 | Chunking activity diagram | How exactly is the handbook cut into chunks? |
| 3 | Sequence diagram | What happens, in order, when one question is answered? |
| 4 | Class diagram | How is the code organised? |

---

## 1. Component diagram

```mermaid
flowchart TB
    subgraph ING["① Ingestion — embeds only NEW chunks; unchanged ones are skipped (loader.py, chunker.py, ingest.py)"]
        direction LR
        PDF[/"Employee Handbook<br/>v2025-26 PDF, 54 pages"/] --> LOAD["Loader<br/>PyMuPDF text +<br/>find_tables()"]
        LOAD --> CLEAN["Cleaner<br/>drop page header/footer,<br/>TOC page, cover table"]
        CLEAN --> TAB["Table converter<br/>rows → 'Header: value'<br/>sentences"]
        TAB --> SPLIT["Section-aware chunker<br/>32 TOC headings,<br/>≤180 words, cut only<br/>between lines"]
        SPLIT --> EMB1["Embedding model<br/>A: all-MiniLM-L6-v2<br/>B: bge-small-en-v1.5"]
    end

    EMB1 --> VS[("Persistent FAISS store x 2<br/>IndexIDMap2(IndexFlatIP)<br/>vectors stored by chunk ID<br/>+ chunks.json, on disk")]

    subgraph QRY["② Online query — generate(query, model) (rag.py)"]
        direction LR
        Q[/"Employee question"/] --> EMB2["Embed query<br/>same model as index"]
        EMB2 --> RET["Retriever<br/>cosine, top-k = 4"]
        RET --> PROMPT["Prompt builder<br/>4 chunks + 'answer only<br/>from the handbook' rule"]
        PROMPT --> LLM["Generator LLM<br/>Groq: gpt-oss-20b"]
        LLM --> ANS[/"Answer + cited<br/>section and page"/]
    end

    VS --> RET

    subgraph EVAL["③ Evaluation (evaluate.py, plots.py)"]
        direction LR
        TS[/"50 questions + reference<br/>answers (incl. 6 out-of-scope)"/] --> RUN["Batch run x 2 models<br/>log Q, contexts, answer,<br/>retrieval_ms, generation_ms"]
        RUN --> RAGAS["Ragas, judge = Gemini<br/>context precision,<br/>faithfulness"]
        RAGAS --> REP[/"Report: model A vs B,<br/>latency plots, samples"/]
    end

    RUN -. calls .-> Q
```

---

## 2. Chunking activity diagram

```mermaid
flowchart TD
    A(["Cleaned text, 52 pages<br/>(cover + TOC removed)"]) --> B["Split on the 32 TOC headings<br/>→ 29 policy sections<br/>(3 are group titles only)"]
    B --> C{"Section ≤ 180 words?"}
    C -- "yes (11 sections)" --> D["Keep whole section<br/>as one chunk"]
    C -- "no (18 sections)" --> E["Split at numbered clauses<br/>'1.', '4.1', 'a.'"]
    E --> F{"Clause ≤ 180 words?"}
    F -- yes --> G["Pack consecutive clauses<br/>into chunks ≤ 180 words"]
    F -- no --> H["Split between lines<br/>(never mid-line):<br/>≤180 words each"]
    D --> I["Prefix every chunk with<br/>'[SECTION TITLE] p.N'"]
    G --> I
    H --> I
    I --> J(["Neighbours share ≤30 words<br/>of whole lines<br/>→ ~131 chunks, each with<br/>a stable text-hash ID"])
```

---

## 3. Sequence diagram — one call to `generate(query, model)`

```mermaid
sequenceDiagram
    autonumber
    actor U as Employee
    participant G as generate()
    participant E as Embedding model (A or B)
    participant V as VectorStore (A or B):<br/>FAISS index + chunks.json
    participant L as Groq LLM

    U->>G: query, model
    Note over G: start retrieval timer
    G->>E: encode(query)
    E-->>G: 384-dim vector (normalised)
    G->>V: search(vector, k=4)
    Note over V: FAISS finds the 4 closest IDs,<br/>chunks.json gives their text
    V-->>G: 4 chunks: text, section, page, score
    Note over G: stop retrieval timer
    Note over G: start generation timer
    G->>L: system rule + 4 chunks + query
    L-->>G: answer text
    Note over G: stop generation timer
    G-->>U: answer + sources + timings
```

---

## 4. Class diagram — code modules

```mermaid
classDiagram
    direction TB

    class config {
        <<settings module>>
        MAX_WORDS = 180
        OVERLAP_WORDS = 30
        EMBED_MODELS
        TOP_K = 4
        GROQ_MODEL
        SYSTEM_PROMPT
    }

    class HandbookLoader {
        +pdf_path
        +load() pages
        +toc_headings() list
        +save()
        -_read_pages()
        -_table_to_sentences(rows)
        -_find_repeated_lines(pages)
        -_clean_page(text)
    }

    class Chunker {
        +max_words
        +overlap_words
        +chunk(pages, headings) chunks
        +split_sections(pages, headings)
        -_chunk_section(section)
    }

    class Embedder {
        +model_key
        +embed_documents(texts) vectors
        +embed_query(text) vector
    }

    class VectorStore {
        +model_key
        +load()
        +save()
        +add(chunks, vectors)
        +delete(ids)
        +search(vector, k) chunks
    }

    class IngestionPipeline {
        +build_chunks() chunks
        +sync(model_key) counts
        +add_text(text, section)
        +delete_ids(ids)
    }

    class RAGPipeline {
        +model_key
        +top_k
        +retrieve(query) chunks
        +build_prompt(query, chunks)
        +call_llm(messages) answer
        +generate(query) result
    }

    IngestionPipeline --> HandbookLoader : uses
    IngestionPipeline --> Chunker : uses
    IngestionPipeline --> Embedder : embeds new chunks
    IngestionPipeline --> VectorStore : add / delete
    RAGPipeline --> Embedder : embeds the question
    RAGPipeline --> VectorStore : search
```

Every class reads its settings from `config.py`; no numbers are hard-coded in the classes.

---

## Design decisions and evidence from the handbook

| Decision | Value | Why (evidence from this handbook) |
|---|---|---|
| Loader | PyMuPDF + `find_tables()` | The PDF is born-digital (exported from Word), so no OCR is needed. 6 pages contain tables. |
| Cleaning | Remove repeated header, TOC page, cover table | Every page carries a letter-spaced header ("I n t e r n a l  u s e  o n l y …"). Without removal it appears in every chunk. The TOC page lists every section title, so it would match almost every query while containing no answers. |
| Tables | Convert each row to "Header: value" text; drop blank forms | Plain text extraction scrambles tables (e.g. shift allowance, travel booking deadlines, travel class by rank). Facts in these tables are likely test questions. The travel request form on p.26 is an empty template and is dropped. The air-travel class table starts on p.19 and continues on p.20, so its header is carried over to the p.20 rows. Serial-number columns are dropped. Table text is removed line by line, not block by block: PyMuPDF can merge a table and the paragraphs after it into one block, and dropping whole blocks lost ~470 words on pp.19-20 in an earlier version. |
| Chunk boundaries | Section first (32 TOC headings), then numbered clauses | Section lengths vary from 61 to 2,603 words (median 266). One fixed window would cut short policies in half and mix two policies in one chunk. Policies are written as numbered clauses, which are natural break points. |
| Chunk size | ≤180 words (~240 tokens), cut only between lines, ≤30-word overlap of whole lines | `all-MiniLM-L6-v2` silently truncates input beyond 256 tokens. 180 words keeps every chunk under that limit, so the A/B comparison uses identical chunks for both models. The overlap keeps a rule intact when it crosses a boundary. |
| Section-title prefix | `[SHIFT POLICY] p.17 …` | "Scope" appears as a sub-heading 8 times and "Deviation/Exception" 11 times across different policies. Without the title, these chunks are indistinguishable. |
| Vector store | FAISS `IndexIDMap2(IndexFlatIP)`, one persistent store per model | ~131 vectors: exact search is instant and runs in-process with no server. Comparing two models = two small index files. `IndexIDMap2` stores each vector under the chunk's own ID, so single chunks can be added or deleted without rebuilding. Every change is saved to disk immediately (atomic write), so the index survives restarts. |
| Chunk IDs | First 15 hex digits of the SHA-1 hash of the chunk's text | The same text always gets the same ID. When ingestion runs again, unchanged chunks are recognised as already indexed and are **not embedded again**: only new chunks are embedded, and chunks no longer in the handbook are deleted. Hand-added chunks are marked `manual` and kept. |
| Code structure | One class per responsibility; all settings in `config.py` | Loader, Chunker, Embedder, VectorStore, IngestionPipeline, RAGPipeline. An experiment (chunk size, model, k) is a one-line change in `config.py`. |
| Embeddings | Compare MiniLM vs bge-small (both 384-dim) | Same dimension and similar size, so the comparison isolates retrieval quality. Vectors are normalised, so inner product = cosine similarity. |
| top-k | 4 | A chunk is ~170 words, and most answers sit in one clause. 4 chunks (~700 words) cover questions that span clauses (e.g. leave types) without flooding the prompt. |
| Generator | Groq, `openai/gpt-oss-20b` (`reasoning_effort=low`, temperature 0) | Fast, free tier, no local GPU. Groq shut down `llama-3.1-8b-instant` for free tiers in Aug 2026; gpt-oss-20b is its recommended replacement. Set via the `GROQ_MODEL` environment variable. |
| Ragas judge | Gemini API | A different model from the generator, so the system does not grade its own answers. |
| Prompt rule | Answer only from the context; otherwise say "not in the handbook" | Raises faithfulness. 6 of the 50 test questions are deliberately out of scope to test this. |
