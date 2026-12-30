"""
config.py — Every setting for the project, in one place.

All other modules import from here, so an experiment (a different chunk size,
another embedding model, a different k) means changing ONE line in this file.
"""
import os
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_PATH = DATA_DIR / "handbook.pdf"        # the handbook (git-ignored: confidential)
PAGES_PATH = DATA_DIR / "pages.json"        # cleaned page text written by the loader
INDEX_DIR = ROOT / "index"                  # one folder per embedding model (git-ignored)
ENV_PATH = ROOT / ".env"                    # holds GROQ_API_KEY (git-ignored)

# ---------- Loading and cleaning (HandbookLoader) ----------
SKIP_PAGES = {1}              # cover page: title + version table, no policy content
FORM_EMPTY_RATIO = 0.5        # a table with more empty cells than this is a blank form -> dropped
HEADER_EDGE_LINES = 3         # look at the top/bottom 3 lines of each page for headers/footers
HEADER_MIN_RATIO = 0.5        # a line on >= 50% of pages there is a header/footer -> removed
MIN_PAGE_CHARS = 50           # pages with less text than this are dropped
TOC_LINE_RATIO = 0.4          # a page where > 40% of lines look like "Title .... 12" is the TOC

# ---------- Chunking (Chunker) ----------
MAX_WORDS = 180               # ~240 tokens: under MiniLM's 256-token limit, so nothing is cut off
OVERLAP_WORDS = 30            # whole lines repeated between neighbouring chunks of a section
MIN_SECTION_WORDS = 15        # sections shorter than this (group titles) are skipped

# ---------- Embedding models (Embedder) ----------
# key: (Hugging Face model name, prefix added to QUERIES only)
EMBED_MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    # bge models were trained with this instruction in front of search queries
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}
DEFAULT_MODEL = "minilm"
EMBED_BATCH_SIZE = 32

# ---------- Retrieval (VectorStore / RAGPipeline) ----------
TOP_K = 4

# ---------- Generation (RAGPipeline) ----------
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")   # see console.groq.com/docs/models
LLM_TEMPERATURE = 0            # 0 = most deterministic answers
LLM_MAX_TOKENS = 1024
LLM_REASONING_EFFORT = "low"   # gpt-oss models "think" first; low is enough for lookups

NOT_FOUND = "I couldn't find this in the employee handbook."

SYSTEM_PROMPT = f"""You are an HR assistant that answers employee questions about the company's Employee Handbook.

Rules:
1. Use ONLY the handbook excerpts provided. Do not use outside knowledge.
2. If the excerpts do not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND}"
3. Be short and specific: give the exact numbers, limits and conditions from the text.
   Treat common abbreviations as the same thing (e.g. "Sr." = "Senior", "VP" = "Vice President").
4. When you do answer, end with the source in brackets, e.g. [SHIFT POLICY, p.17]."""
