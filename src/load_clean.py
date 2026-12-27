"""
load_clean.py — Stage 1 of ingestion: PDF -> clean page text.

Steps (see artifacts/architecture.md, component diagram):
  1. Load every page with PyMuPDF, keeping page numbers.
  2. Find tables, turn each row into a "Header: value" sentence, and put the
     sentence where the table was (plain text extraction scrambles tables).
  3. Remove the repeated page header/footer, the table-of-contents page and
     the cover page.
  4. Repair line breaks and whitespace.

Output: data/pages.json  ->  [{"page": 17, "text": "..."}, ...]

Usage:
    python src/load_clean.py                 # clean data/handbook.pdf
    python src/load_clean.py --inspect       # print raw pages + detected header
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf  # pip install pymupdf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "data" / "handbook.pdf"
DEFAULT_OUT = ROOT / "data" / "pages.json"

SKIP_PAGES = {1}                # cover page: title + version table, no policy content
FORM_EMPTY_RATIO = 0.5          # a table with more empty cells than this is a blank form


# ---------- 1. Tables -> sentences ----------
def _clean_cell(c):
    return re.sub(r"\s+", " ", c or "").strip()


def _dedupe(row):
    """Merged cells come back as repeated/empty cells: drop empties and repeats."""
    out = []
    for c in row:
        if c and (not out or c != out[-1]):
            out.append(c)
    return out


def table_to_sentences(rows, header=None):
    """
    rows   : list of rows (list of cell strings) from PyMuPDF
    header : header carried over from the previous page, for tables split across pages
    Returns (text, header_used, is_form).

    Example:  header ['', 'Domestic', 'International'], row ['VP and above', 'Business', 'Business']
              -> "VP and above — Domestic: Business; International: Business"
    """
    rows = [[_clean_cell(c) for c in r] for r in rows]
    cells = [c for r in rows for c in r]
    if not cells or sum(1 for c in cells if not c) / len(cells) > FORM_EMPTY_RATIO:
        return "", header, True                       # blank form -> drop

    if header is None:                                # first row is the header
        header, rows = rows[0], rows[1:]

    # Drop serial-number columns ("S. No." -> 1., 2., 3.): they add noise, not meaning.
    serial = {j for j in range(len(header))
              if all(re.fullmatch(r"\d+\.?|No\.?", r[j]) for r in rows if j < len(r) and r[j])
              and any(j < len(r) and r[j] for r in rows)}
    header = ["" if j in serial else h for j, h in enumerate(header)]
    rows = [["" if j in serial else c for j, c in enumerate(r)] for r in rows]

    lines = []
    for r in rows:
        if sum(1 for c in r if c) < 2:                # empty row or a header fragment
            continue
        label = r[0] if not header[0] else None       # header like ['', 'Domestic', ...]: first cell is a row label
        pairs = []
        for h, v in zip(header, r):
            if not v or (label and v == label):
                continue
            pairs.append(f"{h}: {v}" if h else v)
        pairs = _dedupe(pairs)
        lines.append((f"{label} — " if label else "") + "; ".join(pairs) + ".")
    return "\n".join(lines), header, False


# ---------- 2. Load pages (text blocks + tables, in reading order) ----------
def load_pages(pdf_path):
    """Return [(page_number, text)] with each table replaced by its sentences."""
    doc = pymupdf.open(pdf_path)
    pages, carried_header = [], None
    for i, page in enumerate(doc):
        tables = page.find_tables().tables
        boxes = [pymupdf.Rect(t.bbox) for t in tables]

        # Work line by line, not block by block: PyMuPDF sometimes merges a table and
        # the paragraphs after it into ONE block, so dropping whole blocks that touch a
        # table would throw away real text (this lost ~470 words on pages 19-20).
        items = []  # (y position, text)
        for block in page.get_text("dict", sort=True)["blocks"]:
            if block.get("type") != 0:                      # 0 = text, 1 = image
                continue
            for line in block["lines"]:
                text = "".join(span["text"] for span in line["spans"])
                r = pymupdf.Rect(line["bbox"])
                centre = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                if not any(b.contains(centre) for b in boxes):   # skip only lines inside a table
                    items.append((r.y0, text))
            if items:
                items.append((items[-1][0] + 0.01, ""))      # blank line = paragraph break

        for t in tables:
            rows = t.extract()
            # A table that starts at the very top of a page and has the same number of
            # columns as the previous page's last table is its continuation (p.19 -> p.20).
            continues = (carried_header is not None and t.bbox[1] < 100
                         and len(rows[0]) == len(carried_header))
            text, header, is_form = table_to_sentences(rows, carried_header if continues else None)
            carried_header = None if is_form else header
            if text:
                items.append((t.bbox[1], "\n" + text + "\n"))
        if not tables:
            carried_header = None

        items.sort(key=lambda it: it[0])
        pages.append((i + 1, "\n".join(t for _, t in items)))
    return pages


# ---------- 3. Repeated header/footer, TOC ----------
def _mask(line):
    return re.sub(r"\d+", "#", line)


def find_repeated_lines(pages, edge_lines=3, min_ratio=0.5):
    """Lines in the top/bottom `edge_lines` of >= min_ratio of pages are header/footer
    (here: the letter-spaced 'I n t e r n a l  u s e  o n l y ...' and 'N | P a g e')."""
    counter = Counter()
    for _, text in pages:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        counter.update({_mask(l) for l in lines[:edge_lines] + lines[-edge_lines:]})
    threshold = max(2, int(len(pages) * min_ratio))
    return {line for line, n in counter.items() if n >= threshold}


TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")             # "SHIFT POLICY ........ 17"
PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
BULLET = re.compile(r"^\s*[•●▪◦■·\-–]\s*")


def is_toc_page(text):
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and sum(bool(TOC_LINE.search(l)) for l in lines) / len(lines) > 0.4


def read_toc_headings(pdf_path):
    """The section titles listed in the table of contents (used by the chunker)."""
    for _, text in load_pages(pdf_path):
        if is_toc_page(text):
            return [re.sub(r"\s*\.{3,}.*", "", l).strip()
                    for l in text.splitlines() if TOC_LINE.search(l)]
    return []


# ---------- 4. Clean one page ----------
def clean_page(text, repeated):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            out.append("")
            continue
        if _mask(s) in repeated or PAGE_NUM.match(s):
            continue
        out.append(BULLET.sub("- ", s))
    text = "\n".join(out)
    text = text.replace("­", "")                          # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)               # re-join hyphenated words
    text = re.sub(r"(?<![.:;?!])\n(?=[a-z0-9(])", " ", text)   # join lines broken mid-sentence
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- Pipeline ----------
def load_and_clean(pdf_path=DEFAULT_PDF):
    pages = load_pages(pdf_path)
    repeated = find_repeated_lines(pages)
    records = []
    for num, raw in pages:
        if num in SKIP_PAGES or is_toc_page(raw):
            continue
        text = clean_page(raw, repeated)
        if len(text) > 50:
            records.append({"page": num, "text": text})
    return records, repeated


def inspect(pdf_path, n=3):
    pages = load_pages(pdf_path)
    print(f"{len(pages)} pages\n")
    for num, raw in pages[:n]:
        print(f"===== RAW PAGE {num} =====\n{raw[:1500]}\n")
    print("Detected header/footer lines:", find_repeated_lines(pages))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?", default=str(DEFAULT_PDF))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.pdf)
    else:
        records, repeated = load_and_clean(args.pdf)
        Path(args.out).write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        words = sum(len(r["text"].split()) for r in records)
        print(f"Kept {len(records)} pages, {words:,} words -> {args.out}")
        print(f"Removed header/footer lines: {repeated}")
