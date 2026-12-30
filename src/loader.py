"""
loader.py — HandbookLoader: PDF -> clean page text.

Steps (artifacts/architecture.md, component diagram):
  1. Read every page with PyMuPDF, keeping page numbers.
  2. Find tables, turn each row into a "Header: value" sentence, and put it
     where the table was (plain text extraction scrambles tables).
  3. Remove the repeated page header/footer, the table-of-contents page and the cover.
  4. Repair line breaks and whitespace.

Usage:
    python src/loader.py              # clean data/handbook.pdf -> data/pages.json
    python src/loader.py --inspect    # print raw pages + detected header/footer
"""
import argparse
import json
import re
from collections import Counter

import pymupdf  # pip install pymupdf

import config

TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")                         # "SHIFT POLICY ........ 17"
PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
BULLET = re.compile(r"^\s*[•●▪◦■·\-–]\s*")


class HandbookLoader:
    """Turns the handbook PDF into a list of {"page": N, "text": "..."} records."""

    def __init__(self, pdf_path=config.PDF_PATH):
        self.pdf_path = pdf_path
        self._raw_pages = None          # parsed once, reused by load() and toc_headings()

    # ---------- public ----------
    def load(self):
        """Returns (records, removed_header_lines)."""
        pages = self._get_raw_pages()
        repeated = self._find_repeated_lines(pages)
        records = []
        for num, raw in pages:
            if num in config.SKIP_PAGES or self._is_toc_page(raw):
                continue
            text = self._clean_page(raw, repeated)
            if len(text) > config.MIN_PAGE_CHARS:
                records.append({"page": num, "text": text})
        return records, repeated

    def toc_headings(self):
        """The section titles listed in the table of contents (used by the Chunker)."""
        for _, text in self._get_raw_pages():
            if self._is_toc_page(text):
                return [re.sub(r"\s*\.{3,}.*", "", l).strip()
                        for l in text.splitlines() if TOC_LINE.search(l)]
        return []

    def save(self, out_path=config.PAGES_PATH):
        records, repeated = self.load()
        out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        return records, repeated

    # ---------- 1. read pages, tables -> sentences ----------
    def _get_raw_pages(self):
        if self._raw_pages is None:
            self._raw_pages = self._read_pages()
        return self._raw_pages

    def _read_pages(self):
        """[(page_number, text)] with every table replaced by its sentences, in reading order."""
        doc = pymupdf.open(self.pdf_path)
        pages, carried_header = [], None
        for i, page in enumerate(doc):
            tables = page.find_tables().tables
            boxes = [pymupdf.Rect(t.bbox) for t in tables]

            # Line by line, not block by block: PyMuPDF sometimes merges a table and the
            # paragraphs after it into ONE block, so dropping whole blocks that touch a
            # table would throw away real text (an earlier version lost ~470 words on pp.19-20).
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
                # A table at the very top of a page with the same number of columns as the
                # previous page's last table is its continuation (p.19 -> p.20).
                continues = (carried_header is not None and t.bbox[1] < 100
                             and len(rows[0]) == len(carried_header))
                text, header, is_form = self._table_to_sentences(rows, carried_header if continues else None)
                carried_header = None if is_form else header
                if text:
                    items.append((t.bbox[1], "\n" + text + "\n"))
            if not tables:
                carried_header = None

            items.sort(key=lambda it: it[0])
            pages.append((i + 1, "\n".join(t for _, t in items)))
        return pages

    @staticmethod
    def _table_to_sentences(rows, header=None):
        """
        Example: header ['', 'Domestic', 'International'], row ['VP and above', 'Business', 'Business']
                 -> "VP and above — Domestic: Business; International: Business."
        Returns (text, header_used, is_form).
        """
        rows = [[re.sub(r"\s+", " ", c or "").strip() for c in r] for r in rows]
        cells = [c for r in rows for c in r]
        if not cells or sum(1 for c in cells if not c) / len(cells) > config.FORM_EMPTY_RATIO:
            return "", header, True                        # blank form -> drop

        if header is None:                                 # first row is the header
            header, rows = rows[0], rows[1:]

        # Drop serial-number columns ("S. No." -> 1., 2., 3.): noise, not meaning.
        serial = {j for j in range(len(header))
                  if all(re.fullmatch(r"\d+\.?|No\.?", r[j]) for r in rows if j < len(r) and r[j])
                  and any(j < len(r) and r[j] for r in rows)}
        header = ["" if j in serial else h for j, h in enumerate(header)]
        rows = [["" if j in serial else c for j, c in enumerate(r)] for r in rows]

        lines = []
        for r in rows:
            if sum(1 for c in r if c) < 2:                 # empty row or a header fragment
                continue
            label = r[0] if not header[0] else None        # first cell is a row label
            pairs = []
            for h, v in zip(header, r):
                if not v or (label and v == label):
                    continue
                pair = f"{h}: {v}" if h else v
                if not pairs or pairs[-1] != pair:         # merged cells repeat -> keep once
                    pairs.append(pair)
            lines.append((f"{label} — " if label else "") + "; ".join(pairs) + ".")
        return "\n".join(lines), header, False

    # ---------- 2. headers/footers, TOC ----------
    @staticmethod
    def _mask(line):
        return re.sub(r"\d+", "#", line)

    def _find_repeated_lines(self, pages):
        """Lines in the top/bottom few lines of most pages are header/footer
        (here: the letter-spaced 'I n t e r n a l  u s e  o n l y ...' and 'N | P a g e')."""
        n = config.HEADER_EDGE_LINES
        counter = Counter()
        for _, text in pages:
            lines = [l.strip() for l in text.splitlines() if l.strip()]
            counter.update({self._mask(l) for l in lines[:n] + lines[-n:]})
        threshold = max(2, int(len(pages) * config.HEADER_MIN_RATIO))
        return {line for line, c in counter.items() if c >= threshold}

    @staticmethod
    def _is_toc_page(text):
        lines = [l for l in text.splitlines() if l.strip()]
        return bool(lines) and sum(bool(TOC_LINE.search(l)) for l in lines) / len(lines) > config.TOC_LINE_RATIO

    # ---------- 3. clean one page ----------
    def _clean_page(self, text, repeated):
        out = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                out.append("")
                continue
            if self._mask(s) in repeated or PAGE_NUM.match(s):
                continue
            out.append(BULLET.sub("- ", s))
        text = "\n".join(out)
        text = text.replace("\u00ad", "")                          # soft hyphens
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)               # re-join hyphenated words
        text = re.sub(r"(?<![.:;?!])\n(?=[a-z0-9(])", " ", text)   # join lines broken mid-sentence
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="print raw pages and detected header")
    args = ap.parse_args()

    loader = HandbookLoader()
    if args.inspect:
        pages = loader._get_raw_pages()
        print(f"{len(pages)} pages\n")
        for num, raw in pages[:3]:
            print(f"===== RAW PAGE {num} =====\n{raw[:1500]}\n")
        print("Detected header/footer lines:", loader._find_repeated_lines(pages))
    else:
        records, repeated = loader.save()
        words = sum(len(r["text"].split()) for r in records)
        print(f"Kept {len(records)} pages, {words:,} words -> {config.PAGES_PATH}")
        print(f"Removed header/footer lines: {repeated}")
