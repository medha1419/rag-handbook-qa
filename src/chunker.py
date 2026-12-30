"""
chunker.py — Chunker: clean pages -> chunks.

Follows artifacts/architecture.md, "Chunking activity diagram":
  1. Split the cleaned text on the handbook's own table-of-contents headings.
  2. Section <= MAX_WORDS        -> one chunk.
     Section longer              -> split at numbered clauses (1., 4.1, a.) and pack
                                    consecutive clauses into chunks <= MAX_WORDS.
     A single clause too long    -> split it between lines (never mid-line, so a
                                    table row or sentence is never cut in half).
     Neighbouring chunks share up to OVERLAP_WORDS words of whole lines.
  3. Prefix every chunk with "[SECTION TITLE] p.N".
  4. Give every chunk a stable ID computed from its text (see make_id).
"""
import hashlib
import re

import config

CLAUSE_START = re.compile(r"^\s*(\d+(\.\d+)*\.?|[a-z]\.)\s+\S")   # "1. ", "4.1 ", "a. "


def make_id(text):
    """
    Stable 60-bit ID from the chunk's text (first 15 hex digits of its SHA-1 hash).
    The same text always gets the same ID, so when ingestion runs again an unchanged
    chunk is recognised as "already in the index" and is NOT embedded again.
    60 bits fits in FAISS's int64 IDs; a collision among ~130 chunks is practically impossible.
    """
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:15], 16)


class Chunker:
    def __init__(self, max_words=config.MAX_WORDS, overlap_words=config.OVERLAP_WORDS):
        self.max_words = max_words
        self.overlap_words = overlap_words

    # ---------- public ----------
    def chunk(self, pages, headings):
        """pages: [{"page", "text"}] from HandbookLoader; headings: TOC titles. Returns chunk dicts."""
        chunks = []
        for section in self.split_sections(pages, headings):
            for words in self._chunk_section(section):
                p0, p1 = words[0][1], words[-1][1]
                pages_label = f"p.{p0}" if p0 == p1 else f"p.{p0}-{p1}"
                text = f"[{section['title']}] {pages_label}\n" + " ".join(w for w, _ in words)
                chunks.append({
                    "id": make_id(text),
                    "section": section["title"],
                    "page_start": p0,
                    "page_end": p1,
                    "n_words": len(words),
                    "source": "handbook",       # manual chunks added later get "manual"
                    "text": text,               # this is what gets embedded
                })
        return chunks

    def split_sections(self, pages, headings):
        """Cut at the TOC headings -> [{"title": "SHIFT POLICY", "lines": [(page, line), ...]}]."""
        wanted = {h.upper() for h in headings}
        sections = [{"title": "INTRODUCTION", "lines": []}]
        for p in pages:
            for line in p["text"].splitlines():
                s = line.strip()
                if s and s.isupper() and s.upper() in wanted:      # heading line, e.g. "SHIFT POLICY"
                    sections.append({"title": s, "lines": []})
                elif s:
                    sections[-1]["lines"].append((p["page"], s))
        return [s for s in sections
                if sum(len(l.split()) for _, l in s["lines"]) >= config.MIN_SECTION_WORDS]

    # ---------- internals ----------
    def _clauses(self, lines):
        """Group lines into clauses (a new clause starts at '4.1 ...'). A clause is a list
        of lines; a line is a list of (word, page). Lines are never split."""
        units, cur = [], []
        for page, line in lines:
            if CLAUSE_START.match(line) and cur:
                units.append(cur)
                cur = []
            words = [(w, page) for w in line.split()]
            # Safety net: a line longer than a whole chunk is split (none in this handbook; longest is 109 words).
            cur.extend(words[i:i + self.max_words] for i in range(0, len(words), self.max_words))
        if cur:
            units.append(cur)
        return units

    @staticmethod
    def _flat(lines):
        return [wp for line in lines for wp in line]

    def _overlap(self, lines):
        """The last whole lines of a chunk, up to overlap_words words."""
        out = []
        for line in reversed(lines):
            if len(self._flat(out)) + len(line) > self.overlap_words:
                break
            out.insert(0, line)
        return out

    def _chunk_section(self, section):
        """Returns a list of chunks, each a list of (word, page)."""
        clauses = self._clauses(section["lines"])
        all_words = self._flat(l for c in clauses for l in c)
        if len(all_words) <= self.max_words:             # short section -> keep whole
            return [all_words]

        size = lambda lines: len(self._flat(lines))
        chunks, buf = [], []                             # buf = lines of the chunk being built

        def flush():
            nonlocal buf
            chunks.append(self._flat(buf))
            buf = self._overlap(buf)                     # carry whole lines into the next chunk

        for clause in clauses:
            if size(buf) + size(clause) <= self.max_words:   # whole clause fits -> pack it
                buf += clause
                continue
            if buf and size(clause) <= self.max_words:       # start a new chunk at the clause
                flush()
                if size(buf) + size(clause) > self.max_words:
                    buf = []
                buf += clause
                continue
            for line in clause:                              # clause too long -> cut between lines
                if buf and size(buf) + len(line) > self.max_words:
                    flush()
                    if size(buf) + len(line) > self.max_words:
                        buf = []
                buf.append(line)
        if buf and (not chunks or self._flat(buf) != chunks[-1][-size(buf):]):
            chunks.append(self._flat(buf))
        return chunks
