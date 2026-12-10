"""Step 1 — Ingestion: load approved Markdown sources and build citable chunks.

Design choices (documented in the presentation and report):
* Document ID = file stem, so citations like `[billing-refunds]` are stable.
* Chunks follow paragraph boundaries: a policy condition and its consequence
  usually live in the same paragraph, so we never cut mid-paragraph unless a
  paragraph exceeds `max_words`; then a sliding word window with overlap is used.
* Each chunk keeps document_id, title, position, word count and the SHA-256 of
  its source file, so any answer can be traced back and stale indexes detected.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .models import Chunk, Document


def load_documents(source_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(source_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"Expected a '# Title' first line in {path.name}")
        title = lines[0].removeprefix("# ").strip()
        body = "\n".join(lines[1:]).strip()
        if not title or not body:
            raise ValueError(f"Empty title or body in {path.name}")
        documents.append(
            Document(
                document_id=path.stem,
                title=title,
                text=body,
                path=path,
                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            )
        )
    if not documents:
        raise ValueError(f"No Markdown documents found in {source_dir}")
    return documents


def _window(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap
    out = []
    for start in range(0, len(words), step):
        piece = words[start : start + max_words]
        if piece:
            out.append(" ".join(piece))
        if start + max_words >= len(words):
            break
    return out


def chunk_documents(
    documents: list[Document], max_words: int = 90, overlap_words: int = 15
) -> list[Chunk]:
    if max_words <= 0 or not 0 <= overlap_words < max_words:
        raise ValueError("Use max_words > 0 and 0 <= overlap_words < max_words")
    chunks: list[Chunk] = []
    for doc in documents:
        paragraphs = [
            p.replace("\n", " ").strip() for p in doc.text.split("\n\n") if p.strip()
        ]
        position = 0
        for paragraph in paragraphs:
            # Sub-headings (## ...) are merged into the following paragraph.
            for passage in _window(paragraph, max_words, overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}#{position}",
                        document_id=doc.document_id,
                        title=doc.title,
                        text=passage,
                        position=position,
                        word_count=len(passage.split()),
                        source_sha256=doc.sha256,
                    )
                )
                position += 1
    return chunks


def corpus_fingerprint(documents: list[Document]) -> str:
    """Hash of every source; a changed fingerprint means the index must be rebuilt."""

    digest = hashlib.sha256()
    for d in documents:
        digest.update(d.document_id.encode())
        digest.update(d.sha256.encode())
    return digest.hexdigest()[:16]
