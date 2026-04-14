"""
Text chunking — splitting documents into pieces the LLM can digest.

Chunking is one of those things that looks trivial until you realize
how much it affects retrieval quality. Too small and you lose context.
Too large and you waste tokens sending irrelevant text to the model.

Three strategies here, ordered by sophistication:

1. Fixed-size:   dumbest, but surprisingly ok for uniform text
2. Paragraph:    respects natural document structure
3. Sentence:     most granular, good for dense technical text

All of them support overlap — repeating a few tokens/sentences between
consecutive chunks so context isn't lost at boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    index: int               # position in the chunk sequence
    start_char: int          # character offset in the original text
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return f"Chunk(index={self.index}, chars={len(self.text)}, text={preview!r}...)"


def chunk_fixed(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Split text into fixed-size character chunks with optional overlap.

    Overlap makes consecutive chunks share some content, reducing the chance
    of cutting a sentence right at the boundary and losing the context.

    Simple but effective for homogeneous text (logs, tabular data, code).
    Falls apart when sentences are much longer than chunk_size.
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    index = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(Chunk(text=chunk_text, index=index, start_char=start))
            index += 1

        if end >= len(text):
            break

        # Step forward by chunk_size minus overlap
        start += chunk_size - overlap

    return chunks


def chunk_by_paragraph(
    text: str,
    max_size: int = 1000,
    overlap_paragraphs: int = 0,
) -> list[Chunk]:
    """
    Split on blank lines, then merge small paragraphs up to max_size.

    This is usually the best default for articles, documentation, READMEs —
    anything written by humans with natural paragraph breaks.

    overlap_paragraphs: include N paragraphs from the previous chunk at the start
    of the next one (helps with paragraphs that refer back to the previous one).
    """
    if not text.strip():
        return []

    # Split on one or more blank lines
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Merge short paragraphs into chunks up to max_size
    chunks = []
    current_parts: list[str] = []
    current_size = 0
    current_start = 0
    char_offset = 0

    for para in raw_paragraphs:
        if current_size + len(para) > max_size and current_parts:
            chunk_text = "\n\n".join(current_parts)
            chunks.append(Chunk(text=chunk_text, index=len(chunks), start_char=current_start))

            # Keep last N paragraphs for overlap
            if overlap_paragraphs > 0:
                current_parts = current_parts[-overlap_paragraphs:]
                current_size = sum(len(p) for p in current_parts)
            else:
                current_parts = []
                current_size = 0
            current_start = char_offset

        current_parts.append(para)
        current_size += len(para)
        char_offset += len(para)

    if current_parts:
        chunk_text = "\n\n".join(current_parts)
        chunks.append(Chunk(text=chunk_text, index=len(chunks), start_char=current_start))

    return chunks


def chunk_sentences(
    text: str,
    target_size: int = 400,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """
    Split into sentences, then group them until reaching target_size.

    Best for dense text where every sentence matters (academic papers,
    legal documents, technical specs). The overlap_sentences parameter
    carries the last N sentences into the next chunk.

    The sentence splitter here is a simple regex — it handles most cases
    but will choke on abbreviations like "Dr. Smith" or "e.g. something".
    Good enough for most real-world use.
    """
    if not text.strip():
        return []

    # Split on sentence-ending punctuation followed by whitespace + capital letter
    sentence_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    sentences = [s.strip() for s in sentence_pattern.split(text) if s.strip()]

    if not sentences:
        return [Chunk(text=text.strip(), index=0, start_char=0)]

    chunks = []
    current_sentences: list[str] = []
    current_size = 0
    start_char = 0

    for sentence in sentences:
        # If adding this sentence would exceed target_size, flush
        if current_size + len(sentence) > target_size and current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(Chunk(text=chunk_text, index=len(chunks), start_char=start_char))

            # Carry over the last N sentences as overlap
            current_sentences = current_sentences[-overlap_sentences:] if overlap_sentences else []
            current_size = sum(len(s) for s in current_sentences)
            start_char += len(chunk_text)

        current_sentences.append(sentence)
        current_size += len(sentence)

    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(Chunk(text=chunk_text, index=len(chunks), start_char=start_char))

    return chunks
