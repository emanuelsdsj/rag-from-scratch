from rag.chunker import chunk_fixed, chunk_by_paragraph, chunk_sentences, Chunk

LONG_TEXT = " ".join([f"Word{i}" for i in range(200)])  # 200 words, ~1200 chars

PARAGRAPH_TEXT = """
First paragraph with some content about topic A.
It has multiple sentences and continues for a while.

Second paragraph talks about topic B.
This one is also multi-sentence.

Third paragraph wraps things up.
Short one.

Fourth paragraph with more detail on topic A again.
""".strip()

SENTENCE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "A journey of a thousand miles begins with a single step. "
    "To be or not to be, that is the question. "
    "All that glitters is not gold. "
    "The only way to do great work is to love what you do. "
    "In the beginning was the Word, and the Word was with God. "
    "It was the best of times, it was the worst of times. "
    "Call me Ishmael."
)


class TestChunkFixed:
    def test_returns_chunks(self):
        chunks = chunk_fixed(LONG_TEXT, chunk_size=200)
        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_size_respected(self):
        chunks = chunk_fixed(LONG_TEXT, chunk_size=100, overlap=0)
        for chunk in chunks[:-1]:
            assert len(chunk.text) <= 110  # small tolerance for strip()

    def test_overlap_creates_more_chunks(self):
        no_overlap = chunk_fixed(LONG_TEXT, chunk_size=200, overlap=0)
        with_overlap = chunk_fixed(LONG_TEXT, chunk_size=200, overlap=50)
        assert len(with_overlap) >= len(no_overlap)

    def test_indices_are_sequential(self):
        chunks = chunk_fixed(LONG_TEXT, chunk_size=200)
        assert [c.index for c in chunks] == list(range(len(chunks)))

    def test_empty_text(self):
        assert chunk_fixed("") == []
        assert chunk_fixed("   ") == []

    def test_text_shorter_than_chunk_size(self):
        chunks = chunk_fixed("Hello world", chunk_size=500)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world"


class TestChunkByParagraph:
    def test_splits_on_blank_lines(self):
        chunks = chunk_by_paragraph(PARAGRAPH_TEXT, max_size=2000)
        # All text should end up in one chunk since it's small
        assert len(chunks) >= 1

    def test_merges_small_paragraphs(self):
        # With a large max_size, should merge all into fewer chunks
        chunks_large = chunk_by_paragraph(PARAGRAPH_TEXT, max_size=5000)
        chunks_small = chunk_by_paragraph(PARAGRAPH_TEXT, max_size=80)
        assert len(chunks_large) <= len(chunks_small)

    def test_no_empty_chunks(self):
        chunks = chunk_by_paragraph(PARAGRAPH_TEXT)
        assert all(c.text.strip() for c in chunks)

    def test_empty_text(self):
        assert chunk_by_paragraph("") == []

    def test_single_paragraph(self):
        chunks = chunk_by_paragraph("Just one paragraph here.")
        assert len(chunks) == 1


class TestChunkSentences:
    def test_splits_into_multiple_chunks(self):
        chunks = chunk_sentences(SENTENCE_TEXT, target_size=100)
        assert len(chunks) > 1

    def test_no_empty_chunks(self):
        chunks = chunk_sentences(SENTENCE_TEXT, target_size=100)
        assert all(c.text.strip() for c in chunks)

    def test_overlap_carries_sentences(self):
        chunks_no_overlap = chunk_sentences(SENTENCE_TEXT, target_size=150, overlap_sentences=0)
        chunks_overlap = chunk_sentences(SENTENCE_TEXT, target_size=150, overlap_sentences=1)
        # Overlap should create more chunks or at least not fewer
        assert len(chunks_overlap) >= len(chunks_no_overlap)

    def test_empty_text(self):
        assert chunk_sentences("") == []

    def test_single_sentence(self):
        chunks = chunk_sentences("Just one sentence here.")
        assert len(chunks) == 1

    def test_indices_sequential(self):
        chunks = chunk_sentences(SENTENCE_TEXT, target_size=100)
        assert [c.index for c in chunks] == list(range(len(chunks)))
