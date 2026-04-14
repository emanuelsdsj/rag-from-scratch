import math
import json
import tempfile
from pathlib import Path

import pytest

from rag.store import VectorStore, Document, SearchResult, cosine_similarity


def make_doc(text: str, vector: list[float], **metadata) -> Document:
    return Document(text=text, vector=vector, metadata=metadata)


# Simple 2D vectors for easy reasoning about similarity
V_RIGHT  = [1.0, 0.0]   # points right
V_UP     = [0.0, 1.0]   # points up (perpendicular to right)
V_DIAG   = [0.7, 0.7]   # diagonal (similar to both)
V_LEFT   = [-1.0, 0.0]  # opposite of right


class TestCosineSimilarity:
    def test_identical_vectors(self):
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)

    def test_perpendicular_vectors(self):
        assert cosine_similarity(V_RIGHT, V_UP) == pytest.approx(0.0, abs=1e-9)

    def test_opposite_vectors(self):
        assert cosine_similarity(V_RIGHT, V_LEFT) == pytest.approx(-1.0)

    def test_diagonal_is_similar_to_both(self):
        sim_right = cosine_similarity(V_DIAG, V_RIGHT)
        sim_up    = cosine_similarity(V_DIAG, V_UP)
        assert sim_right > 0.5
        assert sim_up    > 0.5

    def test_zero_vector_returns_zero(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_magnitude_invariant(self):
        # Scaling a vector shouldn't change cosine similarity
        a = [1.0, 2.0]
        b = [2.0, 4.0]  # same direction, double magnitude
        assert cosine_similarity(a, b) == pytest.approx(1.0)


class TestVectorStore:
    def test_add_and_count(self):
        store = VectorStore()
        store.add(make_doc("hello", [1.0, 0.0]))
        store.add(make_doc("world", [0.0, 1.0]))
        assert store.count() == 2

    def test_get_by_id(self):
        store = VectorStore()
        doc = make_doc("hello", [1.0, 0.0])
        store.add(doc)
        assert store.get(doc.id) is doc

    def test_get_missing_returns_none(self):
        store = VectorStore()
        assert store.get("nonexistent") is None

    def test_delete(self):
        store = VectorStore()
        doc = make_doc("hello", [1.0, 0.0])
        store.add(doc)
        assert store.delete(doc.id) is True
        assert store.count() == 0
        assert store.delete(doc.id) is False

    def test_search_returns_most_similar(self):
        store = VectorStore()
        doc_right = make_doc("points right", V_RIGHT)
        doc_up    = make_doc("points up",    V_UP)
        store.add_many([doc_right, doc_up])

        results = store.search(V_RIGHT, top_k=2)
        assert results[0].document.id == doc_right.id
        assert results[0].score > results[1].score

    def test_search_top_k_limits_results(self):
        store = VectorStore()
        for i in range(10):
            store.add(make_doc(f"doc {i}", [float(i), 0.0]))
        results = store.search([1.0, 0.0], top_k=3)
        assert len(results) == 3

    def test_search_ranks_are_sequential(self):
        store = VectorStore()
        store.add_many([
            make_doc("a", V_RIGHT),
            make_doc("b", V_UP),
            make_doc("c", V_DIAG),
        ])
        results = store.search(V_RIGHT, top_k=3)
        assert [r.rank for r in results] == [1, 2, 3]

    def test_search_empty_store(self):
        store = VectorStore()
        assert store.search([1.0, 0.0]) == []

    def test_numpy_search_matches_python_search(self):
        store = VectorStore()
        import random
        random.seed(42)
        for i in range(20):
            vec = [random.uniform(-1, 1) for _ in range(8)]
            store.add(make_doc(f"doc {i}", vec))

        query = [random.uniform(-1, 1) for _ in range(8)]
        py_results  = store.search(query, top_k=5)
        np_results  = store.search_numpy(query, top_k=5)

        py_ids = [r.document.id for r in py_results]
        np_ids = [r.document.id for r in np_results]
        assert py_ids == np_ids

    def test_save_and_load(self, tmp_path):
        store = VectorStore()
        store.add(make_doc("doc a", [1.0, 0.0], source="test"))
        store.add(make_doc("doc b", [0.0, 1.0]))

        path = tmp_path / "store.json"
        store.save(path)

        loaded = VectorStore.from_file(path)
        assert loaded.count() == 2

        ids = {doc.id for doc in [store.get(d) for d in store._docs]}
        for doc_id in store._docs:
            loaded_doc = loaded.get(doc_id)
            assert loaded_doc is not None
            assert loaded_doc.text == store.get(doc_id).text

    def test_load_preserves_metadata(self, tmp_path):
        store = VectorStore()
        store.add(make_doc("hello", [1.0, 0.0], page=3, source="manual.pdf"))

        path = tmp_path / "store.json"
        store.save(path)

        loaded = VectorStore.from_file(path)
        doc = list(loaded._docs.values())[0]
        assert doc.metadata["page"] == 3
        assert doc.metadata["source"] == "manual.pdf"
