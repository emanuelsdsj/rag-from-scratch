# rag-from-scratch

RAG (Retrieval-Augmented Generation) implemented without frameworks. Just Python, the OpenAI embeddings API, and manual vector search.

I built this to understand what LangChain and LlamaIndex are actually doing. Turns out it's not that complicated — the abstractions just hide a few hundred lines of straightforward code. Knowing what's underneath makes it much easier to debug when retrieval quality is bad (and it will be).

## How RAG works

Two phases:

**Indexing** (once, at setup time):
```
documents → chunking → embeddings → stored in vector store
```

**Querying** (on every question):
```
question → embedding → find similar chunks → build prompt → LLM answers
```

The retrieval step is the whole point: instead of sending your entire knowledge base to the LLM (won't fit), you find the specific chunks that are likely relevant and send only those.

## What's in here

```
rag/
├── chunker.py    # splitting documents into pieces
├── embedder.py   # turning text into vectors (OpenAI API + cache + fake for tests)
├── store.py      # storing vectors and searching by cosine similarity
├── retriever.py  # wires chunker + embedder + store together
└── pipeline.py   # retrieval + prompt building + LLM call

examples/
└── quickstart.py  # end-to-end example with real APIs
```

## The actual math (it's just this)

```python
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x * x for x in a) ** 0.5
    mag_b = sum(x * x for x in b) ** 0.5
    return dot / (mag_a * mag_b)
```

That's it. Search is a loop that scores every stored chunk against the query vector and returns the top-K. LangChain calls this a "vector store retriever" and puts six classes around it.

## Running

```bash
pip install -e ".[dev]"
pytest  # no API keys needed, uses FakeEmbedder
```

For the real example:
```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
python examples/quickstart.py
```

## Plugging in your own pieces

Everything is injected — swap any piece without touching the others:

```python
from rag.chunker import chunk_sentences   # or chunk_fixed, or your own function
from rag.embedder import OpenAIEmbedder, CachedEmbedder, FakeEmbedder
from rag.store import VectorStore
from rag.retriever import Retriever
from rag.pipeline import RAGPipeline

# Wrap with cache so you don't re-embed the same text twice
embedder = CachedEmbedder(OpenAIEmbedder(), cache_path=".cache.json")

retriever = Retriever(
    embedder=embedder,
    store=VectorStore(),
    chunker=lambda text: chunk_sentences(text, target_size=400),
)

def my_llm(prompt: str) -> str:
    # Use whatever model you want here
    ...

pipeline = RAGPipeline(retriever=retriever, llm=my_llm, top_k=5)
pipeline.index(my_documents, metadata=[{"source": "doc.pdf"}])
response = pipeline.query("What does the document say about X?")
print(response.answer)
```

## What LangChain is hiding

- `TextSplitter` → `chunker.py` (~80 lines)
- `OpenAIEmbeddings` → `embedder.py` (~40 lines for the actual API call)
- `Chroma` / `FAISS` → `store.py` (~60 lines for the search logic)
- `RetrievalQA` → `pipeline.py` (~50 lines)
- `PromptTemplate` → f-string in `_build_prompt()`

That's not a criticism of LangChain — the abstractions make sense when you're building something production-grade. But if you're debugging why your RAG answers are wrong, reading this code is easier than reading theirs.

## Why retrieval quality matters more than the LLM

If you send the wrong chunks, the LLM will either make something up or say it doesn't know. The model is not the bottleneck for most RAG failures — bad chunking or bad embeddings are. Things worth tuning:

- **Chunk size**: smaller chunks = more precise retrieval, less context per chunk. Start at 400-600 chars.
- **Overlap**: helps when the answer spans a chunk boundary. Start at 10-20% of chunk size.
- **top_k**: how many chunks to include. More context = higher chance of including the right info, but more noise and token cost.
- **Embedding model**: `text-embedding-3-small` is good. `text-embedding-3-large` helps for technical/domain-specific text.
