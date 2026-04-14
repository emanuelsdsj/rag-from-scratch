"""
RAG pipeline — retrieval + generation tied together.

This is where retrieval meets the LLM. The pipeline:
1. Retrieves the top-K chunks relevant to the question
2. Builds a prompt that includes those chunks as context
3. Sends the prompt to the LLM
4. Returns the answer along with the sources used

The LLM is injected as a callable so you can use any provider
(Anthropic, OpenAI, local Ollama, whatever).

Why inject it? Because the pipeline shouldn't care which model you use.
It just builds the prompt and calls the function. Swap the LLM without
touching anything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .retriever import Retriever
from .store import SearchResult


LLMFn = Callable[[str], str]  # takes a prompt, returns a completion


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[SearchResult]
    prompt: str  # the full prompt sent to the LLM — useful for debugging

    def __repr__(self) -> str:
        return (
            f"RAGResponse(\n"
            f"  question={self.question!r},\n"
            f"  answer={self.answer[:100]!r}...,\n"
            f"  sources={len(self.sources)} chunks\n"
            f")"
        )


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Example:
        import anthropic

        client = anthropic.Anthropic()

        def llm(prompt: str) -> str:
            msg = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text

        pipeline = RAGPipeline(retriever=retriever, llm=llm)
        pipeline.index(documents)
        response = pipeline.query("What is X?")
        print(response.answer)
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMFn,
        top_k: int = 5,
        max_context_chars: int = 8000,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def index(self, documents: list[str], metadata: list[dict] | None = None):
        """Pass-through to retriever.index()."""
        return self.retriever.index(documents, metadata=metadata)

    def query(self, question: str, top_k: int | None = None) -> RAGResponse:
        """Retrieve relevant chunks and generate an answer."""
        k = top_k or self.top_k
        sources = self.retriever.retrieve(question, top_k=k)
        prompt = self._build_prompt(question, sources)
        answer = self.llm(prompt)

        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            prompt=prompt,
        )

    def _build_prompt(self, question: str, sources: list[SearchResult]) -> str:
        """
        Build the prompt that gets sent to the LLM.

        This is the part LangChain hides behind PromptTemplate — it's literally
        just string formatting. The context window is limited, so we truncate
        if the retrieved chunks would exceed max_context_chars.
        """
        context_parts = []
        total_chars = 0

        for result in sources:
            chunk_text = result.document.text
            meta = result.document.metadata

            # Build a source label from metadata if available
            source_label = meta.get("source", f"chunk {result.rank}")
            if "page" in meta:
                source_label += f" (page {meta['page']})"

            entry = f"[Source: {source_label}]\n{chunk_text}"

            if total_chars + len(entry) > self.max_context_chars:
                # Truncate this chunk to fit
                remaining = self.max_context_chars - total_chars
                if remaining > 200:  # only include if there's enough room to be useful
                    entry = entry[:remaining] + "..."
                    context_parts.append(entry)
                break

            context_parts.append(entry)
            total_chars += len(entry)

        context = "\n\n---\n\n".join(context_parts)

        return f"""Answer the question based on the context below.
If the context doesn't contain enough information to answer, say so clearly.
Don't make up information that isn't in the context.

Context:
{context}

Question: {question}

Answer:"""
