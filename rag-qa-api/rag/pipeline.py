"""Retrieve, then answer."""

import os
from pathlib import Path

import numpy as np

from rag import generator
from rag.chunking import load_folder
from rag.retrieval import BM25, CharTfidf, Dense, Hybrid

DOCS = Path(__file__).resolve().parents[1] / "docs"
NOT_FOUND = "I couldn't find this in the documents."


class Assistant:
    def __init__(self, folder: Path = DOCS, use_dense: bool | None = None):
        self.chunks = load_folder(folder)
        if not self.chunks:
            raise ValueError(f"no markdown content found in {folder}")
        if use_dense is None:
            use_dense = os.getenv("RAG_DENSE") == "1"
        self.keywords = BM25(self.chunks)
        parts = [self.keywords, CharTfidf(self.chunks)]
        if use_dense:
            parts.append(Dense(self.chunks))
        self.use_dense = use_dense
        self.retriever = Hybrid(parts)

    def retrieve(self, question: str, top_k: int = 3):
        order = np.argsort(-self.retriever.scores(question), kind="stable")[:top_k]
        return [self.chunks[i] for i in order]

    def ask(self, question: str, top_k: int = 3) -> dict:
        # With keyword search only, no shared word means we have nothing to answer from.
        if not self.use_dense and not self.keywords.scores(question).any():
            return {"answer": NOT_FOUND, "mode": "no-match", "sources": []}
        chunks = self.retrieve(question, top_k)
        if generator.llm_configured():
            answer, mode = generator.generate(question, chunks), "llm"
        else:
            answer, mode = chunks[0].text, "extractive"
        sources = [{"id": i, "file": c.source, "section": c.title} for i, c in enumerate(chunks, 1)]
        return {"answer": answer, "mode": mode, "sources": sources}
