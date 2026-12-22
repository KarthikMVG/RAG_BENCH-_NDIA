"""
Retrieval modules for RAG-Bench India.

Two retrievers, both expose .build(chunks) and .search(query, k):
- BM25Retriever:   sparse,  BM25 scoring via bm25s
- FAISSRetriever:  dense,   sentence-transformer + FAISS cosine

Both accept List[dict] from chunking.py (each dict has at minimum a "text" key)
and return List[dict] so metadata (doc_id, chunk_index, strategy) is preserved
all the way through to the evaluator.

Usage:
    from src.retrieval import get_retriever
    r = get_retriever("faiss")
    r.build(chunks)          # chunks = output of chunk_text()
    results = r.search("What is intermediary?", k=5)
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List
import numpy as np
from config import settings


class BaseRetriever(ABC):
    """Common interface — swap retrievers transparently in the pipeline."""
    name: str = "base"

    @abstractmethod
    def build(self, chunks: List[dict]) -> None:
        """Index a list of chunk dicts produced by chunking.chunk_text()."""
        ...

    @abstractmethod
    def search(self, query: str, k: int = settings.TOP_K) -> List[dict]:
        """Return top-k chunk dicts, highest relevance first."""
        ...


# ─────────────────────── BM25 sparse ────────────────────────────────────────

class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self):
        self._retriever = None
        self._chunks: List[dict] = []

    def build(self, chunks: List[dict]) -> None:
        import bm25s
        self._chunks = chunks
        texts = [c["text"] for c in chunks]          # extract strings for indexing
        tokenized = bm25s.tokenize(texts, stopwords="en")
        self._retriever = bm25s.BM25()
        self._retriever.index(tokenized)

    def search(self, query: str, k: int = settings.TOP_K) -> List[dict]:
        import bm25s
        if self._retriever is None:
            raise RuntimeError("Call .build(chunks) before .search().")
        query_tokens = bm25s.tokenize(query, stopwords="en")
        results, _scores = self._retriever.retrieve(
            query_tokens, k=min(k, len(self._chunks))
        )
        return [self._chunks[idx] for idx in results[0]]


# ─────────────────────── FAISS dense ────────────────────────────────────────

class FAISSRetriever(BaseRetriever):
    name = "faiss"

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        self.model_name = model_name
        self._embedder = None
        self._index = None
        self._chunks: List[dict] = []

    def _load_model(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model_name)

    def build(self, chunks: List[dict]) -> None:
        import faiss
        self._load_model()
        self._chunks = chunks
        texts = [c["text"] for c in chunks]          # extract strings for embedding
        embeddings = self._embedder.encode(
            texts, show_progress_bar=False, normalize_embeddings=True
        ).astype(np.float32)
        # IndexFlatIP on normalized vectors == cosine similarity
        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)

    def search(self, query: str, k: int = settings.TOP_K) -> List[dict]:
        if self._index is None:
            raise RuntimeError("Call .build(chunks) before .search().")
        self._load_model()
        q_emb = self._embedder.encode(
            [query], show_progress_bar=False, normalize_embeddings=True
        ).astype(np.float32)
        _scores, indices = self._index.search(q_emb, min(k, len(self._chunks)))
        return [self._chunks[idx] for idx in indices[0] if idx >= 0]


# ─────────────────────── Hybrid dense + sparse ───────────────────────────────

class HybridRetriever(BaseRetriever):
    name = "hybrid"

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        self.bm25 = BM25Retriever()
        self.faiss = FAISSRetriever(model_name=model_name)
        self._chunks: List[dict] = []

    def build(self, chunks: List[dict]) -> None:
        self._chunks = chunks
        self.bm25.build(chunks)
        self.faiss.build(chunks)

    def search(self, query: str, k: int = settings.TOP_K) -> List[dict]:
        faiss_hits = self.faiss.search(query, k=k)
        bm25_hits = self.bm25.search(query, k=k)

        # Merge with reciprocal rank interleaving & text deduplication
        merged: List[dict] = []
        seen_texts = set()

        max_len = max(len(faiss_hits), len(bm25_hits))
        for i in range(max_len):
            if i < len(faiss_hits):
                t = (faiss_hits[i].get("text") or "").strip()
                if t and t not in seen_texts:
                    seen_texts.add(t)
                    merged.append(faiss_hits[i])
            if i < len(bm25_hits):
                t = (bm25_hits[i].get("text") or "").strip()
                if t and t not in seen_texts:
                    seen_texts.add(t)
                    merged.append(bm25_hits[i])

        return merged[:k]


# ─────────────────────── Factory ────────────────────────────────────────────

def get_retriever(name: str) -> BaseRetriever:
    """Return a fresh retriever instance. name must be in settings.RETRIEVERS or 'hybrid'."""
    name = name.lower()
    if name == "bm25":
        return BM25Retriever()
    if name == "faiss":
        return FAISSRetriever()
    if name == "hybrid":
        return HybridRetriever()
    raise ValueError(
        f"Unknown retriever: '{name}'. Choose from {settings.RETRIEVERS} or 'hybrid'"
    )



# ─────────────────────── Smoke test ─────────────────────────────────────────

if __name__ == "__main__":
    from src.chunking import chunk_text

    sample_text = (
        "The Information Technology Act, 2000 received presidential assent on 9th June 2000. "
        "An intermediary includes ISPs, search engines, and online payment sites. "
        "PMGDISHA trained 6.39 crore individuals in rural India by March 2024. "
        "Pink stem borer is more common in rice-wheat cropping system with zero tillage. "
        "Carbon's tetravalency and catenation enable a vast number of organic compounds."
    )
    query = "What is an intermediary under the IT Act?"

    # Build chunks the same way the pipeline will
    chunks = chunk_text(sample_text, strategy="fixed", doc_id="smoke_test")

    for name in settings.RETRIEVERS:
        print(f"\n--- {name.upper()} ---")
        r = get_retriever(name)
        r.build(chunks)
        results = r.search(query, k=2)
        for i, res in enumerate(results):
            print(f"  [{i}] doc={res['doc_id']} chunk={res['chunk_index']}")
            print(f"       {res['text'][:80]}...")
