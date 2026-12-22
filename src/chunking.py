"""
Chunking strategies for RAG-Bench India.

Three strategies, each returns List[dict]:
    {"text": str, "doc_id": str, "chunk_index": int, "strategy": str}

Usage:
    from src.chunking import chunk_text
    chunks = chunk_text(text, strategy="semantic", doc_id="ncert_bio_ch1")
"""
from __future__ import annotations
import re
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import settings


# ─────────────────────────── helpers ────────────────────────────────────────

def _make_chunks(texts: List[str], doc_id: str, strategy: str) -> List[dict]:
    """Wrap raw text chunks into metadata dicts."""
    return [
        {"text": t, "doc_id": doc_id, "chunk_index": i, "strategy": strategy}
        for i, t in enumerate(texts)
        if t.strip()
    ]


def _split_into_sentences(text: str) -> List[str]:
    """Lightweight sentence splitter — no NLTK dependency."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if s.strip()]


# ─────────────────────── 1. Fixed-size chunking ──────────────────────────────

def fixed_size_chunk(text: str,
                     doc_id: str = "",
                     chunk_size: int = settings.FIXED_CHUNK_SIZE,
                     overlap: int = settings.FIXED_CHUNK_OVERLAP) -> List[dict]:
    """Char-based fixed-size chunks with overlap. Standard RAG baseline."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw = splitter.split_text(text)
    return _make_chunks(raw, doc_id, "fixed")


# ─────────────────────── 2. Semantic chunking ────────────────────────────────

_embedder = None  # lazy-loaded — saves RAM if strategy not used


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _embedder


def semantic_chunk(text: str,
                   doc_id: str = "",
                   percentile: float = settings.SEMANTIC_BREAKPOINT_PERCENTILE
                   ) -> List[dict]:
    """
    Group sentences into chunks at semantic similarity drop-offs.
    Boundary = consecutive-sentence cosine distance > percentile-th threshold.
    """
    import numpy as np

    sentences = _split_into_sentences(text)
    if len(sentences) <= 1:
        return _make_chunks(sentences, doc_id, "semantic")

    model = _get_embedder()
    embeddings = model.encode(sentences, show_progress_bar=False,
                              normalize_embeddings=True)

    distances = [
        1.0 - float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ]

    threshold = float(np.percentile(distances, percentile))

    raw: List[str] = []
    current: List[str] = [sentences[0]]
    for i, dist in enumerate(distances):
        if dist > threshold:
            raw.append(" ".join(current))
            current = [sentences[i + 1]]
        else:
            current.append(sentences[i + 1])
    if current:
        raw.append(" ".join(current))

    return _make_chunks(raw, doc_id, "semantic")


# ─────────────────────── 3. Proposition-based chunking ───────────────────────

def proposition_chunk(text: str,
                      doc_id: str = "",
                      max_len: int = settings.PROPOSITION_MAX_LEN) -> List[dict]:
    """
    Split text into atomic factual statements (propositions).

    Heuristic: splits on sentence boundaries then on conjunctions/punctuation
    to keep segments under max_len characters. Fast, no LLM call needed.
    For a production LLM-based decomposer see Chen et al. (2023).
    """
    sentences = _split_into_sentences(text)
    raw: List[str] = []

    for sent in sentences:
        if len(sent) <= max_len:
            raw.append(sent)
        else:
            parts = re.split(
                r"\s*[;,]\s+|\s+(?:and|but|or|because|while|whereas|although)\s+",
                sent
            )
            buf = ""
            for p in parts:
                if not p.strip():
                    continue
                if len(buf) + len(p) + 1 <= max_len:
                    buf = (buf + " " + p).strip() if buf else p
                else:
                    if buf:
                        raw.append(buf)
                    buf = p
            if buf:
                raw.append(buf)

    return _make_chunks(raw, doc_id, "proposition")


# ─────────────────────── Dispatcher ─────────────────────────────────────────

_DISPATCH = {
    "fixed":       fixed_size_chunk,
    "semantic":    semantic_chunk,
    "proposition": proposition_chunk,
}


def chunk_text(text: str, strategy: str, doc_id: str = "") -> List[dict]:
    """
    Main entry point.

    Args:
        text:     Raw document text.
        strategy: One of "fixed" | "semantic" | "proposition".
        doc_id:   Source document identifier (corpus name, filename, etc.).

    Returns:
        List of dicts: {text, doc_id, chunk_index, strategy}
    """
    if strategy not in _DISPATCH:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            f"Choose from {list(_DISPATCH.keys())}"
        )
    return _DISPATCH[strategy](text, doc_id)


# ─────────────────────── Smoke test ─────────────────────────────────────────

if __name__ == "__main__":
    sample = (
        "The Information Technology Act, 2000 was enacted by the Parliament of India. "
        "It received presidential assent on 9th June 2000. "
        "The Act extends to the whole of India. "
        "It applies even to offences committed outside India by any person. "
        "The Act amended the Indian Penal Code, 1860 and the Indian Evidence Act, 1872. "
        "It was a landmark legislation for electronic commerce in India."
    )

    for strategy in settings.CHUNKING_STRATEGIES:
        chunks = chunk_text(sample, strategy=strategy, doc_id="it_act_2000")
        print(f"\n--- {strategy.upper()} ({len(chunks)} chunks) ---")
        for c in chunks:
            preview = c["text"][:80].replace("\n", " ")
            print(f"  [{c['chunk_index']}] doc={c['doc_id']} | {preview}...")
