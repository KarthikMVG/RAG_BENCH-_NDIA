"""
RAGAS evaluation wrapper (RAGAS 0.2.x).

Computes 4 metrics over a list of records:
- faithfulness:        is the answer grounded in retrieved context?
- answer_relevancy:    does the answer address the question?
- context_recall:      does context cover the ground truth?
- context_precision:   how much of the context is relevant?

IMPORTANT — Judge models:
RAGAS uses an LLM + an embedding model internally to score. By default it
reaches for OpenAI. We override BOTH so no OpenAI key is needed:
  - Judge LLM:        Gemini (settings.RAGAS_JUDGE_LLM)
  - Judge embeddings: the SAME local MiniLM used for retrieval (no API cost)

Usage:
    from src.evaluator import evaluate_run
    metrics = evaluate_run(records)   # records: list of dicts
"""
from __future__ import annotations
from typing import List, Dict, Any
from config import settings


# Cache judge objects across calls (building them is slow)
_judge_llm = None
_judge_embeddings = None


def _build_judge_llm():
    """Wrap the configured judge LLM (Gemini/Groq) for RAGAS."""
    global _judge_llm
    if _judge_llm is not None:
        return _judge_llm

    from ragas.llms import LangchainLLMWrapper
    judge = settings.RAGAS_JUDGE_LLM

    if judge == "gemini":
        if not settings.GEMINI_API_KEY:
            raise EnvironmentError(
                "RAGAS_JUDGE_LLM='gemini' but GEMINI_API_KEY is missing."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.0,
        )
    elif judge == "groq":
        if not settings.GROQ_API_KEY:
            raise EnvironmentError(
                "RAGAS_JUDGE_LLM='groq' but GROQ_API_KEY is missing."
            )
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=settings.LLM_BACKENDS["groq"]["model"],
            groq_api_key=settings.GROQ_API_KEY,
            temperature=0.0,
        )
    elif judge in ("deepseek", "openai_compat"):
        if not settings.DEEPSEEK_API_KEY:
            raise EnvironmentError(
                "RAGAS_JUDGE_LLM='deepseek' but DEEPSEEK_API_KEY is missing."
            )
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.LLM_BACKENDS["deepseek"]["model"],
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.LLM_BACKENDS["deepseek"].get("base_url", "https://api.deepseek.com"),
            temperature=0.0,
        )
    else:
        raise ValueError(
            f"Unsupported RAGAS_JUDGE_LLM='{judge}'. Use 'gemini', 'groq', or 'deepseek'."
        )

    _judge_llm = LangchainLLMWrapper(llm)
    return _judge_llm


def _build_judge_embeddings():
    """
    Wrap a LOCAL sentence-transformer as the judge embedding model.
    Reuses settings.EMBEDDING_MODEL (already downloaded for retrieval) so
    answer_relevancy / context_precision need no embedding API.
    """
    global _judge_embeddings
    if _judge_embeddings is not None:
        return _judge_embeddings

    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_huggingface import HuggingFaceEmbeddings

    hf = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    _judge_embeddings = LangchainEmbeddingsWrapper(hf)
    return _judge_embeddings


def evaluate_run(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Args:
        records: [{"question": str, "answer": str,
                   "contexts": list[str], "ground_truth": str}, ...]
    Returns:
        {metric_name: mean_score} for the 4 RAGAS metrics.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness, answer_relevancy,
        context_recall, context_precision,
    )

    # Defensive normalization — RAGAS errors on missing/None fields
    safe = []
    for r in records:
        contexts = r.get("contexts", []) or []
        # contexts must be a list of strings
        if isinstance(contexts, str):
            contexts = [contexts]
        safe.append({
            "question":     r.get("question", "") or "",
            "answer":       r.get("answer", "") or "",
            "contexts":     [str(c) for c in contexts],
            "ground_truth": r.get("ground_truth", "") or "",
        })

    ds = Dataset.from_list(safe)
    metrics = [faithfulness, answer_relevancy, context_recall, context_precision]

    judge_llm = _build_judge_llm()
    judge_emb = _build_judge_embeddings()

    result = evaluate(
        dataset=ds,
        metrics=metrics,
        llm=judge_llm,           # <- overrides OpenAI default
        embeddings=judge_emb,    # <- local, no API cost
    )

    df = result.to_pandas()

    # RAGAS column names match the metric names; guard with .get-style access
    def _mean(col: str) -> float:
        return float(df[col].mean()) if col in df.columns else float("nan")

    return {
        "faithfulness":      _mean("faithfulness"),
        "answer_relevancy":  _mean("answer_relevancy"),
        "context_recall":    _mean("context_recall"),
        "context_precision": _mean("context_precision"),
    }


# ─────────────────────── Smoke test ──────────────────────────────────────────

if __name__ == "__main__":
    demo = [{
        "question": "What is the IT Act 2000?",
        "answer": ("The Information Technology Act, 2000 is an Indian law on "
                   "cybercrime and electronic commerce, enacted in 2000."),
        "contexts": [
            "The Information Technology Act, 2000 received presidential assent on 9th June 2000.",
            "It deals with cybercrime and electronic commerce in India.",
        ],
        "ground_truth": ("The IT Act, 2000 is the primary Indian law on electronic "
                         "commerce and cybercrime, passed in 2000."),
    }]

    print(f"Judge LLM: {settings.RAGAS_JUDGE_LLM} | "
          f"Judge embeddings: {settings.EMBEDDING_MODEL} (local)\n")

    if settings.RAGAS_JUDGE_LLM == "gemini" and not settings.GEMINI_API_KEY:
        print("Skipping smoke test — GEMINI_API_KEY not set.")
    elif settings.RAGAS_JUDGE_LLM == "groq" and not settings.GROQ_API_KEY:
        print("Skipping smoke test — GROQ_API_KEY not set.")
    else:
        print(evaluate_run(demo))
