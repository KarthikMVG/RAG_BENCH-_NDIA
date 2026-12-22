"""
Adaptive Pipeline Optimization Module for RAG-Bench India.
Fulfills Form 2 Patent Specification, Figures 2 & 3:
"Adaptive Pipeline Optimization Module: Monitor evaluation metrics and compare
with thresholds. When metrics fall below threshold values, automatically select
an alternative pipeline configuration, modify one or more components, and
regenerate the response using the updated configuration."
"""
from __future__ import annotations
from typing import Dict, Any, List, Optional
from config import settings
from src.pipeline import RAGPipeline


class AdaptivePipelineOptimizer:
    """
    Monitors response quality and dynamically reconfigures the RAG pipeline
    if confidence or verification fails.
    """
    def __init__(
        self,
        default_chunking: str = "semantic",
        default_retriever: str = "faiss",
        default_llm: str = "gemini",
    ):
        self.default_chunking = default_chunking
        self.default_retriever = default_retriever
        self.default_llm = default_llm
        self.active_pipeline: Optional[RAGPipeline] = None

    def execute_with_fallback(
        self,
        corpus_text: str,
        question: str,
        doc_id: str = "corpus",
        k: int = settings.TOP_K,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """
        Executes query on default configuration, checks verification,
        and adapts configuration if hallucination is detected or answer is empty.
        """
        candidate_configs = [
            (self.default_chunking, self.default_retriever, self.default_llm),
            ("fixed", "faiss", self.default_llm),
            ("fixed", "bm25", "groq"),
        ]

        attempt_log = []
        for chunking, retriever, llm in candidate_configs[:max_retries + 1]:
            pipe = RAGPipeline(chunking=chunking, retriever=retriever, llm=llm)
            pipe.index(corpus_text, doc_id=doc_id)
            res = pipe.query(question, k=k, verify=True)

            attempt_log.append({
                "config": f"{chunking}__{retriever}__{llm}",
                "answer": res["answer"],
                "verified_answer": res.get("verified_answer", res["answer"]),
                "is_hallucinated": res.get("verification", {}).get("is_hallucinated", False),
            })

            # If answer is non-empty and verified without hallucination, return it
            if res["answer"].strip() and not res.get("verification", {}).get("is_hallucinated", False):
                return {
                    "final_answer": res.get("verified_answer", res["answer"]),
                    "successful_config": f"{chunking}__{retriever}__{llm}",
                    "attempts": attempt_log,
                    "reconfigured": len(attempt_log) > 1,
                }

        # Return best attempt
        best = attempt_log[0]
        return {
            "final_answer": best.get("verified_answer", best["answer"]),
            "successful_config": best["config"],
            "attempts": attempt_log,
            "reconfigured": True,
        }
