"""
Smart Auto-Pilot Query Router for RAG-Bench India.
Analyzes query syntax, lexical patterns, statutory references, and domain context
to dynamically select and apply the Pareto-optimal RAG pipeline configuration tuple.
"""
from __future__ import annotations
import re
from typing import Dict, Any


def route_query_configuration(query: str, current_source_mode: str = "Native Benchmark Corpora") -> Dict[str, Any]:
    r"""
    Examines query syntax and domain keywords to select the Pareto-optimal configuration.

    Rules:
    1. Exact statutory clauses or penalty inquiries (regex r"section\s+\d+", numeric fines)
       -> proposition + hybrid + gemini
    2. Agronomic symptoms or disease diagnosis (crop, borer, pest, rust, NPK, fertilizer)
       -> semantic + faiss + gemini
    3. Tabular policies or government welfare thresholds (PM-KISAN, RTI, DigiLocker, subsidies)
       -> fixed + hybrid + gemini
    4. Temporal or real-time inquiries (today, 2026, latest, current, price, news)
       -> Live Web Search + gemini
    5. Fallback: Pareto-optimal all-round pipeline
       -> proposition + faiss + gemini

    Returns:
        {
            "chunking": "fixed" | "semantic" | "proposition",
            "retriever": "faiss" | "bm25" | "hybrid",
            "llm": "gemini" | "groq" | "deepseek",
            "source_mode": str,
            "detected_domain": str,
            "rationale": str
        }
    """
    q = query.strip()
    q_lower = q.lower()

    # 1. Temporal / Real-Time Inquiries -> Route to Live Web Search & Scraping
    temporal_patterns = [
        r"\b(today|now|202[5-9]|latest|current|recently|recent|live|breaking|price of|weather|stock|score)\b",
        r"\b(who is the current|what is the price|who won|election)\b",
    ]
    if any(re.search(pat, q_lower) for pat in temporal_patterns) and current_source_mode != "Upload Custom Document / Screenshot":
        return {
            "chunking": "fixed",
            "retriever": "faiss",
            "llm": "gemini",
            "source_mode": "Live Web Search & Scraping",
            "detected_domain": "Real-Time / Live Web",
            "rationale": (
                "Detected temporal or real-time query requiring live web ingestion. "
                "Routed to Live Web Scraping + FAISS indexing with Google Gemini 3.1 Flash-Lite "
                "for sub-second synthesis and factual grounding."
            ),
        }

    # 2. Statutory Clauses, Acts, Sections, or Penalty Inquiries -> Legal Framework
    statutory_patterns = [
        r"\bsection\s+\d+[a-z]?\b",
        r"\bact\s*,?\s*(?:19\d\d|20\d\d)\b",
        r"\b(penalt(?:y|ies)|fine of|punishment|imprisonment|contravention|adjudicating officer|cyber appellate|decryption|safe harbour|intermediary)\b",
        r"\b(bns|ipc|crpc|it act|rent act|consumer protection act|shreya singhal|constitution|article\s+\d+)\b",
        r"\b(court|tribunal|jurisdiction|offence|offense|cognizable|eviction|tenant)\b",
    ]
    if any(re.search(pat, q_lower) for pat in statutory_patterns):
        return {
            "chunking": "proposition",
            "retriever": "hybrid",
            "llm": "gemini",
            "source_mode": current_source_mode,
            "detected_domain": "Legal & Statutory Framework",
            "rationale": (
                "Detected statutory section/penalty inquiry. "
                "Proposition chunking isolates individual legal clauses to prevent cross-section bleeding, "
                "while Hybrid retrieval (BM25 + FAISS) pairs exact section keyword matching with semantic intent."
            ),
        }

    # 3. Agronomic Symptoms, Crop Management & Disease Diagnosis -> Agricultural Domain
    agri_patterns = [
        r"\b(pink stem borer|yellow rust|stem borer|blight|pest|fungus|disease|containment)\b",
        r"\b(wheat|paddy|rice|sugarcane|pulses|cotton|mustard|kharif|rabi|zaid)\b",
        r"\b(npk|fertilizer|nitrogen|phosphorus|potassium|dosage|sowing|harvest|agronomy|soil health)\b",
        r"\b(crop|infestation|insecticide|pesticide|fungicide|chlorpyriphos|monocrotophos)\b",
    ]
    if any(re.search(pat, q_lower) for pat in agri_patterns):
        return {
            "chunking": "semantic",
            "retriever": "faiss",
            "llm": "gemini",
            "source_mode": current_source_mode,
            "detected_domain": "Agriculture & Agronomy",
            "rationale": (
                "Detected agronomic symptom or crop management inquiry. "
                "Semantic chunking preserves multi-sentence symptom-to-treatment context windows, "
                "and Dense FAISS vector retrieval matches complex symptom descriptions with high semantic fidelity."
            ),
        }

    # 4. Tabular Policies, Government Welfare Thresholds & Education Frameworks
    policy_patterns = [
        r"\b(pm-kisan|pm kisan|dbt|rti|right to information|public information officer|pio|digilocker)\b",
        r"\b(nep 2020|national education policy|5\+3\+3\+4|rte|right to education|12\(1\)\(c\)|academic bank of credits|abc|nrf)\b",
        r"\b(scheme|subsidy|financial assistance|installment|disadvantaged|quota|eligibility criteria)\b",
        r"\b(time limit|section 7\(1\)|section 20|section 4|proactive disclosure)\b",
    ]
    if any(re.search(pat, q_lower) for pat in policy_patterns):
        return {
            "chunking": "fixed",
            "retriever": "hybrid",
            "llm": "gemini",
            "source_mode": current_source_mode,
            "detected_domain": "Governance & Welfare Policy",
            "rationale": (
                "Detected structured public policy or scheme eligibility inquiry. "
                "Fixed chunking preserves tabular criteria, timelines, and financial benefit schedules, "
                "while Hybrid retrieval ensures accurate scheme acronym lookup and broad semantic retrieval."
            ),
        }

    # 5. Default Fallback -> Pareto-Optimal All-Round Pipeline
    return {
        "chunking": "proposition",
        "retriever": "faiss",
        "llm": "gemini",
        "source_mode": current_source_mode,
        "detected_domain": "General Domain Query",
        "rationale": (
            "Defaulting to Pareto-optimal all-round pipeline (Proposition + FAISS + Gemini 3.1 Flash-Lite). "
            "Achieves the benchmark's highest overall mean performance (0.5590) with balanced precision and sub-second latency."
        ),
    }
