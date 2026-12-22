"""
Hallucination Verification Module for RAG-Bench India.
Fulfills Form 2 Patent Specification, Claim 4 & Figures 1, 2, 3:
"extracts factual statements from a generated response, compares the
extracted statements with retrieved evidence, identifies unsupported content,
and produces a verified response containing supported information."
"""
from __future__ import annotations
import json
import re
from typing import List, Dict, Tuple, Any
from src.llm_backends import get_llm, BaseLLM
from config import settings


# Recognized system disclaimers and fallback patterns that should NOT trigger verification loops
SYSTEM_DISCLAIMERS = [
    "insufficient grounding evidence",
    "no regulatory data provided",
    "does not contain sufficient",
    "insufficient information",
    "no verified information",
    "not mentioned in the provided context",
    "context does not contain",
    "provided context lacks",
    "no information provided",
    "cannot be determined",
]

META_INDICATORS = [
    "candidate answer states",
    "the context does not",
    "the text does not",
    "no claims",
    "no factual claim",
    "internal reasoning",
    "chain of thought",
    "thinking process",
    "step 1",
    "step 2",
    "no substantive claim",
    "insufficient evidence",
    "there is no evidence",
    "unsupported content",
]


def sanitize_candidate_answer(candidate_answer: str) -> str:
    """
    Strips negative disclaimers and meta-statements from the candidate answer
    prior to atomic proposition decomposition.
    """
    text = candidate_answer
    patterns = [
        r"(?i)(statutory/regulatory context:\s*)?insufficient grounding evidence\.?",
        r"(?i)no (regulatory|statutory) data provided\.?",
        r"(?i)the provided context does not contain sufficient verified information\.?",
        r"(?i)insufficient information in the provided context\.?",
        r"(?i)not mentioned in the provided context\.?",
    ]
    for pat in patterns:
        text = re.sub(pat, "", text)
    return text.strip()


VERIFIER_PROMPT = """You are a rigorous hallucination verification judge for Patent Claim 4.
Task:
1. Extract individual substantive factual claims from the candidate answer.
   - EXCLUDE meta-statements, fallback phrases, or disclaimers.
   - If no substantive factual claims exist, set "claims" to an empty list.
2. For each substantive claim, verify if it is directly grounded in the retrieved context.
3. Classify each claim as:
   - "GROUNDED": directly confirmed by the context.
   - "UNSUPPORTED": contradicts or cannot be verified from the context.
4. Extract the exact short quote from the context if GROUNDED, or "" if UNSUPPORTED.
5. Provide the final verified response containing ONLY grounded/supported information.

Context:
{context}

Question:
{question}

Candidate Answer:
{candidate_answer}

Respond ONLY with a JSON object in this exact format (no preamble, no markdown code block, no reasoning):
{{
  "claims": [
    {{"statement": "<claim text>", "status": "GROUNDED", "quote": "<exact source quote>"}}
  ],
  "verified_answer": "<final verified response>"
}}
"""


class HallucinationVerifier:
    """
    Patent Claim 4 Hallucination Verification Module.
    Extracts claims, matches evidence against retrieved context,
    identifies unsupported content, and produces a verified response.
    """
    def __init__(self, judge_llm: BaseLLM | None = None):
        # Route strictly to Groq (Qwen) or Gemini 3.1 Flash-Lite for sub-second parsing,
        # never routing verification to slow reasoning models.
        if judge_llm is not None:
            self.llm = judge_llm
        else:
            try:
                self.llm = get_llm("groq")
            except Exception:
                try:
                    from src.llm_backends import GeminiBackend
                    self.llm = GeminiBackend(model_id="gemini-3.1-flash-lite")
                except Exception:
                    self.llm = get_llm("gemini")

    def verify(
        self,
        question: str,
        candidate_answer: str,
        context_texts: List[str],
    ) -> Dict[str, Any]:
        """
        Execute verification pipeline.

        Returns:
            {
                "verified_answer": str,
                "claims": List[Dict[str, str]], # [{"statement": text, "claim": text, "status": "SUPPORTED"|"UNSUPPORTED", "quote": str}]
                "unsupported_count": int,
                "supported_count": int,
                "is_hallucinated": bool,
            }
        """
        cand_clean = candidate_answer.strip()
        if not cand_clean:
            return {
                "verified_answer": "",
                "claims": [],
                "unsupported_count": 0,
                "supported_count": 0,
                "is_hallucinated": False,
            }

        # 1. Strip negative disclaimers before decomposition
        sanitized = sanitize_candidate_answer(cand_clean)
        if not sanitized or len(sanitized.split()) < 3:
            return {
                "verified_answer": cand_clean,
                "claims": [],
                "unsupported_count": 0,
                "supported_count": 0,
                "is_hallucinated": False,
            }

        # Check if candidate answer is purely a system disclaimer / fallback
        cand_lower = cand_clean.lower()
        if any(d in cand_lower for d in SYSTEM_DISCLAIMERS) and len(cand_clean.split()) < 20:
            return {
                "verified_answer": cand_clean,
                "claims": [],
                "unsupported_count": 0,
                "supported_count": 0,
                "is_hallucinated": False,
            }

        context_joined = "\n---\n".join(context_texts)
        prompt = VERIFIER_PROMPT.format(
            context=context_joined,
            question=question,
            candidate_answer=sanitized,
        )

        raw_output = self.llm.generate(prompt)
        return self._parse_output(raw_output, fallback=candidate_answer)

    def _parse_output(self, raw_output: str, fallback: str) -> Dict[str, Any]:
        claims = []
        verified_answer = fallback

        # Strip chain-of-thought blocks like <think>...</think> or thinking process headers
        cleaned_raw = re.sub(r"(?s)<think>.*?</think>", "", raw_output)
        cleaned_raw = re.sub(r"(?is)thinking process:.*?(?=\{|\n\n|$)", "", cleaned_raw).strip()

        # 1. Enforce strict JSON output parsing first
        json_parsed = False
        try:
            json_match = re.search(r"\{.*\}", cleaned_raw, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                raw_claims = data.get("claims", [])
                if isinstance(raw_claims, list):
                    for c in raw_claims:
                        if isinstance(c, dict):
                            raw_status = str(c.get("status", "")).upper()
                            status = "SUPPORTED" if raw_status in ("SUPPORTED", "GROUNDED") else "UNSUPPORTED"
                            claim_text = str(c.get("statement") or c.get("claim", "")).strip()
                            quote_text = str(c.get("quote", "")).strip()
                            if len(claim_text) >= 8:
                                claim_lower = claim_text.lower()
                                if not any(d in claim_lower for d in SYSTEM_DISCLAIMERS) and not any(m in claim_lower for m in META_INDICATORS):
                                    claims.append({
                                        "statement": claim_text,
                                        "claim": claim_text,
                                        "status": status,
                                        "quote": quote_text,
                                    })
                    json_parsed = True
                    candidate_verified = data.get("verified_answer", "")
                    if candidate_verified and isinstance(candidate_verified, str):
                        verified_answer = candidate_verified.strip()
        except Exception:
            json_parsed = False

        # 2. Resilient object regex parsing (handles truncated or partial JSON seamlessly)
        if not claims:
            obj_matches = re.finditer(
                r'"(?:statement|claim)"\s*:\s*"([^"]+)"\s*,\s*"status"\s*:\s*"(GROUNDED|SUPPORTED|UNSUPPORTED)"',
                cleaned_raw,
                re.DOTALL | re.IGNORECASE
            )
            for m in obj_matches:
                claim_text = m.group(1).strip()
                raw_status = m.group(2).upper()
                status = "SUPPORTED" if raw_status in ("SUPPORTED", "GROUNDED") else "UNSUPPORTED"
                if len(claim_text) >= 8:
                    claim_lower = claim_text.lower()
                    if not any(d in claim_lower for d in SYSTEM_DISCLAIMERS) and not any(m in claim_lower for m in META_INDICATORS):
                        claims.append({
                            "statement": claim_text,
                            "claim": claim_text,
                            "status": status,
                            "quote": "",
                        })

        # 3. Line-by-line fallback parsing
        if not claims:
            parts = re.split(r"(?i)\*{0,2}VERIFIED (?:ANSWER|RESPONSE)\*{0,2}:?", cleaned_raw)
            claims_block = parts[0] if len(parts) > 1 else cleaned_raw
            if len(parts) > 1 and parts[1].strip():
                verified_answer = parts[1].strip()

            for line in claims_block.split("\n"):
                line = line.strip()
                if not line:
                    continue
                match = re.search(r"(?:[-*•\d\.]*\s*)?\[?(GROUNDED|SUPPORTED|UNSUPPORTED)\]?[:\s-]+(.*)", line, re.IGNORECASE)
                if match:
                    raw_status = match.group(1).upper()
                    status = "SUPPORTED" if raw_status in ("SUPPORTED", "GROUNDED") else "UNSUPPORTED"
                    claim_text = match.group(2).strip().strip("[]\"',")
                    claim_lower = claim_text.lower()
                    if not any(d in claim_lower for d in SYSTEM_DISCLAIMERS) and not any(m in claim_lower for m in META_INDICATORS) and len(claim_text) >= 8:
                        claims.append({
                            "statement": claim_text,
                            "claim": claim_text,
                            "status": status,
                            "quote": "",
                        })

        unsupported = sum(1 for c in claims if c["status"] == "UNSUPPORTED")
        supported = sum(1 for c in claims if c["status"] == "SUPPORTED")

        return {
            "verified_answer": verified_answer,
            "claims": claims,
            "unsupported_count": unsupported,
            "supported_count": supported,
            "is_hallucinated": (unsupported > 0),
        }

