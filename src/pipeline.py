"""
End-to-end RAG pipeline. Composes chunking + retrieval + LLM.

Usage as library:
    from src.pipeline import RAGPipeline
    pipe = RAGPipeline(chunking="semantic", retriever="faiss", llm="gemini")
    pipe.index(corpus_text, doc_id="it_act_2000")
    answer, contexts = pipe.query("What is intermediary?")
    # answer: str
    # contexts: List[str]   <- ready for RAGAS

Usage as CLI:
    python -m src.pipeline --chunking semantic --retriever faiss --llm gemini \\
        --question "What is the IT Act?"
"""
from __future__ import annotations
import argparse
import io
import re
from typing import List, Tuple, Any
from src.chunking import chunk_text
from src.retrieval import get_retriever, BaseRetriever
from src.llm_backends import get_llm, BaseLLM
from config import settings


def extract_document_content(file_bytes: bytes, filename: str) -> Tuple[str, str]:
    """
    Extract text content from uploaded files across formats:
    - TXT / MD / CSV: native UTF-8 instant decoding
    - DOCX: python-docx paragraph and table extraction
    - PDF: pdfplumber / pypdf page extraction
    - Images / Screenshots (PNG, JPG, JPEG, WEBP): Gemini 3.1 Flash-Lite Multimodal Vision API
    """
    name = filename.lower()

    # 1. Plain Text / Markdown / CSV (Native UTF-8 instant extraction)
    if name.endswith((".txt", ".md", ".csv", ".json", ".tsv")):
        try:
            return file_bytes.decode("utf-8").strip(), "Plain Text Document (UTF-8)"
        except UnicodeDecodeError:
            return file_bytes.decode("utf-8", errors="replace").strip(), "Plain Text Document (Decoded)"

    # 2. Microsoft Word Parsing via python-docx
    elif name.endswith(".docx"):
        try:
            import docx
            doc = docx.Document(io.BytesIO(file_bytes))
            parts = []
            for p in doc.paragraphs:
                if p.text.strip():
                    parts.append(p.text.strip())
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_text:
                        parts.append(" | ".join(row_text))
            text = "\n\n".join(parts).strip()
            return text, "Word Document (DOCX)"
        except Exception as e:
            return f"Word document extraction error: {e}", "Word Document (Error)"

    # 3. PDF Parsing via pdfplumber / pypdf
    elif name.endswith(".pdf"):
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            text = "\n\n".join(pages).strip()
            if text:
                return text, "PDF Document (pdfplumber)"
        except Exception:
            pass
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages).strip(), "PDF Document (pypdf)"
        except Exception as e:
            return f"PDF extraction error: {e}", "PDF Document (Error)"

    # 4. Images & Screenshots via Gemini 3.1 Flash-Lite Multimodal Vision API
    elif name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        try:
            from PIL import Image
            from google import genai
            img = Image.open(io.BytesIO(file_bytes))
            keys = settings.get_gemini_keys()
            if keys:
                client = genai.Client(api_key=keys[0])
                # Route directly to Gemini 3.1 Flash-Lite Vision API
                vision_model = "gemini-3.1-flash-lite"
                prompt = (
                    "Transcribe all text, laws, statutory provisions, tables, headings, "
                    "and numerical data from this document or screenshot accurately into clean plain text."
                )
                try:
                    res = client.models.generate_content(
                        model=vision_model,
                        contents=[img, prompt]
                    )
                    return res.text.strip(), f"Image / Screenshot (Gemini 3.1 Flash-Lite Vision OCR)"
                except Exception:
                    # Fallback to gemini-2.5-flash if needed
                    res = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[img, prompt]
                    )
                    return res.text.strip(), f"Image / Screenshot (Gemini Vision OCR Fallback)"
            return "No Gemini API key available for image OCR.", "Image (Error)"
        except Exception as e:
            return f"Image OCR extraction error: {e}", "Image / Screenshot (Error)"

    # Default fallback
    else:
        try:
            return file_bytes.decode("utf-8", errors="replace").strip(), "Generic Document"
        except Exception as e:
            return f"Document decode error: {e}", "Document (Error)"



def sanitize_statutory_text(text: str) -> str:
    """
    Strips procedural boilerplate, Gazette headers/dates, legislative enactment
    formulas, and signature blocks from Indian legal and government texts to conserve tokens.
    """
    if not text:
        return ""
    # 1. Strip Gazette publication headers and registry numbers
    text = re.sub(r"(?i)(?:THE\s+)?GAZETTE\s+OF\s+INDIA\s*:\s*EXTRAORDINARY[^\n]*", "", text)
    text = re.sub(r"(?i)Registered\s+No\.?[^\n]*", "", text)
    text = re.sub(r"(?i)PUBLISHED\s+BY\s+AUTHORITY[^\n]*", "", text)
    text = re.sub(r"(?i)MINISTRY\s+OF\s+[A-Z\s,]+(?:NOTIFICATION|New Delhi)[^\n]*", "", text)

    # 2. Strip bracketed enactment dates e.g. [9th June, 2000]
    text = re.sub(r"\[\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4}\]", "", text)

    # 3. Strip formal enacting formula
    text = re.sub(r"(?i)BE\s+it\s+enacted\s+by\s+Parliament\s+in\s+the\s+[^.\n]+?as\s+follows[:\-\s—]*", "", text)

    # 4. Strip long-title preambles e.g. 'An Act to provide... and matters connected therewith.'
    text = re.sub(r"(?i)An\s+Act\s+to\s+[^.\n]+?\.(?:\s*and\s+matters\s+connected\s+therewith\.)?", "", text)
    text = re.sub(r"(?i)[^\n]*matters\s+connected\s+therewith\.\s*", "", text)

    # 5. Strip sign-offs and signatory lines at the end
    text = re.sub(r"(?i)\n\s*(?:DR\.|MR\.|MS\.|SHRI)?\s*[A-Z\s\.\-]{3,35},\s*(?:Secy\.|Secretary|Joint\s+Secretary|Director)[^\n]*", "", text)
    text = re.sub(r"(?i)\n\s*\[?By\s+order\s+(?:and\s+in\s+the\s+name\s+)?of\s+the\s+(?:President|Governor)[^.\n]*\]?", "", text)

    # Clean multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


PROMPT_TEMPLATE = """You are an authoritative Indian statutory and policy expert.
Rules:
1. Lead with the definitive, exact answer in sentence 1.
2. Follow with relevant statutory sections and penalties in concise bullet points.
3. Prohibit introductory filler, conversational transitions, or meta-commentary.
4. If the retrieved context lacks the answer, output exactly: "Insufficient grounding evidence."

Context:
{context}

Question: {question}

Answer:"""


def profile_document_and_query(
    corpus_text: str,
    query: str,
    default_chunking: str = "fixed",
    default_k: int = settings.TOP_K,
) -> Tuple[str, int, bool]:
    """
    Document Profiler:
    When a document is uploaded, inspects character count and query intent.
    If length > 5,000 characters and query contains exploratory keywords
    ('summarize', 'about', 'overview', 'main points', 'findings', 'key takeaways'):
    - Force chunking strategy to 'fixed' (512 tokens, 64 overlap) or 'semantic' (never proposition for global summaries).
    - Dynamically scale retrieval to top_k = 8 chunks to ensure comprehensive document coverage.

    Returns:
        (applied_chunking, applied_k, is_summary_query)
    """
    q_lower = query.lower()
    exploratory_keywords = [
        "summarize", "summarise", "summary", "about", "overview",
        "main points", "findings", "key takeaways", "explain this document",
        "what is this document", "literature survey", "abstract",
        "describe this document", "review this document",
    ]
    is_summary = any(k in q_lower for k in exploratory_keywords)
    is_large = len(corpus_text) > 5000

    if is_large and is_summary:
        applied_chunking = "fixed" if default_chunking == "proposition" else default_chunking
        applied_k = max(default_k, 8)
        return applied_chunking, applied_k, True

    return default_chunking, default_k, False


def run_naive_rag_baseline(
    corpus_text: str,
    query: str,
    llm_name: str = "gemini",
) -> str:
    """
    Industry standard Naive RAG baseline:
    - Fixed 512 character/token chunking
    - FAISS dense top-4 retrieval
    - Passes raw context to LLM without Patent Claim 4 verification.
    """
    try:
        from src.chunking import chunk_text
        from src.retrieval import get_retriever
        from src.llm_backends import get_llm

        chunks = chunk_text(corpus_text, strategy="fixed", doc_id="naive_baseline")
        retriever = get_retriever("faiss")
        retriever.build(chunks)
        top_chunks = retriever.search(query, k=4)
        context_str = "\n---\n".join(c.get("text", "") for c in top_chunks)

        prompt = (
            f"Review the retrieved context and synthesize a direct factual answer to the query. "
            f"If specific nuances are omitted in context, state the closest available factual provision without meta-disclaimers.\n\n"
            f"Context:\n{context_str[:4000]}\n\n"
            f"Question: {query}\n\nAnswer:"
        )
        llm = get_llm(llm_name)
        return llm.generate(prompt)
    except Exception as e:
        return f"Naive RAG baseline note: {e}"


def generate_baseline_response(
    llm_name: str,
    query: str,
    source_mode: str,
    raw_extracted_text: str = ""
) -> str:
    """
    Generate an ungrounded raw LLM or naive long-context baseline response for split-screen comparison.
    - Native / Open Domain: Zero-context general knowledge prompt.
    - Document Upload mode: Injects raw extracted document text directly up to 8000 chars (naive unchunked baseline).
    """
    try:
        model = get_llm(llm_name)
        if "Upload" in source_mode and raw_extracted_text.strip():
            prompt = (
                f"Review the provided source text directly and answer the user query based solely on it:\n"
                f"--- DOCUMENT CONTENT ---\n{raw_extracted_text[:8000]}\n--- END CONTENT ---\n"
                f"Question: {query}\nAnswer:"
            )
        else:
            prompt = f"Answer the following query using your pre-trained internal knowledge without external tools: {query}"
        return model.generate(prompt)
    except Exception as e:
        return f"Raw LLM generation note: {e}"


class RAGPipeline:
    def __init__(self, chunking: str, retriever: str, llm: str):
        self.chunking = chunking
        self.retriever_name = retriever
        self.llm_name = llm
        self.retriever: BaseRetriever | None = None
        self.llm: BaseLLM | None = None
        self.last_contexts: List[dict] = []
        self.verifier = None
        self.corpus_text: str = ""
        self.doc_id: str = "corpus"

    def index(self, corpus_text: str, doc_id: str = "corpus") -> int:
        """Chunk + index a corpus. Returns number of chunks indexed."""
        self.corpus_text = corpus_text
        self.doc_id = doc_id
        chunks = chunk_text(corpus_text, strategy=self.chunking, doc_id=doc_id)
        self.retriever = get_retriever(self.retriever_name)
        self.retriever.build(chunks)
        return len(chunks)

    def query(
        self,
        question: str,
        k: int = settings.TOP_K,
        verify: bool = False
    ) -> Any:
        """
        Retrieve top-k contexts and generate an answer.

        Returns:
            If verify is False (default): (answer: str, context_texts: List[str])
            If verify is True: dict with {answer, context_texts, verified_answer, verification}
        """
        if self.retriever is None:
            raise RuntimeError("Call .index(corpus) before .query().")
        if self.llm is None:
            self.llm = get_llm(self.llm_name)

        # Document profiling: dynamically adapt retrieval budget for large summary queries
        c_text = getattr(self, "corpus_text", "")
        applied_chunking, applied_k, is_summary = profile_document_and_query(
            c_text,
            question,
            default_chunking=self.chunking,
            default_k=k,
        )
        search_k = max(k, applied_k)

        # Retriever returns List[dict]; keep the dicts, extract text for the prompt
        retrieved = self.retriever.search(question, k=search_k)
        self.last_contexts = retrieved

        # Strip statutory boilerplate and deduplicate chunks to conserve tokens & maximize speed
        cleaned_chunks = []
        for c in retrieved:
            raw_t = (c.get("text") or "").strip()
            sanitized_t = sanitize_statutory_text(raw_t)
            t = sanitized_t if len(sanitized_t) > 30 else raw_t
            if t and t not in cleaned_chunks:
                cleaned_chunks.append(t)

        # Direct text fallback for large documents if retrieval returns sparse chunks
        if len(cleaned_chunks) < 2 and c_text.strip():
            first_slice = c_text.strip()[:2500]
            if first_slice and first_slice not in cleaned_chunks:
                cleaned_chunks.append(first_slice)

        context_texts = cleaned_chunks
        joined_context = "\n---\n".join(cleaned_chunks)
        if len(joined_context) > 5000:
            joined_context = joined_context[:5000]
            last_break = max(joined_context.rfind("\n"), joined_context.rfind(". "))
            if last_break > 3000:
                joined_context = joined_context[:last_break]

        if is_summary:
            prompt = (
                f"You are an authoritative research and domain intelligence analyst. "
                f"Synthesize an executive summary and detailed thematic breakdown of the provided document context:\n\n"
                f"Document Context:\n{joined_context}\n\n"
                f"User Question: {question}\n\n"
                f"Executive Summary:"
            )
        else:
            prompt = PROMPT_TEMPLATE.format(
                context=joined_context,
                question=question,
            )
        answer = self.llm.generate(prompt)

        if verify:
            from src.verifier import HallucinationVerifier
            if self.verifier is None:
                self.verifier = HallucinationVerifier()
            v_res = self.verifier.verify(question, answer, context_texts)
            return {
                "answer": answer,
                "contexts": context_texts,
                "verified_answer": v_res["verified_answer"],
                "verification": v_res,
            }

        return answer, context_texts

    def __repr__(self) -> str:
        return (f"RAGPipeline(chunking={self.chunking!r}, "
                f"retriever={self.retriever_name!r}, llm={self.llm_name!r})")


# ─────────────────────── CLI ─────────────────────────────────────────────────

def _cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunking", default="semantic",
                        choices=settings.CHUNKING_STRATEGIES)
    parser.add_argument("--retriever", default="faiss",
                        choices=settings.RETRIEVERS)
    parser.add_argument("--llm", default="gemini",
                        choices=list(settings.LLM_BACKENDS.keys()))
    parser.add_argument("--question", required=True)
    parser.add_argument("--corpus", default=None,
                        help="Path to corpus text file. Uses demo text if omitted.")
    args = parser.parse_args()

    if args.corpus:
        with open(args.corpus, encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = (
            "The Information Technology Act, 2000 received presidential assent on "
            "9th June 2000. The Act extends to the whole of India and applies to "
            "offences committed outside India by any person. An intermediary "
            "includes ISPs, search engines, online marketplaces, and cyber cafes. "
            "Section 66A was struck down by the Supreme Court in 2015 in the "
            "Shreya Singhal case as it violated free speech."
        )

    pipe = RAGPipeline(args.chunking, args.retriever, args.llm)
    n_chunks = pipe.index(corpus, doc_id="cli_demo")
    print(f"[Indexed {n_chunks} chunks]\n")

    answer, ctx = pipe.query(args.question)
    print(f"Q: {args.question}")
    print(f"A: {answer}\n")
    print(f"Top contexts ({len(ctx)}):")
    for i, (text, meta) in enumerate(zip(ctx, pipe.last_contexts)):
        print(f"  [{i}] doc={meta['doc_id']} chunk={meta['chunk_index']}")
        print(f"       {text[:120]}...")


if __name__ == "__main__":
    _cli()
