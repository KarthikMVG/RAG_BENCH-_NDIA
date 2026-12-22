"""
Central configuration for RAG-Bench India.
All hyperparameters, model names, and API keys flow through here.
Edit this file to change experiments without touching the rest of the code.
"""
import os
import itertools
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# ─────────────────────── Paths ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
QA_DIR       = DATA_DIR / "qa_pairs"
CORPORA_DIR  = DATA_DIR / "corpora"
RESULTS_DIR  = PROJECT_ROOT / "results"
CACHE_DIR    = RESULTS_DIR / "cache"

for d in (DATA_DIR, QA_DIR, CORPORA_DIR, RESULTS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

QA_DATASET_PATH = QA_DIR / "rag_bench_india_qa_full.json"

# ─────────────────────── API key pool loader ─────────────────────────────────

def _load_key_pool(env_prefix: str) -> list:
    """
    Load all keys for a provider from .env.
    Looks for PROVIDER_KEY_1 through PROVIDER_KEY_9.
    Falls back to plain PROVIDER_KEY for single-key setups.
    Empty strings are filtered out automatically.
    """
    keys = []
    for i in range(1, 10):
        k = os.getenv(f"{env_prefix}_{i}", "").strip()
        if not k:
            break
        keys.append(k)
    if not keys:
        plain = os.getenv(env_prefix, "").strip()
        if plain:
            keys.append(plain)
    return keys


def get_gemini_keys()   -> list: return _load_key_pool("GEMINI_API_KEY")
def get_groq_keys()     -> list: return _load_key_pool("GROQ_API_KEY")
def get_deepseek_keys() -> list: return _load_key_pool("DEEPSEEK_API_KEY")

# Single-key aliases for backward compatibility (evaluator.py, assert_api_keys)
GEMINI_API_KEY   = (get_gemini_keys()   or [""])[0]
GROQ_API_KEY     = (get_groq_keys()     or [""])[0]
DEEPSEEK_API_KEY = (get_deepseek_keys() or [""])[0]
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")

# ─────────────────────── Chunking ────────────────────────────────────────────
CHUNKING_STRATEGIES = ["fixed", "semantic", "proposition"]

FIXED_CHUNK_SIZE    = 1500   # characters (~300-400 tokens)
FIXED_CHUNK_OVERLAP = 150    # characters (10% overlap)

SEMANTIC_BREAKPOINT_PERCENTILE = 95
PROPOSITION_MAX_LEN            = 200

# ─────────────────────── Retrieval ───────────────────────────────────────────
RETRIEVERS      = ["bm25", "faiss"]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K           = 5

# ─────────────────────── LLM Backends ────────────────────────────────────────
LLM_BACKENDS = {
    "gemini": {
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
    },
    "groq": {
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
    },
    "deepseek": {
        "provider": "openai_compat",
        "model": "deepseek-v4-flash",
        "base_url": "https://api.deepseek.com",
    },
}

LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS  = 512

# ─────────────────────── Rate limiting ───────────────────────────────────────
LLM_RATE_LIMIT_SLEEP = {
    "gemini":   0.8,   # 5 rotating keys * 4.0s = 0.8s pace -> 75 requests/minute
    "groq":     0.5,
    "deepseek": 0.5,
}

# ─────────────────────── Evaluation ──────────────────────────────────────────
RAGAS_METRICS = ["faithfulness", "answer_relevancy",
                 "context_recall", "context_precision"]

RAGAS_JUDGE_LLM = "groq"   # options: "groq" | "gemini" | "deepseek"

# ─────────────────────── Run config ──────────────────────────────────────────
ALL_CONFIGS = [
    {"chunking": c, "retriever": r, "llm": l}
    for c in CHUNKING_STRATEGIES
    for r in RETRIEVERS
    for l in LLM_BACKENDS.keys()
]  # 3 × 2 × 3 = 18 configurations


def assert_api_keys(required: list):
    """Fail fast if required keys are missing. Pass e.g. ["GROQ", "GEMINI"]"""
    missing = [k for k in required if not globals().get(f"{k}_API_KEY")]
    if missing:
        raise EnvironmentError(
            f"Missing API keys: {missing}. Set them in .env at {PROJECT_ROOT}"
        )
