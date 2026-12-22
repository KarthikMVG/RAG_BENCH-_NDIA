"""
LLM backends for RAG-Bench India.

Three providers, all exposing .generate(prompt) -> str:
- GeminiBackend   (Google Gemini via google-genai SDK)
- GroqBackend     (Groq, OpenAI-compatible)
- DeepSeekBackend (DeepSeek, OpenAI-compatible)

Usage:
    from src.llm_backends import get_llm
    llm = get_llm("gemini")
    answer = llm.generate("What is the capital of India?")

Model names and API keys are read from config/settings.py.
To change a model, edit LLM_BACKENDS in settings — no changes needed here.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import time
import hashlib
import json
import itertools
from config import settings

_RESPONSE_CACHE: dict[str, str] = {}
_CACHE_FILE = settings.CACHE_DIR / "llm_responses.json"


def _load_response_cache():
    global _RESPONSE_CACHE
    if not _RESPONSE_CACHE and _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE, "r", encoding="utf-8") as f:
                _RESPONSE_CACHE = json.load(f)
        except Exception:
            _RESPONSE_CACHE = {}


def _save_response_cache_entry(cache_key: str, text: str):
    global _RESPONSE_CACHE
    _RESPONSE_CACHE[cache_key] = text
    try:
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_RESPONSE_CACHE, f, ensure_ascii=False)
    except Exception:
        pass


class BaseLLM(ABC):
    name: str = "base"

    def get_cache_key(self, prompt: str) -> str:
        model_name = getattr(self, "model_id", "")
        raw = f"{self.name}:{model_name}:{prompt.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str) -> str:
        """Cached generation method to optimize latency and token expenses."""
        _load_response_cache()
        key = self.get_cache_key(prompt)
        if key in _RESPONSE_CACHE and _RESPONSE_CACHE[key].strip():
            return _RESPONSE_CACHE[key]

        ans = self._generate_impl(prompt)
        if ans and ans.strip():
            _save_response_cache_entry(key, ans.strip())
        return ans

    @abstractmethod
    def _generate_impl(self, prompt: str) -> str:
        """Generate a response for the given prompt string via the LLM API."""
        ...


# ─────────────────────── Gemini ──────────────────────────────────────────────

class GeminiBackend(BaseLLM):
    name = "gemini"

    def __init__(self, model_id: str = settings.LLM_BACKENDS["gemini"]["model"]):
        self.keys = settings.get_gemini_keys()
        if not self.keys:
            raise EnvironmentError("GEMINI_API_KEY missing. Set in env or .env file.")
        self._key_cycle = itertools.cycle(self.keys)
        self.model_id = model_id
        from google import genai
        from google.genai import types
        self._genai = genai
        self._types = types
        self._clients: dict = {}

    def _get_client(self, api_key: str):
        if api_key not in self._clients:
            self._clients[api_key] = self._genai.Client(
                api_key=api_key,
                http_options=self._types.HttpOptions(timeout=15000),
            )
        return self._clients[api_key]

    def _generate_impl(self, prompt: str) -> str:
        candidate_models = list(dict.fromkeys([self.model_id, "gemini-3.1-flash-lite", "gemini-2.5-flash"]))

        for model_name in candidate_models:
            exhausted_keys = 0
            for attempt in range(len(self.keys)):
                api_key = next(self._key_cycle)
                client = self._get_client(api_key)
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=self._types.GenerateContentConfig(
                            temperature=settings.LLM_TEMPERATURE,
                            max_output_tokens=settings.LLM_MAX_TOKENS,
                        ),
                    )
                    text = (response.text or "").strip()
                    if text:
                        return text
                except Exception as e:
                    err_str = str(e).lower()
                    is_rate_limit = "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str
                    if is_rate_limit:
                        exhausted_keys += 1
                        time.sleep(0.1)
                    else:
                        time.sleep(0.2)
            if exhausted_keys == len(self.keys):
                continue

        # Fallback to alternative provider if all Gemini keys/models are quota exhausted
        try:
            from src.llm_backends import GroqBackend, DeepSeekBackend
            for backend_cls in [DeepSeekBackend, GroqBackend]:
                try:
                    fallback_llm = backend_cls()
                    fallback_text = fallback_llm.generate(prompt)
                    if fallback_text.strip():
                        return fallback_text.strip()
                except Exception:
                    pass
        except Exception:
            pass

        return ""


# ─────────────────────── Groq ────────────────────────────────────────────────

class GroqBackend(BaseLLM):
    name = "groq"

    def __init__(self, model_id: str = settings.LLM_BACKENDS["groq"]["model"]):
        self.keys = settings.get_groq_keys()
        if not self.keys:
            raise EnvironmentError("GROQ_API_KEY missing. Set in env or .env file.")
        self._key_cycle = itertools.cycle(self.keys)
        self.model_id = model_id
        from groq import Groq
        self._groq_cls = Groq
        self._clients: dict = {}

    def _get_client(self, api_key: str):
        if api_key not in self._clients:
            self._clients[api_key] = self._groq_cls(api_key=api_key)
        return self._clients[api_key]

    def _generate_impl(self, prompt: str) -> str:
        max_attempts = max(len(self.keys) * 2, 3)
        for attempt in range(max_attempts):
            api_key = next(self._key_cycle)
            client = self._get_client(api_key)
            try:
                response = client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS,
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as e:
                err_str = str(e).lower()
                is_rate_limit = "429" in err_str or "rate limit" in err_str or "tokens" in err_str
                if is_rate_limit:
                    print(f"[Groq] Key rate limited, rotating to next key (attempt {attempt + 1}/{max_attempts})")
                    time.sleep(0.5)
                elif attempt < max_attempts - 1:
                    time.sleep(1.5 ** attempt)
                else:
                    print(f"[Groq] Final failure: {e}")
                    return ""
        return ""


# ─────────────────────── DeepSeek ────────────────────────────────────────────

class DeepSeekBackend(BaseLLM):
    name = "deepseek"

    def __init__(self, model_id: str = settings.LLM_BACKENDS["deepseek"]["model"]):
        self.keys = settings.get_deepseek_keys()
        if not self.keys:
            raise EnvironmentError("DEEPSEEK_API_KEY missing. Set in env or .env file.")
        self._key_cycle = itertools.cycle(self.keys)
        self.model_id = model_id
        from openai import OpenAI
        self._openai_cls = OpenAI
        self._base_url = settings.LLM_BACKENDS.get("deepseek", {}).get(
            "base_url", "https://api.deepseek.com"
        )
        self._clients: dict = {}
        self.consecutive_errors: int = 0

    def _get_client(self, api_key: str):
        if api_key not in self._clients:
            self._clients[api_key] = self._openai_cls(
                api_key=api_key,
                base_url=self._base_url,
            )
        return self._clients[api_key]

    def _generate_impl(self, prompt: str) -> str:
        if self.consecutive_errors >= 5:
            raise RuntimeError(
                "[DeepSeek Safeguard Active] 5 consecutive failures detected. "
                "Halting DeepSeek execution immediately to protect account balance."
            )

        models_to_try = list(dict.fromkeys([self.model_id, "deepseek-v4-flash", "deepseek-chat"]))

        max_attempts = max(len(self.keys) * 2, 3)
        for attempt in range(max_attempts):
            api_key = next(self._key_cycle)
            client = self._get_client(api_key)
            for m in models_to_try:
                try:
                    response = client.chat.completions.create(
                        model=m,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=settings.LLM_TEMPERATURE,
                        max_tokens=settings.LLM_MAX_TOKENS,
                    )
                    ans = (response.choices[0].message.content or "").strip()
                    if ans:
                        self.consecutive_errors = 0
                    return ans
                except Exception as e:
                    err_str = str(e).lower()
                    if "model" in err_str and "not found" in err_str:
                        continue
                    is_rate_limit = "429" in err_str or "rate limit" in err_str
                    if is_rate_limit:
                        print(f"[DeepSeek] Key rate limited, rotating (attempt {attempt + 1}/{max_attempts})")
                        time.sleep(1.0)
                        break
                    elif attempt < max_attempts - 1:
                        time.sleep(1.5 ** attempt)
                        break
                    else:
                        print(f"[DeepSeek] Final failure: {e}")
                        self.consecutive_errors += 1
                        return ""
        self.consecutive_errors += 1
        return ""


# ─────────────────────── Factory ─────────────────────────────────────────────

_PROVIDER_MAP = {
    "gemini":        GeminiBackend,
    "groq":          GroqBackend,
    "deepseek":      DeepSeekBackend,
    "openai_compat": DeepSeekBackend,
}


def get_llm(name: str) -> BaseLLM:
    """
    Return a configured LLM backend instance.
    Reads provider and model ID from settings.LLM_BACKENDS.
    """
    name = name.lower()
    if name not in settings.LLM_BACKENDS:
        raise ValueError(
            f"Unknown LLM: '{name}'. Choose from {list(settings.LLM_BACKENDS.keys())}"
        )
    cfg = settings.LLM_BACKENDS[name]
    provider = cfg.get("provider", name).lower()
    backend_cls = _PROVIDER_MAP.get(provider, _PROVIDER_MAP.get(name))
    if not backend_cls:
        raise ValueError(f"Unknown provider '{provider}' for LLM '{name}'")
    return backend_cls(model_id=cfg["model"])


# ─────────────────────── Smoke test ──────────────────────────────────────────

if __name__ == "__main__":
    test_prompt = "Reply with exactly one word: 'OK'"
    for name in settings.LLM_BACKENDS:
        print(f"\n--- {name.upper()} ---")
        try:
            llm = get_llm(name)
            response = llm.generate(test_prompt)
            print(f"  Response: {response!r}")
        except EnvironmentError as e:
            print(f"  [SKIP] {e}")
        except Exception as e:
            print(f"  [ERROR] {e}")
