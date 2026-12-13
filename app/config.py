"""Runtime configuration, read from environment variables (or a .env file).

The chat and transcription calls use the OpenAI API *format*, so any compatible
provider works by changing LLM_BASE_URL: Groq (free tier, the default here),
OpenAI, Google Gemini, or a local Ollama server.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _env(*names: str, default: str = "") -> str:
    """First non-empty value among several variable names (new name first, legacy names after)."""
    for n in names:
        v = os.getenv(n, "").strip()
        if v:
            return v
    return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Empty string = the official OpenAI endpoint. Set LLM_BASE_URL= (empty) to use OpenAI.
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", GROQ_BASE_URL).strip())
    # "auto": strict JSON schema for text answers on OpenAI (which supports it together with
    # tools); JSON requested by the prompt elsewhere. "on": always try the schema (dropped
    # automatically if the provider rejects it). "off": prompt only.
    structured_output: str = field(default_factory=lambda: _env("STRUCTURED_OUTPUT", default="auto").lower())

    # "local": free multilingual model running on this machine (downloaded once, ~120 MB).
    # "api": the provider's embeddings endpoint (e.g. OpenAI text-embedding-3-small).
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", default="local").lower())

    rag_top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 3))
    max_history_messages: int = field(default_factory=lambda: _int("MAX_HISTORY_MESSAGES", 30))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", ROOT_DIR / "data")))
    model_cache_dir: Path = field(default_factory=lambda: Path(os.getenv("MODEL_CACHE_DIR", ROOT_DIR / ".cache" / "models")))

    # Model names. The older OPENAI_* variable names are honoured only when the provider is
    # OpenAI, so leftovers in .env never send an OpenAI model name to Groq.
    def _model(self, name: str, legacy: str, default: str, openai_default: str) -> str:
        if not self.base_url:
            return _env(name, legacy, default=openai_default)
        return _env(name, default=default)

    @property
    def chat_model(self) -> str:
        return self._model("CHAT_MODEL", "OPENAI_CHAT_MODEL", "openai/gpt-oss-120b", "gpt-4.1-mini")

    @property
    def transcribe_model(self) -> str:
        return self._model("TRANSCRIBE_MODEL", "OPENAI_TRANSCRIBE_MODEL", "whisper-large-v3", "whisper-1")

    @property
    def embedding_model(self) -> str:
        if self.embedding_provider == "api":
            return self._model("EMBEDDING_MODEL", "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small", "text-embedding-3-small")
        return _env("EMBEDDING_MODEL", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    @property
    def use_json_schema(self) -> bool:
        if self.structured_output == "on":
            return True
        return self.structured_output == "auto" and not self.base_url

    @property
    def api_key(self) -> str:
        """The key for the configured provider. A provider-specific key is only ever sent to
        that provider (an OPENAI_API_KEY is never sent to Groq, and vice versa)."""
        if not self.base_url:
            return _env("LLM_API_KEY", "OPENAI_API_KEY")
        if "groq" in self.base_url:
            return _env("LLM_API_KEY", "GROQ_API_KEY")
        return _env("LLM_API_KEY")

    @property
    def provider_name(self) -> str:
        if not self.base_url:
            return "OpenAI"
        if "groq" in self.base_url:
            return "Groq"
        if "generativelanguage.googleapis" in self.base_url:
            return "Google Gemini"
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return "Local (Ollama)"
        return self.base_url

    @property
    def hospital_path(self) -> Path:
        return self.data_dir / "hospital.json"

    @property
    def kb_path(self) -> Path:
        return self.data_dir / "medical_kb.json"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "kb_index.npz"


settings = Settings()
