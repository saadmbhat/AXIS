"""
Central configuration for the AXIS hybrid framework.

Everything is environment-driven so the *same* codebase runs:
  - fully offline on the user's machine (RUNTIME=local, Ollama),
  - in the cloud on Hugging Face Spaces (RUNTIME=cloud, Groq/OpenRouter),
  - or adaptively switching between the two (RUNTIME=hybrid, the default).

No secrets are hard-coded. Keys are read from the environment / .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: S110 -- dotenv is optional; env vars still work without it
    pass


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _env_list(key: str, default: list[str]) -> list[str]:
    raw = _env(key)
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


# --------------------------------------------------------------------------- #
# Runtime modes
# --------------------------------------------------------------------------- #
# local  -> only ever use on-device models (max privacy, works offline)
# cloud  -> only ever use remote API models (for HF Spaces / no local GPU)
# hybrid -> route per-turn between local and cloud based on the policy below
RUNTIME = _env("AXIS_RUNTIME", "hybrid").lower()


@dataclass
class CloudConfig:
    """OpenAI-compatible cloud providers. Listed in priority order."""

    # Groq: blazing-fast free inference, OpenAI-compatible endpoint.
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_models: list[str] = field(
        default_factory=lambda: _env_list(
            "GROQ_MODELS",
            # Qwen3-32B = Alibaba's free Chinese model on Groq; Llama as fallback.
            ["qwen/qwen3-32b", "llama-3.3-70b-versatile"],
        )
    )

    # OpenRouter: aggregates many free/open models behind one OpenAI-compatible API.
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_models: list[str] = field(
        default_factory=lambda: _env_list(
            "OPENROUTER_MODELS",
            ["meta-llama/llama-3.1-8b-instruct:free", "google/gemma-2-9b-it:free"],
        )
    )

    request_timeout: int = int(_env("AXIS_HTTP_TIMEOUT", "45") or "45")

    @property
    def has_any_key(self) -> bool:
        return bool(self.groq_api_key or self.openrouter_api_key)


@dataclass
class LocalConfig:
    """On-device model configuration (Ollama / fine-tuned adapters)."""

    ollama_model: str = field(default_factory=lambda: _env("AXIS_LOCAL_MODEL", "phi3"))
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    # The fine-tuned PEFT adapter living in this repo (microsoft/phi-1_5 base).
    peft_adapter_path: str = field(default_factory=lambda: _env("AXIS_PEFT_ADAPTER", "."))


@dataclass
class PrivacyConfig:
    """
    Privacy-first routing. If an input is classified as sensitive, the router
    will *never* send it to a cloud provider, even in hybrid/cloud mode -- it is
    forced to a local model (and if none is available, the turn is handled with a
    safe, non-exfiltrating fallback).
    """

    # Force local handling whenever any of these patterns appear.
    sensitive_keywords: list[str] = field(
        default_factory=lambda: _env_list(
            "AXIS_SENSITIVE_KEYWORDS",
            [
                "password", "passwd", "secret", "api key", "api_key", "token",
                "ssn", "social security", "credit card", "card number", "cvv",
                "bank account", "routing number", "passport", "private key",
                "seed phrase", "pin number", "address", "medical", "diagnosis",
            ],
        )
    )
    # Regexes (emails, long digit runs, etc.) that also force local handling.
    sensitive_regexes: list[str] = field(
        default_factory=lambda: [
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",  # email
            r"\b(?:\d[ -]?){13,19}\b",                               # card-like
            r"\b\d{3}-\d{2}-\d{4}\b",                                # SSN
            r"sk-[A-Za-z0-9]{16,}",                                   # API key-ish
        ]
    )
    # If True, sensitive turns with no local model fall back to a refusal rather
    # than silently going to the cloud.
    block_cloud_for_sensitive: bool = _env("AXIS_BLOCK_CLOUD_SENSITIVE", "true").lower() == "true"


@dataclass
class RoutingConfig:
    """Heuristics for choosing local vs cloud in hybrid mode."""

    # Inputs longer than this (chars) are considered "complex" -> prefer cloud.
    complexity_char_threshold: int = int(_env("AXIS_COMPLEXITY_CHARS", "180") or "180")
    # Intents that benefit from a strong cloud model (reasoning/synthesis).
    cloud_preferred_intents: list[str] = field(
        default_factory=lambda: _env_list(
            "AXIS_CLOUD_INTENTS", ["searchWeb", "summarize", "general_conversation"]
        )
    )
    # Intents that should be handled locally/fast (low latency, deterministic).
    local_preferred_intents: list[str] = field(
        default_factory=lambda: _env_list(
            "AXIS_LOCAL_INTENTS", ["launchApp", "sendEmail", "remember_this"]
        )
    )


@dataclass
class Paths:
    """Locations of the existing fine-tuned assets in this repo."""

    emotion_model: str = "emotion_classifier.joblib"
    # The original code referenced a non-existent 'nlu_classifier.joblib'.
    # The real artifacts shipped in this repo are the two below.
    nlu_snips_model: str = "nlu_snips_classifier.joblib"
    nlu_multiwoz_model: str = "nlu_multiwoz_classifier.joblib"
    retriever_model_dir: str = "axis-retriever-model"
    persona_csv: str = "personality.csv"


@dataclass
class Settings:
    runtime: str = RUNTIME
    cloud: CloudConfig = field(default_factory=CloudConfig)
    local: LocalConfig = field(default_factory=LocalConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    paths: Paths = field(default_factory=Paths)

    # Shared generation defaults.
    max_tokens: int = int(_env("AXIS_MAX_TOKENS", "512") or "512")
    temperature: float = float(_env("AXIS_TEMPERATURE", "0.4") or "0.4")

    def summary(self) -> str:
        return (
            f"AXIS Settings | runtime={self.runtime} "
            f"| groq_key={'yes' if self.cloud.groq_api_key else 'no'} "
            f"| openrouter_key={'yes' if self.cloud.openrouter_api_key else 'no'} "
            f"| local_model={self.local.ollama_model}"
        )


# A module-level singleton most callers can just import.
settings = Settings()
