"""
Model providers for the hybrid framework.

Two tiers:
  * CloudLLM  -> OpenAI-compatible remote APIs (Groq, then OpenRouter), with
                 automatic model + provider fallback. Uses plain `requests`
                 (already a dependency) so there is no heavy SDK requirement.
  * LocalLLM  -> on-device inference via Ollama (optional import).

A tiny connectivity probe lets the router know whether the cloud is reachable,
which is what makes the system "offline-capable": if the network is down we
transparently fall back to the local tier.
"""

from __future__ import annotations

import re
import socket
from dataclasses import dataclass

import requests

from .config import settings

# Some reasoning models (Qwen3, DeepSeek-R1, QwQ) wrap their chain-of-thought in
# <think>...</think>. Strip it so only the final answer is shown/spoken.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


# --------------------------------------------------------------------------- #
# Connectivity
# --------------------------------------------------------------------------- #
def is_online(host: str = "api.groq.com", port: int = 443, timeout: float = 2.5) -> bool:
    """Fast TCP probe -- no payload, no API key needed."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass
class LLMResult:
    text: str
    provider: str          # "groq" | "openrouter" | "ollama" | "fallback"
    model: str
    ok: bool = True
    error: str | None = None


Messages = list[dict[str, str]]


# --------------------------------------------------------------------------- #
# Cloud tier
# --------------------------------------------------------------------------- #
class CloudLLM:
    """OpenAI-compatible chat completions against Groq and OpenRouter."""

    def __init__(self, cfg=None):
        self.cfg = cfg or settings.cloud

    def _providers(self):
        """Yield (name, base_url, api_key, [models]) in priority order."""
        if self.cfg.groq_api_key:
            yield "groq", self.cfg.groq_base_url, self.cfg.groq_api_key, self.cfg.groq_models
        if self.cfg.openrouter_api_key:
            yield "openrouter", self.cfg.openrouter_base_url, self.cfg.openrouter_api_key, self.cfg.openrouter_models

    def available(self) -> bool:
        return self.cfg.has_any_key

    def chat(self, messages: Messages, *, max_tokens: int = None,
             temperature: float = None) -> LLMResult:
        max_tokens = max_tokens or settings.max_tokens
        temperature = settings.temperature if temperature is None else temperature

        last_error = "no cloud provider configured"
        for name, base_url, api_key, models in self._providers():
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if name == "openrouter":
                # OpenRouter likes these attribution headers (optional but polite).
                headers["HTTP-Referer"] = "https://huggingface.co/spaces"
                headers["X-Title"] = "AXIS Hybrid"

            for model in models:
                payload = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                # Qwen3 (and other reasoning models) emit a <think> monologue by
                # default -- disable it so we don't speak/show internal reasoning.
                if "qwen3" in model.lower() or "qwq" in model.lower():
                    payload["reasoning_effort"] = "none"
                try:
                    resp = requests.post(
                        f"{base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=self.cfg.request_timeout,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        text = _strip_reasoning(data["choices"][0]["message"]["content"])
                        return LLMResult(text=text, provider=name, model=model)
                    last_error = f"{name}/{model}: HTTP {resp.status_code} {resp.text[:160]}"
                except Exception as exc:  # network, json, etc. -> try next model/provider
                    last_error = f"{name}/{model}: {exc}"
                    continue

        return LLMResult(text="", provider="cloud", model="-", ok=False, error=last_error)


# --------------------------------------------------------------------------- #
# Local tier
# --------------------------------------------------------------------------- #
class LocalLLM:
    """On-device inference via Ollama (graceful if Ollama is not installed)."""

    def __init__(self, cfg=None):
        self.cfg = cfg or settings.local
        self._ollama = None
        try:
            import ollama  # noqa
            self._ollama = ollama
        except Exception:
            self._ollama = None

    def available(self) -> bool:
        if self._ollama is None:
            return False
        # Confirm the daemon actually answers.
        try:
            host = self.cfg.ollama_host.replace("http://", "").replace("https://", "")
            hostname, _, port = host.partition(":")
            with socket.create_connection((hostname or "localhost", int(port or 11434)), timeout=1.5):
                return True
        except Exception:
            return False

    def chat(self, messages: Messages, *, max_tokens: int = None,
             temperature: float = None) -> LLMResult:
        if self._ollama is None:
            return LLMResult("", "ollama", self.cfg.ollama_model, ok=False,
                             error="ollama not installed")
        try:
            options = {"temperature": settings.temperature if temperature is None else temperature}
            if max_tokens:
                options["num_predict"] = max_tokens
            resp = self._ollama.chat(
                model=self.cfg.ollama_model, messages=messages, options=options
            )
            return LLMResult(text=resp["message"]["content"].strip(),
                             provider="ollama", model=self.cfg.ollama_model)
        except Exception as exc:
            return LLMResult("", "ollama", self.cfg.ollama_model, ok=False, error=str(exc))


# --------------------------------------------------------------------------- #
# Safe last-resort fallback (never leaves the device, no models needed)
# --------------------------------------------------------------------------- #
def safe_fallback(reason: str = "") -> LLMResult:
    msg = (
        "I can't reach a language model right now, so I'm operating in safe local "
        "mode. Your request was kept on-device and not sent anywhere."
    )
    if reason:
        msg += f" (reason: {reason})"
    return LLMResult(text=msg, provider="fallback", model="none", ok=True)
