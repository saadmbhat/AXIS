"""
Natural-language understanding for the hybrid framework.

Three signals are produced for every turn and used to drive routing and
contextual transitions inside the LangGraph orchestrator:

  1. intent     -> from the fine-tuned SNIPS/MultiWOZ sklearn classifiers
  2. emotion    -> text-based lexicon classifier (cloud-safe), plus optional
                   audio MFCC classifier (the original RAVDESS model) for voice
  3. sensitivity-> privacy classification (see privacy.py)

All model loading is lazy and fault-tolerant: if an artifact is missing the
component degrades to a rule-based fallback instead of crashing.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import joblib

from .config import settings

# --------------------------------------------------------------------------- #
# Intent
# --------------------------------------------------------------------------- #
# Maps raw classifier labels onto the tool names AXIS already implements.
INTENT_TO_TOOL = {
    "launchApp": "launch_app",
    "searchWeb": "browse_web",
    "sendEmail": "send_email",
    "getWeather": "get_weather",
    "GetWeather": "get_weather",
    "SearchCreativeWork": "browse_web",
}


class IntentClassifier:
    def __init__(self):
        self.model = None
        self.labels = None
        self._load()

    def _load(self):
        # Prefer SNIPS (small, general intents); fall back to MultiWOZ.
        for path in (settings.paths.nlu_snips_model, settings.paths.nlu_multiwoz_model):
            if os.path.exists(path):
                try:
                    self.model = joblib.load(path)
                    self.labels = getattr(self.model, "classes_", None)
                    print(f"[NLU] Intent classifier loaded: {path}")
                    return
                except Exception as exc:
                    print(f"[NLU] Failed to load {path}: {exc}")
        print("[NLU] No intent classifier found; using keyword fallback.")

    def _keyword_fallback(self, text: str) -> str:
        t = text.lower()
        if any(w in t for w in ("open ", "launch ", "start ", "run ")):
            return "launchApp"
        if "email" in t or "send a mail" in t:
            return "sendEmail"
        if t.startswith(("remember", "note that", "don't forget", "keep in mind")):
            return "remember_this"
        # Weather gets its own dedicated tool (Open-Meteo), not a generic search.
        if any(w in t for w in ("weather", "forecast", "temperature", "how hot", "how cold")):
            return "getWeather"
        # Live-info queries that need a web lookup (LLM alone can't answer these).
        web_cues = (
            "search", "look up", "google", "who is", "what is", "what's",
            "weather", "forecast", "temperature", "news", "latest",
            "price of", "stock", "score", "today", "current", "how much is",
        )
        if any(w in t for w in web_cues):
            return "searchWeb"
        return "general_conversation"

    def predict(self, text: str) -> str:
        if self.model is not None:
            try:
                pred = self.model.predict([text])[0]
                pred = str(pred).strip()
                # Some classifiers were trained on integer targets and expose no
                # id->name map; a bare number carries no usable intent, so we let
                # the keyword fallback / conversation path handle it.
                if pred.isdigit() or pred.lower() in ("oos", "out_of_scope", "none", ""):
                    return self._keyword_fallback(text)
                return pred
            except Exception as exc:
                print(f"[NLU] intent predict error: {exc}")
        return self._keyword_fallback(text)

    @staticmethod
    def to_tool(intent: str) -> str:
        return INTENT_TO_TOOL.get(intent, intent)


# --------------------------------------------------------------------------- #
# Emotion
# --------------------------------------------------------------------------- #
# Lightweight, dependency-free text emotion lexicon. Cloud-safe (no audio needed).
_EMOTION_LEXICON = {
    "angry": ["angry", "furious", "annoyed", "hate", "stupid", "useless", "frustrat", "pissed"],
    "sad": ["sad", "depressed", "unhappy", "miserable", "lonely", "cry", "hopeless", "tired of"],
    "fearful": ["scared", "afraid", "worried", "anxious", "nervous", "panic", "terrified"],
    "happy": ["happy", "great", "awesome", "love", "thanks", "thank you", "excellent", "glad"],
    "surprised": ["wow", "really", "unbelievable", "no way", "shocked", "surprised"],
}

# RAVDESS numeric labels used by the original audio model.
_AUDIO_EMOTION_LABELS = {
    1: "neutral", 2: "calm", 3: "happy", 4: "sad",
    5: "angry", 6: "fearful", 7: "disgust", 8: "surprised",
}


@dataclass
class EmotionResult:
    label: str
    source: str  # "text" | "audio" | "neutral"


class EmotionClassifier:
    def __init__(self):
        self.audio_model = None
        self._load_audio()

    def _load_audio(self):
        path = settings.paths.emotion_model
        if os.path.exists(path):
            try:
                self.audio_model = joblib.load(path)
                print("[NLU] Audio emotion model loaded.")
            except Exception as exc:
                print(f"[NLU] Audio emotion load failed: {exc}")

    def from_text(self, text: str) -> EmotionResult:
        t = text.lower()
        scores = {emo: sum(t.count(k) for k in kws) for emo, kws in _EMOTION_LEXICON.items()}
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return EmotionResult("neutral", "neutral")
        return EmotionResult(best, "text")

    def from_audio(self, audio_data, sample_rate: int = 16000) -> EmotionResult:
        """audio_data: float32 numpy array. Returns neutral if model/lib missing."""
        if self.audio_model is None or audio_data is None:
            return EmotionResult("neutral", "neutral")
        try:
            import librosa
            import numpy as np

            mfccs = np.mean(
                librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=40).T, axis=0
            )
            pred = self.audio_model.predict(mfccs.reshape(1, -1))[0]
            return EmotionResult(_AUDIO_EMOTION_LABELS.get(int(pred), "neutral"), "audio")
        except Exception as exc:
            print(f"[NLU] Audio emotion predict failed: {exc}")
            return EmotionResult("neutral", "neutral")


# --------------------------------------------------------------------------- #
# Privacy / sensitivity
# --------------------------------------------------------------------------- #
@dataclass
class SensitivityResult:
    sensitive: bool
    reason: str = ""


class PrivacyClassifier:
    def __init__(self):
        self.cfg = settings.privacy
        self._regexes = [re.compile(rx, re.IGNORECASE) for rx in self.cfg.sensitive_regexes]

    def classify(self, text: str) -> SensitivityResult:
        t = text.lower()
        for kw in self.cfg.sensitive_keywords:
            if kw in t:
                return SensitivityResult(True, f"keyword:{kw}")
        for rx in self._regexes:
            if rx.search(text):
                return SensitivityResult(True, f"pattern:{rx.pattern[:24]}")
        return SensitivityResult(False)


# Convenience singletons (loaded once at import).
intent_classifier = IntentClassifier()
emotion_classifier = EmotionClassifier()
privacy_classifier = PrivacyClassifier()

