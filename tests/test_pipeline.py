"""
Unit tests for the NLU signals, the privacy gate and the routing policy.

The engine is exercised with stub providers so the suite runs offline, with no
API keys, no Ollama and no model artifacts present.
"""

import pytest

from hybrid.nlu import EmotionClassifier, IntentClassifier, PrivacyClassifier
from hybrid.providers import LLMResult, _strip_reasoning, safe_fallback


# --------------------------------------------------------------------------- #
# Privacy classification
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def privacy():
    return PrivacyClassifier()


@pytest.mark.parametrize("text", [
    "my password is hunter2",
    "the api key is sk-abcdefghijklmnopqrst",
    "card number 4111 1111 1111 1111",
    "my ssn is 123-45-6789",
    "email me at someone@example.com",
])
def test_sensitive_inputs_are_flagged(privacy, text):
    assert privacy.classify(text).sensitive, text


@pytest.mark.parametrize("text", [
    "what's the weather in Srinagar",
    "summarise the risks of deploying LLMs offline",
    "open notepad",
])
def test_ordinary_inputs_are_not_flagged(privacy, text):
    assert not privacy.classify(text).sensitive, text


def test_sensitivity_reason_is_populated(privacy):
    assert privacy.classify("my password is x").reason.startswith("keyword:")


# --------------------------------------------------------------------------- #
# Emotion
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def emotion():
    return EmotionClassifier()


@pytest.mark.parametrize("text,expected", [
    ("I'm really frustrated with this bug", "angry"),
    ("I feel so lonely today", "sad"),
    ("I'm anxious about the deadline", "fearful"),
    ("thank you, that's excellent", "happy"),
    ("the meeting is at four", "neutral"),
])
def test_text_emotion(emotion, text, expected):
    assert emotion.from_text(text).label == expected


def test_audio_emotion_is_neutral_without_a_model(emotion):
    assert emotion.from_audio(None).label == "neutral"


# --------------------------------------------------------------------------- #
# Intent
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def intent():
    return IntentClassifier()


@pytest.mark.parametrize("text,expected", [
    ("open notepad", "launchApp"),
    ("remember that my flight is on Tuesday", "remember_this"),
    ("what's the weather in Delhi", "getWeather"),
])
def test_keyword_fallback(intent, text, expected):
    assert intent._keyword_fallback(text) == expected


def test_intent_maps_to_tool(intent):
    assert intent.to_tool("launchApp") == "launch_app"
    assert intent.to_tool("unknown_intent") == "unknown_intent"


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #
def test_reasoning_monologue_is_stripped():
    assert _strip_reasoning("<think>internal</think>Answer.") == "Answer."
    assert _strip_reasoning("<think>a\nb</think>  Final  ") == "Final"


def test_safe_fallback_never_claims_failure():
    result = safe_fallback("offline")
    assert result.ok and result.provider == "fallback"
    assert "not sent anywhere" in result.text


# --------------------------------------------------------------------------- #
# Routing policy
# --------------------------------------------------------------------------- #
class _StubLLM:
    """Minimal stand-in for CloudLLM / LocalLLM."""

    def __init__(self, available=True, text="stub reply", ok=True):
        self._available, self._text, self._ok = available, text, ok
        self.calls = 0

    def available(self):
        return self._available

    def chat(self, messages, **kw):
        self.calls += 1
        return LLMResult(self._text, "stub", "stub-1", ok=self._ok)


@pytest.fixture
def engine(monkeypatch):
    """An engine with both tiers stubbed and no real models loaded."""
    from hybrid import engine as engine_mod

    monkeypatch.setattr(engine_mod, "is_online", lambda *a, **k: True)
    eng = object.__new__(engine_mod.AxisHybridEngine)
    eng.cloud = _StubLLM()
    eng.local = _StubLLM()
    eng.tools = type("T", (), {"has": staticmethod(lambda n: False)})()
    return eng


def _route(engine, text, *, sensitive=False, intent="general_conversation"):
    state = {"user_input": text, "intent": intent,
             "tool_name": intent, "sensitive": sensitive}
    return engine.node_route(state)


def test_sensitive_turns_never_route_to_cloud(engine):
    state = _route(engine, "my password is hunter2", sensitive=True)
    assert state["route"] == "local"
    assert "sensitive" in state["route_reason"]


def test_sensitive_turn_without_local_model_refuses_rather_than_leaking(engine):
    engine.local = _StubLLM(available=False)
    state = _route(engine, "my password is hunter2", sensitive=True)
    assert state["route"] == "fallback"
    assert engine.cloud.calls == 0


def test_falls_back_to_local_when_cloud_is_unreachable(engine):
    engine.cloud = _StubLLM(available=False)
    assert _route(engine, "hello there")["route"] == "local"


def test_falls_back_gracefully_when_nothing_is_reachable(engine):
    engine.cloud = _StubLLM(available=False)
    engine.local = _StubLLM(available=False)
    assert _route(engine, "hello there")["route"] == "fallback"


def test_datetime_questions_bypass_the_llm(engine):
    state = _route(engine, "what time is it right now")
    assert state["route"] == "datetime"
    assert engine.cloud.calls == 0 and engine.local.calls == 0


def test_remember_intent_routes_to_memory(engine):
    state = _route(engine, "remember my flight is Tuesday", intent="remember_this")
    assert state["route"] == "memory"


def test_long_inputs_prefer_the_cloud_tier(engine):
    assert _route(engine, "x" * 500)["route"] == "cloud"
