"""
AxisHybridEngine -- the orchestration core.

It exposes a single `process(text, audio=None)` call that runs a structured,
context-aware pipeline:

    understand -> privacy_gate -> route -> retrieve -> act -> respond

Each stage is a pure-ish function over a `dict` state, so the *same* node
functions are reused by the LangGraph build (hybrid/graph.py). If LangGraph is
installed the engine runs the compiled state graph; otherwise it executes the
nodes sequentially. Behaviour is identical -- LangGraph just adds
observability/streaming and is the "official" path described in the docs.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .config import settings
from .memory_bridge import MemoryBridge
from .nlu import emotion_classifier, intent_classifier, privacy_classifier
from .providers import CloudLLM, LLMResult, LocalLLM, is_online, safe_fallback
from .tools import ToolRegistry

# --------------------------------------------------------------------------- #
# Result object returned to callers
# --------------------------------------------------------------------------- #
# Argument names each tool expects, used to guide the extractor LLM.
TOOL_ARG_SCHEMAS = {
    "browse_web": "query",
    "get_weather": "city, units (optional: metric or imperial)",
    "launch_app": "app_name",
    "send_email": "recipient, subject, body",
    "get_emails": "(none)",
    "ingest_document": "filepath",
    "create_directory": "path",
    "rename_file": "old_path, new_path",
    "search_files": "directory, filename",
    "type_text": "text_to_type",
    "press_hotkey": "key1, key2",
    "click_coordinates": "x, y",
    "summarize_text": "text_to_summarize, question (optional)",
}


def _datetime_query_kind(text: str):
    """Return 'time', 'date', or None for direct clock answers (no LLM needed)."""
    t = text.lower()
    asks = any(k in t for k in ("what", "current", "tell me", "today", "right now"))
    if not asks:
        return None
    if "time" in t:
        return "time"
    if any(k in t for k in ("date", "day", "month", "year", "today")):
        return "date"
    return None


@dataclass
class TurnResult:
    response: str
    intent: str
    emotion: str
    route: str               # "cloud" | "local" | "tool" | "memory" | "fallback"
    provider: str
    model: str
    sensitive: bool
    trace: dict[str, Any] = field(default_factory=dict)


def _build_persona() -> str:
    try:
        df = pd.read_csv(settings.paths.persona_csv)
        # Keep identity traits but drop hard length caps that make answers too terse.
        skip = {"max_sentence_length", "humor_level"}
        details = "\n".join(
            f"{r['trait']}: {r['value']}"
            for _, r in df.iterrows()
            if str(r["trait"]).strip().lower() not in skip
        )
    except Exception:
        details = "name: AXIS\ntone: clear, authoritative"
    return (
        f"SYSTEM IDENTITY:\n{details}\n\n"
        "OPERATIONAL RULES:\n"
        "1. Answer completely. Give as much detail as the question needs: a quick "
        "question gets a short answer, a complex or how-to question gets a thorough, "
        "well-structured explanation with steps or examples.\n"
        "2. Stay direct and substantive -- no filler, but do not artificially truncate.\n"
        "3. Maintain continuity using the provided conversation history.\n"
        "4. If code is requested, output the code block plus a brief explanation.\n"
    )


class AxisHybridEngine:
    def __init__(self, cloud_safe_tools: bool | None = None):
        # On a cloud runtime, restrict to headless-safe tools by default.
        if cloud_safe_tools is None:
            cloud_safe_tools = settings.runtime == "cloud"

        print(settings.summary())
        self.persona = _build_persona()
        self.memory = MemoryBridge()
        self.tools = ToolRegistry(cloud_safe_only=cloud_safe_tools)
        self.cloud = CloudLLM()
        self.local = LocalLLM()

        # Build the LangGraph app if available; else None -> sequential fallback.
        self.graph_app = None
        try:
            from .graph import build_graph

            self.graph_app = build_graph(self)
            print("[Engine] LangGraph orchestrator compiled.")
        except Exception as exc:
            print(f"[Engine] LangGraph unavailable, using sequential pipeline ({exc}).")

    # ------------------------------------------------------------------ #
    # Pipeline nodes (operate on a mutable state dict)
    # ------------------------------------------------------------------ #
    def node_understand(self, state: dict) -> dict:
        text = state["user_input"]
        intent = intent_classifier.predict(text)
        state["intent"] = intent
        state["tool_name"] = intent_classifier.to_tool(intent)

        audio = state.get("audio")
        if audio is not None:
            emo = emotion_classifier.from_audio(audio, state.get("sample_rate", 16000))
        else:
            emo = emotion_classifier.from_text(text)
        state["emotion"] = emo.label
        state["emotion_source"] = emo.source
        return state

    def node_privacy_gate(self, state: dict) -> dict:
        s = privacy_classifier.classify(state["user_input"])
        state["sensitive"] = s.sensitive
        state["sensitivity_reason"] = s.reason
        return state

    def node_route(self, state: dict) -> dict:
        """Decide which execution path this turn takes."""
        # Read defensively: LangGraph's TypedDict is total=False, so a node may
        # be invoked with a partially-populated state (e.g. when replaying or
        # resuming a graph) and a missing key must not raise.
        intent = state.get("intent", "general_conversation")
        tool_name = state.get("tool_name", intent)
        sensitive = state.get("sensitive", False)
        text = state["user_input"]

        # 0. Time/date questions -> answered directly from the system clock.
        dt_kind = _datetime_query_kind(text)
        if dt_kind:
            state["route"], state["route_reason"] = "datetime", f"clock:{dt_kind}"
            state["datetime_kind"] = dt_kind
            return state

        # 1. Explicit memory intent.
        if intent == "remember_this":
            state["route"], state["route_reason"] = "memory", "explicit remember intent"
            return state

        # 2. Known executable tool -> tool path.
        if self.tools.has(tool_name):
            state["route"], state["route_reason"] = "tool", f"intent->tool:{tool_name}"
            return state

        # 3. Conversational. Choose local vs cloud.
        online = is_online() if settings.runtime != "local" else False
        cloud_ok = settings.runtime in ("cloud", "hybrid") and self.cloud.available() and online
        local_ok = settings.runtime in ("local", "hybrid") and self.local.available()

        # Privacy-first: sensitive content never goes to the cloud.
        if sensitive and settings.privacy.block_cloud_for_sensitive:
            if local_ok:
                state["route"], state["route_reason"] = "local", f"sensitive({state.get('sensitivity_reason', '')})->local"
            else:
                state["route"], state["route_reason"] = "fallback", "sensitive, no local model available"
            return state

        # Heuristic preference.
        prefer_cloud = (
            intent in settings.routing.cloud_preferred_intents
            or len(text) > settings.routing.complexity_char_threshold
        )
        prefer_local = intent in settings.routing.local_preferred_intents

        if prefer_local and local_ok:
            state["route"], state["route_reason"] = "local", "intent prefers local"
        elif prefer_cloud and cloud_ok:
            state["route"], state["route_reason"] = "cloud", "complex/cloud-preferred intent"
        elif cloud_ok:
            state["route"], state["route_reason"] = "cloud", "cloud available"
        elif local_ok:
            state["route"], state["route_reason"] = "local", "cloud unavailable -> local"
        else:
            state["route"], state["route_reason"] = "fallback", "no model reachable"
        return state

    def node_retrieve(self, state: dict) -> dict:
        text = state["user_input"]
        state["history"] = self.memory.recent(limit=6)
        state["recall"] = self.memory.recall(text, top_k=3)
        return state

    def node_act(self, state: dict) -> dict:
        route = state.get("route", "fallback")
        if route == "datetime":
            now = datetime.datetime.now()
            if state.get("datetime_kind") == "time":
                state["response"] = now.strftime("It is %I:%M %p.").lstrip("0")
            else:
                state["response"] = now.strftime("Today is %A, %B %d, %Y.")
            state["provider"], state["model"] = "clock", "system"
            return state

        if route == "memory":
            self.memory.remember(state["user_input"])
            state["response"] = "Noted. I've committed that to long-term memory."
            state["provider"], state["model"] = "memory", "chromadb"
            return state

        if route == "tool":
            result = self._run_tool(state)
            state["response"] = result
            state["provider"], state["model"] = "tool", state.get("tool_name", "")
            return state

        if route == "fallback":
            fb = safe_fallback(state.get("route_reason", ""))
            state["response"], state["provider"], state["model"] = fb.text, fb.provider, fb.model
            return state

        # Conversational generation (local or cloud).
        messages = self._build_messages(state)
        llm = self.local if route == "local" else self.cloud
        result: LLMResult = llm.chat(messages, max_tokens=settings.max_tokens)

        # Cross-tier fallback if the chosen tier fails.
        if not result.ok or not result.text:
            if route == "cloud" and self.local.available():
                result = self.local.chat(messages)
                state["route_reason"] += " | cloud failed -> local"
            elif route == "local" and self.cloud.available() and not state.get("sensitive"):
                result = self.cloud.chat(messages)
                state["route_reason"] += " | local failed -> cloud"

        if not result.ok or not result.text:
            fb = safe_fallback(result.error or "all tiers failed")
            result = fb

        state["response"] = result.text
        state["provider"], state["model"] = result.provider, result.model
        return state

    def node_respond(self, state: dict) -> dict:
        self.memory.add("user", state["user_input"])
        self.memory.add("assistant", state.get("response", ""))
        return state

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _build_messages(self, state: dict) -> list[dict[str, str]]:
        now = datetime.datetime.now()
        messages = [
            {"role": "system", "content": self.persona},
            {"role": "system", "content": (
                f"CURRENT DATE & TIME: {now.strftime('%A, %B %d, %Y, %I:%M %p')}. "
                "Use this for any time-relative question (today, tomorrow, now, this week). "
                "Do not claim you lack access to the current date or time."
            )},
        ]

        emotion = state.get("emotion", "neutral")
        if emotion in ("angry", "sad", "fearful"):
            messages.append({
                "role": "system",
                "content": f"SITUATIONAL DIRECTIVE: the user appears {emotion}. "
                           "Adopt a calmer, more supportive tone while staying concise.",
            })

        recall = state.get("recall") or []
        if recall:
            messages.append({
                "role": "system",
                "content": "RELEVANT LONG-TERM MEMORY:\n" + "\n".join(f"- {m}" for m in recall),
            })

        for role, content in state.get("history", []):
            r = role if role in ("user", "assistant", "system") else "user"
            messages.append({"role": r, "content": content})

        messages.append({"role": "user", "content": state["user_input"]})
        return messages

    def _run_tool(self, state: dict) -> str:
        """Extract arguments for the tool via the active LLM, then execute."""
        tool_name = state.get("tool_name", "")
        text = state["user_input"]

        # Pick an extractor LLM that respects privacy.
        use_local = (
            state.get("sensitive") and settings.privacy.block_cloud_for_sensitive
        ) or settings.runtime == "local"
        extractor = self.local if (use_local and self.local.available()) else self.cloud
        if not extractor.available():
            extractor = self.local if self.local.available() else self.cloud

        schema = TOOL_ARG_SCHEMAS.get(tool_name, "")
        schema_hint = f" The required argument keys are: {schema}." if schema else ""
        prompt = (
            f"Extract the arguments for the tool '{tool_name}' from this user request."
            f"{schema_hint} Respond with ONLY a minified JSON object mapping each "
            f"argument name to its value. No prose, no code fences.\n\nRequest: {text}"
        )
        args: dict = {}
        if extractor.available():
            res = extractor.chat([{"role": "user", "content": prompt}], max_tokens=200, temperature=0.0)
            if res.ok and res.text:
                args = self._safe_json(res.text)
        return self.tools.run(tool_name, args)

    @staticmethod
    def _safe_json(text: str) -> dict:
        try:
            return json.loads(text)
        except Exception:
            start, end = text.find("{"), text.rfind("}")
            if 0 <= start < end:
                try:
                    return json.loads(text[start:end + 1])
                except Exception:
                    return {}
            return {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def process(self, text: str, audio=None, sample_rate: int = 16000) -> TurnResult:
        if not text or not text.strip():
            return TurnResult("", "none", "neutral", "none", "none", "none", False)

        state: dict = {"user_input": text.strip(), "audio": audio, "sample_rate": sample_rate}

        if self.graph_app is not None:
            state = self.graph_app.invoke(state)
        else:
            for node in (self.node_understand, self.node_privacy_gate, self.node_route,
                         self.node_retrieve, self.node_act, self.node_respond):
                state = node(state)

        return TurnResult(
            response=state.get("response", ""),
            intent=state.get("intent", "general_conversation"),
            emotion=state.get("emotion", "neutral"),
            route=state.get("route", "none"),
            provider=state.get("provider", "none"),
            model=state.get("model", "none"),
            sensitive=state.get("sensitive", False),
            trace={
                "route_reason": state.get("route_reason", ""),
                "sensitivity_reason": state.get("sensitivity_reason", ""),
                "emotion_source": state.get("emotion_source", ""),
                "tool_name": state.get("tool_name", ""),
            },
        )
