# AXIS — Hybrid Intelligence Framework: Architecture

> Privacy-first, offline-capable orchestration of cloud and local models,
> driven by NLU + emotion classification and structured context-aware reasoning.

## 1. Goals

The framework, layered on top of the existing AXIS assistant, delivers four things:

1. **Hybrid intelligence** — route each turn to either a state-of-the-art cloud
   LLM (Groq / OpenRouter free tiers, OpenAI-compatible) or a fine-tuned local
   model (Ollama running `phi3`, plus the in-repo `microsoft/phi-1_5` PEFT
   adapter and the fine-tuned ChromaDB retriever).
2. **NLU + emotion workflows** — a fast intent classifier and an emotion
   classifier produce signals that drive routing and tone/contextual transitions.
3. **Privacy-first + offline-capable** — sensitive inputs never leave the device;
   if the network is down, the system transparently falls back to local models.
4. **Free cloud deployment** — a CPU-only Gradio app deployable to a free
   Hugging Face Space.

## 2. Component map

```
hybrid/
├── config.py         # env-driven settings: runtime mode, model tiers, privacy rules
├── providers.py      # CloudLLM (Groq/OpenRouter) + LocalLLM (Ollama) + connectivity probe
├── nlu.py            # IntentClassifier, EmotionClassifier, PrivacyClassifier
├── memory_bridge.py  # adapter over existing MemoryManager (ChromaDB) w/ fallback
├── tools.py          # lazy, fault-tolerant registry over system_actions.py
├── engine.py         # AxisHybridEngine: pipeline nodes + public process() API
└── graph.py          # LangGraph wiring of the same node functions
app.py                # Hugging Face Spaces / local Gradio entry point
axis_server.py        # hardened headless JSON API over the engine
tests/                # offline pytest suite covering routing + the tool boundary
```

The engine **reuses existing assets** rather than replacing them: `memory.py`
(ChromaDB + fine-tuned retriever), `system_actions.py` (tools), the
`*.joblib` NLU/emotion classifiers, `personality.csv`, and the PEFT adapter.

## 3. The reasoning graph (LangGraph)

```
        ┌──────────────┐
input → │  understand  │  intent (SNIPS/MultiWOZ clf) + emotion (text/audio)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ privacy_gate │  classify sensitivity (keywords + regex: PII, keys, cards)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │    route     │  pick: memory | tool | local | cloud | fallback
        └──┬────────┬──┘
   conv.   │        │  tool/memory/fallback
           ▼        ▼
   ┌────────────┐   │
   │  retrieve  │   │   pull recent history + relevant long-term memory
   └─────┬──────┘   │
         ▼          ▼
        ┌──────────────┐
        │     act      │  run tool / store memory / generate (local|cloud)
        └──────┬───────┘   with cross-tier fallback on failure
               ▼
        ┌──────────────┐
        │   respond    │  persist turn to memory, return TurnResult
        └──────────────┘
```

If `langgraph` is not installed, `engine.py` executes the identical node
functions sequentially, so the framework always runs.

## 4. Routing policy (`engine.node_route`)

Decision order:

1. `remember_this` intent → **memory** path.
2. Intent maps to an available tool → **tool** path (args extracted by the
   privacy-appropriate LLM, then `system_actions` executes).
3. Otherwise conversational. Compute availability:
   - `online` = TCP probe to the cloud endpoint,
   - `cloud_ok` = runtime allows cloud **and** a key exists **and** online,
   - `local_ok` = runtime allows local **and** Ollama answers.
4. **Privacy override:** if the turn is sensitive and
   `AXIS_BLOCK_CLOUD_SENSITIVE=true`, force **local** (or a safe refusal if no
   local model is present) — the cloud is never used.
5. Preference heuristics: long/complex or reasoning-heavy intents prefer cloud;
   fast deterministic intents prefer local; then fall back to whatever is
   reachable; finally a safe on-device **fallback** message.

## 5. Privacy model

- **Detection:** keyword list + regexes for emails, card numbers, SSNs, API keys.
  All configurable via env (`AXIS_SENSITIVE_KEYWORDS`).
- **Enforcement:** sensitive turns are pinned to the local tier; the cloud
  fallback in `node_act` is disabled for sensitive turns.
- **Data minimization:** the `MemoryBridge` keeps long-term memory on-device
  (ChromaDB). The in-memory fallback holds nothing on disk.
- **Secrets:** keys are env-only; `.gitignore` excludes `.env`, `*.key`,
  `*.pem` and any `*credentials*.json` / `*service-account*.json`.
- **Logging:** the bridge server logs routing metadata only, never message
  content -- logging turns would defeat the gate it sits behind.
- **Tool boundary:** tool arguments are LLM-extracted from untrusted text, so
  the tool layer is deny-by-default: an allow-list for `launch_app`, an
  `AXIS_FILE_ROOT` sandbox for every filesystem tool, and a recipient
  allow-list that leaves `send_email` disabled until configured. See
  `SECURITY.md`.

## 6. Offline capability

`providers.is_online()` is a 2.5s TCP probe. When it fails (or
`AXIS_RUNTIME=local`), routing chooses the local Ollama tier; if that's also
unavailable, `safe_fallback()` returns an on-device message and nothing is sent
anywhere. This is what makes the pipeline degrade gracefully from
cloud → local → safe-local.

## 7. Deployment

| Target | Mode | Models | Notes |
|--------|------|--------|-------|
| Desktop | `hybrid` | Cloud + Ollama + voice/tools | full feature set |
| HF Space (free CPU) | `cloud` | Groq / OpenRouter only | `app.py`, no GPU/voice |
| Air-gapped | `local` | Ollama + PEFT + retriever | no network calls |

See the *Deploying to Hugging Face Spaces* section of `README.md`.

The bridge server (`axis_server.py`) is a headless JSON API: it binds to
loopback by default, trusts no browser origin, and requires a bearer token
(`AXIS_API_TOKEN`) for any non-loopback caller -- because a turn routed to the
tool path can drive the host desktop.

## 8. Extending

- **Add a provider:** extend `CloudLLM._providers()` (any OpenAI-compatible API).
- **Add a tool:** add the function to `system_actions.py`; it's auto-discovered
  by `ToolRegistry` (mark it cloud-safe in `ToolRegistry.CLOUD_SAFE` if headless).
- **Add a graph stage:** add a `node_*` method on the engine and an edge in
  `graph.py`.
