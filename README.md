# AXIS — Hybrid Intelligence Framework

[![CI](https://github.com/USERNAME/axis-hybrid/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/axis-hybrid/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A privacy-first personal assistant that routes every turn between **cloud LLMs**
and **fine-tuned local models**, using NLU intent and emotion classification to
decide where the turn should go — and refusing to send sensitive input off the
device at all.

The interesting part isn't the chat UI. It's the router: a six-stage reasoning
graph that classifies each turn, gates it on privacy, picks an execution tier,
and degrades cleanly from cloud → local → safe-offline as capabilities
disappear.

```
input → understand → privacy_gate → route → retrieve → act → respond
          ↓              ↓            ↓
       intent +      sensitive?    cloud | local | tool
       emotion                     memory | datetime | fallback
```

---

## Why it exists

Assistants that are useful want your calendar, your inbox and your files.
Assistants that are private can't phone home. AXIS treats that as a routing
problem rather than a choice: a turn containing a password or a card number is
pinned to an on-device model, and if no local model is available it is answered
with a safe on-device message instead of being quietly sent to an API.

Everything else — the parts that benefit from a 70B model — goes to the cloud.

---

## Features

| | |
|---|---|
| **Hybrid routing** | Per-turn choice between Groq / OpenRouter (OpenAI-compatible) and a local Ollama model, with automatic cross-tier failover. |
| **NLU-driven control flow** | A fine-tuned SNIPS/MultiWOZ intent classifier selects the tool path; a keyword classifier backs it up when the artifact is absent. |
| **Emotion-aware responses** | Text-lexicon classification (plus an optional RAVDESS audio MFCC model) injects a tone directive into the system prompt. |
| **Privacy gate** | Keyword + regex detection of PII, credentials, card numbers and SSNs. Sensitive turns never reach a cloud provider. |
| **Offline capable** | A 2.5s TCP probe drives the fallback chain. With the network down, everything runs locally; with nothing available, nothing is transmitted. |
| **Structured reasoning** | A LangGraph state machine, with an identical sequential pipeline as a fallback so the framework runs even without LangGraph installed. |
| **Tool use** | Web search, weather, email, document ingestion, file operations and desktop control — every one of them sandboxed and deny-by-default. |
| **Long-term memory** | ChromaDB + a fine-tuned sentence-transformers retriever, degrading to an in-process ring buffer. |
| **Local neural TTS** | Piper, on-device, no API key, exposed over `/speak`. |

---

## Quick start

```bash
git clone https://github.com/USERNAME/axis-hybrid.git
cd axis-hybrid

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # optional — see Configuration below
python app.py               # Gradio UI at http://127.0.0.1:7860
```

It runs with **zero configuration**. With no API keys and no Ollama, the engine
reports that it is in safe local mode rather than failing.

To get actual generation, pick a tier:

```bash
# Cloud: free key from https://console.groq.com/keys
echo "GROQ_API_KEY=gsk_..." >> .env

# Local: fully offline
ollama pull phi3
```

### The desktop build

`axis_server.py` exposes the engine as a headless JSON API — point your own
client at it, or use it to add Piper TTS and the desktop tool set:

```bash
pip install -r requirements.txt -r requirements-desktop.txt
python scripts/fetch_models.py     # optional model artifacts
python axis_server.py              # http://127.0.0.1:5000

curl -s localhost:5000/process -H 'Content-Type: application/json' \
     -d '{"message":"what is the weather in Srinagar"}'
```

```json
{"response": "Weather in Srinagar, Jammu and Kashmir, India: partly cloudy, 24.3°C ...",
 "route": "tool", "provider": "tool", "intent": "getWeather",
 "emotion": "neutral", "sensitive": false}
```

Every response carries the routing trace, so you can see which tier answered
and why.

---

## Configuration

Everything is environment-driven; see [`.env.example`](.env.example) for the
annotated list. The settings that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `AXIS_RUNTIME` | `hybrid` | `local` (offline only) · `cloud` (APIs only) · `hybrid` (route per turn) |
| `GROQ_API_KEY` / `OPENROUTER_API_KEY` | — | Cloud tier. Either, both, or neither. |
| `AXIS_LOCAL_MODEL` | `phi3` | Ollama model for the local tier. |
| `AXIS_BLOCK_CLOUD_SENSITIVE` | `true` | Pin sensitive turns to the local tier. |
| `AXIS_DATA_DIR` | `data` | Where conversation history and memory are written. |

### Tool permissions — deny by default

The tool arguments are extracted by an LLM from untrusted user text, so the
tools are locked down and opt-in:

| Variable | Effect when unset |
|---|---|
| `AXIS_FILE_ROOT` | File tools are confined to `$HOME`. Traversal outside it is refused. |
| `AXIS_EXTRA_APPS` | `launch_app` opens only allow-listed applications. |
| `AXIS_EMAIL_ALLOWLIST` | **`send_email` is disabled.** No recipient is permitted until you list one. |
| `AXIS_BIND` | The server binds to `127.0.0.1` only. |
| `AXIS_API_TOKEN` | Non-loopback callers are rejected with 401. |
| `AXIS_ALLOWED_ORIGINS` | No browser origin may call the API. |

See [SECURITY.md](SECURITY.md) for the threat model.

---

## Deploying to Hugging Face Spaces

`app.py` is a CPU-only Gradio app that runs on the free tier.

1. Create a Space with SDK **Gradio**, then push this repo to it.
2. In *Settings → Variables and secrets*, add `GROQ_API_KEY` as a **secret**.
3. Set `AXIS_RUNTIME=cloud` as a variable (`app.py` also infers this from `SPACE_ID`).

On a Space there is no Ollama and no GUI, so the engine restricts itself to
headless-safe tools automatically.

---

## Project layout

```
hybrid/                 the framework
├── config.py           env-driven settings: runtime, tiers, privacy rules
├── providers.py        CloudLLM + LocalLLM + connectivity probe
├── nlu.py              intent, emotion and privacy classifiers
├── memory_bridge.py    adapter over MemoryManager, with a zero-dep fallback
├── tools.py            fault-tolerant registry over system_actions
├── engine.py           the pipeline nodes and the public process() API
└── graph.py            LangGraph wiring of those same nodes

app.py                  Gradio chat UI (local + Spaces)
axis_server.py          hardened headless JSON API
system_actions.py       tool implementations (sandboxed)
memory.py               ChromaDB + fine-tuned retriever
tts_piper.py            offline neural TTS

integrations/           optional desktop extras (mail, habits, tasks, scheduler)
scripts/                model fetching and classifier training
tests/                  pytest suite — runs offline, no keys, no models
docs/ARCHITECTURE.md    the design in depth
```

---

## Development

```bash
pip install -r requirements-dev.txt
ruff check .        # lint
pytest              # 49 tests, all offline
bandit -r . -ll     # static security analysis
```

CI runs the suite on Python 3.10–3.12 plus Bandit, `pip-audit` and a Gitleaks
history scan on every push.

### A note on model weights

Model artifacts are **not** committed — the MultiWOZ intent classifier alone is
171 MB, past GitHub's 100 MB hard limit. `scripts/fetch_models.py` pulls what
you want. Every artifact is optional: without the intent classifier the router
uses keyword matching, without the retriever it uses `all-MiniLM-L6-v2`, and
without a Piper voice TTS falls back to the browser.

---

## License

MIT — see [LICENSE](LICENSE).
