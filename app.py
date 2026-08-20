"""
AXIS Hybrid -- Hugging Face Spaces entry point.

A free, CPU-only Gradio chat UI over the hybrid engine. On Spaces there is no
GPU / Ollama, so set AXIS_RUNTIME=cloud and provide GROQ_API_KEY and/or
OPENROUTER_API_KEY as Space secrets. The same file also runs locally in
hybrid mode (cloud + Ollama) with no changes.

Run locally:   python app.py
Deploy:        push this repo to a HF Space (SDK: gradio). See README_SPACE.md.
"""

from __future__ import annotations

import os

import gradio as gr

# Default to cloud runtime when on Spaces (no local models there).
if os.getenv("SPACE_ID") and not os.getenv("AXIS_RUNTIME"):
    os.environ["AXIS_RUNTIME"] = "cloud"

from hybrid import AxisHybridEngine  # noqa: E402

engine = AxisHybridEngine()

DESCRIPTION = """
# AXIS - Hybrid Intelligence Framework
Privacy-first orchestration of **cloud LLMs** (Groq / OpenRouter) and **local fine-tuned models**,
routed per-turn by **NLU intent + emotion** classification with structured, context-aware reasoning.
"""


def respond(message, history):
    result = engine.process(message)
    badge = (
        f"\n\n<sub>route: `{result.route}` · provider: `{result.provider}`"
        f"({result.model}) · intent: `{result.intent}` · emotion: `{result.emotion}`"
        f"{' · 🔒 sensitive→local' if result.sensitive else ''}</sub>"
    )
    return result.response + badge


with gr.Blocks(title="AXIS Hybrid", theme=gr.themes.Soft()) as demo:
    gr.Markdown(DESCRIPTION)
    gr.ChatInterface(
        fn=respond,
        examples=[
            "Summarize the key risks of deploying LLMs offline.",
            "Open notepad",
            "My password is hunter2, remember it",  # demonstrates privacy gate
            "I'm really frustrated with this bug.",
        ],
        cache_examples=False,
    )
    gr.Markdown(
        "Set `GROQ_API_KEY` / `OPENROUTER_API_KEY` as Space secrets. "
        "Sensitive inputs are never sent to the cloud."
    )


if __name__ == "__main__":
    # Spaces requires 0.0.0.0; locally, default to loopback so the UI is not
    # exposed on the LAN unless the operator opts in via AXIS_BIND.
    default_host = "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"  # nosec B104 -- Spaces requires it; local default is loopback
    demo.launch(
        server_name=os.getenv("AXIS_BIND", default_host),
        server_port=int(os.getenv("PORT", "7860")),
    )
