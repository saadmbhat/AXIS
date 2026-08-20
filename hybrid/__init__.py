"""
AXIS Hybrid Intelligence Framework
==================================

A privacy-first, offline-capable hybrid layer that orchestrates state-of-the-art
cloud LLMs (Groq / OpenRouter free tiers) alongside fine-tuned local models
(Ollama / PEFT adapters), driven by NLU intent + emotion classification.

Public entry point:

    from hybrid import AxisHybridEngine

    engine = AxisHybridEngine()
    result = engine.process("remind me to email the team at 5pm")
    print(result.response)
"""

from .engine import AxisHybridEngine, TurnResult

__all__ = ["AxisHybridEngine", "TurnResult"]
__version__ = "0.1.0"
