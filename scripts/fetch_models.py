#!/usr/bin/env python3
"""
Fetch the model artifacts AXIS uses at runtime.

Model weights are deliberately kept out of git (the MultiWOZ intent classifier
alone is 171 MB, past GitHub's 100 MB hard limit), so a fresh clone downloads
what it needs here instead.

Usage:
    python scripts/fetch_models.py            # everything that's free to grab
    python scripts/fetch_models.py --voice    # Piper voice only
    python scripts/fetch_models.py --list     # show what would be fetched

Nothing here is mandatory. AXIS runs without every one of these artifacts:
the intent classifier degrades to a keyword matcher, the retriever falls back
to all-MiniLM-L6-v2, and TTS falls back to the browser voice.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

MODELS_DIR = os.getenv("AXIS_MODELS_DIR", "models")


def _run(cmd: list[str]) -> bool:
    print(f"  $ {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  ! failed: {exc}")
        return False


def fetch_retriever() -> None:
    """Sentence-transformers retriever used by the long-term memory tier."""
    print("\n[1/3] Embedding model (all-MiniLM-L6-v2, ~90 MB)")
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer("all-MiniLM-L6-v2")
        print("  ok -- cached in ~/.cache/huggingface")
    except ImportError:
        print("  ! sentence-transformers not installed; pip install -r requirements.txt")
    except Exception as exc:
        print(f"  ! failed: {exc}")


def fetch_local_llm() -> None:
    """Pull the local generation model into Ollama."""
    model = os.getenv("AXIS_LOCAL_MODEL", "phi3")
    print(f"\n[2/3] Local LLM via Ollama ({model}, ~2.3 GB)")
    if not _run(["ollama", "pull", model]):
        print("  -> install Ollama from https://ollama.com, or run in cloud mode.")


def fetch_voice() -> None:
    """Download a Piper voice for offline neural TTS."""
    voice = os.getenv("AXIS_PIPER_VOICE", "en_US-amy-medium")
    print(f"\n[3/3] Piper voice ({voice}, ~63 MB)")
    os.makedirs("piper_voices", exist_ok=True)
    if _run([sys.executable, "-m", "piper.download_voices", voice,
             "--download-dir", "piper_voices"]):
        onnx = os.path.join("piper_voices", f"{voice}.onnx")
        print(f"  ok -- now set PIPER_MODEL={onnx} in your .env")
    else:
        print("  -> pip install piper-tts, or let the browser voice handle TTS.")


TARGETS = {
    "retriever": fetch_retriever,
    "llm": fetch_local_llm,
    "voice": fetch_voice,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in TARGETS:
        ap.add_argument(f"--{name}", action="store_true", help=f"fetch the {name} only")
    ap.add_argument("--list", action="store_true", help="list targets and exit")
    args = ap.parse_args()

    if args.list:
        print("Available targets: " + ", ".join(TARGETS))
        return 0

    chosen = [n for n in TARGETS if getattr(args, n)] or list(TARGETS)
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"Fetching: {', '.join(chosen)}")
    for name in chosen:
        TARGETS[name]()

    print("\nDone. Anything that failed is optional -- AXIS degrades gracefully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
