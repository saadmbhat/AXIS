"""
Piper TTS integration for AXIS -- fully local, offline, neural text-to-speech.

Piper runs on-device (no API key, no network), which fits AXIS's privacy-first
design. This module wraps it and exposes `synthesize(text) -> wav_bytes`.

SETUP (one time):
    pip install piper-tts
    # download a voice model (creates .onnx + .onnx.json):
    python -m piper.download_voices en_US-amy-medium
    # ...then point AXIS at it (or drop the files in ./piper_voices/):
    set PIPER_MODEL=C:\\path\\to\\en_US-amy-medium.onnx       (Windows)
    export PIPER_MODEL=/path/to/en_US-amy-medium.onnx          (Linux/Mac)

Browse voices: https://rhasspy.github.io/piper-samples/
If no model is configured, available() returns False and the /speak endpoint
returns 503, so a client can fall back to its own voice.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave


class PiperTTS:
    def __init__(self):
        self.bin = os.getenv("PIPER_BIN", "piper").strip() or "piper"
        self.model = os.getenv("PIPER_MODEL", "").strip()
        # Lower = faster speech. 1.0 is default; ~0.85 is a brisk, natural pace.
        try:
            self.length_scale = float(os.getenv("PIPER_LENGTH_SCALE", "0.9"))
        except ValueError:
            self.length_scale = 0.9
        self._voice = None
        if not (self.model and os.path.exists(self.model)):
            self._resolve_default_model()
        self._try_python_api()
        if self.available():
            print(f"[Piper] Ready. model={os.path.basename(self.model)} "
                  f"mode={'python' if self._voice else 'cli'}")
        else:
            print("[Piper] Not configured (no voice model found); "
                  "/speak will return 503. See tts_piper.py for setup.")

    # ------------------------------------------------------------------ #
    def _resolve_default_model(self):
        """Look for a .onnx voice in ./piper_voices/ or the repo root."""
        here = os.path.dirname(os.path.abspath(__file__))
        for d in (os.path.join(here, "piper_voices"), here, os.getcwd()):
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.endswith(".onnx"):
                        self.model = os.path.join(d, f)
                        return

    def _try_python_api(self):
        """Best-effort load via the Python API; CLI is the stable fallback."""
        if not (self.model and os.path.exists(self.model)):
            return
        try:
            from piper import PiperVoice
            self._voice = PiperVoice.load(self.model)
        except Exception:
            self._voice = None

    # ------------------------------------------------------------------ #
    def available(self) -> bool:
        if not (self.model and os.path.exists(self.model)):
            return False
        return self._voice is not None or shutil.which(self.bin) is not None

    def synthesize(self, text: str):
        """Return WAV bytes for `text`, or None if synthesis isn't possible."""
        text = (text or "").strip()
        if not text or not (self.model and os.path.exists(self.model)):
            return None

        # 1) Python API (varies by version; guarded). Only used at default speed;
        # custom length_scale is applied reliably through the CLI below.
        if self._voice is not None and abs(self.length_scale - 1.0) < 1e-3:
            try:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    if hasattr(self._voice, "synthesize_wav"):
                        self._voice.synthesize_wav(text, wf)
                    else:
                        self._voice.synthesize(text, wf)
                data = buf.getvalue()
                if data:
                    return data
            except Exception as exc:
                print(f"[Piper] python API failed, trying CLI: {exc}")

        # 2) CLI fallback (stable across versions).
        if shutil.which(self.bin) is None:
            return None
        out_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                out_path = tmp.name
            cmd = [self.bin, "-m", self.model, "-f", out_path,
                   "--length-scale", str(self.length_scale)]
            subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=True, timeout=60,
            )
            with open(out_path, "rb") as f:
                return f.read()
        except Exception as exc:
            print(f"[Piper] CLI synthesis failed: {exc}")
            return None
        finally:
            if out_path and os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass


# Singleton used by the server.
piper_tts = PiperTTS()
