"""
AXIS bridge server -- a headless JSON API over the hybrid engine.

Exposes the engine to any client you care to point at it (a desktop app, a
shell script, your own UI) without bundling one:

    POST /process  {"message": "..."}  ->  {"response", "route", "provider",
                                            "model", "intent", "emotion",
                                            "sensitive"}
    POST /speak    {"text": "..."}     ->  audio/wav  (local Piper TTS)
    GET  /health                       ->  {"status", "piper"}

Run:
    python axis_server.py
    curl -s localhost:5000/process -H 'Content-Type: application/json' \
         -d '{"message":"what time is it"}'

For a ready-made chat UI, use `app.py` (Gradio) instead.

Requires: flask, flask-cors  (pip install flask flask-cors)

SECURITY
--------
This server can drive the host desktop (launch apps, type, send mail), so it is
deliberately locked down:

  * It binds to 127.0.0.1 only. Set AXIS_BIND=0.0.0.0 to expose it on the LAN,
    and only do that together with AXIS_API_TOKEN.
  * CORS allows no browser origin unless AXIS_ALLOWED_ORIGINS names one.
  * If AXIS_API_TOKEN is set, every /process and /speak call must carry a
    matching `Authorization: Bearer <token>` header.
  * Request bodies are size-capped and errors are never echoed to the client.
"""

from __future__ import annotations

import hmac
import logging
import os

from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from hybrid import AxisHybridEngine
from tts_piper import piper_tts

BIND_HOST = os.getenv("AXIS_BIND", "127.0.0.1")
BIND_PORT = int(os.getenv("AXIS_PORT", "5000"))
API_TOKEN = os.getenv("AXIS_API_TOKEN", "").strip()
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("AXIS_ALLOWED_ORIGINS", "").split(",") if o.strip()]

app = Flask(__name__)
# Cap request bodies at 1 MB -- nothing here needs more, and it stops a trivial
# memory-exhaustion POST.
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

# No browser origin is trusted by default -- this is an API, not a web app.
# Set AXIS_ALLOWED_ORIGINS only if you build a browser client for it.
CORS(
    app,
    resources={r"/(process|speak|health)": {"origins": ALLOWED_ORIGINS or []}},
    supports_credentials=False,
)

log = logging.getLogger("axis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _authorized() -> bool:
    """Constant-time bearer-token check. No token configured => local-only mode."""
    if not API_TOKEN:
        # Without a token we only accept loopback callers.
        return request.remote_addr in ("127.0.0.1", "::1")
    header = request.headers.get("Authorization", "")
    presented = header[7:] if header.startswith("Bearer ") else ""
    return hmac.compare_digest(presented, API_TOKEN)


@app.before_request
def _guard():
    if request.endpoint in (None, "index", "static"):
        return None
    if not _authorized():
        return jsonify({"error": "unauthorized"}), 401
    return None


print("-" * 45)
print("   STARTING AXIS HYBRID BRIDGE...")
print("-" * 45)
engine = AxisHybridEngine()
print("-" * 45)
print(f"   AXIS BRIDGE // ONLINE  ->  http://{BIND_HOST}:{BIND_PORT}")
if BIND_HOST != "127.0.0.1" and not API_TOKEN:
    print("   !! WARNING: bound beyond loopback with no AXIS_API_TOKEN set.")
print("-" * 45)


@app.route("/")
def index():
    """Service descriptor -- this server is an API, it does not serve a UI."""
    return jsonify({
        "service": "axis-hybrid",
        "endpoints": {
            "POST /process": {"message": "str"},
            "POST /speak": {"text": "str"},
            "GET /health": {},
        },
    })


@app.route("/process", methods=["POST"])
def process_command():
    try:
        data = request.get_json(silent=True) or {}
        user_input = (data.get("message") or "").strip()[:8000]
        if not user_input:
            return jsonify({"response": ""})

        # Log only metadata, never the message itself -- conversation content is
        # exactly what the privacy gate exists to keep off disk and out of logs.
        result = engine.process(user_input)
        log.info("turn route=%s provider=%s intent=%s emotion=%s sensitive=%s chars=%d",
                 result.route, result.provider, result.intent, result.emotion,
                 result.sensitive, len(user_input))

        return jsonify({
            "response": result.response,
            "route": result.route,
            "provider": result.provider,
            "model": result.model,
            "intent": result.intent,
            "emotion": result.emotion,
            "sensitive": result.sensitive,
        })
    except Exception:
        # Log the trace server-side; return an opaque message so internals
        # (paths, module names, keys in messages) are never leaked to callers.
        log.exception("error handling /process")
        return jsonify({"response": "Internal error in AXIS core."}), 500


@app.route("/speak", methods=["POST"])
def speak():
    """Local neural TTS via Piper. Returns audio/wav, or 503 if unavailable."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()[:2000]
    if not text:
        return Response(status=204)
    if not piper_tts.available():
        return jsonify({"error": "piper_unavailable"}), 503
    wav = piper_tts.synthesize(text)
    if not wav:
        return jsonify({"error": "synthesis_failed"}), 503
    return Response(wav, mimetype="audio/wav")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "online", "piper": piper_tts.available()})


if __name__ == "__main__":
    # debug=False: the Werkzeug debugger is a remote-code-execution console.
    app.run(host=BIND_HOST, port=BIND_PORT, debug=False)
