# Security

## Threat model

AXIS is an LLM that can act on a machine: it launches applications, reads and
moves files, sends mail and drives the desktop. Every argument reaching a tool
was extracted by a language model from text that the model does not control.

The governing assumption of this codebase is therefore:

> **Any string reaching a tool may be attacker-authored.**

An attacker doesn't need access to the machine. A web page returned by
`browse_web`, an email read by `get_emails`, or a PDF passed to
`ingest_document` all become model context, and text in that context can try to
steer the next tool call. Indirect prompt injection is the realistic attack, not
a hypothetical one.

## Controls

| Control | Where | What it stops |
|---|---|---|
| No shell interpolation, ever | `system_actions.launch_app` | Command injection. Subprocesses take an argv list with `shell=False`; app names are matched against an allow-list, so `notepad & del /f /s /q C:\` matches nothing and runs nothing. |
| Filesystem sandbox | `_resolve_in_sandbox` | Path traversal. Every path is resolved and checked against `AXIS_FILE_ROOT` (default `$HOME`). `../../etc/passwd`, absolute escapes and symlink escapes are refused. |
| Rename is non-clobbering | `rename_file` | Silent destruction of an existing file, and moves out of the sandbox. |
| Bounded walks and reads | `search_files`, `ingest_document` | Resource exhaustion from `search / for *` or a 4 GB "document". |
| Outbound mail deny-by-default | `send_email` | Exfiltration. Sending is disabled until `AXIS_EMAIL_ALLOWLIST` names permitted recipients; addresses are validated and header CR/LF is stripped. |
| Loopback bind + bearer token | `axis_server.py` | Anyone on the LAN driving your desktop. The server binds `127.0.0.1`; widening it without `AXIS_API_TOKEN` prints a warning, and non-loopback callers without a valid token get 401. |
| No CORS origin by default | `axis_server.py` | A malicious web page in your browser POSTing to your local assistant. The API trusts no origin unless `AXIS_ALLOWED_ORIGINS` names one, and never `*`. |
| Opaque error responses | `axis_server.py` | Leaking paths, module names or message content in tracebacks. |
| Metadata-only logging | `axis_server.py` | Conversation content landing in logs — which would defeat the privacy gate. |
| Request size caps | `axis_server.py` | Trivial memory exhaustion via a large POST. |

## The privacy gate

Separate from the controls above, `hybrid/nlu.PrivacyClassifier` screens every
turn for credentials, PII, card numbers and SSNs. A turn that trips it is pinned
to the local tier. If no local model is reachable, the turn is answered with an
on-device fallback message — it is **never** silently upgraded to the cloud.
`hybrid/engine.node_act` also disables the local→cloud failover for sensitive
turns, so a local model failure cannot leak the input.

This is a heuristic, not a guarantee. It catches recognisable secrets; it will
not catch every sensitive disclosure. Treat it as defence in depth.

## Secrets

No credential is committed to this repository, and none is hard-coded. Keys are
read from the environment (optionally via a gitignored `.env`).

`.gitignore` excludes `.env`, `*.key`, `*.pem`, `*credentials*.json`,
`*service-account*.json` and `token.json`. CI runs Gitleaks over the full
history on every push.

If you fork or redeploy this project, do not reuse any key you have previously
pasted into a chat, a screenshot or a support ticket. Rotate it.

## A note on the bundled classifier

`nlu_snips_classifier.joblib` (122 KB) is committed so the intent router works
on a fresh clone. It is a scikit-learn pipeline serialised with joblib, which
means **loading it unpickles Python objects**. That is safe here because the
file is built by `scripts/train_emotion_model.py` in this repository and its
integrity is covered by git — but the same caution applies as to any pickle:
never point `AXIS_RETRIEVER_MODEL` or a classifier path at an artifact from an
untrusted source. `hybrid/nlu.py` wraps every load in a try/except and falls
back to keyword matching, so a corrupt or incompatible artifact degrades rather
than crashes.

## Known limitations

- **Prompt injection is mitigated, not solved.** The sandbox and allow-lists cap
  the blast radius of a successful injection; they don't prevent one.
- **Desktop control is inherently powerful.** `type_text`, `press_hotkey` and
  `click_coordinates` drive real input. They require `pyautogui`, which is not
  in the base requirements — install it only if you want them.
- **The privacy classifier is lexical.** It has no semantic understanding of
  what you consider private.
- **Cloud providers see non-sensitive turns.** That's the design. Run with
  `AXIS_RUNTIME=local` if you want nothing to leave the device.

## Reporting a vulnerability

Open a GitHub security advisory rather than a public issue.
