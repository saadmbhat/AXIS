"""
Tool registry for the hybrid engine.

Wraps the existing system_actions module. Importing system_actions pulls in
pyautogui / smtplib / PyPDF2 etc., which are fine on a desktop but unavailable
on a headless cloud Space. So the import is lazy and fault-tolerant: tools that
can't load simply aren't offered, and the router falls back to conversation.
"""

from __future__ import annotations

import json
from collections.abc import Callable


class ToolRegistry:
    # Tools that are safe in a headless/cloud environment (no GUI, no OS control).
    CLOUD_SAFE = {"browse_web", "send_email", "ingest_document", "get_emails", "get_weather"}

    def __init__(self, cloud_safe_only: bool = False):
        self.tools: dict[str, Callable] = {}
        self._load(cloud_safe_only)

    def _load(self, cloud_safe_only: bool):
        try:
            import system_actions as sa
        except Exception as exc:
            print(f"[Tools] system_actions unavailable ({exc}); running tool-less.")
            return

        candidates = {
            "browse_web": getattr(sa, "browse_web", None),
            "get_weather": getattr(sa, "get_weather", None),
            "send_email": getattr(sa, "send_email", None),
            "get_emails": getattr(sa, "get_emails", None),
            "ingest_document": getattr(sa, "ingest_document", None),
            "launch_app": getattr(sa, "launch_app", None),
            "type_text": getattr(sa, "type_text", None),
            "press_hotkey": getattr(sa, "press_hotkey", None),
            "click_coordinates": getattr(sa, "click_coordinates", None),
            "create_directory": getattr(sa, "create_directory", None),
            "rename_file": getattr(sa, "rename_file", None),
            "search_files": getattr(sa, "search_files", None),
            "summarize_text": getattr(sa, "summarize_text", None),
        }
        for name, fn in candidates.items():
            if fn is None:
                continue
            if cloud_safe_only and name not in self.CLOUD_SAFE:
                continue
            self.tools[name] = fn
        print(f"[Tools] Loaded {len(self.tools)} tools: {sorted(self.tools)}")

    def has(self, name: str) -> bool:
        return name in self.tools

    def names(self):
        return list(self.tools)

    def run(self, name: str, arguments: dict) -> str:
        if name not in self.tools:
            return f"Tool '{name}' is not available in this environment."
        if not isinstance(arguments, dict):
            return "Invalid tool arguments."
        try:
            result = self.tools[name](**arguments)
            if isinstance(result, list):
                return json.dumps(result)[:2000]
            return str(result)
        except TypeError as exc:
            return f"Tool '{name}' argument mismatch: {exc}"
        except Exception as exc:
            return f"Tool '{name}' failed: {exc}"
