"""
Proactive scheduler.

Runs in a background thread and drops messages onto a one-slot "proactive
channel" that the UI polls. Kept intentionally simple: no external scheduler
dependency, no persistent state.
"""

from __future__ import annotations

import logging
import threading
import time

from integrations import habit_memory
from integrations import todo_integrator as todo
from integrations.email_fetcher import fetch_unread_emails_summary

log = logging.getLogger("axis.scheduler")

# --------------------------------------------------------------------------- #
# Proactive message channel
# --------------------------------------------------------------------------- #
_LOCK = threading.Lock()
_PROACTIVE_MESSAGE: str | None = None


def set_proactive_message(msg: str) -> None:
    global _PROACTIVE_MESSAGE
    with _LOCK:
        _PROACTIVE_MESSAGE = msg


def get_proactive_message() -> str | None:
    """Return the pending message (if any) and clear the slot."""
    global _PROACTIVE_MESSAGE
    with _LOCK:
        msg, _PROACTIVE_MESSAGE = _PROACTIVE_MESSAGE, None
    return msg


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
def build_morning_briefing() -> str:
    """Compose the morning summary from unread mail, open tasks and habit nudges."""
    try:
        emails = fetch_unread_emails_summary(limit=3)
    except Exception as exc:
        log.warning("email fetch failed: %s", exc)
        emails = "Email unavailable."

    try:
        tasks = todo.list_tasks(limit=5) or []
        tasks_text = "\n".join(
            f"- [{t.get('source')}] {t.get('title')}" for t in tasks[:5]
        ) or "No open tasks."
    except Exception as exc:
        log.warning("task fetch failed: %s", exc)
        tasks_text = "Tasks unavailable."

    try:
        nudges = habit_memory.recommend_nudges() or []
        nudges_text = " ".join(n["msg"] for n in nudges) or "Nothing to flag."
    except Exception as exc:
        log.warning("habit nudges failed: %s", exc)
        nudges_text = ""

    return (
        f"Morning summary:\nEmails:\n{emails}\n\n"
        f"Tasks:\n{tasks_text}\n\nSuggestions:\n{nudges_text}"
    )


def morning_job() -> None:
    set_proactive_message(build_morning_briefing())


# --------------------------------------------------------------------------- #
# Scheduler loop
# --------------------------------------------------------------------------- #
class Scheduler:
    """Fires the morning briefing once a day and an hourly check-in."""

    def __init__(self, morning_hour: int = 8, tick_seconds: int = 30):
        self.morning_hour = morning_hour
        self.tick_seconds = tick_seconds
        self.last_hour = -1
        self.sent_morning_report = False   # was missing -> AttributeError in run()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run(self) -> None:
        while not self._stop.is_set():
            hour = time.localtime().tm_hour

            if hour == self.morning_hour:
                if not self.sent_morning_report:
                    morning_job()
                    self.sent_morning_report = True
            else:
                self.sent_morning_report = False

            if hour != self.last_hour:
                self.last_hour = hour
                if hour != self.morning_hour:
                    set_proactive_message("Hourly check-in: all systems nominal.")

            self._stop.wait(self.tick_seconds)

    def start(self) -> Scheduler:
        if self._thread and self._thread.is_alive():
            return self
        self._thread = threading.Thread(target=self.run, name="axis-scheduler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(build_morning_briefing())
