"""
Optional desktop integrations for AXIS.

These modules are *not* imported by the hybrid engine. They are opt-in helpers
for the full desktop build (inbox triage, habit tracking, a lightweight to-do
store, cloud TTS, and a proactive scheduler). Each one degrades to a clear
error message when its credentials or optional dependencies are absent.
"""

__all__ = [
    "email_fetcher",
    "habit_memory",
    "scheduler",
    "speaker",
    "todo_integrator",
]
