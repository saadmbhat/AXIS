"""
LangGraph orchestration build.

Defines the AXIS reasoning graph as an explicit state machine. This is the
"structured, context-aware reasoning" path: each node is a discrete cognitive
stage and the edges encode the contextual transitions between them.

    understand -> privacy_gate -> route -> retrieve -> act -> respond -> END

The node *logic* lives on the engine (hybrid/engine.py) so the sequential
fallback and the graph share exactly one implementation. This module only wires
them into a langgraph.StateGraph. If langgraph isn't installed, importing this
module raises and the engine silently uses its sequential pipeline.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph


class AxisState(TypedDict, total=False):
    user_input: str
    audio: Any
    sample_rate: int
    intent: str
    tool_name: str
    emotion: str
    emotion_source: str
    sensitive: bool
    sensitivity_reason: str
    route: str
    route_reason: str
    datetime_kind: str
    history: list[Any]
    recall: list[str]
    response: str
    provider: str
    model: str


def build_graph(engine):
    """Compile the AXIS LangGraph using the engine's node implementations."""
    g = StateGraph(AxisState)

    g.add_node("understand", engine.node_understand)
    g.add_node("privacy_gate", engine.node_privacy_gate)
    g.add_node("route", engine.node_route)
    g.add_node("retrieve", engine.node_retrieve)
    g.add_node("act", engine.node_act)
    g.add_node("respond", engine.node_respond)

    g.set_entry_point("understand")
    g.add_edge("understand", "privacy_gate")
    g.add_edge("privacy_gate", "route")

    # After routing, memory/tool/fallback paths skip retrieval of dialogue
    # context (they don't need it); conversational paths retrieve first.
    def after_route(state: AxisState) -> str:
        return "retrieve" if state.get("route") in ("local", "cloud") else "act"

    g.add_conditional_edges("route", after_route, {"retrieve": "retrieve", "act": "act"})
    g.add_edge("retrieve", "act")
    g.add_edge("act", "respond")
    g.add_edge("respond", END)

    return g.compile()
