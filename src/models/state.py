"""
State model for the graph-based RAG system.
"""

from typing import TypedDict, Annotated, Literal, NotRequired, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class State(TypedDict):
    """State schema for the RAG graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    binary_score: Optional[str]
    route: Optional[str]
    latest_query: Optional[str]
    rewrite_attempted: NotRequired[bool]
    classifier_route: NotRequired[str]
    document_question: NotRequired[bool]
    document_only: NotRequired[bool]
    context_origin: NotRequired[Literal["document", "web", "none"]]
    contexts: NotRequired[list[str]]
    sources: NotRequired[list[str]]
    fallback: NotRequired[bool]
