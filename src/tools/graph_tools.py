"""
Tools for graph routing and document grading.
"""

from typing import Literal

from src.config.settings import Config
from src.llms.openai import llm
from src.models.state import State
from src.models.verification_result import VerificationResult
from src.tools.common_tools import evidence_messages

config = Config()


def routing_tool(state: State) -> Literal["retriever", "general_llm", "web_search"]:
    """
    Route the graph to the appropriate node based on query classification.

    Args:
        state (State): The current state of the graph.

    Returns:
        The next node to execute: "retriever", "general_llm", or "web_search".
    """
    if state["route"] == "index":
        return "retriever"
    elif state["route"] == "general":
        return "general_llm"
    else:
        return "web_search"


def doc_tool(state: State) -> Literal["rewrite", "generate", "web_search"]:
    """
    Determine whether the query needs rewriting based on grading score.

    Args:
        state (State): The current state of the graph.

    Returns:
        Generate from relevant context, try one rewrite, then use web search.
    """
    score = state["binary_score"]
    if score == "yes":
        return "generate"
    if state.get("rewrite_attempted", False):
        return "web_search"
    return "rewrite"


def verify_answer(context: str, answer: str) -> bool:
    """Check a candidate against retrieved text without seeing the user request."""
    if not context.strip() or not answer:
        return False
    verifier = llm.with_structured_output(VerificationResult)
    result = verifier.invoke(evidence_messages(config.prompt("verify_prompt"), context=context, answer=answer))
    return result is not None and result.faithful
