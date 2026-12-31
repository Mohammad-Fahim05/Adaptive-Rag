"""
Graph builder module for the adaptive RAG system.
"""

from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langgraph.constants import START, END
from langgraph.graph.state import StateGraph
from requests import RequestException

from src.rag.reAct_agent import get_agent_executor
from src.rag.retriever_setup import get_retriever
from src.config.settings import Config
from src.core.service_errors import service_error
from src.llms.openai import llm
from src.models.grade import Grade
from src.models.route_identifier import RouteIdentifier
from src.models.state import State
from src.tools.graph_tools import routing_tool, doc_tool

config = Config()
DOCUMENT_ANSWER_MISSING = "I could not find the requested information in the uploaded document."


# Node implementations
def query_classifier(state: State):
    """
    Classify the query to determine if it's related to indexed documents.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Updated state with route and latest_query.
    """
    question = state["messages"][-1].content
    retriever = get_retriever()
    context = retriever.invoke(question) if retriever else "No document has been uploaded."

    llm_with_structured_output = llm.with_structured_output(RouteIdentifier)
    classify_prompt = PromptTemplate(
        template=config.prompt("classify_prompt"),
        input_variables=["question", "context"]
    )
    chain = classify_prompt | llm_with_structured_output
    result = chain.invoke({"question": question, "context": context})
    route = result.route
    document_question = result.document_question or result.document_only
    if document_question and (route == "general" or (route == "index" and retriever is None)):
        route = "search"
    elif route == "index" and retriever is None:
        route = "general"
    return {
        "route": route,
        "classifier_route": result.route,
        "latest_query": question,
        "document_question": document_question,
        "document_only": result.document_only,
    }


def general_llm(state: State):
    """
    Fetch general common knowledge result from the LLM.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Updated messages from LLM.
    """
    result = llm.invoke(state["messages"])
    return {"messages": result}


def retriever_node(state: State):
    """
    Retrieve results from vector stores using the reAct agent.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Retrieved text from tool calls.
    """
    retriever = get_retriever()
    result = get_agent_executor(retriever).invoke({"input": state["latest_query"]})
    observations = [
        str(content)
        for action, content in result["intermediate_steps"]
        if action.tool == retriever.name
    ]
    return {
        "messages": [AIMessage(content="\n\n".join(observations))],
        "context_origin": "document",
    }


def grade(state: State):
    """
    Grade the results retrieved from vector stores.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Updated state with binary_score.
    """
    grading_prompt = PromptTemplate(
        template=config.prompt("grading_prompt"),
        input_variables=["question", "context"]
    )
    context = state["messages"][-1].content
    question = state["latest_query"]

    llm_with_grade = llm.with_structured_output(Grade)

    chain_graded = grading_prompt | llm_with_grade
    result = chain_graded.invoke({"question": question, "context": context})

    return {"binary_score": result.binary_score.strip().lower()}


def rewrite_query(state: State):
    """
    Rewrite the query to get better retrieval results.

    Args:
        state (State): State of the question.

    Returns:
        dict: Updated latest_query.
    """
    query = state["latest_query"]
    rewrite_prompt = PromptTemplate(
        template=config.prompt("rewrite_prompt"),
        input_variables=["query"]
    )
    chain = rewrite_prompt | llm
    result = chain.invoke({"query": query})
    return {
        "latest_query": result.content,
        "rewrite_attempted": True,
    }


def generate(state: State):
    """Answer using the evidence selected by the graph."""
    origin = state["context_origin"]
    if origin == "none":
        return {"messages": [AIMessage(content=DOCUMENT_ANSWER_MISSING)], "contexts": []}

    context = state["messages"][-1].content
    question = next(
        message.content for message in reversed(state["messages"])
        if isinstance(message, HumanMessage)
    )
    prompt = PromptTemplate.from_template(config.prompt("generate_prompt"))
    result = (prompt | llm).invoke({"question": question, "context": context, "context_origin": origin})
    answer = result.content
    if origin == "web":
        answer = f"From the web:\n{answer}"
        if state.get("document_question") or state.get("fallback"):
            answer = f"{DOCUMENT_ANSWER_MISSING}\n\n{answer}"
    return {
        "messages": [AIMessage(content=answer)],
        "contexts": [context] if context else [],
    }


def web_search(state: State):
    """
    Search the web for the rewritten query.

    Args:
        state (State): The current state of the graph.

    Returns:
        dict: Search results as messages.
    """
    if state.get("document_only"):
        return {"context_origin": "none", "fallback": False}

    try:
        result = TavilySearchAPIWrapper().results(state["latest_query"])
    except (RequestException, ValueError, KeyError, TypeError) as error:
        raise service_error("Tavily", error) from error
    evidence = [item for item in result if item.get("content")]
    contents = [item["content"] for item in evidence]
    sources = [item["url"] for item in evidence if item.get("url")]

    return {
        "messages": [AIMessage(content="\n\n".join(contents))],
        "sources": sources,
        "context_origin": "web",
        "fallback": state["route"] == "index",
    }


# Build the graph
graph = StateGraph(State)

graph.add_node("query_analysis", query_classifier)
graph.add_node("retriever", retriever_node)
graph.add_node("grade", grade)
graph.add_node("generate", generate)
graph.add_node("rewrite", rewrite_query)
graph.add_node("web_search", web_search)
graph.add_node("general_llm", general_llm)

graph.add_edge(START, "query_analysis")
graph.add_edge("web_search", "generate")
graph.add_edge("retriever", "grade")
graph.add_edge("rewrite", "retriever")
graph.add_conditional_edges("query_analysis", routing_tool)
graph.add_conditional_edges("grade", doc_tool)
graph.add_edge("generate", END)
graph.add_edge("general_llm", END)

builder = graph.compile()

