"""
API routes for RAG operations.
"""

import os

from fastapi import APIRouter, File, Header, Request, Response, UploadFile
from langchain_core.messages import HumanMessage, AIMessage
from limits import parse
from openai import APIError
from pymongo.errors import PyMongoError
from slowapi import Limiter
from slowapi.util import get_remote_address

from src.core.service_errors import service_error

from src.memory.chat_history_mongo import ChatHistory
from src.models.query_request import QueryRequest
from src.rag.document_upload import documents
from src.rag.graph_builder import builder

def configured_limit(name: str, default: str) -> str:
    value = os.getenv(name, default)
    try:
        parse(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a rate such as {default}") from error
    return value


router = APIRouter()
limiter = Limiter(key_func=get_remote_address, headers_enabled=True)
QUERY_LIMIT = configured_limit("ADAPTIVE_RAG_QUERY_RATE_LIMIT", "5/minute")
UPLOAD_LIMIT = configured_limit("ADAPTIVE_RAG_UPLOAD_RATE_LIMIT", "2/minute")


@router.post("/rag/query")
@limiter.limit(QUERY_LIMIT)
async def rag_query(req: QueryRequest, request: Request, response: Response):
    """
    Process a RAG query and return the result.

    Args:
        req: The query request containing query text and session_id.

    Returns:
        The generated response from the RAG pipeline.
    """
    history = ChatHistory.get_session_history(req.session_id)
    user_message = HumanMessage(content=req.query)
    try:
        messages = await history.get_messages()
    except PyMongoError as error:
        raise service_error("MongoDB", error) from error

    try:
        result = builder.invoke({"messages": [*messages, user_message]})
    except APIError as error:
        raise service_error("Gemini", error) from error

    assistant_message = result["messages"][-1]
    try:
        await history.aadd_messages([user_message, AIMessage(content=assistant_message.content)])
    except PyMongoError as error:
        raise service_error("MongoDB", error) from error

    return {
        "result": assistant_message,
        "route": result["classifier_route"],
        "contexts": result.get("contexts", []),
        "sources": result.get("sources", []),
        "fallback": result.get("fallback", False),
    }


@router.post("/rag/documents/upload")
@limiter.limit(UPLOAD_LIMIT)
async def upload_file(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    description: str = Header(..., alias="X-Description")
):
    """
    Upload a document for RAG processing.

    Args:
        file: The file to upload (PDF or TXT).
        description: Document description provided via header.

    Returns:
        Upload status.
    """
    status_upload = documents(description, file)
    return {"status": status_upload}

