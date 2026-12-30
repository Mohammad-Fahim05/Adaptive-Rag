"""Build the in-memory FAISS index and expose it as a LangChain tool."""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import create_retriever_tool
from langchain_openai import OpenAIEmbeddings

from src.core.config import GEMINI_API_BASE, settings

if settings.GEMINI_API_KEY:
    embeddings = OpenAIEmbeddings(
        model="gemini-embedding-001",
        api_key=settings.GEMINI_API_KEY,
        base_url=GEMINI_API_BASE,
        check_embedding_ctx_length=False,
        chunk_size=32,
        request_timeout=30,
        max_retries=1,
    )
else:
    embeddings = OpenAIEmbeddings()

_indexed_document: tuple[FAISS, str] | None = None


def retriever_chain(chunks: list[Document], description: str) -> None:
    """Replace the current index after the latest upload is embedded."""
    global _indexed_document
    vectorstore = FAISS.from_documents(chunks, embeddings)
    _indexed_document = (vectorstore, description)


def get_retriever():
    """Return a tool for the currently indexed document, if any."""
    indexed_document = _indexed_document
    if indexed_document is None:
        return None

    vectorstore, description = indexed_document
    return create_retriever_tool(
        vectorstore.as_retriever(),
        "retriever_customer_uploaded_documents",
        f"Answer questions about the uploaded document: {description}",
    )
