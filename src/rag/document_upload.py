"""
Document upload and processing module.
"""

import os
import tempfile

from fastapi import HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import APIError

from src.core.service_errors import service_error
from src.rag.retriever_setup import retriever_chain

MAX_UPLOAD_BYTES = 10_000_000


def documents(description: str, file: UploadFile) -> bool:
    """
    Process and upload a document for RAG.

    Validates inputs, loads and chunks the text,
    and stores them in the vector database.

    Args:
        description: User-provided document description.
        file: The uploaded file (PDF or TXT).

    Returns:
        Boolean indicating success of the upload process.

    Raises:
        HTTPException: If file type is not supported or loading fails.
    """
    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )
    if not description.strip():
        raise HTTPException(status_code=400, detail="A description is required")

    file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 10 MB limit.")

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension
    ) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        if extension == ".pdf":
            loader = PyPDFLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
        docs = loader.load()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read"
        ) from e
    finally:
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise HTTPException(status_code=400, detail="The file has no extractable text")

    try:
        retriever_chain(chunks)
    except APIError as error:
        raise service_error("Gemini", error) from error
    except Exception as e:
        raise HTTPException(status_code=502, detail="Document indexing failed") from e
    return True




