"""
OpenAI LLM initialization and configuration.
"""

from langchain_openai import ChatOpenAI

from src.core.config import GEMINI_API_BASE, settings

if settings.GEMINI_API_KEY:
    llm = ChatOpenAI(
        model="gemini-3.5-flash-lite",
        api_key=settings.GEMINI_API_KEY,
        base_url=GEMINI_API_BASE,
        reasoning_effort="minimal",
        timeout=30,
        max_retries=1,
    )
else:
    llm = ChatOpenAI(model="gpt-4o")
