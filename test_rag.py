"""Offline checks for the Adaptive RAG API and graph."""

import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from openai import InternalServerError, RateLimitError
from pymongo.errors import ServerSelectionTimeoutError
from requests import HTTPError, Response, Timeout

from src.api import routes
from src.main import app
from src.rag import document_upload, graph_builder


def gemini_error(error_class, status, headers=None):
    request = httpx.Request("POST", "https://example.test/gemini")
    response = httpx.Response(status, request=request, headers=headers)
    return error_class("Private upstream details", response=response, body=None)


class QueryServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.history = AsyncMock()
        self.history.get_messages.return_value = []
        patcher = patch.object(routes.ChatHistory, "get_session_history", return_value=self.history)
        patcher.start()
        self.addCleanup(patcher.stop)

    def query(self):
        return self.client.post("/rag/query", json={"query": "Question?", "session_id": "test"})

    def test_gemini_quota_returns_429_and_does_not_save_failed_turn(self):
        error = gemini_error(RateLimitError, 429, {"Retry-After": "40"})
        with patch.object(routes.builder, "invoke", side_effect=error):
            response = self.query()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "40")
        self.assertEqual(response.json(), {"detail": "Gemini rate limit or quota reached."})
        self.history.aadd_messages.assert_not_awaited()

    def test_gemini_unavailable_returns_503(self):
        error = gemini_error(InternalServerError, 500)
        with patch.object(routes.builder, "invoke", side_effect=error):
            response = self.query()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Gemini is unavailable."})
        self.history.aadd_messages.assert_not_awaited()

    def test_mongo_unavailable_prevents_model_call(self):
        self.history.get_messages.side_effect = ServerSelectionTimeoutError("Private connection details")
        with patch.object(routes.builder, "invoke") as invoke:
            response = self.query()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "MongoDB is unavailable."})
        invoke.assert_not_called()

    def test_successful_query_saves_the_turn_and_preserves_metadata(self):
        reply = AIMessage(content="A grounded reply.")
        with patch.object(routes.builder, "invoke", return_value={
            "messages": [reply], "classifier_route": "index", "contexts": ["Passage"],
        }) as invoke:
            response = self.query()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["content"], reply.content)
        self.assertEqual(response.json()["contexts"], ["Passage"])
        self.assertEqual(invoke.call_args.args[0]["messages"], [HumanMessage(content="Question?")])
        self.history.aadd_messages.assert_awaited_once_with([HumanMessage(content="Question?"), reply])

    def test_tavily_errors_preserve_quota_and_unavailability(self):
        remote_response = Response()
        remote_response.status_code = 432
        for error, expected in ((HTTPError(response=remote_response), 429), (Timeout(), 503)):
            with self.subTest(expected=expected), patch.object(
                graph_builder, "TavilySearchAPIWrapper",
            ) as tavily, patch.object(
                routes.builder, "invoke",
                side_effect=lambda _: graph_builder.web_search({"latest_query": "test", "route": "search"}),
            ):
                tavily.return_value.results.side_effect = error
                response = self.query()
                self.assertEqual(response.status_code, expected)
                self.assertTrue(response.json()["detail"].startswith("Tavily"))


class UploadServiceTests(unittest.TestCase):
    def test_upload_validation_stays_400(self):
        with patch.object(document_upload, "retriever_chain") as embed:
            response = TestClient(app).post(
                "/rag/documents/upload",
                files={"file": ("blank.txt", b"", "text/plain")},
                headers={"X-Description": "Test policy"},
            )
        self.assertEqual(response.status_code, 400)
        embed.assert_not_called()

    def test_embedding_quota_returns_429(self):
        with patch.object(
            document_upload, "enhance_description_with_llm", return_value="Test",
        ), patch.object(
            document_upload, "retriever_chain", side_effect=gemini_error(RateLimitError, 429),
        ):
            response = TestClient(app).post(
                "/rag/documents/upload",
                files={"file": ("policy.txt", b"Meal limit USD 45.", "text/plain")},
                headers={"X-Description": "Test policy"},
            )
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json(), {"detail": "Gemini rate limit or quota reached."})
