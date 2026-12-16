import unittest
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from langchain_google_genai._common import GoogleGenerativeAIError
from pinecone.exceptions import PineconeException

from jajantimes_chatbot.main import app
from jajantimes_chatbot.services import gemini_chain


class TestInvalidInputHandling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint_returns_ok(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_empty_and_whitespace_query_rejected(self):
        for bad_query in ("", "   \n\t "):
            with self.subTest(query=bad_query):
                resp = self.client.post("/chat", json={"query": bad_query})
                self.assertEqual(resp.status_code, 422)
                body = resp.json()
                self.assertEqual(body["error_code"], "INVALID_INPUT")
                self.assertIn("Pertanyaan tidak boleh kosong", body["detail"])

    def test_query_too_long_rejected(self):
        resp = self.client.post("/chat", json={"query": "a" * 1001})
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["error_code"], "INVALID_INPUT")
        self.assertIn("terlalu panjang", body["detail"])

    def test_missing_query_field_rejected(self):
        resp = self.client.post("/chat", json={"history": []})
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["error_code"], "INVALID_INPUT")
        self.assertIn("query", body["detail"])

    def test_wrong_field_types_rejected(self):
        resp = self.client.post(
            "/chat", json={"query": 12345, "history": "bukan-list"}
        )
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["error_code"], "INVALID_INPUT")
        self.assertIn("Tipe data", body["detail"])

    def test_malformed_json_rejected(self):
        resp = self.client.post(
            "/chat",
            content="{invalid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["error_code"], "INVALID_INPUT")
        self.assertIn("JSON", body["detail"])

    def test_history_too_many_items_rejected(self):
        resp = self.client.post(
            "/chat",
            json={"query": "Halo", "history": [f"msg {i}" for i in range(51)]},
        )
        self.assertEqual(resp.status_code, 422)
        body = resp.json()
        self.assertEqual(body["error_code"], "INVALID_INPUT")
        self.assertIn("Riwayat percakapan terlalu panjang", body["detail"])


class TestAIServiceFailureHandling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_generative_model_timeout_returns_504(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = httpx.ReadTimeout(
            "Request timed out"
        )

        with (
            patch.object(
                gemini_chain,
                "get_relevant_context",
                return_value="Informasi 1:\nJawaban: Brownies Mini Rp3.000.",
            ),
            patch.object(
                gemini_chain,
                "get_genai_client",
                return_value=fake_client,
            ),
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 504)
        body = resp.json()
        self.assertEqual(body["error_code"], "AI_TIMEOUT")
        self.assertIn("terlalu lambat", body["detail"])

    def test_embedding_timeout_returns_504(self):
        fake_vectorstore = MagicMock()
        fake_vectorstore.similarity_search_with_score.side_effect = TimeoutError(
            "Embedding request timed out"
        )

        with patch.object(
            gemini_chain,
            "get_vectorstore",
            return_value=fake_vectorstore,
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 504)
        body = resp.json()
        self.assertEqual(body["error_code"], "AI_TIMEOUT")
        self.assertIn("terlalu lambat", body["detail"])

    def test_generative_model_quota_exceeded_returns_429(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded",
                }
            },
        )

        with (
            patch.object(
                gemini_chain,
                "get_relevant_context",
                return_value="Informasi 1:\nJawaban: Brownies Mini Rp3.000.",
            ),
            patch.object(
                gemini_chain,
                "get_genai_client",
                return_value=fake_client,
            ),
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 429)
        body = resp.json()
        self.assertEqual(body["error_code"], "QUOTA_EXCEEDED")
        self.assertIn("batas kuota", body["detail"])

    def test_embedding_quota_exceeded_returns_429(self):
        fake_vectorstore = MagicMock()
        fake_vectorstore.similarity_search_with_score.side_effect = (
            GoogleGenerativeAIError("429 RESOURCE_EXHAUSTED: Free tier quota exceeded")
        )

        with patch.object(
            gemini_chain,
            "get_vectorstore",
            return_value=fake_vectorstore,
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 429)
        body = resp.json()
        self.assertEqual(body["error_code"], "QUOTA_EXCEEDED")
        self.assertIn("batas kuota", body["detail"])

    def test_pinecone_error_returns_503(self):
        fake_vectorstore = MagicMock()
        fake_vectorstore.similarity_search_with_score.side_effect = PineconeException(
            "Pinecone unavailable"
        )

        with patch.object(
            gemini_chain,
            "get_vectorstore",
            return_value=fake_vectorstore,
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 503)
        body = resp.json()
        self.assertEqual(body["error_code"], "AI_SERVICE_UNAVAILABLE")
        self.assertIn("gangguan sementara", body["detail"])

    def test_generative_server_error_returns_503(self):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = genai_errors.ServerError(
            503,
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "Backend unavailable",
                }
            },
        )

        with (
            patch.object(
                gemini_chain,
                "get_relevant_context",
                return_value="Informasi 1:\nJawaban: Brownies Mini Rp3.000.",
            ),
            patch.object(
                gemini_chain,
                "get_genai_client",
                return_value=fake_client,
            ),
        ):
            resp = self.client.post("/chat", json={"query": "Harga brownies mini?"})

        self.assertEqual(resp.status_code, 503)
        body = resp.json()
        self.assertEqual(body["error_code"], "AI_SERVICE_UNAVAILABLE")
        self.assertIn("gangguan sementara", body["detail"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
