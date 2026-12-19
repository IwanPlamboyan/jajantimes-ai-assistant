import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from jajantimes_chatbot.api.routes import chat as chat_route
from jajantimes_chatbot.main import app
from jajantimes_chatbot.services import intent_classifier


class TestIntentClassifierAndRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_clean_normalizes_punctuation_case_and_whitespace(self):
        self.assertEqual(
            intent_classifier.clean("  Harga Brownies-Mini!! Brp??  "),
            "harga brownies mini brp",
        )

    def test_predict_intent_loads_model_and_classifies_queries(self):
        intent_classifier.load_intent_model.cache_clear()
        self.assertEqual(
            intent_classifier.predict_intent("Harga brownies mini berapa ya?"),
            "ask_product",
        )
        self.assertEqual(
            intent_classifier.predict_intent("Pesanan saya telat dan rusak, kecewa!"),
            "complaint",
        )

    def test_chat_complaint_returns_escalation_response_without_calling_llm(self):
        with patch.object(chat_route, "gen_response") as mock_gen_response:
            resp = self.client.post(
                "/chat",
                json={
                    "query": "Pesanan saya kemarin penyok dan rusak kak!",
                    "history": ["user: Halo", "assistant: Halo Kak!"],
                },
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        mock_gen_response.assert_not_called()
        body = resp.json()
        self.assertIn("0896-6772-3845", body["response"])
        self.assertEqual(len(body["history"]), 4)
        self.assertEqual(
            body["history"][-2],
            "user: Pesanan saya kemarin penyok dan rusak kak!",
        )

    def test_chat_non_complaint_delegates_to_gen_response(self):
        with patch.object(
            chat_route,
            "gen_response",
            return_value=(
                "Halo Kak! Brownies Mini Rp3.000.",
                ["user: Harga brownies mini?", "assistant: Halo Kak! Brownies Mini Rp3.000."],
            ),
        ) as mock_gen_response:
            resp = self.client.post(
                "/chat",
                json={"query": "Harga brownies mini?", "history": []},
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        mock_gen_response.assert_called_once_with("Harga brownies mini?", [])
        self.assertIn("Rp3.000", resp.json()["response"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
