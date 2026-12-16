import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from jajantimes_chatbot.core import prompts
from jajantimes_chatbot.services import gemini_chain


class TestPromptTemplateAndFewShot(unittest.TestCase):
    def test_system_instruction_contains_business_style_and_few_shot_examples(self):
        instruction = prompts.SYSTEM_INSTRUCTION
        self.assertIn("### PERAN", instruction)
        self.assertIn("### GAYA BAHASA USAHA", instruction)
        self.assertIn("### ATURAN KETAT", instruction)
        self.assertIn("### CONTOH GAYA JAWABAN (FEW-SHOT)", instruction)
        self.assertIn("0896-6772-3845", instruction)
        self.assertIn("Kak", instruction)
        self.assertGreaterEqual(len(prompts.FEW_SHOT_EXAMPLES), 4)

        for idx, example in enumerate(prompts.FEW_SHOT_EXAMPLES, start=1):
            self.assertIn(f"Contoh {idx} ({example['scenario']})", instruction)
            self.assertIn(example["answer"], instruction)

    def test_build_user_prompt_renders_all_sections_and_limits_history(self):
        history = [f"turn-{i}" for i in range(15)]
        prompt = prompts.build_user_prompt(
            query="Harga brownies mini?",
            context="Informasi 1:\nJawaban: Rp3.000 per pcs.",
            history=history,
        )

        self.assertIn("### RIWAYAT PERCAKAPAN", prompt)
        self.assertIn("### PERTANYAAN PELANGGAN\nHarga brownies mini?", prompt)
        self.assertIn("### KONTEKS KNOWLEDGE BASE JAJANTIMES", prompt)
        self.assertIn("### INSTRUKSI JAWABAN", prompt)
        self.assertNotIn("turn-0", prompt)
        self.assertIn("turn-14", prompt)

    def test_gen_response_uses_structured_prompt_and_system_instruction(self):
        fake_response = SimpleNamespace(
            text="Halo Kak! Untuk Brownies Mini harganya Rp3.000 per pcs ya, Kak."
        )
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        with (
            patch.object(
                gemini_chain,
                "get_relevant_context",
                return_value="Informasi 1:\nJawaban: Rp3.000 per pcs.",
            ),
            patch.object(
                gemini_chain,
                "get_genai_client",
                return_value=fake_client,
            ),
        ):
            answer, updated_history = gemini_chain.gen_response(
                "Harga brownies mini?",
                ["user: Halo", "assistant: Halo Kak!"],
            )

        self.assertIn("Kak", answer)
        self.assertEqual(len(updated_history), 4)

        call_kwargs = fake_client.models.generate_content.call_args.kwargs
        self.assertEqual(
            call_kwargs["config"].system_instruction,
            prompts.SYSTEM_INSTRUCTION,
        )
        self.assertIn("### PERTANYAAN PELANGGAN", call_kwargs["contents"])
        self.assertIn("### KONTEKS KNOWLEDGE BASE JAJANTIMES", call_kwargs["contents"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
