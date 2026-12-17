from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from jajantimes_chatbot.embedding import sync_pinecone


class TestSyncPineconeHelpers(unittest.TestCase):
    def test_safe_text_normalizes_empty_and_null_like_values(self):
        self.assertEqual(sync_pinecone.safe_text(None), "")
        self.assertEqual(sync_pinecone.safe_text(float("nan")), "")
        self.assertEqual(sync_pinecone.safe_text("  None "), "")
        self.assertEqual(sync_pinecone.safe_text("NULL"), "")
        self.assertEqual(sync_pinecone.safe_text("  Brownies Mini  "), "Brownies Mini")

    def test_build_text_formats_all_expected_fields(self):
        row = pd.Series(
            {
                "kategori": "Bakery",
                "intent": "ask_price",
                "pertanyaan": "Harga brownies mini?",
                "jawaban": "Rp3.000 per pcs.",
                "menu": "Brownies Mini",
                "info_harga": "Rp3.000",
                "status_info": "known_menu_info",
            }
        )
        rendered = sync_pinecone.build_text(row)
        self.assertIn("Kategori: Bakery", rendered)
        self.assertIn("Jawaban: Rp3.000 per pcs.", rendered)
        self.assertIn("Status info: known_menu_info", rendered)

    def test_load_dataset_validates_file_columns_and_ids(self):
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            with self.assertRaises(FileNotFoundError):
                sync_pinecone.load_dataset(tmp_path / "missing.txt")

            missing_col_file = tmp_path / "missing_col.txt"
            missing_col_file.write_text("id;kategori\nQ1;Bakery\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sync_pinecone.load_dataset(missing_col_file)

            dup_id_file = tmp_path / "dup.txt"
            dup_id_file.write_text(
                "id;Kategori;intent;Pertanyaan;Jawaban;menu;info_harga;status_info\n"
                "Q1;Bakery;ask_price;P1;J1;M1;H1;known_menu_info\n"
                "Q1;Bakery;ask_price;P2;J2;M2;H2;known_menu_info\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                sync_pinecone.load_dataset(dup_id_file)

            valid_file = tmp_path / "valid.txt"
            valid_file.write_text(
                "id;Kategori;intent;Pertanyaan;Jawaban;menu;info_harga;status_info\n"
                " Q1 ;Bakery;ask_price;P1;J1;M1;H1;known_menu_info\n",
                encoding="utf-8",
            )
            df = sync_pinecone.load_dataset(valid_file)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["id"], "Q1")

    def test_embed_with_retry_retries_transient_rate_limit_and_fails_on_daily_quota(self):
        embed_model = MagicMock()
        embed_model.embed_documents.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED: transient"),
            [[0.1, 0.2]],
        ]

        with patch.object(sync_pinecone.time, "sleep") as mock_sleep:
            vectors = sync_pinecone.embed_with_retry(embed_model, ["halo"])

        self.assertEqual(vectors, [[0.1, 0.2]])
        mock_sleep.assert_called_once_with(sync_pinecone.WAIT_SECONDS)

        daily_model = MagicMock()
        daily_model.embed_documents.side_effect = RuntimeError(
            "429 RESOURCE_EXHAUSTED: daily quota exceeded"
        )
        with self.assertRaises(RuntimeError):
            sync_pinecone.embed_with_retry(daily_model, ["halo"])

    def test_sync_with_pinecone_skips_unchanged_and_upserts_changed(self):
        data = pd.DataFrame(
            [
                {
                    "id": "Q1",
                    "kategori": "Bakery",
                    "intent": "ask_price",
                    "pertanyaan": "P1",
                    "jawaban": "J1",
                    "menu": "M1",
                    "info_harga": "H1",
                    "status_info": "known_menu_info",
                },
                {
                    "id": "Q2",
                    "kategori": "Bakery",
                    "intent": "ask_price",
                    "pertanyaan": "P2",
                    "jawaban": "J2",
                    "menu": "M2",
                    "info_harga": "H2",
                    "status_info": "known_menu_info",
                },
            ]
        )

        unchanged_hash = sync_pinecone.text_hash(sync_pinecone.build_text(data.iloc[0]))
        fake_index = MagicMock()
        fake_index.fetch.return_value = SimpleNamespace(
            vectors={
                "Q1": SimpleNamespace(metadata={"text_hash": unchanged_hash}),
                "Q2": SimpleNamespace(metadata={"text_hash": "outdated-hash"}),
            }
        )
        fake_embed_model = MagicMock()
        fake_embed_model.embed_documents.return_value = [[0.5, 0.6]]

        sync_pinecone.sync_with_pinecone(
            data,
            index=fake_index,
            embed_model=fake_embed_model,
        )

        fake_embed_model.embed_documents.assert_called_once()
        self.assertEqual(len(fake_embed_model.embed_documents.call_args.args[0]), 1)
        fake_index.upsert.assert_called_once()
        upserted_vectors = fake_index.upsert.call_args.kwargs["vectors"]
        self.assertEqual(len(upserted_vectors), 1)
        self.assertEqual(upserted_vectors[0]["id"], "Q2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
