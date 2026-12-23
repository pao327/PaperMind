"""Library invariants with real SQLite, FAISS, BM25 and PDF extraction."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import os
import unittest

import numpy as np
import pymupdf

from papermind.embedding import DIMENSION
from papermind.library import Library, hybrid_search
from papermind.stage51 import ask


def pdf(path, text):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 60), text)
        doc.save(path)


class FakeEncoder:
    def tokenize(self, texts):
        return texts

    def encode(self, texts, batch_size):
        vectors = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i, 0 if "alpha" in text.lower() else 1] = 1.0
        return vectors


class FakeReranker:
    def rerank(self, question, hits, top_k):
        return [{**hit, "rrf_rank": i, "input_tokens": 10, "truncated": False}
                for i, hit in enumerate(hits[:top_k], 1)]


class LibraryTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(root / "data/cache/tiktoken"))
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.library = Library(self.path / "library.sqlite3")
        self.encoder = FakeEncoder()
        self.reranker = FakeReranker()
        pdf(self.path / "alpha.pdf", "Alpha uses lexical retrieval.")
        pdf(self.path / "beta.pdf", "Beta uses dense retrieval.")

    def test_duplicate_by_pdf_bytes_and_reopen_delete_and_scope(self):
        a = self.library.import_pdf(self.path / "alpha.pdf", self.encoder)
        b = self.library.import_pdf(self.path / "beta.pdf", self.encoder)
        copied = self.path / "renamed.pdf"
        copied.write_bytes((self.path / "alpha.pdf").read_bytes())
        duplicate = self.library.import_pdf(copied, None)
        self.assertEqual(duplicate["document_id"], a["document_id"])
        self.assertEqual(duplicate["status"], "duplicate")
        reopened = Library(self.library.path)
        self.assertEqual(reopened.verify()["faiss_rows"], 2)
        all_hits = hybrid_search("alpha retrieval", self.encoder, self.reranker, reopened.load())
        self.assertEqual({hit["chunk"]["document_id"] for hit in all_hits},
                         {a["document_id"], b["document_id"]})
        scoped = hybrid_search("retrieval", self.encoder, self.reranker, reopened.load(b["document_id"][:12]))
        self.assertTrue(scoped)
        self.assertEqual({hit["chunk"]["document_id"] for hit in scoped}, {b["document_id"]})
        reopened.delete(b["document_id"])
        self.assertEqual(reopened.verify()["chunks"], 1)
        self.assertTrue((self.path / "beta.pdf").is_file())
        with self.assertRaisesRegex(ValueError, "Unknown"):
            reopened.load(b["document_id"])
        reopened.delete(a["document_id"])
        self.assertEqual(Library(self.library.path).verify()["faiss_rows"], 0)

    def test_index_failure_rolls_back_pdf_chunks_and_both_indexes(self):
        self.library.import_pdf(self.path / "alpha.pdf", self.encoder)
        before = self.library.verify()
        with patch("papermind.library.build_index", side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                self.library.import_pdf(self.path / "beta.pdf", self.encoder)
            with self.assertRaises(RuntimeError):
                self.library.delete(self.library.list_papers()[0]["document_id"])
        self.assertEqual(self.library.verify(), before)
        self.assertEqual(len(self.library.list_papers()), 1)

    def test_corrupt_materialized_indexes_are_detected(self):
        self.library.import_pdf(self.path / "alpha.pdf", self.encoder)
        with closing(self.library.connect()) as db, db:
            db.execute("UPDATE indexes SET lexical='{}'")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.library.load()

    def test_qa_validates_citations_and_only_sends_title_for_local_pdfs(self):
        self.library.import_pdf(self.path / "alpha.pdf", self.encoder)
        client = Mock()
        client.complete.return_value = ("Alpha uses lexical retrieval [1].", {"total_tokens": 12})
        result = ask("What is alpha?", self.library, self.encoder, self.reranker, client=client)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"], [1])
        messages = client.complete.call_args.args[0]
        self.assertIn("Alpha uses lexical retrieval.", messages[-1]["content"])
        self.assertNotIn("file://", messages[-1]["content"])
        client.complete.return_value = ("Outside evidence [9].", None)
        result = ask("What is alpha?", self.library, self.encoder, self.reranker, client=client)
        self.assertEqual(result["status"], "invalid_citations")
        self.assertIsNone(result["answer"])


if __name__ == "__main__":
    unittest.main()
