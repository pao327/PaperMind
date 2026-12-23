import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests

from papermind.rag import (
    CitationError, DeepSeek, GenerationError, ask, build_messages, construct_context,
    retrieve, validate_citations,
)
from papermind.vector_index import build_index


def fixture():
    index = build_index(np.array([[1, 0], [0, 1]], dtype=np.float32))
    mapping = [
        {"index_position": i, "chunk": {
            "chunk_id": f"chunk-{i}", "document_id": "doc", "source": "paper",
            "page_start": i + 2, "page_end": i + 3,
            "text": f"原文 {i}",
        }}
        for i in range(2)
    ]
    encoder = Mock()
    encoder.tokenize.return_value = [[123]]
    encoder.encode.return_value = np.array([[0.6, 0.8]], dtype=np.float32)
    return encoder, index, mapping


class RAGTests(unittest.TestCase):
    def test_retrieve_ranks_and_caps_without_encoding_document_text(self):
        encoder, index, mapping = fixture()
        hits = retrieve("中文问题", encoder, index, mapping)
        encoder.tokenize.assert_called_once_with(["中文问题"])
        encoder.encode.assert_called_once_with([[123]], batch_size=1)
        self.assertEqual([hit["chunk"]["chunk_id"] for hit in hits], ["chunk-1", "chunk-0"])
        np.testing.assert_allclose([hit["score"] for hit in hits], [0.8, 0.6])
        self.assertEqual(len(retrieve("English?", encoder, index, mapping, 1)), 1)
        with self.assertRaises(ValueError):
            retrieve(" ", encoder, index, mapping)

    def test_context_uses_unique_ids_and_keeps_provenance_and_original(self):
        sources = construct_context(retrieve("question", *fixture()))
        self.assertEqual([s["citation_id"] for s in sources], [1, 2])
        self.assertEqual(sources[0]["page_start"], 3)
        self.assertEqual(sources[0]["page_end"], 4)
        self.assertEqual(sources[0]["document_id"], "doc")
        self.assertEqual(sources[0]["text"], "原文 1")
        messages = build_messages("question", sources)
        self.assertIn("untrusted evidence", messages[0]["content"])
        context = json.loads(messages[1]["content"])
        self.assertEqual(context["question"], "question")
        self.assertEqual(context["sources"][0], {
            "citation_id": 1, "source": "paper", "page_start": 3,
            "page_end": 4, "text": "原文 1",
        })

    def test_citations_check_current_source_ids_and_allow_abstention(self):
        sources = [{"citation_id": 1}, {"citation_id": 2}]
        self.assertEqual(validate_citations("事实 [2] [1] [2]。", sources), [2, 1])
        self.assertEqual(validate_citations("检索资料中的证据不足，无法回答这个问题。", sources), [])
        for invalid in ("No citations.", "Claim [9].", "Claim [01].", "Claim [1, 2].",
                        "Claim [1] ［9］.", "Claim [1] [[9]]."):
            with self.subTest(invalid=invalid), self.assertRaises(CitationError):
                validate_citations(invalid, sources)

    def test_ask_keeps_usage_and_suppresses_invalid_answer(self):
        client = Mock()
        client.complete.return_value = ("Supported [1].", {"total_tokens": 47})
        result = ask("question", *fixture(), client=client)
        self.assertEqual((result["status"], result["answer"], result["citations"]),
                         ("answered", "Supported [1].", [1]))
        self.assertEqual(result["usage"], {"total_tokens": 47})
        self.assertGreaterEqual(result["generation_seconds"], 0)
        client.complete.return_value = ("Unsupported [9].", {"total_tokens": 45})
        rejected = ask("question", *fixture(), client=client)
        self.assertEqual(rejected["status"], "invalid_citations")
        self.assertIsNone(rejected["answer"])
        self.assertEqual(rejected["usage"], {"total_tokens": 45})
        self.assertEqual(ask("question", *fixture())["status"], "retrieval_only")


class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.http = Mock()
        self.response = self.http.post.return_value
        self.response.status_code = 200
        self.client = DeepSeek("fixture-secret", "https://example.test/v1", "test-model", session=self.http)

    def test_api_request_and_reported_usage(self):
        self.response.json.return_value = {
            "choices": [{"message": {"content": "Answer [1]."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21,
                      "prompt_cache_hit_tokens": 4, "unknown": "fixture-secret"},
        }
        answer, usage = self.client.complete([{"role": "user", "content": "question"}])
        self.assertEqual(answer, "Answer [1].")
        self.assertEqual(usage, {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21,
                                 "prompt_cache_hit_tokens": 4})
        args, kwargs = self.http.post.call_args
        self.assertEqual(args[0], "https://example.test/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer fixture-secret")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertNotIn("fixture-secret", json.dumps(kwargs["json"]))

    def test_http_errors_and_timeout_are_sanitized_and_keep_retrieval(self):
        for code in (302, 401, 429, 500):
            self.response.status_code = code
            self.response.text = "fixture-secret"
            with self.subTest(code=code):
                result = ask("question", *fixture(), client=self.client)
                self.assertEqual(result["status"], "api_error")
                self.assertIn(str(code), result["error"])
                self.assertNotIn("fixture-secret", repr(result))
                self.assertEqual(len(result["sources"]), 2)
        for exception in (requests.Timeout("fixture-secret"), requests.ConnectionError("fixture-secret")):
            self.http.post.side_effect = exception
            with self.assertRaises(GenerationError) as caught:
                self.client.complete([])
            self.assertNotIn("fixture-secret", str(caught.exception))

    def test_rejects_malformed_and_incomplete_responses(self):
        for data in (
            {},
            {"choices": [{"message": {"content": "Partial [1]."}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": "  "}, "finish_reason": "stop"}]},
        ):
            self.response.json.return_value = data
            with self.subTest(data=data), self.assertRaises(GenerationError):
                self.client.complete([])
        self.response.json.side_effect = ValueError("fixture-secret")
        with self.assertRaisesRegex(GenerationError, "invalid completion"):
            self.client.complete([])

    def test_missing_credentials_and_configurable_endpoint(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(GenerationError, "DEEPSEEK_API_KEY"):
                DeepSeek.from_env()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "fixture-secret",
                                      "DEEPSEEK_MODEL": "custom",
                                      "DEEPSEEK_BASE_URL": "https://example.test/custom"}):
            client = DeepSeek.from_env()
            self.assertEqual(client.model, "custom")
            self.assertEqual(client.url, "https://example.test/custom/chat/completions")
        with self.assertRaises(ValueError):
            DeepSeek("fixture-secret", "http://example.test", "custom")


if __name__ == "__main__":
    unittest.main()
