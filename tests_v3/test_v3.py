import unittest
from unittest.mock import Mock, patch

from papermind.rag import GenerationError
from v3.adaptive import ask, plan_queries, quote_in_source, verify_answer
from v3.provider import Budget, Provider


PAPERS = [{"title": "RAG", "document_id": "rag"}, {"title": "REALM", "document_id": "realm"}]
SOURCES = [{"citation_id": 1, "title": "RAG", "text": "The document encoder is fixed."},
           {"citation_id": 2, "title": "REALM", "text": "The retriever is trained during pre-training."}]


class AdaptiveTests(unittest.TestCase):
    def test_budget_limits_calls_and_reserved_tokens(self):
        budget = Budget(max_calls=2, max_tokens=30)
        budget.reserve(10, 10)
        with self.assertRaises(GenerationError):
            budget.reserve(10, 5)
        budget.reserve(4, 4)
        with self.assertRaises(GenerationError):
            budget.reserve(1, 1)

    def test_simple_and_cross_paper_routes(self):
        self.assertEqual(plan_queries("What is MIPS?", PAPERS, [], None, None, Budget(), True),
                         ("single", [("What is MIPS?", None)]))
        route, jobs = plan_queries("Compare RAG and REALM", PAPERS, PAPERS, None, None, Budget(), True)
        self.assertEqual(route, "multi")
        self.assertEqual([scope for _, scope in jobs], [None, "rag", "realm"])

    def test_scope_is_enforced(self):
        provider = Mock()
        provider.call.return_value = {"queries": [{"query": "other collection", "paper": "REALM"}]}
        _, jobs = plan_queries("Compare RAG and REALM", PAPERS, PAPERS, "rag", provider, Budget(), True)
        self.assertTrue(all(scope == "rag" for _, scope in jobs))

    def test_valid_citation_number_does_not_guarantee_support(self):
        provider = Mock()
        provider.call.return_value = {"complete": True, "claims": [
            {"cite": 2, "claim": "Frozen document encoder", "quote": SOURCES[0]["text"], "supported": True}]}
        outcome = verify_answer("How is RAG trained?", "The document encoder is fixed [2].",
                                SOURCES, provider, Budget())
        self.assertFalse(outcome["valid"])
        self.assertEqual(outcome["state"], "unsupported")

    def test_supported_partial_answer(self):
        provider = Mock()
        provider.call.return_value = {"complete": False, "missing": ["Explain REALM"],
                                      "claims": [{"cite": 1, "claim": "Frozen encoder",
                                                  "quote": SOURCES[0]["text"], "supported": True}]}
        self.assertTrue(quote_in_source(provider.call.return_value["claims"][0], {1: SOURCES[0]}))
        outcome = verify_answer("Compare", "The document encoder is fixed [1].", SOURCES, provider, Budget())
        self.assertEqual((outcome["state"], outcome["valid"]), ("partial", True))

    def test_empty_library_abstains_without_api(self):
        library = Mock()
        library.list_papers.return_value = []
        library.load.return_value = (None, [], None)
        provider = Mock()
        with patch("v3.adaptive.fused_hits", return_value=[]):
            result = ask("What is RAG?", library, None, None, provider=provider)
        self.assertEqual(result["status"], "abstained")
        provider.call.assert_not_called()
        self.assertEqual(result["trace"][-1]["queries"], 1)

    def test_http_failure_is_sanitized_and_still_spends_a_call(self):
        backend = Mock(model="model", url="https://example.test", key="placeholder")
        backend.session.post.return_value.status_code = 401
        provider = Provider(backend)
        budget = Budget()
        with self.assertRaisesRegex(GenerationError, "HTTP 401"):
            provider.call([{"role": "user", "content": "hello"}], budget)
        self.assertEqual(budget.calls, 1)


if __name__ == "__main__":
    unittest.main()
