import unittest
from unittest.mock import Mock

import torch

from papermind.reranker import CrossEncoder


class RerankerTests(unittest.TestCase):
    def test_stable_reordering_preserves_rrf_metadata_and_limits_output(self):
        scorer = CrossEncoder.__new__(CrossEncoder)
        scorer.score = Mock(return_value=[
            {"score": 1.0}, {"score": 5.0}, {"score": 5.0},
        ])
        hits = [{"score": 1/(60+i), "chunk": {"text": str(i)}} for i in (1, 2, 3)]
        found = scorer.rerank("query", hits, 2)
        scorer.score.assert_called_once_with("query", ["1", "2", "3"])
        self.assertEqual([row["rrf_rank"] for row in found], [2, 3])
        self.assertEqual(found[0]["rrf_score"], hits[1]["score"])
        self.assertEqual(found[0]["score"], 5.0)
        self.assertEqual(hits[1]["score"], 1/62)

    def test_pair_lengths_record_actual_truncation_before_padding(self):
        scorer = CrossEncoder.__new__(CrossEncoder)
        scorer.batch_size = 2
        scorer.max_length = 5
        scorer.device = torch.device("cpu")
        scorer.tokenizer = Mock(side_effect=[{"input_ids": [[1] * 7, [2] * 4]},
                                             {"input_ids": [[1] * 5, [2] * 4]}])
        scorer.tokenizer.pad.return_value.to.return_value = {"input_ids": torch.ones(2, 5)}
        scorer.model = Mock()
        scorer.model.return_value.logits = torch.tensor([[0.2], [0.8]])
        found = scorer.score("Q", ["long", "short"])
        self.assertEqual([(s["input_tokens"], s["used_tokens"], s["truncated"]) for s in found],
                         [(7, 5, True), (4, 4, False)])
        self.assertEqual(scorer.tokenizer.call_args_list[0].args, (["Q", "Q"], ["long", "short"]))
        self.assertEqual(scorer.tokenizer.call_args_list[1].kwargs["truncation"], "longest_first")
        self.assertAlmostEqual(found[1]["score"], 0.8)


if __name__ == "__main__":
    unittest.main()
