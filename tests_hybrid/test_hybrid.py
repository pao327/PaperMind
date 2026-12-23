import math
import unittest

from papermind.hybrid import BM25, lexical_tokens, reciprocal_rank_fusion


def hit(position, text):
    return {"index_position": position, "chunk": {"chunk_id": str(position), "text": text}}


class HybridTests(unittest.TestCase):
    def test_mixed_tokenization_preserves_terms_and_numbers(self):
        self.assertEqual(lexical_tokens("ＢＧＥ-M3 中文 1,024 0.75"),
                         ["bge", "m", "3", "中", "文", "中文", "1024", "0.75"])

    def test_bm25_uses_positive_idf_saturation_and_no_zero_padding(self):
        index = BM25([hit(0, "FAIRSEQ 362"), hit(1, "Fairseq other"), hit(2, "unrelated")])
        result = index.search("ＦＡＩＲＳＥＱ 362")
        self.assertEqual([row["index_position"] for row in result], [0, 1])
        self.assertGreater(result[0]["score"], result[1]["score"])
        self.assertEqual(index.search("unknown"), [])
        expected = math.log1p((3 - 1 + 0.5)/(1 + 0.5))
        expected *= 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / (5 / 3)))
        self.assertAlmostEqual(index.search("362")[0]["score"], expected)

    def test_rrf_accumulates_one_based_ranks_and_ignores_original_scores(self):
        a, b, c = [hit(i, str(i)) for i in range(3)]
        results = reciprocal_rank_fusion(([a, b], [c, b, b]), top_k=2)
        self.assertEqual([row["index_position"] for row in results], [1, 0])
        self.assertAlmostEqual(results[0]["score"], 2 / 62)
        self.assertAlmostEqual(results[1]["score"], 1 / 61)

    def test_rrf_can_use_one_nonempty_list(self):
        self.assertEqual(reciprocal_rank_fusion(([hit(1, "x")], []))[0]["index_position"], 1)


if __name__ == "__main__":
    unittest.main()
