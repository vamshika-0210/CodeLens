import math
import unittest
import numpy as np

from codelens.hybrid import embedding_windows, rank_parents
from codelens.lexical import BM25, terms, reciprocal_rank_fusion
from test_baseline import CharacterTokenizer


class HybridTests(unittest.TestCase):
    def test_identifier_parts_and_bm25_formula(self):
        tokens = terms("build_user_content HTTPServer")
        self.assertIn("build_user_content", tokens)
        self.assertTrue({"build", "user", "content", "httpserver", "http", "server"} <= set(tokens))
        lexical = BM25(["apple apple", "banana"])
        expected = math.log(2)*2*2.5/(2+1.5*(0.25+0.75*2/1.5))
        result = lexical.rank("apple")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 0)
        self.assertAlmostEqual(result[0][1], expected)
        self.assertEqual(lexical.rank("missing_identifier"), [])
        self.assertEqual(BM25([]).rank("apple"), [])

    def test_rrf_uses_ranks_not_incompatible_raw_scores(self):
        rankings = [[(0, 0.9), (1, 0.8)], [(1, 500), (2, 100)]]
        fused = reciprocal_rank_fusion(rankings)
        self.assertEqual(fused[0][0], 1)
        self.assertAlmostEqual(fused[0][1], 1/62+1/61)

    def test_max_window_scores_return_distinct_parents(self):
        vectors = np.array([[1., 0.], [0.9, 0.1], [0., 1.]])
        ranked = rank_parents(vectors, np.array([0, 0, 1]), np.array([1., 0.]), 2)
        self.assertEqual(ranked, [(0, 1.), (1, 0.)])

    def test_long_parent_kept_intact_and_all_body_characters_embedded(self):
        body = "".join(chr(0x400+i) for i in range(200))
        chunk = {"context_header": "File: a.py", "chunk_id": "x", "spans": [{"text": body}]}
        windows = embedding_windows(chunk, CharacterTokenizer(), 80)
        prefix = chunk["context_header"] + "\n\n"
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(w.startswith(prefix) and len(w)<=80 for w in windows))
        self.assertEqual(set("".join(w[len(prefix):] for w in windows)), set(body))
        self.assertEqual(chunk["spans"][0]["text"], body)


if __name__ == "__main__":
    unittest.main()
