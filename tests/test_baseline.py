import unittest
import numpy as np
from codelens.baseline import rank, source_coverage, fixed_chunks
from codelens.loader import RepositorySnapshot, SourceFile


class CharacterTokenizer:
    """Deterministic test double; no download needed for source-boundary tests."""
    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i+1) for i in range(len(text))]}


class BaselineTests(unittest.TestCase):
    def test_windows_preserve_source_and_overlap_without_gaps(self):
        source = SourceFile("a.py", "x = 1\ny = 2\n")
        chunks = fixed_chunks(RepositorySnapshot("abc", ".", (source,)), CharacterTokenizer(), 5, 2)
        covered = set()
        for c in chunks:
            self.assertEqual(c["text"], source.text[c["start_char"]:c["end_char"]])
            covered.update(range(c["start_char"], c["end_char"]))
        self.assertEqual(covered, set(range(len(source.text))))
        self.assertEqual(source_coverage(chunks, {"a.py": source.text})[0]["spans"], [{"start_line": 1, "end_line": 2}])
        with self.assertRaises(ValueError):
            fixed_chunks(RepositorySnapshot("abc", ".", (source,)), CharacterTokenizer(), 5, 5)

    def test_partial_lines_are_not_overcredited_but_union_is(self):
        files = {"a.py": "abcdef\nxyz\n"}
        left = {"file_path": "a.py", "start_char": 0, "end_char": 3}
        right = {"file_path": "a.py", "start_char": 3, "end_char": 7}
        self.assertEqual(source_coverage([left], files)[0]["spans"], [])
        self.assertEqual(source_coverage([left, right], files)[0]["spans"], [{"start_line": 1, "end_line": 1}])

    def test_cosine_order_and_top_k(self):
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        self.assertEqual(rank(vectors, np.array([1., 0.]), 2), [(0, 1.), (1, 0.)])


if __name__ == "__main__":
    unittest.main()
