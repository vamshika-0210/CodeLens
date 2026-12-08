from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from codelens.embeddings import LocalEmbedder, QUERY_PREFIX


class EmbeddingTests(unittest.TestCase):
    def test_cache_separates_queries_and_model_revisions_and_rejects_long_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            embedder = LocalEmbedder.__new__(LocalEmbedder)
            embedder.metadata = {"model_id": "test", "revision": "one"}
            embedder.cache_dir = Path(directory)
            embedder.max_tokens = 100
            embedder.tokenizer = lambda text, **kwargs: {"input_ids": list(text)}
            embedder.model = Mock()
            embedder.model.encode.side_effect = lambda texts, **kwargs: np.array([[1., 0.] for _ in texts])
            first = embedder.encode(["hello"])
            np.testing.assert_equal(first, embedder.encode(["hello"]))
            self.assertEqual(embedder.model.encode.call_count, 1)
            embedder.encode(["hello"], query=True)
            self.assertEqual(embedder.model.encode.call_args.args[0], [QUERY_PREFIX + "hello"])
            embedder.metadata["revision"] = "two"
            embedder.encode(["hello"])
            self.assertEqual(embedder.model.encode.call_count, 3)
            with self.assertRaisesRegex(ValueError, "No truncation"):
                embedder.encode(["x" * 101])
            self.assertEqual(embedder.model.encode.call_count, 3)


if __name__ == "__main__":
    unittest.main()
