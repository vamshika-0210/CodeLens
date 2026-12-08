import unittest

from codelens.chunker import chunk_file
from codelens.loader import SourceFile


SOURCE = '''"""Module purpose."""
import os
LIMIT = 3

class Store:
    """Stores records."""
    enabled = True

    @staticmethod
    async def save(
        record: dict[str, int],
    ) -> bool:
        """Save a record."""
        value = record.get("id")
        return bool(value)

def outer():
    def inner():
        return LIMIT
    return inner()

if __name__ == "__main__":
    outer()
'''


class ChunkerTests(unittest.TestCase):
    def test_boundaries_outlines_and_source_mapping(self):
        source = SourceFile("pkg/storage.py", SOURCE)
        chunks = chunk_file(source, "abc")
        by_name = {c.symbol_name: c for c in chunks}
        method = by_name["Store.save"]
        self.assertEqual(method.kind, "method")
        self.assertEqual(method.spans[0].start_line, 9)
        self.assertEqual(method.spans[0].end_line, 15)
        self.assertIn("Class: Store", method.context_header)
        outline = by_name["Store"].embedding_text
        self.assertIn("enabled = True", outline)
        self.assertIn("Save a record.", outline)
        self.assertNotIn('value = record.get', outline)
        module = by_name["pkg.storage"].embedding_text
        self.assertIn("LIMIT = 3", module)
        self.assertIn('if __name__', module)
        self.assertNotIn("class Store", module)
        self.assertIn("outer.inner", by_name)
        self.assertEqual(by_name["outer.inner"].kind, "function")
        original = SOURCE.split("\n")
        for chunk in chunks:
            for span in chunk.spans:
                self.assertEqual(span.text, "\n".join(original[span.start_line - 1:span.end_line]))
        self.assertEqual(chunks, chunk_file(source, "abc"))
        self.assertNotEqual(chunks[0].chunk_id, chunk_file(source, "def")[0].chunk_id)

    def test_empty_invalid_and_conditional_definitions(self):
        self.assertEqual(chunk_file(SourceFile("empty.py", ""), "abc"), [])
        with self.assertRaises(SyntaxError):
            chunk_file(SourceFile("bad.py", "def broken("), "abc")
        chunks = chunk_file(SourceFile("conditional.py", "if True:\n    def f(): return 1\n"), "abc")
        self.assertEqual({c.symbol_name for c in chunks}, {"f", "conditional"})


if __name__ == "__main__":
    unittest.main()
