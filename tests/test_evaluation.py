from copy import deepcopy
import unittest

from codelens.evaluation import evidence_recall_at_k, validate_dataset
from codelens.loader import RepositorySnapshot, SourceFile


class EvaluationTests(unittest.TestCase):
    def test_coverage_requires_all_lines_and_counts_only_first_k(self):
        question = {"answerable": True, "evidence": [
            {"file_path": "a.py", "start_line": 2, "end_line": 4},
            {"file_path": "b.py", "start_line": 1, "end_line": 1},
        ]}
        chunks = [
            {"file_path": "a.py", "spans": [{"start_line": 2, "end_line": 2}, {"start_line": 4, "end_line": 4}]},
            {"file_path": "a.py", "spans": [{"start_line": 3, "end_line": 3}]},
            {"file_path": "b.py", "spans": [{"start_line": 1, "end_line": 1}]},
        ]
        self.assertEqual(evidence_recall_at_k(question, chunks, 1), 0)
        self.assertEqual(evidence_recall_at_k(question, chunks, 2), 0.5)
        self.assertEqual(evidence_recall_at_k(question, chunks, 3), 1)
        self.assertEqual(evidence_recall_at_k(question, [chunks[0], chunks[0]], 2), 0)
        self.assertIsNone(evidence_recall_at_k({"answerable": False}, []))
        with self.assertRaises(ValueError):
            evidence_recall_at_k(question, chunks, 0)

    def test_validation_rejects_mismatched_commit_and_invented_evidence(self):
        snapshot = RepositorySnapshot("abc", ".", (SourceFile("a.py", "x = 1\n"),))
        dataset = {"commit_sha": "abc", "scope": ".", "questions": [{
            "id": "q1", "split": "dev", "question": "What is x?", "expected_answer": "1",
            "answerable": True, "evidence": [{"file_path": "a.py", "start_line": 1,
            "end_line": 1, "text": "x = 1"}], "abstention_reason": None,
        }]}
        validate_dataset(dataset, snapshot)
        wrong = deepcopy(dataset)
        wrong["commit_sha"] = "other"
        with self.assertRaises(ValueError):
            validate_dataset(wrong, snapshot)
        wrong = deepcopy(dataset)
        wrong["questions"][0]["evidence"][0]["text"] = "x = 2"
        with self.assertRaises(ValueError):
            validate_dataset(wrong, snapshot)


if __name__ == "__main__":
    unittest.main()
