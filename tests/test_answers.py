from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from codelens.answers import Answer, validate_answer, render_answer, ABSTENTION
from codelens.context import pack_evidence, render_evidence
from codelens.generation import generate


BLOCK = {"id": "E1", "file_path": "pkg/store.py", "symbol_name": "save", "excerpt": False,
         "spans": [{"start_line": 10, "end_line": 11, "text": "def save():\n    return True"}]}
VALID = {"status": "answer", "claims": [{"text": "The function returns True.", "citations": [{
    "evidence_id": "E1", "start_line": 11, "end_line": 11, "quote": "    return True"}]}],
    "abstention_reason": ""}


class AnswerTests(unittest.TestCase):
    def test_valid_citation_and_abstention_rendering(self):
        context = {"blocks": [BLOCK]}
        self.assertIn("pkg/store.py:11-11", render_answer(Answer.model_validate(VALID), context))
        refusal = Answer(status="abstain", claims=[], abstention_reason="No runtime observations supplied")
        self.assertEqual(render_answer(refusal, context), ABSTENTION)

    def test_rejects_unknown_evidence_missing_lines_and_fabricated_quotes(self):
        for field, value in [("evidence_id", "E99"), ("start_line", 9), ("end_line", 100), ("quote", "return False")]:
            raw = deepcopy(VALID)
            raw["claims"][0]["citations"][0][field] = value
            with self.assertRaises(ValueError):
                validate_answer(Answer.model_validate(raw), {"blocks": [BLOCK]})

    def test_rejects_uncited_claims_and_citations_crossing_outline_gaps(self):
        raw = deepcopy(VALID)
        raw["claims"][0]["citations"] = []
        with self.assertRaises(ValidationError):
            Answer.model_validate(raw)
        raw = deepcopy(VALID)
        raw["claims"][0]["citations"][0].update(start_line=10, end_line=12, quote="a\nb\nc")
        block = {**BLOCK, "spans": [{"start_line": 10, "end_line": 10, "text": "a"},
                                  {"start_line": 12, "end_line": 12, "text": "c"}]}
        with self.assertRaises(ValueError):
            validate_answer(Answer.model_validate(raw), {"blocks": [block]})

    def test_budget_deduplication_and_original_line_numbers(self):
        chunk = {**BLOCK, "chunk_id": "c1"}
        context = pack_evidence([chunk, {**chunk, "chunk_id": "c2"}], "save", len, budget=1000, per_parent_budget=500)
        self.assertEqual(len(context["blocks"]), 1)
        self.assertLessEqual(len(render_evidence(context["blocks"])), 1000)
        self.assertIn("10: def save()", render_evidence(context["blocks"]))
        self.assertEqual(context["blocks"][0]["spans"], BLOCK["spans"])

    def test_oversized_chunk_excerpts_preserve_source(self):
        lines = [f"value_{i} = {i}" for i in range(120)]
        chunk = {**BLOCK, "chunk_id": "big", "spans": [{"start_line": 20, "end_line": 139, "text": "\n".join(lines)}]}
        context = pack_evidence([chunk], "value_90", len, budget=1400, per_parent_budget=1300)
        self.assertTrue(context["blocks"])
        self.assertTrue(all(b["excerpt"] for b in context["blocks"]))
        self.assertLessEqual(len(render_evidence(context["blocks"])), 1400)
        for block in context["blocks"]:
            for span in block["spans"]:
                self.assertEqual(span["text"], "\n".join(lines[span["start_line"]-20:span["end_line"]-19]))

    @patch("codelens.generation.settings", return_value=("test-key-not-real", "test-model"))
    @patch("groq.Groq")
    def test_provider_failure_is_not_abstention(self, client_class, settings):
        client = client_class.return_value
        client.chat.completions.create.side_effect = RuntimeError("Do not expose this error")
        result = generate("prompt", {"blocks": [BLOCK]})
        self.assertEqual(result["status"], "provider_error")
        self.assertNotIn("Do not expose", str(result))
        self.assertNotEqual(result["text"], ABSTENTION)

    @patch("codelens.generation.settings", return_value=("test-key-not-real", "test-model"))
    @patch("groq.Groq")
    def test_unverified_model_output_is_not_displayed(self, client_class, settings):
        client = client_class.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"status":"answer","claims":[],"abstention_reason":""}'))],
            usage=None, model="test-model")
        result = generate("prompt", {"blocks": [BLOCK]})
        self.assertEqual(result["status"], "validation_error")

    @patch("codelens.generation.settings", return_value=("test-key-not-real", "test-model"))
    @patch("groq.Groq")
    def test_successful_provider_contract(self, client_class, settings):
        client = client_class.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=Answer.model_validate(VALID).model_dump_json()))],
            usage=None, model="test-model")
        result = generate("question here", {"blocks": [BLOCK]})
        self.assertEqual(result["status"], "answer")
        self.assertIn("pkg/store.py:11-11", result["text"])
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIn("question here", request["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
