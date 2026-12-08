"""Build request-local citation references from the evidence sent to the model."""
import ast
import json
from textwrap import dedent


def statement_references(context):
    references = {}
    labels = []
    for block in context["blocks"]:
        for span in block["spans"]:
            lines = span["text"].split("\n")
            try:
                tree = ast.parse(dedent(span["text"]))
                statements = {node.lineno: node.end_lineno for node in ast.walk(tree)
                              if isinstance(node, ast.stmt)
                              and not any(isinstance(child, ast.stmt) for child in ast.iter_child_nodes(node))}
            except SyntaxError:
                statements = {}
            offset = 0
            while offset < len(lines):
                if not lines[offset].strip():
                    offset += 1
                    continue
                end = statements.get(offset + 1, offset + 1)
                start_line = span["start_line"] + offset
                end_line = span["start_line"] + end - 1
                ref = f"{block['id']}.S{start_line}"
                references[ref] = {"evidence_id": block["id"], "start_line": start_line, "end_line": end_line}
                labels.append([ref, block["file_path"], start_line, end_line])
                offset = end
    return references, json.dumps(labels, ensure_ascii=False)
