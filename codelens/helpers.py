"""Find direct calls to explicitly imported repository functions."""
import ast
from importlib.util import resolve_name
from pathlib import PurePosixPath
from textwrap import dedent


def imported_helpers(chunks, corpus):
    definitions = {}
    for chunk in corpus:
        if chunk["kind"] != "function" or "." in chunk["symbol_name"]:
            continue
        definitions.setdefault((chunk["file_path"], chunk["symbol_name"]), []).append(chunk)
    selected = {chunk["chunk_id"] for chunk in chunks}
    for chunk in chunks:
        if chunk["kind"] not in {"method", "function"}:
            continue
        try:
            tree = ast.parse(dedent(chunk["spans"][0]["text"]))
        except SyntaxError:
            continue
        package = ".".join(PurePosixPath(chunk["file_path"]).parent.parts)
        calls = {node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            try:
                module = resolve_name("." * node.level + (node.module or ""), package)
            except ImportError:
                continue
            path = module.replace(".", "/")
            for name in node.names:
                if (name.asname or name.name) not in calls:
                    continue
                matches = (definitions.get((path + ".py", name.name), [])
                           + definitions.get((path + "/__init__.py", name.name), []))
                if len(matches) == 1 and matches[0]["chunk_id"] not in selected:
                    yield matches[0]
                    selected.add(matches[0]["chunk_id"])
