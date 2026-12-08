"""AST finds boundaries; original source provides the evidence.

Outlines use source spans rather than generated prose. Nested functions get
their own chunks and also remain inside their complete enclosing function.
"""

import ast
from dataclasses import dataclass
import hashlib
import io
from pathlib import PurePosixPath
import tokenize

from .loader import RepositorySnapshot, SourceFile


@dataclass(frozen=True)
class SourceSpan:
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    commit_sha: str
    file_path: str
    symbol_name: str
    kind: str
    context_header: str
    spans: tuple[SourceSpan, ...]

    @property
    def embedding_text(self) -> str:
        return self.context_header + "\n\n" + "\n\n".join(s.text for s in self.spans)


def chunk_file(source: SourceFile, commit_sha: str) -> list[Chunk]:
    """Raise SyntaxError on invalid/unsupported Python; never silently omit it."""
    tree = ast.parse(source.text, filename=source.path)
    # Python's line positions use newline, not all Unicode line separators.
    lines = source.text.split("\n")
    if lines[-1] == "":
        lines.pop()
    module = str(PurePosixPath(source.path).with_suffix("")).replace("/", ".")
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    chunks = []

    def start(node):
        return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])

    def line_set(node):
        return set(range(start(node), node.end_lineno + 1))

    def header_lines(node):
        # Locate the signature's colon outside parentheses/brackets/braces.
        # This also works for multiline signatures and annotations containing ':'.
        fragment = "\n".join(lines[node.lineno - 1:])
        depth = 0
        for token in tokenize.generate_tokens(io.StringIO(fragment).readline):
            if token.type != tokenize.OP:
                continue
            if token.string in ("(", "[", "{"):
                depth += 1
            elif token.string in (")", "]", "}"):
                depth -= 1
            elif token.string == ":" and depth == 0:
                end = node.lineno + token.end[0] - 1
                return set(range(start(node), end + 1))
        raise ValueError(f"Cannot locate definition header: {source.path}:{node.lineno}")

    def emit(symbol, kind, selected, parent_class=None):
        # Drop empty-only chunks but preserve comments and original line numbers.
        if not any(lines[n - 1].strip() for n in selected):
            return
        ranges = []
        for number in sorted(selected):
            if ranges and number == ranges[-1][1] + 1:
                ranges[-1][1] = number
            else:
                ranges.append([number, number])
        spans = tuple(SourceSpan(a, b, "\n".join(lines[a - 1:b])) for a, b in ranges)
        header = f"File: {source.path}\nModule: {module}\nSymbol: {symbol}\nKind: {kind}"
        if parent_class:
            header += f"\nClass: {parent_class}"
        identity = f"{commit_sha}:{source.path}:{symbol}:{kind}:{ranges}"
        chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
        chunks.append(Chunk(chunk_id, commit_sha, source.path, symbol, kind, header, spans))

    def direct_definitions(container):
        # Include definitions under if/try/with blocks, but stop at each scope.
        for child in ast.iter_child_nodes(container):
            if isinstance(child, definitions):
                yield child
            else:
                yield from direct_definitions(child)

    def visit(node, parents=(), parent_kind=None):
        symbol = ".".join((*parents, node.name))
        children = list(direct_definitions(node))
        if isinstance(node, ast.ClassDef):
            selected = line_set(node)
            for child in children:
                selected -= line_set(child)
                selected |= header_lines(child)
                if ast.get_docstring(child, clean=False) is not None:
                    selected |= line_set(child.body[0])
            emit(symbol, "class_summary", selected)
        else:
            kind = "method" if parent_kind == "class" else "function"
            emit(symbol, kind, line_set(node), ".".join(parents) if kind == "method" else None)
        for child in children:
            visit(child, (*parents, node.name), "class" if isinstance(node, ast.ClassDef) else "function")

    top_definitions = list(direct_definitions(tree))
    module_lines = set(range(1, len(lines) + 1))
    for node in top_definitions:
        module_lines -= line_set(node)
        visit(node)
    emit(module, "module", module_lines)
    return chunks


def chunk_snapshot(snapshot: RepositorySnapshot) -> list[Chunk]:
    return [chunk for source in snapshot.files for chunk in chunk_file(source, snapshot.commit_sha)]
