"""Run with: python -m codelens repos/openworker."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .loader import load_repository
from .chunker import chunk_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a Python repository snapshot")
    parser.add_argument("repo", type=Path)
    parser.add_argument("--scope", default=".")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--show", help="Print one repository-relative file with line numbers")
    parser.add_argument("--output", type=Path, help="Save the snapshot, including source, as JSON")
    parser.add_argument("--chunks-output", type=Path, help="Save AST chunks as JSON (use --show to select one file)")
    args = parser.parse_args()
    try:
        snapshot = load_repository(args.repo, args.scope, args.revision)
        selected = None
        if args.show:
            selected = next((f for f in snapshot.files if f.path == args.show), None)
            if selected is None:
                raise ValueError(f"File is not in this snapshot: {args.show}")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(asdict(snapshot), indent=2, ensure_ascii=False), encoding="utf-8")
        if args.chunks_output:
            sources = (selected,) if selected else snapshot.files
            chunks = [chunk for source in sources for chunk in chunk_file(source, snapshot.commit_sha)]
            args.chunks_output.parent.mkdir(parents=True, exist_ok=True)
            args.chunks_output.write_text(json.dumps([
                {**asdict(chunk), "embedding_text": chunk.embedding_text} for chunk in chunks
            ], indent=2, ensure_ascii=False), encoding="utf-8")
    except (ValueError, OSError, SyntaxError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Commit: {snapshot.commit_sha}")
    print(f"Scope: {snapshot.scope}/ | Python files: {len(snapshot.files)}")
    print(f"Source lines: {sum(f.line_count for f in snapshot.files)}")
    if args.chunks_output:
        print(f"Chunks: {len(chunks)} | Saved to: {args.chunks_output}")
        return
    if selected:
        print(f"\n{selected.path}")
        lines = selected.text.split("\n")
        if lines[-1] == "":
            lines.pop()
        for number, line in enumerate(lines, 1):
            print(f"{number:5}: {line}")
    else:
        for source in snapshot.files:
            print(f"{source.line_count:6}  {source.path}")


if __name__ == "__main__":
    main()
