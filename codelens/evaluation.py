"""Validate gold evidence and score source coverage independently of chunking."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .loader import RepositorySnapshot, SourceFile


def validate_dataset(dataset: dict, snapshot: RepositorySnapshot) -> None:
    if dataset["commit_sha"] != snapshot.commit_sha or dataset["scope"] != snapshot.scope:
        raise ValueError("Benchmark and snapshot must have the same commit and scope")
    files = {f.path: f for f in snapshot.files}
    seen = set()
    for question in dataset["questions"]:
        qid = question["id"]
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        if question["split"] not in {"dev", "test"}:
            raise ValueError(f"Unknown split: {qid}")
        if not question["question"].strip() or not question["expected_answer"].strip():
            raise ValueError(f"Empty question or expected answer: {qid}")
        if question["answerable"] != bool(question["evidence"]):
            raise ValueError(f"Answerability/evidence mismatch: {qid}")
        if not question["answerable"] and not question["abstention_reason"]:
            raise ValueError(f"Missing abstention reason: {qid}")
        for evidence in question["evidence"]:
            source = files.get(evidence["file_path"])
            if source is None:
                raise ValueError(f"Evidence file outside snapshot: {qid}")
            start, end = evidence["start_line"], evidence["end_line"]
            if not 1 <= start <= end <= source.line_count:
                raise ValueError(f"Invalid evidence range: {qid}")
            actual = "\n".join(source.text.split("\n")[start-1:end])
            if actual != evidence["text"]:
                raise ValueError(f"Evidence text differs from snapshot: {qid}")


def evidence_recall_at_k(question: dict, ranked_chunks: list[dict], k: int = 5) -> float | None:
    """Fraction of gold source spans fully covered by the first k chunks.

    Chunks use file_path and spans[{start_line, end_line}]. Coverage can be
    assembled across chunks, but gaps between outline spans never count.
    Unanswerable questions have no retrieval recall (None), not zero or one.
    Caller must validate source provenance and commit before scoring results.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if not question["answerable"]:
        return None
    if not question["evidence"]:
        raise ValueError("Answerable question has no gold evidence")
    covered = {}
    for chunk in ranked_chunks[:k]:
        lines = covered.setdefault(chunk["file_path"], set())
        for span in chunk["spans"]:
            lines.update(range(span["start_line"], span["end_line"] + 1))
    hits = sum(
        set(range(e["start_line"], e["end_line"] + 1)) <= covered.get(e["file_path"], set())
        for e in question["evidence"]
    )
    return hits / len(question["evidence"])


def main():
    parser = argparse.ArgumentParser(description="Validate benchmark evidence against a source snapshot")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        raw = json.loads(args.snapshot.read_text(encoding="utf-8"))
        snapshot = RepositorySnapshot(raw["commit_sha"], raw["scope"], tuple(SourceFile(**f) for f in raw["files"]))
        validate_dataset(dataset, snapshot)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Validated {len(dataset['questions'])} questions against {snapshot.commit_sha}")
    print("Splits:", dict(Counter(q["split"] for q in dataset["questions"])))
    print("Categories:", dict(Counter(q["category"] for q in dataset["questions"])))


if __name__ == "__main__":
    main()
