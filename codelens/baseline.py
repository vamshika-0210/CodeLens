"""Fixed-token chunks, local vector search, and a development-only baseline run."""
import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .embeddings import LocalEmbedder, download_model
from .evaluation import evidence_recall_at_k, validate_dataset
from .loader import RepositorySnapshot, SourceFile


def read_snapshot(path: Path) -> RepositorySnapshot:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RepositorySnapshot(raw["commit_sha"], raw["scope"], tuple(SourceFile(**f) for f in raw["files"]))


def fixed_chunks(snapshot, tokenizer, size=384, overlap=64):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    chunks = []
    for source in snapshot.files:
        offsets = tokenizer(source.text, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, verbose=False)["offset_mapping"]
        line_starts = [0] + [i+1 for i, char in enumerate(source.text) if char == "\n"]
        for start in range(0, len(offsets), size-overlap):
            stop = min(start+size, len(offsets))
            # Include whitespace between tokens, including the leading/trailing file whitespace.
            a = offsets[start][0] if start else 0
            b = offsets[stop][0] if stop < len(offsets) else len(source.text)
            text = source.text[a:b]
            identity = f"{snapshot.commit_sha}:{source.path}:{a}:{b}:fixed-v1"
            chunks.append({"chunk_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
                           "file_path": source.path, "commit_sha": snapshot.commit_sha,
                           "start_char": a, "end_char": b, "text": text,
                           "start_line": bisect_right(line_starts, a),
                           "end_line": bisect_right(line_starts, max(a, b-1)),
                           "kind": "fixed_token",
                           "token_count": len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])})
            if stop == len(offsets):
                break
    return chunks


def rank(vectors, query_vector, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    scores = vectors @ query_vector
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


def source_coverage(ranked_chunks, files):
    """Convert union of exact character intervals to fully retrieved source lines.

    Token windows can split lines. Do not credit an entire boundary line merely
    because a fragment was retrieved; do combine fragments from adjacent windows.
    """
    by_file = {}
    for chunk in ranked_chunks:
        by_file.setdefault(chunk["file_path"], []).append((chunk["start_char"], chunk["end_char"]))
    result = []
    for path, intervals in by_file.items():
        merged = []
        for a, b in sorted(intervals):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        spans, offset = [], 0
        lines = files[path].split("\n")
        if lines[-1] == "":
            lines.pop()
        for number, line in enumerate(lines, 1):
            # Ignore the terminal newline when checking source-line evidence.
            end = offset + len(line)
            if any(a <= offset and end <= b for a, b in merged):
                if spans and spans[-1]["end_line"] + 1 == number:
                    spans[-1]["end_line"] = number
                else:
                    spans.append({"start_line": number, "end_line": number})
            offset += len(line) + 1
        result.append({"file_path": path, "spans": spans})
    return result


def load_index(directory):
    metadata = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(metadata["chunks"]) or not np.isfinite(vectors).all():
        raise ValueError("Index vectors do not match chunk metadata")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Index vectors must be normalized")
    return metadata, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download-model", "index", "search", "evaluate"])
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/bge-small"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/embedding-cache"))
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshot.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/openworker.v1.json"))
    parser.add_argument("--query")
    args = parser.parse_args()
    if args.action == "download-model":
        download_model(args.model_dir)
        print(f"Model downloaded to {args.model_dir}")
        return
    embedder = LocalEmbedder(args.model_dir, args.cache_dir)
    if args.action == "index":
        snapshot = read_snapshot(args.snapshot)
        chunks = fixed_chunks(snapshot, embedder.tokenizer)
        if not chunks:
            raise ValueError("No nonempty source chunks")
        print(f"Indexing {len(chunks)} chunks from {len(snapshot.files)} files; max input tokens: {max(c['token_count'] for c in chunks)}", flush=True)
        started = time.perf_counter()
        vectors = embedder.encode([c["text"] for c in chunks])
        args.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.index_dir / "vectors.npy", vectors, allow_pickle=False)
        metadata = {"commit_sha": snapshot.commit_sha, "scope": snapshot.scope,
                    "snapshot_sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
                    "model": embedder.metadata, "configuration": {"chunk_tokens": 384, "overlap_tokens": 64,
                    "normalization": True, "embedding_headers": False},
                    "index_seconds": time.perf_counter()-started, "chunks": chunks}
        (args.index_dir / "index.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Saved {vectors.shape} vector matrix in {metadata['index_seconds']:.1f}s")
        return
    metadata, vectors = load_index(args.index_dir)
    if metadata["model"] != embedder.metadata:
        raise ValueError("Query model must match the index model and revision")
    if args.action == "search":
        if not args.query or not args.query.strip():
            parser.error("search requires a nonempty --query")
        query = embedder.encode([args.query], query=True)[0]
        for position, (i, score) in enumerate(rank(vectors, query), 1):
            c = metadata["chunks"][i]
            print(f"\n{position}. {c['file_path']}:{c['start_line']}-{c['end_line']} similarity={score:.4f} (boundary lines may be partial)")
            print(c["text"])
        return
    snapshot = read_snapshot(args.snapshot)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    validate_dataset(dataset, snapshot)
    if metadata["snapshot_sha256"] != hashlib.sha256(args.snapshot.read_bytes()).hexdigest():
        raise ValueError("Index and evaluation snapshot differ")
    # Verify the actual indexed text before trusting character positions for metrics.
    files = {f.path: f.text for f in snapshot.files}
    for c in metadata["chunks"]:
        if files[c["file_path"]][c["start_char"]:c["end_char"]] != c["text"]:
            raise ValueError("Index chunk text does not match source")
    questions = [q for q in dataset["questions"] if q["split"] == "dev"]
    query_vectors = embedder.encode([q["question"] for q in questions], query=True)
    rows = []
    for question, query in zip(questions, query_vectors):
        started = time.perf_counter()
        ranked = rank(vectors, query)
        search_ms = (time.perf_counter()-started)*1000
        retrieved = [metadata["chunks"][i] for i, _ in ranked]
        coverage = source_coverage(retrieved, files)
        recall = evidence_recall_at_k(question, coverage, k=max(1, len(coverage)))
        rows.append({"question_id": question["id"], "question": question["question"],
                     "category": question["category"], "recall_at_5": recall,
                     "retrieved_tokens": sum(c["token_count"] for c in retrieved),
                     "vector_search_ms": search_ms,
                     "results": [{"chunk_id": c["chunk_id"], "file_path": c["file_path"],
                                  "start_line": c["start_line"], "end_line": c["end_line"],
                                  "score": score} for c, (_, score) in zip(retrieved, ranked)]})
    recalls = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
    report = {"split": "dev", "commit_sha": snapshot.commit_sha, "model": embedder.metadata,
              "configuration": metadata["configuration"], "answerable_questions": len(recalls),
              "mean_recall_at_5": float(np.mean(recalls)),
              "fully_covered_questions": sum(r == 1 for r in recalls),
              "mean_retrieved_tokens": float(np.mean([r["retrieved_tokens"] for r in rows])),
              "note": "Retrieval only. No abstention decisions or generated answers. Test split not evaluated.",
              "questions": rows}
    output = args.index_dir / "dev-results.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Development recall@5: {report['mean_recall_at_5']:.3f}; full coverage: {report['fully_covered_questions']}/{len(recalls)}")
    print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
