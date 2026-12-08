"""Code-aware parent retrieval, BM25, fusion, and a four-way dev comparison."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .baseline import read_snapshot, rank, load_index, source_coverage
from .chunker import chunk_snapshot
from .embeddings import LocalEmbedder
from .evaluation import evidence_recall_at_k, validate_dataset
from .lexical import BM25, reciprocal_rank_fusion


def embedding_windows(chunk, tokenizer, max_tokens=512):
    """Keep complete parent evidence; embed every part without truncating it."""
    def count(text):
        return len(tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
    header = chunk["context_header"] + "\n\n"
    body = "\n\n".join(s["text"] for s in chunk["spans"])
    if count(header + body) <= max_tokens:
        return [header + body]
    budget = min(384, max_tokens-count(header)-8)
    if budget < 16:
        raise ValueError(f"Context header too long: {chunk['chunk_id']}")
    offsets = tokenizer(body, add_special_tokens=False, truncation=False, verbose=False,
                        return_offsets_mapping=True)["offset_mapping"]
    windows, start = [], 0
    while start < len(offsets):
        stop = min(start+budget, len(offsets))
        a = offsets[start][0] if start else 0
        while stop > start:
            b = offsets[stop][0] if stop < len(offsets) else len(body)
            window = header + body[a:b]
            if count(window) <= max_tokens:
                break
            stop -= 1
        if stop == start:
            raise ValueError("Cannot create a token-safe embedding window")
        windows.append(window)
        if stop == len(offsets):
            break
        start = stop-min(64, (stop-start)//4)
    if not windows:
        raise ValueError("Oversized text produced no embedding windows")
    return windows


def rank_parents(vectors, window_parents, query, parent_count, k=20):
    """Max over window similarity, then rank distinct parents."""
    scores = np.full(parent_count, -np.inf)
    np.maximum.at(scores, window_parents, vectors @ query)
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if np.isfinite(scores[i])]


def build_index(snapshot_path, directory, embedder):
    snapshot = read_snapshot(snapshot_path)
    chunks = [asdict(c) for c in chunk_snapshot(snapshot)]
    texts, parents = [], []
    for index, chunk in enumerate(chunks):
        chunk["embedding_text"] = chunk["context_header"] + "\n\n" + "\n\n".join(s["text"] for s in chunk["spans"])
        chunk["token_count"] = len(embedder.tokenizer(chunk["embedding_text"], truncation=False, verbose=False)["input_ids"])
        windows = embedding_windows(chunk, embedder.tokenizer, embedder.max_tokens)
        chunk["embedding_window_count"] = len(windows)
        texts.extend(windows)
        parents.extend([index]*len(windows))
    if not texts:
        raise ValueError("No chunks to index")
    print(f"Indexing {len(chunks)} parent chunks through {len(texts)} windows; {sum(c['embedding_window_count']>1 for c in chunks)} parents need multiple windows", flush=True)
    started = time.perf_counter()
    vectors = embedder.encode(texts)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "vectors.npy", vectors, allow_pickle=False)
    metadata = {"commit_sha": snapshot.commit_sha, "scope": snapshot.scope,
                "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                "model": embedder.metadata, "window_parents": parents,
                "configuration": {"chunking": "AST parents", "long_chunk_scoring": "max window cosine",
                                  "max_body_window_tokens": 384, "window_overlap_tokens": 64,
                                  "embedding_headers": True, "candidates_per_search": 20,
                                  "rrf_constant": 60, "bm25_k1": 1.5, "bm25_b": 0.75},
                "index_seconds": time.perf_counter()-started, "chunks": chunks}
    (directory / "index.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {vectors.shape} matrix in {metadata['index_seconds']:.1f}s", flush=True)


def load_code_index(directory):
    metadata = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    parents = np.array(metadata["window_parents"], dtype=int)
    if vectors.ndim != 2 or len(vectors) != len(parents) or not len(parents):
        raise ValueError("Window/vector mismatch")
    if set(parents) != set(range(len(metadata["chunks"]))):
        raise ValueError("Each chunk must have at least one window")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid embedding vectors")
    return metadata, vectors, parents


def validate_code_source(metadata, snapshot_path, snapshot):
    if metadata["snapshot_sha256"] != hashlib.sha256(snapshot_path.read_bytes()).hexdigest():
        raise ValueError("Index and evaluation snapshot differ")
    files = {f.path: f.text.split("\n") for f in snapshot.files}
    for chunk in metadata["chunks"]:
        if chunk["commit_sha"] != snapshot.commit_sha:
            raise ValueError("Chunk commit mismatch")
        for span in chunk["spans"]:
            if "\n".join(files[chunk["file_path"]][span["start_line"]-1:span["end_line"]]) != span["text"]:
                raise ValueError("Chunk evidence differs from source")


def evaluate(args, embedder, code, vectors, parents, lexical):
    snapshot = read_snapshot(args.snapshot)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    validate_dataset(dataset, snapshot)
    validate_code_source(code, args.snapshot, snapshot)
    fixed, fixed_vectors = load_index(args.baseline_dir)
    if fixed["snapshot_sha256"] != code["snapshot_sha256"] or fixed["model"] != code["model"]:
        raise ValueError("Controlled comparison requires the same snapshot and embedding model")
    files = {f.path: f.text for f in snapshot.files}
    for c in fixed["chunks"]:
        if files[c["file_path"]][c["start_char"]:c["end_char"]] != c["text"]:
            raise ValueError("Fixed chunk evidence differs from source")
    fixed_lexical = BM25([c["text"] for c in fixed["chunks"]])
    questions = [q for q in dataset["questions"] if q["split"] == args.split]
    queries = embedder.encode([q["question"] for q in questions], query=True)
    runs = {name: [] for name in ("fixed_semantic", "code_semantic", "fixed_hybrid", "code_hybrid")}
    for question, query in zip(questions, queries):
        fixed_semantic = rank(fixed_vectors, query, 20)
        code_semantic = rank_parents(vectors, parents, query, len(code["chunks"]))
        rankings = {"fixed_semantic": fixed_semantic[:5], "code_semantic": code_semantic[:5],
                    "fixed_hybrid": reciprocal_rank_fusion([fixed_semantic, fixed_lexical.rank(question["question"])]),
                    "code_hybrid": reciprocal_rank_fusion([code_semantic, lexical.rank(question["question"])])}
        for name, ranking in rankings.items():
            is_fixed = name.startswith("fixed")
            corpus = fixed["chunks"] if is_fixed else code["chunks"]
            retrieved = [corpus[i] for i, _ in ranking]
            coverage = source_coverage(retrieved, files) if is_fixed else retrieved
            recall = evidence_recall_at_k(question, coverage, max(1, len(coverage)))
            runs[name].append({"question_id": question["id"], "question": question["question"],
                               "category": question["category"], "recall_at_5": recall,
                               "retrieved_tokens": sum(c["token_count"] for c in retrieved),
                               "results": [{"chunk_id": c["chunk_id"], "file_path": c["file_path"],
                                            "symbol_name": c.get("symbol_name"), "score": score}
                                           for c, (_, score) in zip(retrieved, ranking)]})
    summaries = {}
    for name, rows in runs.items():
        values = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
        summaries[name] = {"mean_recall_at_5": float(np.mean(values)),
                           "fully_covered_questions": sum(v == 1 for v in values),
                           "answerable_questions": len(values),
                           "mean_retrieved_tokens": float(np.mean([r["retrieved_tokens"] for r in rows])),
                           "max_retrieved_tokens": max(r["retrieved_tokens"] for r in rows)}
        print(f"{name}: recall@5={np.mean(values):.3f}, full={sum(v==1 for v in values)}/{len(values)}, mean tokens={summaries[name]['mean_retrieved_tokens']:.0f}")
    report = {"split": args.split, "commit_sha": snapshot.commit_sha, "model": code["model"],
              "configuration": code["configuration"], "summaries": summaries, "runs": runs,
              "limitations": ["Not equal token budgets: full AST parents may be much larger than fixed windows.",
                              "Code-aware comparison includes headers and max-over-window scoring, not only boundary changes.",
                              "Maximum window scoring can favor long parents with many windows.",
                              "Retrieval only, before evidence packing or same-file expansion."]}
    (args.index_dir / f"{args.split}-comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "search", "evaluate"])
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshot.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/code-aware"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/bge-small"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/embedding-cache"))
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/openworker.v1.json"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--query")
    parser.add_argument("--mode", choices=["semantic", "bm25", "hybrid"], default="hybrid")
    args = parser.parse_args()
    lexical_only = args.action == "search" and args.mode == "bm25"
    embedder = None if lexical_only else LocalEmbedder(args.model_dir, args.cache_dir)
    if args.action == "index":
        build_index(args.snapshot, args.index_dir, embedder)
        return
    metadata, vectors, parents = load_code_index(args.index_dir)
    if embedder is not None and metadata["model"] != embedder.metadata:
        raise ValueError("Query and index models differ")
    lexical = BM25([c["embedding_text"] for c in metadata["chunks"]])
    if args.action == "evaluate":
        evaluate(args, embedder, metadata, vectors, parents, lexical)
        return
    if not args.query or not args.query.strip():
        parser.error("search requires --query")
    keywords = lexical.rank(args.query)
    semantic = []
    if embedder is not None:
        query = embedder.encode([args.query], query=True)[0]
        semantic = rank_parents(vectors, parents, query, len(metadata["chunks"]))
    ranking = semantic[:5] if args.mode == "semantic" else keywords[:5] if args.mode == "bm25" else reciprocal_rank_fusion([semantic, keywords])
    for position, (index, score) in enumerate(ranking, 1):
        chunk = metadata["chunks"][index]
        print(f"\n{position}. {chunk['file_path']} :: {chunk['symbol_name']} [{chunk['kind']}] score={score:.4f}")
        for span in chunk["spans"]:
            print(f"--- {chunk['file_path']}:{span['start_line']}-{span['end_line']} ---")
            print(span["text"])


if __name__ == "__main__":
    main()
