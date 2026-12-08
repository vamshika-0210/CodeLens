"""Retrieve -> bounded evidence -> Groq -> validated cited claims or abstention."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from .answers import build_prompt
from .baseline import read_snapshot
from .context import pack_evidence
from .embeddings import LocalEmbedder
from .evaluation import evidence_recall_at_k, validate_dataset
from .generation import generate, settings
from .hybrid import load_code_index, rank_parents, validate_code_source
from .helpers import imported_helpers
from .lexical import BM25, reciprocal_rank_fusion


def retrieve_context(question, metadata, vectors, parents, lexical, embedder, budget, mode="hybrid"):
    query = embedder.encode([question], query=True)[0]
    semantic = rank_parents(vectors, parents, query, len(metadata["chunks"]))
    ranking = semantic[:5] if mode == "semantic" else reciprocal_rank_fusion([semantic, lexical.rank(question)])
    chunks = [metadata["chunks"][i] for i, _ in ranking]
    # A relevant file can contain adjacent functions with different roles.
    # Give one matching peer definition a chance before lower-ranked hits.
    if chunks:
        selected_ids = {chunk["chunk_id"] for chunk in chunks}
        peers = [chunk for chunk in metadata["chunks"]
                 if chunk["file_path"] == chunks[0]["file_path"]
                 and chunk["kind"] in {"function", "method"}
                 and chunk["chunk_id"] not in selected_ids]
        matches = BM25([chunk["embedding_text"] for chunk in peers]).rank(question, k=1)
        if matches:
            chunks.insert(1, peers[matches[0][0]])
        helper = next(imported_helpers(chunks, metadata["chunks"]), None)
        if helper is not None:
            chunks.insert(2, helper)
    count = lambda text: len(embedder.tokenizer(text, truncation=False, verbose=False)["input_ids"])
    context = pack_evidence(chunks, question, count, budget=budget)
    context["retrieved_parent_ids"] = [c["chunk_id"] for c in chunks]
    return context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query")
    parser.add_argument("--dry-run", action="store_true", help="Save evidence and prompt; make no API call")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--context-eval", action="store_true", help="Measure evidence coverage locally")
    modes.add_argument("--answer-eval", choices=["dev", "test"], help="Generate benchmark answers with Groq")
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshot.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("artifacts/code-aware"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/bge-small"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/embedding-cache"))
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/openworker.v1.json"))
    parser.add_argument("--budget", type=int, default=6000, help="Evidence budget in BGE tokens")
    parser.add_argument("--model", help="Groq model override; otherwise GROQ_MODEL")
    parser.add_argument("--review", action="store_true", help="Ask Groq to review and revise its draft against the evidence")
    parser.add_argument("--statement-ids", action="store_true", help="Use statement IDs instead of model-selected line ranges")
    parser.add_argument("--paired-citations", action="store_true", help="Evaluate both citation modes with identical evidence")
    parser.add_argument("--resume-pairs", action="store_true", help="Reuse successful responses from the paired output")
    parser.add_argument("--retrieval", choices=["hybrid", "semantic"], default="hybrid")
    parser.add_argument("--output", type=Path, default=Path("artifacts/answers/latest.json"))
    args = parser.parse_args()
    if args.paired_citations and (not args.answer_eval or args.review or args.statement_ids):
        parser.error("--paired-citations requires --answer-eval and runs both modes without --review")
    if args.resume_pairs and not args.paired_citations:
        parser.error("--resume-pairs requires --paired-citations")
    if args.answer_eval and (args.dry_run or args.query):
        parser.error("--answer-eval cannot be combined with --dry-run or --query")
    if not (args.context_eval or args.answer_eval) and (not args.query or not args.query.strip()):
        parser.error("Provide a nonempty --query, --context-eval, or --answer-eval")
    if not args.dry_run and not args.context_eval and not settings()[0]:
        parser.exit(1, "Set GROQ_API_KEY in the local .env file or use --dry-run.\n")
    embedder = LocalEmbedder(args.model_dir, args.cache_dir)
    metadata, vectors, parents = load_code_index(args.index_dir)
    snapshot = read_snapshot(args.snapshot)
    validate_code_source(metadata, args.snapshot, snapshot)
    if metadata["model"] != embedder.metadata:
        raise ValueError("Query and index models differ")
    lexical = BM25([c["embedding_text"] for c in metadata["chunks"]])
    if args.context_eval or args.answer_eval:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        validate_dataset(dataset, snapshot)
        rows = []
        split = args.answer_eval or "dev"
        paired_config = {"commit_sha": snapshot.commit_sha, "split": split, "budget_bge": args.budget,
                         "retrieval": args.retrieval, "model": args.model or settings()[1]}
        previous = {}
        if args.resume_pairs and args.output.exists():
            saved = json.loads(args.output.read_text(encoding="utf-8"))
            if saved.get("paired_config", paired_config) != paired_config:
                parser.error("Saved paired run uses different settings")
            previous = {row["question_id"]: row for row in saved["questions"]}
        rate_limited = False
        for question in dataset["questions"]:
            if question["split"] != split:
                continue
            context = retrieve_context(question["question"], metadata, vectors, parents, lexical, embedder, args.budget, args.retrieval)
            recall = evidence_recall_at_k(question, context["blocks"], max(1, len(context["blocks"])))
            row = {"question_id": question["id"], "recall_after_packing": recall, "context": context}
            if args.answer_eval:
                prompt = build_prompt(question["question"], context, snapshot.commit_sha, snapshot.scope)
                modes = ["line_ranges", "statement_ids"] if args.paired_citations else [
                    "statement_ids" if args.statement_ids else "line_ranges"
                ]
                if args.paired_citations and len(rows) % 2:
                    modes.reverse()
                responses = {}
                prior = previous.get(question["id"], {})
                if prior and (prior["question"] != question["question"] or prior["context"] != context):
                    parser.error(f"Saved evidence differs for {question['id']}")
                for mode in modes:
                    old = prior.get("responses", {}).get(mode)
                    if old and old["status"] not in {"provider_error", "not_run"}:
                        responses[mode] = old
                        continue
                    if rate_limited:
                        responses[mode] = old or {"status": "not_run"}
                        continue
                    started = perf_counter()
                    response = generate(prompt, context, model=args.model, review=args.review,
                                        statement_ids=mode == "statement_ids")
                    response["generation_seconds"] = perf_counter() - started
                    responses[mode] = response
                    rate_limited = args.paired_citations and response.get("http_code") == 429
                    print(f"{question['id']} {mode}: {response['status']}", flush=True)
                row.update(question=question["question"], answerable=question["answerable"],
                           expected_answer=question["expected_answer"], response=responses[modes[0]])
                if args.paired_citations:
                    row["responses"] = responses
                    row["response"] = responses["line_ranges"]
            rows.append(row)
            if args.paired_citations:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps({"split": split, "complete": False, "paired_config": paired_config,
                                                  "questions": rows + [old for qid, old in previous.items()
                                                                       if qid not in {r["question_id"] for r in rows}]},
                                                  indent=2, ensure_ascii=False), encoding="utf-8")
        values = [r["recall_after_packing"] for r in rows if r["recall_after_packing"] is not None]
        result = {"split": split, "commit_sha": snapshot.commit_sha, "api_called": bool(args.answer_eval),
                  "retrieval": args.retrieval, "budget_bge": args.budget, "review_enabled": args.review,
                  "statement_ids": args.statement_ids,
                  "mean_recall_after_packing": sum(values)/len(values),
                  "note": "Context coverage, not answer correctness or refusal quality.", "questions": rows}
        print(f"{split} evidence recall after packing: {result['mean_recall_after_packing']:.3f}")
        if args.answer_eval:
            if args.paired_citations:
                result.update(paired_citations=True, paired_config=paired_config,
                              complete=all(response["status"] not in {"provider_error", "not_run"}
                                           for row in rows for response in row["responses"].values()))
            result["outcomes"] = dict(Counter(row["response"]["status"] for row in rows))
            result["correct_abstentions"] = sum(not row["answerable"] and row["response"]["status"] == "abstain" for row in rows)
            result["false_abstentions"] = sum(row["answerable"] and row["response"]["status"] == "abstain" for row in rows)
            result["note"] = "Citations are checked against supplied code. Answer correctness and claim support require manual review."
    else:
        context = retrieve_context(args.query, metadata, vectors, parents, lexical, embedder, args.budget, args.retrieval)
        prompt = build_prompt(args.query, context, snapshot.commit_sha, snapshot.scope)
        result = {"question": args.query, "commit_sha": snapshot.commit_sha, "scope": snapshot.scope,
                  "context": context, "prompt": prompt}
        if args.dry_run:
            result.update(status="dry_run", api_called=False)
            print(f"Prepared {len(context['blocks'])} evidence blocks; {context['evidence_tokens_bge']} BGE tokens. No API call.")
        else:
            started = perf_counter()
            result["response"] = generate(prompt, context, model=args.model, review=args.review, statement_ids=args.statement_ids)
            result["response"]["generation_seconds"] = perf_counter() - started
            print(result["response"]["text"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.output}")
    if result.get("response", {}).get("status") in {"provider_error", "validation_error", "context_limit"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
