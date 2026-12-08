"""Select bounded, source-mapped evidence without modifying indexed chunks."""
import json

from .lexical import BM25


def render_evidence(blocks):
    data = []
    for block in blocks:
        data.append({"id": block["id"], "file": block["file_path"],
                     "symbol": block["symbol_name"], "excerpt": block["excerpt"],
                     "source": ["\n".join(f"{span['start_line']+i}: {line}" for i, line in enumerate(span["text"].split("\n")))
                                for span in block["spans"]]})
    return json.dumps(data, ensure_ascii=False, indent=2)


def pack_evidence(chunks, question, count_tokens, budget=6000, per_parent_budget=1800):
    """Budget uses the local BGE tokenizer, not the answer provider's tokenizer.

    Keep complete parents when they fit. For oversized parents, rank overlapping
    30-line excerpts lexically. Preserve original lines; mark excerpts explicitly.
    No gold answers or evidence labels are accepted as arguments.
    """
    if budget < 1 or per_parent_budget < 1:
        raise ValueError("Evidence budgets must be positive")
    if count_tokens(render_evidence([])) > budget:
        raise ValueError("Budget is too small even for an empty evidence list")
    selected, covered, omitted = [], set(), []
    for chunk in chunks:
        base = {"id": "", "chunk_id": chunk["chunk_id"], "file_path": chunk["file_path"],
                "symbol_name": chunk["symbol_name"], "excerpt": False, "spans": chunk["spans"]}
        full = {**base, "id": f"E{len(selected)+1}"}
        candidates = [base]
        if count_tokens(render_evidence([full])) > per_parent_budget:
            candidates = []
            for span in chunk["spans"]:
                lines = span["text"].split("\n")
                for start in range(0, len(lines), 20):
                    end = min(start+30, len(lines))
                    candidates.append({**base, "excerpt": True, "spans": [{
                        "start_line": span["start_line"]+start,
                        "end_line": span["start_line"]+end-1, "text": "\n".join(lines[start:end])}]})
                    if end == len(lines):
                        break
            lexical = BM25([c["symbol_name"]+"\n"+c["spans"][0]["text"] for c in candidates])
            order = [i for i, _ in lexical.rank(question, max(1, len(candidates)))]
            order += [i for i in range(len(candidates)) if i not in set(order)]
            candidates = [candidates[i] for i in order]
        used = 0
        accepted = 0
        for candidate in candidates:
            # Deduplicate source lines, retaining disjoint spans and true positions.
            spans = []
            for span in candidate["spans"]:
                for i, line in enumerate(span["text"].split("\n")):
                    number = span["start_line"]+i
                    if (candidate["file_path"], number) in covered:
                        continue
                    if spans and spans[-1]["end_line"]+1 == number:
                        spans[-1]["end_line"] = number
                        spans[-1]["text"] += "\n" + line
                    else:
                        spans.append({"start_line": number, "end_line": number, "text": line})
            if not spans:
                continue
            block = {**candidate, "id": f"E{len(selected)+1}", "spans": spans,
                     "excerpt": candidate["excerpt"] or spans != candidate["spans"]}
            size = count_tokens(render_evidence([block]))
            if used+size > per_parent_budget or count_tokens(render_evidence(selected+[block])) > budget:
                continue
            selected.append(block)
            used += size
            accepted += 1
            for span in spans:
                covered.update((block["file_path"], n) for n in range(span["start_line"], span["end_line"]+1))
            if accepted >= 2:
                break
        if not accepted:
            omitted.append(chunk["chunk_id"])
    return {"blocks": selected, "evidence_tokens_bge": count_tokens(render_evidence(selected)),
            "budget_bge": budget, "per_parent_budget_bge": per_parent_budget,
            "omitted_parent_ids": omitted}
