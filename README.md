# CodeLens — milestones 1–6

A learning project for repository-grounded answers. Implemented so far: an
immutable Python source loader, AST chunking, a pinned evaluation dataset,
local semantic and hybrid retrieval, bounded evidence selection, and a Groq
answer pipeline with citation validation.

## Run (PowerShell)

```powershell
cd D:\CodeLens
python -m codelens repos/openworker --scope coworker --output artifacts/snapshot.json
python -m codelens repos/openworker --show coworker/conversations.py
python -m codelens repos/openworker --scope coworker --show coworker/conversations.py --chunks-output artifacts/conversations.chunks.json
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

The loader and AST chunker use only the standard library. Semantic search uses
the dependencies below. No API keys are needed yet. Git must be installed.
The downloaded repository is input data; no repository code runs.

## Local semantic baseline

Use the project's Python 3.10 virtual environment for these commands:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m codelens.baseline download-model
.\.venv\Scripts\python.exe -X utf8 -m codelens.baseline index
.\.venv\Scripts\python.exe -X utf8 -m codelens.baseline search --query "How does the conversation store handle malformed JSON lines?"
.\.venv\Scripts\python.exe -X utf8 -m codelens.baseline evaluate
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Model download needs internet; indexing, querying, and evaluation run on CPU
using local files. `--snapshot`, `--index-dir`, `--model-dir`, and `--cache-dir`
let the same pipeline target other snapshots. The benchmark is OpenWorker-specific.
`requirements-lock.txt` records the complete installed dependency versions for
this Windows/Python 3.10 run; use it with pip's `-r` flag to reproduce that environment.

- Model: `BAAI/bge-small-en-v1.5`, pinned to the downloaded Hugging Face commit
  in `artifacts/models/bge-small/codelens-model.json`.
- Baseline: fixed 384-token windows with 64-token overlap, measured using the
  model tokenizer. No AST boundaries or context headers in this baseline.
- Token windows are mapped back to exact original character ranges. A slice
  is re-tokenized and checked against the model limit before embedding.
- Vectors are normalized; NumPy dot products produce cosine similarities.
- Questions receive the model's retrieval prefix; source passages do not.
- Embeddings are cached by text, model ID/revision, and normalization version.
  Each completed batch is saved so interrupted runs can resume.
- `index.json` and `vectors.npy` store the corpus and its vector matrix. The
  source snapshot hash prevents evaluating an index against different code.
- `dev-results.json` contains development-only recall@5, individual rankings,
  retrieved token counts (including overlap and special tokens), and vector
  search timings. Timings exclude query embedding/model loading.

Token windows may begin/end inside a source line. Search output labels this;
the evaluator uses exact character ranges and only credits fully retrieved
lines after combining the top five windows. Similarity scores are rankings,
not probabilities or answerability judgments. No answers or refusals are
generated yet. The test split is deliberately not evaluated by this command.

Reference: https://huggingface.co/BAAI/bge-small-en-v1.5

## Code-aware and hybrid retrieval

```powershell
.\.venv\Scripts\python.exe -X utf8 -m codelens.hybrid index
.\.venv\Scripts\python.exe -X utf8 -m codelens.hybrid search --query "Where is build_user_content defined?"
.\.venv\Scripts\python.exe -X utf8 -m codelens.hybrid search --mode semantic --query "How are conversation logs rewritten?"
.\.venv\Scripts\python.exe -X utf8 -m codelens.hybrid search --mode bm25 --query "ConversationStore._read_jsonl"
.\.venv\Scripts\python.exe -X utf8 -m codelens.hybrid evaluate
```

`lexical.py` implements BM25 directly using term counts and an inverted index:
rare matching terms receive more weight, repeated occurrences saturate, and
document length affects scoring. `build_user_content` is indexed both whole
and as `build`, `user`, `content`; camel-case names are split too. Nonmatching
documents receive no lexical candidate rank. Parameters are k1=1.5 and b=0.75.

`hybrid.py` embeds the AST chunks with their context headers. If a chunk is
too long, its original evidence remains intact while overlapping windows
cover its full text. Each window repeats the context header. The best window
similarity determines the parent score, and candidates are distinct parents.
There is no silent truncation or function-body loss. Window body size is at
most 384 tokens, overlap at most 64, and every final input is checked against
the model limit. Very long context headers fail explicitly.

Hybrid search takes the top 20 distinct parents from semantic search and up to
20 positive-scoring BM25 hits. Reciprocal rank fusion gives each candidate
`1 / (60 + rank)` from each list in which it occurs, then returns the top five.
This combines rankings without adding incompatible cosine and BM25 scores.
The lexical index is rebuilt from saved chunk text at process startup; no
additional dependency, model, or remote service is needed for BM25.

`artifacts/code-aware/dev-comparison.json` contains four development runs:
fixed semantic, code-aware semantic, fixed hybrid, and code-aware hybrid.
The fixed-size index is reused unchanged. Only query text reaches retrieval;
gold answers are used exclusively for scoring. The held-out split stays unused.

Limitations: complete parent chunks can make the retrieved context large, and
max-window scoring can favor long chunks. Report token counts alongside recall.
The code-aware change includes headers and window aggregation, not just AST
boundaries. This is a top-five comparison, not a matched-token-budget study.
The generation milestone must select a bounded evidence context explicitly.
Call-graph expansion is still optional and not implemented.

BM25 background: https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity

### First four-way development comparison

Using the same snapshot/model and the same 15 answerable development questions:

- Fixed semantic: recall@5 **0.4556**, full coverage **5/15**.
- Code-aware semantic: recall@5 **0.8778**, full coverage **12/15**.
- Fixed hybrid: recall@5 **0.7889**, full coverage **11/15**.
- Code-aware hybrid: recall@5 **0.8444**, full coverage **11/15**.

Across all 18 development queries, mean retrieved tokens were respectively
1,842, 15,618, 1,849, and 6,124 (including headers/special tokens where present,
and without deduplicating overlapping evidence). Code-aware hybrid reached
36,059 tokens on its largest query. A context budget is therefore required
before answer generation; these are not equal-token-budget results.

The 5,341 AST parents use 7,476 embedding windows; 617 parents exceed the single
input limit. The initial embedding/write pass took 1,093.7 seconds on CPU.
All windows and development-query embeddings are cached. A repeat evaluation
with deterministic BM25 query-term accumulation reproduced these metrics.

Concrete observations: hybrid now ranks `build_user_content` first, whereas
fixed semantic missed its definition in the top five. But fusion dropped
`is_safe_session_id` from the top five for the path-safety question (ow-021),
reducing its evidence recall from 1.0 for code semantic to 0.5 for code hybrid.
All approaches remain imperfect; code-aware retrieval also misses the required
evidence for the all-invalid-attachments question (ow-014). Do not tune on the
held-out questions. No held-out, answer-generation, or abstention scores exist.

### First development baseline (2026-12-07)

The pinned OpenWorker corpus produced 4,150 chunks and a 4,150 x 384 vector
matrix. The largest actual input was 387 tokens including special tokens.
The initial CPU embedding/index-writing pass took 554.2 seconds (model loading
and chunk construction excluded). The cache is available for subsequent runs.

On the 15 answerable development questions, mean evidence recall@5 was
0.4556, with all gold evidence covered for 5/15 questions. Across all 18 dev
queries, mean retrieved size was 1,841.8 model tokens including overlap and
special tokens. No held-out questions were run. These are retrieval results,
not generated-answer or abstention scores. See `artifacts/baseline/dev-results.json`
for per-question rankings and `artifacts/baseline/example-search.txt` for a
sample CLI search. This is the unchanged first configuration, not a tuned result.

## Evaluation

See `evaluation/README.md` for the 30-question benchmark, development/test split,
source-evidence validation, and recall@5 definition. Run:

```powershell
python -m codelens.evaluation evaluation/openworker.v1.json artifacts/snapshot.json
```

## Grounded answers with Groq

To open the local browser UI, run
`.\.venv\Scripts\python.exe -X utf8 -m codelens.ui` from the project root
and visit `http://127.0.0.1:8765`. Use **Add repository** with a public GitHub
repository URL. CodeLens clones and indexes its Python files in the background.
Completed indexes persist under `artifacts/ui-repos`. One repository can index
at a time. The file tree lists regular files from the pinned commit and previews
text files up to 1 MB. Clicking a citation highlights its pinned source lines.

Copy `.env.example` to `.env` and set `GROQ_API_KEY` locally, or use an
environment variable. The key is never written into result artifacts. `.env`
is ignored by Git. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`; `--model` can
override it. The default model uses Groq's strict structured output. CodeLens
checks the response and compares each citation with the supplied source.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m codelens.ask --dry-run --query "How are malformed conversation-log lines handled?"
.\.venv\Scripts\python.exe -X utf8 -m codelens.ask --query "How are malformed conversation-log lines handled?"
.\.venv\Scripts\python.exe -X utf8 -m codelens.ask --context-eval --output artifacts/answers/dev-contexts.json
.\.venv\Scripts\python.exe -X utf8 -m codelens.ask --answer-eval dev --output artifacts/answers/groq-dev.json
```

Add `--review` to an answer or answer evaluation command to make one extra
Groq call using the same evidence. Groq checks the draft for unsupported details
and missing branches. CodeLens validates the revised citations before using the
revision. If the review fails validation or the API call fails, the CLI keeps
the validated draft. Reports include both replies, their combined reported
token usage, and elapsed generation time.

Add `--statement-ids` to let the model select references assigned to the
supplied code. CodeLens resolves each ID to the original file and line range.
Complete statements are grouped where the excerpt parses as Python. Other
excerpts use line references. The reference list adds tokens to the request.

`context.py` packs evidence from the top five hybrid parents and up to one
additional function or method from the top hit's file, chosen by local BM25.
Complete chunks
are preferred; oversized chunks use query-ranked, overlapping 30-line excerpts.
The excerpts retain original line numbers and are marked incomplete. Duplicate
source lines are removed. At most two blocks contribute per parent. A block
that cannot fit is skipped rather than silently truncated, which can lose useful
evidence. The default total budget is 6,000 BGE tokens with a 1,800-token cap
per parent. These are local selection units, not Groq token counts.

On all 18 development queries, packed evidence averaged 3,242 BGE tokens and
never exceeded 4,931. Mean gold-evidence coverage on the 15 answerable questions
was 0.8444 after packing before adding the same-file candidate. With that
candidate, development coverage rose to 0.9111 at the same evidence budget.
This is a context-coverage measurement; it says
nothing by itself about generated answer correctness or abstention behavior.

`answers.py` defines a structured response containing answer/abstain status,
individual claims, and citations. Each citation names an evidence block,
original line range, and exact source quote. CodeLens copies the quote from the
selected source after checking the range. The system instruction restricts
answers to supplied evidence and treats repository instructions as data.
The renderer produces `file:start-end` citations only after checks pass.

`generation.py` sends the selected question/source to Groq's Chat Completions
API. No web search, code execution, or other tools are enabled. The default
model has a 131,072-token context window; local evidence selection is bounded
by the BGE-token budget above. Groq-reported token usage is recorded when
available. Generation output is capped at 4,096 tokens.

Outcomes are separate:

- `answer`: schema and citation checks passed; only cited claims are rendered.
- `abstain`: prints exactly `Not found in this repository.` This means the
  selected evidence was insufficient, not proof of repository-wide absence.
- `provider_error` or `validation_error`: an operational
  failure, not a claim that the repository lacks the answer. CLI exits nonzero.
- `dry_run`: saves evidence and the prompt without making an API call.

Citation checks establish that quoted code exists in the supplied evidence.
They do **not** prove the claim logically follows from that code. Unsupported
interpretations can still pass structural validation; manual claim-support and
correctness evaluation remains required. Provider failure and invalid-citation
tests use mocks, explicitly separate from real model measurements.

Result JSON includes the commit, question, selected evidence, prompt, structured
answer when valid, and usage when available. Do not treat API errors as successful
refusals. No held-out answer evaluation has been performed.

The answer evaluation report pairs each response with its expected answer for
review. It counts successful abstentions and false abstentions automatically.
Review correctness and claim support against the cited lines before reporting
an answer quality score.

### Verification status

All 21 local tests pass, including citation fabrication/gaps, uncited claims,
context budgets, deduplication, provider failures, and the mocked SDK contract.
All 18 development contexts were built and validated locally. The example
malformed-log question produced five evidence blocks using 2,780 BGE tokens.

Groq has successfully returned a completion with usage data. If answer validation
fails, the CLI reports the reason without displaying the unverified reply.

Provider references:
- https://console.groq.com/docs/structured-outputs
- https://console.groq.com/docs/text-chat
- https://console.groq.com/docs/models

## What the loader does

1. Resolves HEAD (or `--revision`) to a commit SHA.
2. Lists tracked files at that commit and selects regular `.py` files under
   the repository root by default (or a directory selected with `--scope`).
   Symlinks and submodules are excluded.
3. Reads each Git blob, respects Python encoding declarations, and normalizes
   line endings without changing line numbering.
4. Returns a snapshot containing the commit, scope, and sorted source records.

`SourceFile` contains the repository-relative path and source text.
`RepositorySnapshot` ties those files to a commit. Later chunks will refer to
this commit and original source lines. Local edits and untracked files are
ignored intentionally. To repeat a snapshot, pass its full SHA with `--revision`.

The JSON export contains source text as well as metadata; it is local and ignored
by Git. All tracked Python files in scope are included, including any tests there.
The loader itself does no parsing or model calls.

## Chunking

`chunker.py` parses Python with `ast.parse`, then slices the original source:

- Each function/method retains its full body, decorators, and docstring.
- Each class outline retains its header and class-level code plus child
  definition headers/docstrings, excluding multiline method bodies.
- A module chunk retains code and comments outside top-level definitions.

Context headers describe the file, module path, symbol, kind, and owning class
for methods. Headers are metadata, not citable source. Every chunk has original
source spans and a deterministic ID tied to its commit. Nonadjacent spans keep
their own line numbers. Nested functions remain in their enclosing function and
also have their own chunks. This intentional overlap preserves complete functions.
One-line method signatures share a line with their body, so outlines retain that
whole original line. Syntax errors stop chunk export rather than silently omitting
files. Oversized chunks are preserved for now; embedding token limits must be
handled explicitly in the embedding milestone, never by silent truncation.

## Repository support

The loader and chunker work on arbitrary local Git repositories containing Python,
not just OpenWorker. GitHub URL cloning and uploaded-folder/archive ingestion are
planned entry points; they are not implemented in this CLI yet. Non-Python files
are outside the current scope. CodeLens never imports or executes target code.
