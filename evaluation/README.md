# OpenWorker benchmark v1

This is a small, hand-authored learning benchmark, not a repository-wide quality
certification. The retrieval corpus is all 266 Python files under `coworker/` at
commit `83dc779b6e6f36316b4886a7ba460b687d5ae183`. Gold answers concentrate on
conversation storage, attachments, and agent construction (four files). Results
must not be generalized to all OpenWorker features or to arbitrary repositories.

The 30 questions comprise 10 identifier lookups, 10 conceptual questions, five
multi-symbol questions, and five abstention cases. There are 18 development and
12 held-out test questions. Use only dev results to tune retrieval, fusion,
prompts, and abstention. Test questions are visible source data, not a secret
exam; once test results influence tuning, treat them as development data and
write a fresh held-out set. Related topics are grouped where practical, but the
splits share files and are not independent repository-level samples.

`build_questions.py` contains the human-readable, hand-selected questions,
answers, and line ranges. It does not ask a model to generate gold answers.
`openworker.v1.json` is the consumable dataset, including exact evidence excerpts.
Never include questions' expected answers, excerpts, or abstention reasons in
the searchable corpus or answer-model context. Only the question is input.

## Run

```powershell
python evaluation/build_questions.py
python -m codelens.evaluation evaluation/openworker.v1.json artifacts/snapshot.json
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Validation checks the commit, scope, source locations, and exact evidence text.
It cannot prove that the gold answer correctly explains those lines; the initial
answers were checked by reading the source, and further human review is welcome.

## Metrics contract

Each evidence range is a required evidence unit. A unit is retrieved only when
ALL its lines are present in the union of the top five chunks' actual source
spans. For example, one of two required units found gives recall@5 = 0.5. Gaps
in class/module outlines do not count as retrieved lines. Average per-question
recall across answerable questions; omit unanswerable ones from that average.
Gold ranges are independent of either chunking strategy. These are selected
sufficient locations, not an exhaustive list of alternative valid evidence.
Freeze labels before comparisons and review apparent misses for alternatives.

Score top-five retrieval before optional graph expansion; report coverage after
expansion separately. Also report retrieved token counts. Fixed-size and AST
chunks must use the same source snapshot and model for a controlled comparison.

Answer evaluation will separately record correctness, claim support, valid
citations, correct abstentions, and false abstentions. A score of 1 for evidence
recall does not guarantee a correct answer. Abstention cases here ask for private
runtime/external observations that static code cannot establish; they do not
yet test subtle nonexistent-feature questions or ambiguous near misses.

The semantic baseline now has development-only results in
`artifacts/baseline/dev-results.json`: mean recall@5 0.4556 over 15 answerable
questions, with complete evidence for 5/15. No held-out or generated-answer
evaluation has been performed. Run the baseline commands in the project README
to reproduce the report.

The four-way development comparison is in
`artifacts/code-aware/dev-comparison.json`. Code-aware semantic scored 0.8778,
fixed hybrid 0.7889, and code-aware hybrid 0.8444. Token counts and limitations
are included: full AST parents can retrieve substantially more code. See the
main README for the observed fusion regression and context-size tradeoff.
