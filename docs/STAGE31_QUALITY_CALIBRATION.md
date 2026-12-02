# Stage 3.1 quality calibration (experimental)

## Why this change exists

The first 20-example patch-review pilot completed after the Stage 3.1 reliability
work: 11 of 20 candidate responses passed the independent model judge, and nine
were rejected. Some rejections reflected material reasoning mistakes (unsupported
failure claims, missed concurrency or encoding defects); others involved narrower
missing test recommendations. Those labels are **model judgments**, not
independent ground truth. Human review is needed to estimate which rejections
were correct.

The purpose of this iteration is **better discrimination and evidence**, not
inflating the machine pass rate.

## New data contract

New `demonstration_check` and `skill_evaluation` calls request
`diagnostic_findings` with the following fields:

- `kind`: incorrect conclusion, unsupported claim, missing required behavior,
  inadequate evidence, incomplete test plan, or presentation only
- `severity`: `material` or `minor`
- `rule_ids`: source-anchored rule IDs implicated in the judgment
- `evidence`: specific, checkable reason
- `recommendation`: targeted correction, test, or missing information

The original `passes`, `critical_violation`, `violations`,
`rule_coverage` and `rationale` fields remain, for auditability. A material
diagnostic finding always vetoes a pass even if the model mistakenly says
`passes=true`. A minor finding can be attached to a machine pass only when
the judge also says `passes=true`, lists no hard violations and reports no
critical violation. Malformed diagnostics fail closed. Each judged example
records its machine `disposition`, finding counts and full evidence. **These
are machine screening statuses, not human approval or training eligibility.**

The teacher is explicitly asked to distinguish observed behavior from missing
evidence, check material edge cases and counterexamples, and recommend
targeted tests. This is a **generic** skill-compiler instruction: it should not
hardcode a patch-review answer, verdict or test result.

The counterfactual judge now records whether each of its two answers accounts
for its own substituted fact, whether the observed effect is supported, and a
textual explanation of that effect. A different top-level verdict is **not
required** when the fact only changes uncertainty, recommended tests, or another
material response detail.

Human review notes now reject obvious repeated-character/filler placeholders.
That validation is a low-bar safeguard, not an automatic assessment that the
review was thoughtful or accurate.

## Fast iteration without writing review comments

Human line-by-line comments are **not required** to debug or compare compiler
revisions. Stage 3.1 now has a free, fully offline report:

```bash
ROOT="$HOME/.skill2lora/stage31-jobs/<job-id>"
python -m skill2lora.quality_report "$ROOT/screened.jsonl" \
  --json-out "$ROOT/diagnostics-v1.json" \
  --md-out "$ROOT/diagnostics-v1.md"
```

The local web workbench also offers **diagnostic snapshot.jsonl** on the
`data/` tab as soon as candidates are loaded, even if nobody has reviewed
any of them. That export **resets approval flags** and is explicitly marked
`unreviewed_for_debugging_only`. The existing reviewed-data export and
human approval gate are unchanged.

The report groups recurring screen failures, verifier outcomes, cited rule
IDs, category coverage, missing critical-violation flags, placeholder approval
notes, and linked counterfactual examples. The priority queue reduces repeated
inspection of both members of a pair. It does not classify the real-world
correctness of generated answers.

For a future, separately authorized run on the same exact task prompts:

```bash
python -m skill2lora.quality_report new-review.jsonl \
  --baseline original-review.jsonl \
  --md-out comparison-v2.md
```

The comparison keys on **byte-identical prompts** and separates
*same-answer* judgment flips (primarily verifier calibration) from
*different-answer* flips (generator and verifier both potentially changed).
The report does **not** equate a higher machine pass rate with actual quality.
No paid calls are made by either command.

For rapid development, triage high-priority patterns first, fix the code or
prompt, and rerun offline tests. If semantic correctness is genuinely
ambiguous, request a **small targeted spot-check**, not 20 written comments.
The only unavoidable per-example human signoff is for examples you actually
intend to release as **training labels**; diagnostic snapshots must never
be treated as approved datasets.

## Calibration protocol

1. Keep the original pilot `review.jsonl`, source/plan/dimension digests,
   original teacher/judge identifiers and outputs **outside the public Git
   repository**. The baseline is read-only and must not be modified.
2. Start with the **automated failure report**, not manual comments. Group
   recurring verifier complaints, counterfactual misses and deterministic
   validation errors. If the report cannot distinguish a real error from
   verifier overreach, spot-check only a few representative disputed cases
   using coarse labels (material error / minor omission / uncertain / acceptable).
   Detailed notes are optional for diagnosis and required only when releasing
   individual training labels.
3. Before any new paid model evaluation, run all offline tests and replay
   synthetic fixtures that cover contradictory judge flags, optional test
   omissions, material false passes and ignored counterfactual facts.
4. If a billed comparison is authorized, produce a **separate, clearly
   versioned run** on the same diagnostic prompts (not an in-place overwrite or
   resume of earlier judge artifacts). Capture provider/model/revision, prompt
   and schema hashes, outputs, API calls and reported tokens.
5. Compare original vs revised machine signals for the **same tasks**,
   and isolate same-answer judge-only changes from new demonstration answers.
   Use any small set of independently adjudicated cases to estimate material
   error recall and false rejection, but label these estimates as preliminary
   and sample-limited. Report category-level changes and costs instead of
   claiming that a higher machine pass rate is accuracy.
6. Build fresh unseen task families for any final specialist evaluation. Do
   **not** use this diagnostic set both to optimize and to prove transfer.
   Human-approved dataset construction, source-group isolation and baseline
   comparison remain mandatory.

## Important limitations

- New strict structured-output fields require **new** model calls. Old recorded
  verifier responses do not magically acquire graded labels. The helper fails
  closed on missing diagnostics rather than silently treating them as empty.
- A model can make wrong severity or pair-sensitivity judgments, even if its
  JSON schema is valid. Human calibration and independent task outcomes remain
  necessary.
- Tests in this PR make **no network/model calls**. They validate contracts and
  deterministic gates, not live model improvement.
- Model-verified examples are still **candidates**. They must pass human review
  before training, and should not be put into a held-out evaluation set after
  tuning on them.

## Offline checks

```bash
python -m unittest discover -s tests -v
node --check apps/web/app.js
```
