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

## Calibration protocol

1. Keep the original pilot `review.jsonl`, source/plan/dimension digests,
   original teacher/judge identifiers and outputs **outside the public Git
   repository**. The baseline is read-only and must not be modified.
2. Human-adjudicate **all nine rejected cases and representative passed
   cases** using the original SKILL.md and actual supplied evidence. Label:
   material failure, minor omission, insufficient evidence for adjudication,
   or correct pass; record concrete reasons and applicable source rules.
3. Before any new paid model evaluation, run all offline tests and replay
   synthetic fixtures that cover contradictory judge flags, optional test
   omissions, material false passes and ignored counterfactual facts.
4. If a billed comparison is authorized, produce a **separate, clearly
   versioned run** on the same diagnostic prompts (not an in-place overwrite or
   resume of earlier judge artifacts). Capture provider/model/revision, prompt
   and schema hashes, outputs, API calls and reported tokens.
5. Compare original vs revised labels **against human-adjudicated cases**:
   material-error recall, mistaken rejection of acceptable responses, minor
   omission detection, and counterfactual sensitivity. Report per-bucket
   outcomes and cost rather than only an overall model pass percentage.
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
