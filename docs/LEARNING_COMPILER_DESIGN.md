# General-purpose skill-to-learning compiler

**Design direction (December 2026).** This is a research architecture, not a
claim that arbitrary skills can already be automatically fine-tuned.

## Goal and optimization target

Given a versioned `SKILL.md` and a target student/runtime, the system should
return one of three decisions:

1. **Adapt** when well-supported examples can teach reusable behavioral
   choices and held-out evaluation demonstrates a useful improvement over
   full-skill prompting or another cheap baseline.
2. **Use a simpler mechanism** (prompt, deterministic code, retrieval, tool
   interface, or explicit workflow) when that mechanism is more reliable,
   affordable or the behavior cannot sensibly be internalized into weights.
3. **Insufficient evidence** when behavior, runtime requirements or correctness
   cannot currently be observed or checked. Never substitute a model judge's
   opinion for ground truth.

The objective is downstream task quality, cost and robustness under distribution
shift, **not** the number of generated examples or the teacher/judge agreement
rate. A rejected candidate may expose a broken generator, a wrong judge, or an
invalid task; these are different causal failure modes.

## Compiler contracts

```text
Source skill + target runtime + constraints
  -> source-grounded behavior spec (stable atomic rules)
  -> learnability / execution / oracle feasibility assessment
  -> learning blueprint + measurement plan
  -> scenario curriculum + independent held-out task families
  -> teacher response or agent trajectory
  -> validation cascade with uncertainty and provenance
  -> data selection / de-duplication / partitioning
  -> baseline-aware training decision and evaluation
```

### 1. Grounded behavioral requirements

Normalize each source-grounded rule into a typed *behavior atom*, preserving its
literal quotation and stable identifier. The eventual ontology should include:

- **Output invariants:** structure, safety boundaries, refusal/uncertainty
  conditions, globally applicable constraints
- **Decisions and transformations:** given evidence, what judgment/action/output
  should change under meaningful variations?
- **Procedures and dependencies:** order, prerequisites and state transitions
- **Tool/action behavior:** tool choice, arguments, permission boundaries,
  observation/response interleavings, and side-effect checks
- **Knowledge and environment dependencies:** facts not actually supplied in
  the user request or backed by a trustworthy reference
- **Cross-cutting failure and abstention behavior:** when to reject, ask for
  missing evidence, or defer rather than invent an answer

A behavior atom may be invariant but still need examples; it need not have
synthetic `value_id` variants. Dimensions are therefore *one representation*
of learnable decisions, not the complete semantics of the skill.

Do not classify an item as verified solely because an LLM labeled it. The source
quote establishes *what was instructed*, not whether a candidate was correct.

### 2. Learning and verification feasibility

Assess, with explicitly versioned evidence, whether each requirement can be
trained and checked using the currently available environment:

| Behavior family | Useful supervision | Strongest useful oracle |
| --- | --- | --- |
| Format / exact transformation | input -> final output | parser, schema or deterministic reference |
| Decisions / epistemic boundaries | input, response, justified evidence | trusted reference, explicit rules or targeted adjudication |
| Multi-step workflows | state/observation/action trajectory | verified state transitions and process checks |
| Tool-using agents | tool schema, observation, calls, resulting state | sandbox execution, mocked tools or integration tests |
| External or changing facts | retrieval context, citations, conditioned answer | versioned trusted source; do not memorize changing facts |
| Safety and permissions | allowed/disallowed action scenarios | deterministic permission checks plus independent review |

The tool/runtime contract must distinguish **single-turn text responses**,
**multi-turn dialogue**, **agent trajectories**, and **state-changing tasks**.
Current Stage 3.1 implements only the first. Arbitrary tools, external systems
and multi-turn agent state are not yet represented or evaluated.

The initial `learning_blueprint.py` deliberately assigns every requirement
`verification_method=not_assessed` and
`execution_support=not_assessed` rather than making keyword-based guesses.
A future vetted extraction/evaluation step should populate these fields with
evidence and route tasks to the right verifier. Missing evidence should not
silently turn into a model-only claim of correctness.

### 3. Coverage as curriculum design, not bucket quotas

Separate:

- **Invariants** that should hold across every relevant task;
- **Behavioral axes** and their decision-relevant values;
- **Interactions** among axes (including compositional generalization);
- **Boundary, contradiction, adversarial and abstention cases**;
- **Independent environment/task families** used to check generalization.

Generate a minimal set of sufficiently diverse tasks covering these factors,
not a large set of paraphrases. Prefer marginal coverage, pairwise interactions,
actual student failure modes, and evidence-quality gaps. Avoid overfitting to
fixed examples or leaking the skill contract into the task prompt.

Initially the old six buckets and quotas remain for compatibility; the
**new** model-free learning blueprint identifies unmapped rules and tracks
*declared* rule/value/interaction coverage. The Stage 3.1 generator now
requests the least-represented behavioral targets within each bucket. Both
the target and whether the response metadata matched it are saved as candidate
provenance. This is not semantic proof.

Eventually, an adaptive curriculum planner should allocate examples by expected
marginal training value, confidence in the oracle and cost, rather than giving
every skill the same fixed percentage of counterfactuals and boundary cases.
Keep a *frozen, source-separated evaluation pool* that is never used to decide
which individual training prompts to generate.

### 4. Verification evidence ladder

Prefer verifiable tests and state outcomes whenever they exist. Then use
versioned trusted references, constraint checks, and focused independent review.
A language-model judge can catch many anomalies, but should be recorded as
`model_judged_candidate`, not `verified_ground_truth`.

Track separate provenance for:

- The source skill/plan and requested capability
- The synthetic task and its generator, task-family group and target axes
- The teacher demonstration, model/revision and any tool/environment trace
- Each verifier, deterministic outcome, uncertainty and reviewer adjudication
- Data partition, original task family, source/teacher overlap and access rules

A structured "severity" field is useful for triage, but lowering the judge's
rejection rate is never, by itself, evidence of a better student.

### 5. Data selection and training decision

The useful unit for supervised training may be the **final response**, selected
assistant actions in a verified trajectory, or a sequence of tool calls and
observations. It should not automatically include hidden model reasoning or
unverified environment claims.

Compare against three minimum baselines: a model with the full skill in context,
a model with a compact summary/prompt, and the untuned student. Add scripts and
retrieval where appropriate. Measure task success, regressions on unrelated
skills, abstention/calibration, deployment cost, latency and amortized training
cost. When no measurable gain exists, do **not** fine-tune.

## Current implementation: v1 learning blueprint

`skill2lora.learning_blueprint` is a **free offline inspector**:

```bash
ROOT="$HOME/.skill2lora/stage31-jobs/<job-id>"
python -m skill2lora.learning_blueprint \
  --skill "$ROOT/SKILL.md" \
  --plan "$ROOT/plan.json" \
  --dimensions "$ROOT/dimensions.json" \
  --cases "$ROOT/scenarios.jsonl"
```

It outputs source-anchored requirement IDs and quotes, classification of
universal/varying/unmodeled rules **based only on the approved dimensions**,
declared metadata coverage and missing elements. It explicitly says that
tool-use support, runtime fit and independent oracles are **not assessed**.
It does not call a teacher, modify existing run files, mark training records
approved, or know whether the generated answer is actually correct.

The Stage 3.1 scenario generator uses its factorized coverage request
(invariant rules excluded from sampling as varying values) and retains the
selected targets in metadata. Existing run artifacts continue to load; old
rows without `coverage_focus` are supported. Any claim of generalization
needs evidence from new skills and unseen task families.

## Capability preflight (implemented as an experimental, offline contract)

The capability layer is separate from behavioral-dimension coverage. A skill
can require a single textual answer, a multi-turn interaction, a tool-call
trajectory, a state transition, or a mixture of these. It may also depend on
external references, a tool runtime, persistent state, side effects, or human
permission. These are **not** interchangeable training targets.

The current \`skill2lora.capability_router\` supports five typed supervision
units (\`single_turn_text\`, \`multi_turn_dialogue\`, \`tool_trajectory\`,
\`state_transition\`, \`unknown\`) and separate environment dependencies.
Each proposed capability is keyed by an approved \`R#\` rule. The compiler
copies that rule's exact source quote from the approved plan; the provider never
gets to invent a quote or modify the skill's asserted requirements.

A model-derived classification is **only a proposal**. The compiler can emit an
all-\`unknown\` profile for any skill with zero API calls, or validate a
schema-compatible proposal with exactly one entry per approved rule. A later,
separately authorized model stage may invoke \`propose()\`; it makes exactly one
model call, refuses to overwrite previous results before billing, does not
execute tools, and cannot transition a job to approved training data.

Conservative routing returns one of:

| Status | Meaning |
| --- | --- |
| \`needs_capability_assessment\` | At least one rule remains unclassified |
| \`unsupported_training_unit\` | A rule requires multi-turn, tool, or state-transition supervision unsupported by Stage 3.1 |
| \`requires_environment_or_authorization\` | A text response still depends on external evidence, tools, state, side effects, or permission |
| \`candidate_text_only\` | The proposed rule types appear compatible with current text examples, but correctness and training value remain unproven |

Unsupported supervision takes precedence over other blockers, while all unknown
and environment-dependent rules remain visible. Every route sets
\`training_eligible=false\`, \`human_approved=false\` and
\`oracle_attestation=not_performed\`. A model cannot self-certify a trusted
reference, executable verifier, suitable runtime, or release approval.

No automated runtime-verification discovery is implemented yet. The normal
localhost Stage 3.1 worker has not been changed to run an extra billable stage.
This is a read-only preflight and an explicit model-proposal API, **not yet**
fully automatic skill classification in the web workflow.

With an existing approved plan:

\`\`\`bash
ROOT="$HOME/.skill2lora/stage31-jobs/<job-id>"
python -m skill2lora.capability_router \
  --skill "$ROOT/SKILL.md" --plan "$ROOT/plan.json" \
  --out "$ROOT/capabilities-unassessed.json"

python -m skill2lora.learning_blueprint \
  --skill "$ROOT/SKILL.md" --plan "$ROOT/plan.json" \
  --dimensions "$ROOT/dimensions.json" \
  --assessment "$ROOT/capabilities-unassessed.json"
\`\`\`

To enforce the candidate preflight **before** a separately authorized
scenario-generation call, the standalone Stage 3.1 CLI accepts the same
assessment:

```bash
python -m skill2lora.stage31 propose \
  --skill "$ROOT/SKILL.md" --plan "$ROOT/plan.json" \
  --dimensions "$ROOT/dimensions.json" \
  --out "/path/to/new-scenarios.jsonl" --count 20 \
  --assessment "$ROOT/capabilities-unassessed.json"
```

An unassessed profile **deliberately refuses generation** before any model
requests. The preflight must return `candidate_text_only` to permit the
legacy single-turn generator; that is still only a provisional classification
and does not attest the verifier, approve a dataset, or guarantee meaningful
training. The normal localhost Stage 3.1 worker is unchanged until we build
a separately consented capability-proposal and runtime-evidence stage.

These commands are offline. The second command revalidates the source and plan
hashes and recomputes routing from per-rule classifications. Even if an imported
JSON claims \`training_eligible=true\`, that claim is ignored.

## Cost-aware experiment scheduling

Cost is part of the compiler objective, not just the deployment dashboard.
Optimize for **verified downstream skill improvement per dollar and per unit
of latency**, conditional on meeting safety and evidence requirements. The
system should first ask whether another paid model call will provide
information that an existing artifact, deterministic check, or cheaper
reference can already supply.

Practical development order:

1. **Zero-call first:** plan/skill provenance, structural checks, capability
   routing, coverage audit, issue clustering and same-answer comparison.
2. **Reuse expensive artifacts:** a frozen scenario can serve multiple
   independent teacher/verifier experiments. Verifier-only replay avoids
   paying for new demonstrations; small targeted subsets reduce diagnostic
   calls further. Never edit the original benchmark.
3. **Allocate models by role, not habit:** use affordable models when their
   independently measured reliability is sufficient, reserve stronger
   models or executable checks for ambiguous/high-impact cases. Keep
   independent judge identities and do not substitute model agreement for
   ground truth.
4. **Budget *before* execution:** forecast call count, use actual reported
   input/output token data and an optional user-maintained rate card. Fail
   closed when explicitly capped calls/tokens are insufficient. Pricing
   and future token loads are uncertain; no estimate is a billing guarantee.
5. **Measure marginal value:** record which scenario groups expose new
   failures, which teach a student to generalize, and which repeat known
   behavior. Stop adding examples when evidence of additional benefit
   falls below incremental generation and verification cost.

The first bounded implementation is
[the frozen-scenario replay workflow](STAGE31_COST_REPLAY.md).
It provides **offline preparation and cost estimation**, separate per-experiment
ledgers, independent model routing, one-step explicit paid execution,
validated prefix recovery and an auditable diagnostic subset. The
`experiment_planner` chooses diverse candidate metadata under an optional
**paid-call budget**, treating whole counterfactual pairs as indivisible and
model-judge failures as diagnostic hints only. It may recommend leaving
unused budget when additional examples would repeat known metadata; this is
*not* an estimated learning curve or proof that more data is unnecessary.
Nothing launches automatically, uses live pricing by default, or grants
dataset approval.

## High-priority next research milestones

1. **Integrate candidate capability extraction and runtime attestation.**
   Route source-grounded proposals through the existing explicit billing and
   approval checkpoints, distinguish supervised text from verified tool traces,
   and add trusted runtime/oracle evidence. Do not run untrusted tools.
2. **Frozen-task replay.** Reuse approved scenario prompts to compare revised
   teachers/judges *without regenerating tasks*. Record versioned prompts,
   configuration, model identifiers and explicit separate billing consent.
3. **Independent verifiers.** Add genuine deterministic/executable evaluators
   for suitable skill families, with controlled sandboxes and side-effect limits.
4. **Learning-value selection.** Estimate student uncertainty, failure
   probability, transfer and curriculum coverage on multiple skill archetypes.
   Optimize for improvement per cost, not count or model-judge pass percentage.
5. **Cross-skill validation.** Use disjoint skill families (structured
   transformation, domain decision, multi-step workflow and tool-dependent)
   and report capabilities the current runtime cannot represent. Include
   benchmark contamination and negative-transfer checks.

Do not turn our patch-review pilot into a universal benchmark. It is a
diagnostic set for one skill family.
