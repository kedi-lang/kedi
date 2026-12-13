# GEPA Optimization

## When to Use GEPA

GEPA reflectively evolves prompt instructions from execution traces, metric
scores, and feedback. Use it when:

- the procedure structure and output fields are already correct;
- representative training examples exist;
- a metric can distinguish better prompts from worse prompts;
- the extra model-call cost is justified.

Do not use GEPA to compensate for a wrong type schema, a nondeterministic
dataset, or a metric that rewards the wrong outcome.

## Run GEPA

GEPA is selected explicitly; the CLI's default optimizer is `mock`, which is
intended for deterministic development and tests:

```bash
kedi program.kedi --optimize --optimizer gepa
```

The mock optimizer is not a no-model-call mode: its metric can still invoke
model-backed procedures. Its output is not evidence of prompt quality gains.

`--optimize` works without `--eval`. Add `--eval` when the same command should
also score the resulting program.

## Target and reflection models

Each candidate is a literal instruction prefix for a typed template. For each
row, Kedi runs your metric once with the original input and expected value.
Your metric calls the procedure. Computed inputs, native types, images, tools
and output validation follow the same path as in normal execution. Duplicate
rows stay separate. A failed row scores zero and its error becomes feedback.
As in an eval, rows share the program’s runtime state, so a history-enabled
program sees earlier rows.

By default the target keeps the model selected by its profile, `> model:` or
`--adapter-model`. To try another model on the current span only, set
`--optimizer-model` or `KEDI_OPTIMIZER_MODEL`. Other calls keep their program
settings. A prefix learned on another model may perform differently in
production. Evaluate it again with the intended deployment model.

The reflector sees rendered target prompts, media summaries, validated
outputs or errors, feedback and scores. It makes a text call using a separate
adapter without program tools, instructions, history, hooks, approvals or
request budgets. It uses the runtime framework (Pydantic or LangChain), or
Pydantic for an agent harness. The default reflection model is the runtime
model, independent of the target override. For difficult tasks, choose a
stronger text model with `--optimizer-reflection-model` or
`KEDI_OPTIMIZER_REFLECTION_MODEL`. A harness-specific model may need an
explicit Pydantic-compatible ID.

```bash
kedi program.kedi --optimize --optimizer gepa \
  --optimizer-reflection-model openai/gpt-6.1-sol
```

## Metric Call Budget

Bound optimization work with:

```bash
kedi program.kedi --optimize --optimizer gepa \
  --optimizer-max-metric-calls 100
```

The budget applies to each span separately. One metric evaluation may make
several model calls. GEPA evaluates batches, so a final batch can cross the
budget. Reflection and final training scores also incur work.

Spans run in source order. Each winner is saved immediately and applied while
searching subsequent spans. For each winner Kedi rescores the first ten training
rows (or all rows for smaller sets), clipping scores to [0, 1]. The stored
procedure score averages these span means. Measure final performance separately
on examples kept out of training and validation.

## Token Budgets

Configure model output limits independently:

```bash
kedi program.kedi --optimize --optimizer gepa \
  --optimizer-model-max-tokens 8000 \
  --optimizer-reflection-model-max-tokens 32000
```

The target keeps its program settings unless you explicitly override its limit.
Use the target option only with models that accept `max_tokens`. Reflection defaults
to 32,000 tokens. Lower limits reduce cost but can truncate reasoning or generated
instructions.

## Reflection Minibatches

`--optimizer-reflection-minibatch-size` controls how many evaluated examples
are accumulated before reflection:

```bash
kedi program.kedi --optimize --optimizer gepa \
  --optimizer-reflection-minibatch-size 3
```

Small minibatches reflect more frequently. Larger minibatches provide broader
evidence per reflection step but consume more of the budget before adaptation.

## Validation Limits

When `> test_data:` is present, GEPA uses it as validation data:

```bash
kedi program.kedi --optimize --optimizer gepa \
  --optimizer-max-validation-examples 20
```

The limit slices the explicit validation set from the beginning. Leave it
unset to use all held-out rows. Without test data, GEPA derives validation rows
from the first quarter of the training data, rounded down. With fewer than
four training examples it uses them all.

## Checkpoints and Resume

Each span gets a checkpoint directory:

```text
program.kedi.gepa/
└── procedure__span/
    └── gepa_state.bin
```

Kedi checks the other spans' effective prefixes against `other_prefixes.json`
before reusing scores. If the prefixes changed or this metadata is missing,
restart the search. Increasing the budget alone keeps the checkpoint compatible.

Checkpoints from the DSPy bridge are incompatible. Back up any results you
want to keep and use `--optimizer-fresh` to restart.

Later runs resume from this state and seed from the saved optimized prefix. If
a resumed run ends immediately, its prior evaluation count may already meet
the current budget; increase `--optimizer-max-metric-calls`.

Resume does not guarantee zero model calls: GEPA can reevaluate the seed
validation set before loading the checkpoint, and Kedi computes a final training
score after selecting the candidate. These calls can occur even when the search
budget has already been spent. Output-format repairs can add further requests.

## Start Fresh

Discard prefixes, stored scores, and all checkpoints:

```bash
kedi program.kedi --optimize --optimizer gepa --optimizer-fresh
```

Use this after changing the metric, materially changing datasets, or replacing
the source prompt's objective. Keep resume state when only extending the
budget.

## Installation

Install the optional dependency with `uv add 'kedi[dspy]'`. This transition
release obtains GEPA through the existing extra. The optimizer calls GEPA
directly and evaluates the program through Kedi.

GEPA also requires valid credentials for the selected optimizer and reflection
models. Use `--quiet` to suppress progress reporting, not errors.

Checkpoints can contain example data, responses and feedback. Treat them as
trusted local state, not files to load from unknown authors. Quiet mode does
not redact sensitive data; review artifacts before sharing them.
