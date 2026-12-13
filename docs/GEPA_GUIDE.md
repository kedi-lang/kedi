# Optimize Kedi template prefixes with GEPA

GEPA proposes instructions to prepend to a typed template. Kedi evaluates the
whole procedure and keeps the original inputs, media references, capture names
and types. Start with a working procedure, a representative dataset and a
metric that explains failures.

## First run

Install `kedi[gepa]` in the environment that runs Kedi. From a Kedi checkout,
use `uv sync --extra gepa`. The following example uses provider credentials and
can incur charges.

```sh
uv run --extra gepa kedi examples/knapsack/main.kedi --optimize --optimizer gepa \
  --adapter-model openai/gpt-6-luna \
  --optimizer-reflection-model openai/gpt-6.1-sol \
  --optimizer-max-metric-calls 30
```

The default optimizer is `mock`. Even a mock search can run model-backed
procedures through the metric. For offline verification, run
`uv run --group dev pytest tests/test_gepa_native.py tests/test_knapsack_example.py`.
These tests use local fake models.

## What runs

1. Mark one `>>` block with `> optimize: name:`. Define a matching `@eval:`
   suite with `> data:` and `> metric:`. For consistent evaluation and
   optimization, pair an input with a dictionary of expected fields.
2. The initial candidate is the typed template with any saved prefix. Kedi
   strips the template suffix when applying a candidate. An empty prefix
   runs the original template. The source file stays unchanged.
3. Kedi invokes the metric once per row in order, including duplicates. The
   metric calls the procedure. Call it once and reuse the answer for scoring
   and feedback. Return a score or a pair `(score, feedback)`. Errors give
   the row a zero score and diagnostic feedback. As in an eval, rows share the
   program’s runtime state, so a history-enabled program sees earlier rows.
4. Reflection receives the rendered target prompts, media summaries,
   outputs or errors, scores and feedback. A separate adapter makes a text
   request without program tools, history, hooks, approvals, instructions or
   request budgets. Review what your metric and prompts disclose to that model.
5. Kedi saves each winning prefix immediately and uses it when evaluating
   subsequent spans in source order.

## Model selection

| Option | Effect |
| --- | --- |
| `--optimizer-model` | Override the current target span only. Omit it to keep the model selected by the program and runtime. `KEDI_OPTIMIZER_MODEL` also sets this override. |
| `--optimizer-reflection-model` | Defaults to the runtime model independently of the target override. A stronger text model can help interpret difficult failures. |
| `--optimizer-model-max-tokens` | Optional target output limit on Pydantic and LangChain. Omit it to keep the program settings. |
| `--optimizer-reflection-model-max-tokens` | Reflection output limit, default 32000. |

Reflection uses the runtime's Pydantic or LangChain framework. For agent
harnesses such as Claude, Codex, ACP or A2A it uses Pydantic. Supply an
explicit compatible reflection model if a harness model ID cannot be used
there. A model override can change which prefix works best. Recheck the result
on the deployment model.

## Budget and results

GEPA uses `> test_data:` for candidate selection. Limit the explicit validation
set with `--optimizer-max-validation-examples`. Without it, if no test data is
defined, validation uses the first quarter of training rows rounded down, or
all rows when there are fewer than four. Keep an independent holdout.

The default budget is 100 metric calls **per span**. Set it with
`--optimizer-max-metric-calls`. The default reflection minibatch is three rows
(`--optimizer-reflection-minibatch-size`). Batches can cross the budget. Model
retries, multiple procedure calls, reflection and final scoring can add work.
Progress includes reflection calls and reported token and cost totals.

For `program.kedi`, inspect these local files.

| Path | Contents |
| --- | --- |
| `program.kedi.optimized.json` | Prefixes by procedure and span, loaded by subsequent executions. |
| `program.kedi.optimized_scores.json` | Mean of accepted spans' training scores by procedure. Each span uses up to the first ten rows, clipping each score to [0, 1]. |
| `program.kedi.gepa/procedure__span/gepa_state.bin` | GEPA search state for a single span. Only load trusted checkpoints. |

Rerun the command to resume. Increase the budget to extend a completed search.
Seed validation and training rescoring can run even with an exhausted budget.
Kedi checks other spans’ prefixes against `other_prefixes.json` before reusing scores.
For changed prefixes, missing metadata, a changed dataset or metric, or an incompatible DSPy checkpoint, back up
your results and use `--optimizer-fresh`. It deletes both result files and
the entire program checkpoint directory.

## Examples

- [Knapsack](../examples/knapsack/README.md) demonstrates a typed multi-argument procedure.
- [Math](gepa_aime.md) scores exact integer answers.
- [Support routing](gepa_structured.md) scores typed collections.
- [Feedback](gepa_papillon.md) diagnoses partial credit and privacy tradeoffs.
