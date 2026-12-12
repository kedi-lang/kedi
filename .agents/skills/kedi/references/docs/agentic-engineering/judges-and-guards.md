# Judges and Guards

A judge rates a subject with one typed model request. Define it at top level with
`> judge: name:` or `> judge: name(params):`:

```kedi
> import: decisions:
  Rubric

> judge: faithfulness(source: str):
    > adapter: pydantic
    > model: typesafe/jev-latest
    > question: How faithfully does the subject summarize <source>?
    > verdict: `Rubric(["Unfaithful", "Partly faithful", "Fully faithful"])`

> judge: supported(source: str):
    > adapter: pydantic
    > model: typesafe/jev-latest
    > question: Is every claim in the subject supported by <source>?
    > verdict: bool

[article] = Paris is the capital of France.
[summary] = Paris is in France.
[rating: JudgeResult] = `faithfulness(summary, source=article)`
[check: JudgeResult] = `supported(summary, source=article)`
> if: `check.passed`:
    = <`rating.verdict`>
```

A rubric measures how good the subject is; a `bool` decides whether it passes. Evals read a
rubric's score, and guards and `> if:` read a `bool`'s pass.

## Defining a judge

Members:

- `> question:` (required) — one line or an indented block of template text. `<name>`
  substitutions read the judge's parameters and the module's values. It is the question the
  verdict answers. For a `bool` verdict, phrase it so that yes is the passing answer: "Is the
  subject free of personal data?", not "Does the subject contain personal data?".
- `> verdict:` (required) — the scale:
  - `bool` — yes or no. The result passes when the answer is yes.
  - `Probability` (from `> import: decisions`) — a number from 0 to 1. It passes at its
    `> threshold:`.
  - `` `Rubric([...])` `` — ordered levels, written with the decisions `Rubric` API in
    backticks (`Annotated[float, Rubric([...])]` works too). A rubric has 2 to 10 levels and
    needs the optional `kedi-decisions` package. It has no pass or fail: it gives the nearest
    level and a score.
  - any other backtick type that is one of these: a type alias, or a `Rubric` built from a
    Python list (`` `Rubric(LEVELS)` ``).
- `> threshold:` — where a `Probability` passes: a number above 0, up to 1, or a backtick
  expression. Only a probability takes one: a `bool` passes when yes, and a rubric does not
  pass or fail.
- `> adapter:`, `> model:`, `> effort:`, `> settings:` — the judge's request configuration.
  No other member is allowed; a judge has no tools.

## Rubric levels

Write a rubric's levels from the worst to the best. The order is the scale: the first level is
score 0, the last is the top score, and every level in between sits at its place in the list.
A list written best first reverses every score, and nothing can tell it from a correct one. A
level is the whole text the model reads and the verdict gives back, so keep levels short
labels and put what each one means in the question, or keep long levels in a Python list:

````kedi
```
LEVELS = [
    "It contradicts the source or invents facts.",
    "Minor details are unsupported.",
    "Every claim is supported by the source.",
]
```
> import: decisions:
  Rubric

> judge: faithfulness(source: str):
    > question: How faithfully does the subject summarize <source>?
    > verdict: `Rubric(LEVELS)`
````

## Calling a judge

A judge is called like a procedure whose first argument is the subject:
`faithfulness(summary, source=article)`. Parameters bind positionally or by name, are
type-checked like a procedure's, and may have backtick defaults (`policy: str = `"GDPR"``).
A parameter cannot be named `subject`. The subject goes to the model by reference, like
`<<name>>`: an attachment named `subject`, so a judge can rate a long text, a JSON value or an
image.

The call returns a `JudgeResult` (a built-in type: `[check: JudgeResult] = ...`):

- `verdict` — the answer: `True`/`False`, the probability, or the nearest rubric level (a
  fractional rubric score rounds half up, so 1.4 is the second level and 1.5 the third).
- `score` — the verdict on 0-1: a bool is 0 or 1 (on a decision model, its probability), a
  probability is itself, a rubric score is divided by its top level (1.4 of 0-2 is 0.7).
- `passed` — for a `bool`, the answer; for a `Probability`, `verdict >= threshold`. Reading it
  on a rubric, or on a probability without a threshold, raises an error naming the judge.
- `reason` — one sentence on the verdict. Generative models give it; decision models (Jev,
  Laya, the Decisions endpoints) give no text, so it is `None` there.
- `confidence` — a decision model's confidence (for a `bool` verdict, its probability).
- `threshold` — the probability's threshold, or `None`.

`feedback` is the reason, or for a decision model the verdict and its confidence. An
`@eval` metric may return a `JudgeResult`; Kedi scores it with `score` and `feedback` (see
[Datasets and Metrics](../evals-and-optimization/datasets-and-metrics.md)), so a
rubric gives an optimizer a graded score and a reason to learn from.

## The request

The judge's request is one direct-mode request. It uses the judge's own `> adapter:` and
`> model:` over the profile where the judge is written; a judge written without a model uses
the invoking agent's, as a procedure does. Only adapters that make direct requests (Pydantic
AI, LangChain) can run it: a judge written under `> agent: claude` must name its own
`> adapter:` and `> model:`. The request runs isolated, as `llm_approval`'s does: no tools,
hooks, guards, history or artifacts. It is an ordinary managed request, so `> budget:` counts
it, request observers and telemetry see it, and a decision model leaves decision evidence.

For a decision model the question becomes the field's question and the rubric's levels its
criteria; a `bool` verdict on a decision model passes over `decision_boolean_threshold` (`0.85`
unless the judge's own `> settings:` sets it). A generative model
reads the question, the levels with their numbers, and the subject, and answers the verdict
and the reason.

Each call records a `judge` telemetry span with `kedi.judge.name`, `kedi.judge.verdict` and
`kedi.judge.score`, `kedi.judge.threshold` and `kedi.judge.passed` where the result has them,
and `kedi.judge.reason` only where content capture is on.

## Guards

`> guards:` attaches judges to [hook events](hooks.md). It is valid where `> hooks:` is (top level,
procedures, profiles), except in a capability, and belongs to agent mode:

```kedi
> judge: no_pii:
    > adapter: pydantic
    > model: openai/gpt-6-luna
    > question: Is the subject free of personal data such as emails or phone numbers?
    > verdict: bool

> profile: support:
    > agent: claude
    > guards:
        user_prompt_submit: no_pii
        pre_tool_use: no_pii
```

- `user_prompt_submit` — the judge rates the prompt, as the event's hooks left it. A failing
  guard denies the prompt: it never reaches the model, and the program gets a
  `HookDeniedError` naming the guard and its reason.
- `pre_tool_use` — the judge rates the call, `{"tool": name, "arguments": {...}}`, after the
  event's hooks and before approval. A failing guard denies the call: the tool never runs, and
  the model reads the guard's name and reason as the denied call's result, never its score or
  threshold.
- `post_tool_use` — the judge rates the call with its result,
  `{"tool": name, "arguments": {...}, "result": ...}`, after the event's hooks and before the
  model reads it. A failing guard withholds the result: the model reads
  `withheld by guard <name>` in its place, without the judge's reason, which may quote the
  result. The program's own record of the call keeps the result. A result that holds media is
  withheld too, as a prompt with attachments is denied. Claude holds every tool result itself,
  and a JSON-RPC bridge holds its own tools' results: there a failing result stops the run
  before the model reads it, with a `HookDeniedError`.
- `output` — the judge rates the output a run produced: a template's fields, or a `<<`
  capture's value (what code submitted, with CodeMode `submit_outputs`). It holds no hook
  event, so every agent adapter takes it. A failing guard is a correction where the adapter
  corrects outputs: the model reads `rejected by guard <name>: <reason>` and answers again,
  within its output retries (`> retries:`). Pydantic AI corrects every output; LangChain,
  JSON-RPC bridges and WebGPU correct the outputs they validate (LangChain: typed ones). The
  run's last output must pass, or the call fails with `OutputRejectedError`; on Claude, Codex,
  ACP and A2A, which take no corrections, that is the first output. The final check reuses the
  run's verdicts, so a judge reads each output once. An output guard cannot hold a `Stream`
  capture, which publishes the output before the guard reads it, nor an image or speech
  output, nor a realtime session's replies; `early_fields` resolves the fields only after the
  guard passes the whole output. It holds the program's own request: a delegated child's
  output reaches its parent as the delegation's result, which a `post_tool_use` guard holds.

Guards run after every hook of their event, tool-local ones included, and `> hooks: disabled`
does not lift them. A run a hook handler starts skips its hooks, which would recurse into the
running chain, but not its guards. In a session, every turn goes through `user_prompt_submit`,
also a turn without text, with what it attaches. A guard that cannot judge denies too: a judge error stops the run, and a
prompt with attachments does not pass (the hook event carries only their summaries). A guard's
judge takes nothing but the subject, so each of its parameters needs a default, and it must
pass or fail: a `bool` verdict, or a `Probability` with a threshold. A rubric judge cannot
guard: its result has no pass or fail, so the first prompt or call it holds stops the run. The
parser checks a judge the source defines, and that the name is not one of its procedures or
profiles; a backtick verdict, and a name the source does not define (an import's, an earlier
cell's), are checked when the guard runs. A lexical `> guards:` also holds the children
it delegates to; a profile's own guards stay with that profile, as hooks do. The adapter must
support the event (ACP and A2A have only `user_prompt_submit`); the editor reports a guard the
selected adapter cannot hold (`K-ADAPTER-GUARDS`). A session whose profile has guards cannot
be saved in the portable format; judges and their results can. A served program (A2A) and an
`@eval` run no top-level statement: only the guards inside a served profile hold it, and a
judge there reads values from its parameter defaults rather than from top-level bindings, as a
procedure does.

## Approval

[`> approval:`](approvals.md) takes a judge's name besides `allow`, `deny` and a backtick
handler. The judge
decides the calls approval decides, the `mutating` and `sensitive` ones, in place of the CLI's
question or the default deny; `read_only` calls stay allowed without it:

```kedi
> judge: safe_action:
    > adapter: pydantic
    > model: openai/gpt-6-luna
    > question: Is this tool call bounded, reversible and clearly within the task?
    > verdict: bool

> approval: safe_action
```

- The subject is the call: `{"tool": name, "arguments": {...}, "risk": ...}`, with
  `"description"` when the tool has one and `"reason"` when tool reasons are enabled. All of it
  is written by the model, so the question should not trust it.
- A passing result allows the call. A failing one denies it, and the model reads the judge's
  name and reason as the denied call's result, never its score or threshold. A wrong yes runs
  the tool, so phrase the question so that yes is the answer that should run it.
- A judge that cannot decide stops the run, as an approval handler that raises does.
- The judge follows a guard's rules: each parameter has a default, and it passes or fails on
  its own (`bool`, or a `Probability` with a threshold). It cannot edit the arguments; a
  Python handler can. A judge's name in backticks works the same way
  (`` > approval: `safe_action` ``).
- `allow`, `deny` and `edit` are approval words, so a judge cannot take those names. A name
  the source does not define is looked up when the approval runs, so a misspelled
  `> approval: alow` fails then, not when the program is parsed.

A `pre_tool_use` guard and an approval judge differ in what they decide. A guard rates every
call, `read_only` ones included, and can only stop it; a call it lets through still goes to
approval. An approval judge rates only the risky calls, and allowing them is its job. A guard
with `> approval: allow` comes close to an approval judge, but judges every read-only call
too. Approval spans record the judge as `kedi.approval.mechanism = "judge"`. A session whose
approval is a judge cannot be saved in the portable format, as with any dynamic handler.
