# Judges and Guards

A judge rates a subject with one typed model request. Define it at top level with
`> judge: name:` or `> judge: name(params):`:

```kedi
> import: decisions:
  Probability

> judge: faithfulness(source: str):
    > adapter: pydantic
    > model: typesafe/jev-latest
    > question: How faithfully does the subject summarize <source>?
    > verdict: Rubric:
        Unfaithful: it contradicts the source or invents facts.
        Partly faithful: minor details are unsupported.
        Fully faithful: every claim is supported by the source.
    > threshold: Partly faithful

[article] = Paris is the capital of France.
[check: JudgeResult] = `faithfulness("Paris is in France.", source=article)`
> if: `check.passed`:
    = <`check.verdict`>
```

## Defining a judge

Members:

- `> question:` (required) — one line or an indented block of template text. `<name>`
  substitutions read the judge's parameters and the module's values. It is the question the
  verdict answers.
- `> verdict:` (required) — the scale: `bool`, `Probability` (from `> import: decisions`), a
  backtick type, or a rubric block `> verdict: Rubric:` whose lines are its levels, from worst
  to best. A level line is `Name: description` (the name ends at the first colon) or a bare
  `Name`; descriptions take `<name>` substitutions too. The model reads each whole line. A
  rubric has 2 to 10 levels and needs the optional `kedi-decisions` package. A backtick type
  must be `bool`, a probability (a float from 0 to 1) or a `Rubric`-annotated number.
- `> threshold:` — where a result passes: a number (a probability, or a backtick rubric's level
  index), a level name of a rubric block, or a backtick expression. A `bool` verdict takes none:
  it passes when true. A threshold at the bottom of the scale (0, or a rubric's lowest level) is
  an error, since every verdict would pass.
- `> adapter:`, `> model:`, `> effort:`, `> settings:` — the judge's request configuration.
  No other member is allowed; a judge has no tools.

## Calling a judge

A judge is called like a procedure whose first argument is the subject:
`faithfulness(summary, source=article)`. Parameters bind positionally or by name, are
type-checked like a procedure's, and may have backtick defaults (`policy: str = `"GDPR"``).
A parameter cannot be named `subject`. The subject goes to the model by reference, like
`<<name>>`: an attachment named `subject`, so a judge can rate a long text, a JSON value or an
image.

The call returns a `JudgeResult` (a built-in type: `[check: JudgeResult] = ...`):

- `verdict` — the answer: `True`/`False`, the probability, or the nearest rubric level's name
  (a fractional rubric score rounds half up).
- `score` — the verdict on 0-1: a bool is 0 or 1 (on a decision model, its probability), a
  probability is itself, a rubric score is divided by its top level.
- `passed` — `verdict >= threshold` on the verdict's own scale (a rubric's raw score against the
  threshold level's index, so 1.4 passes at level 1 and 0.9 does not). Reading it on a judge
  without a threshold raises an error naming the judge.
- `reason` — one sentence on the verdict. Generative models give it; decision models (Jev,
  Laya) give no text, so it is `None` there.
- `confidence` — a decision model's confidence (for a `bool` verdict, its probability).
- `threshold` — the threshold on the verdict's scale, or `None`.

`feedback` is the reason, or for a decision model the verdict and its confidence. An
`@eval` metric may return a `JudgeResult`; Kedi scores it with `score` and `feedback` (see
[Datasets and Metrics](../evals-and-optimization/datasets-and-metrics.md)).

## The request

The judge's request is one direct-mode request. It uses the judge's own `> adapter:` and
`> model:` over the profile where the judge is written; a judge written without a model uses
the invoking agent's, as a procedure does. Only adapters that make direct requests (Pydantic
AI, LangChain) can run it: a judge written under `> agent: claude` must name its own
`> adapter:` and `> model:`. The request runs isolated, as `llm_approval`'s does: no tools,
hooks, guards, history or artifacts. It is an ordinary managed request, so `> budget:` counts
it, request observers and telemetry see it, and a decision model leaves decision evidence.

For a decision model the question becomes the field's question and the rubric's levels its
criteria; a `bool` verdict on Jev passes over `decision_boolean_threshold`. A generative model
reads the question, the levels with their numbers, and the subject, and answers the verdict
and the reason.

Each call records a `judge` telemetry span with `kedi.judge.name`, `kedi.judge.verdict`,
`kedi.judge.score`, `kedi.judge.threshold` and `kedi.judge.passed`; `kedi.judge.reason` only
where content capture is on.

## Guards

`> guards:` attaches judges to [hook events](hooks.md). It is valid where `> hooks:` is (top level,
procedures, profiles), except in a capability, and belongs to agent mode:

```kedi
> judge: no_pii:
    > adapter: pydantic
    > model: openai/gpt-5-mini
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

Guards run after every hook of their event, tool-local ones included, and `> hooks: disabled`
does not lift them. A run a hook handler starts skips its hooks, which would recurse into the
running chain, but not its guards. In a session, every turn goes through `user_prompt_submit`,
also a turn without text, with what it attaches. A guard that cannot judge denies too: a judge error stops the run, and a
prompt with attachments does not pass (the hook event carries only their summaries). A guard's
judge takes nothing but the subject, so each of its parameters needs a default, and it must
decide on its own: a threshold, or a `bool` verdict. The parser checks both for a judge the
source defines, and that the name is not one of its procedures or profiles; a name the source
does not define (an import's, an earlier cell's) is checked when the guard runs. A lexical `> guards:` also holds the children
it delegates to; a profile's own guards stay with that profile, as hooks do. The adapter must
support the event (ACP and A2A have only `user_prompt_submit`); the editor reports a guard the
selected adapter cannot hold (`K-ADAPTER-GUARDS`). A session whose profile has guards cannot
be saved in the portable format; judges and their results can. A served program (A2A) and an
`@eval` run no top-level statement: only the guards inside a served profile hold it, and a
judge there reads values from its parameter defaults rather than from top-level bindings, as a
procedure does.
