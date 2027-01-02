# Limits, Isolation and Safety

Delegation has several independent bounds. Increasing one does not increase
the others, and a profile cannot remove a limit that the Python host set.

## Resource Limits

| Boundary | Default | Upper bound / behavior |
| --- | ---: | --- |
| Descendant starts per profile invocation (`max_agents`) | 100 when omitted | At most 100; oversized explicit budgets are rejected. |
| Active children (`subagent_max_concurrency`) | 4 | Clamped to 32; a full slot set rejects a model-driven or Python start, while a `> task` waits for a free slot. |
| Child depth (`subagent_max_depth`) | 5 | Clamped to 5. |
| Child deadline (`subagent_timeout_seconds`) | 120 seconds | Positive values capped at 600; `None` disables this deadline. |
| Model requests per child | 8 | A `request_limit` in `> budget:` replaces the 8. From Python, capped at 50. |
| Tool calls per child | 16 | A `tool_attempt_limit` in `> budget:` replaces the 16. From Python, capped at 100. |
| Input/output/total token limits | Unset | Each configured limit is capped at 1,000,000. |
| Completed turns per child conversation | 8 | Includes the initial run. |

A child that needs more requests or tool calls than the defaults gets them from
a `> budget:` in its own profile, or from one in force around it:

```kedi
> profile: researcher:
    > instructions: Read the sources and answer with evidence.
    > budget:
        request_limit: 40
        tool_attempt_limit: 80
```

Each setting replaces the default of its own kind, so a child with many tool
calls needs both. Pydantic AI, LangChain and a governed JSON-RPC bridge keep
these budgets; another agent refuses them, and its children keep the defaults.

A Python host sets the model/tool/token limits through `SubagentUsageLimits`, and
those hold next to any `> budget:`. `> settings: max_tokens` is a
model-generation setting and does not replace the whole-child budget. See
[Python Embedding](subagent-python.md).
Request and tool-call counts must be positive integers. The three token limits
are positive integers or `None`. Boolean and fractional values are invalid.

## Shared Run Budget

See [Run Budgets](../runtime/run-budgets.md) for a complete offline example,
provider retry configuration, and the distinction from token limits.

For a ceiling across the root invocation and all descendants, use:

```kedi
> budget:
    request_limit: 10
    tool_attempt_limit: 20
```

Or pass `run_budget=RunBudget(request_limit=10, tool_attempt_limit=20)` to
`compile_program`. Each independent root invocation starts a fresh ledger.
Nested procedure/profile/child budgets can narrow, but never extend, the
remaining ancestor budget. Concurrent admissions are atomic.

`request_limit` counts actual managed model generations, including tool-loop
and output-repair turns. `tool_attempt_limit` counts entry into managed tool
bodies, including every selective retry. Validation and approval denial do not
consume attempts. An exhausted budget raises `RunBudgetExceeded` before the
next operation; a spent slot is not refunded after a failure. A dimension that
an adapter cannot enforce is rejected before the corresponding model call.
Embedded Python calls to unrelated SDKs and opaque remote/provider tools are
outside this local managed boundary.

Fallback models debit one request per attempted generation, not one per whole
fallback chain. A finite request budget requires provider SDK retries to be
disabled (`max_retries=0`). Providers whose retry controls cannot be inspected
are rejected for that budget rather than silently undercounted. These checks
do not mutate a shared model or SDK client.

CodeMode discovery and execution-control wrappers do not consume application
tool attempts. Nested application tools and their body retries do, equally
with Pydantic AI and LangChain.

## What Consumes a Start

Repeated calls to one child count separately. Once admitted, failed and
cancelled work still consumes its start. A request rejected before admission
does not. Nested descendants consume the immediate parent's budget and every
active ancestor's budget.

For a parent with `max_agents: 3`, three completed calls exhaust the budget just
as three failed calls do. `max_agents` is not a concurrency setting: sequential
calls can exhaust it. Active concurrency is also bounded across root
invocations sharing the runtime, not just within one parent's prompt.

## Isolated Child Configuration

A child uses its own instructions, tools, MCP, skills, and direct-child list.
It does not inherit the parent's conversation or local
variables. Put required data in the task or expose a deliberate read tool in
the child profile. Only directly declared children are callable; forward
references work, but unknown children and cyclic graphs fail.

This is agent-context isolation, not a Python security sandbox. Tools still
execute trusted host code and may share resources explicitly provided by the
embedding application.

### The Child's Model

A child that names neither `> model:` nor `> agent:` runs where its caller runs:
on the same model and agent, with the caller's `> effort:`, `> settings:` and
`> fallback:`. What the child names of these is its own:

```kedi
> model: anthropic/claude-sonnet-5-6
> effort: high

> profile: reader:
    > instructions: Read the change and list what it touches.
    > effort: low

> profile: reviewer:
    > subagent: reader

> use: reviewer
[review] << Ask the reader what the change touches, then review it.
= <review>
```

`reader` runs on `anthropic/claude-sonnet-5-6` with low effort.

- A child that names a model or an agent takes nothing from its caller. With
  only `> agent:`, it runs on that agent's default model.
- `tool_choice` stays with the caller, since it is about the caller's own tools.
- An A2A agent runs on a model of its own, which a program cannot pass on. Its
  child runs on the program's default model unless it names one.

## Host Safety Ceilings

Descendants can narrow inherited host permissions, not widen them:

- A child's `cwd` must stay within the parent's working-directory boundary.
- A relative child path resolves beneath that boundary.
- Sandbox order is `read-only` < `workspace-write` < `danger-full-access`.
- An ancestor deny cannot be replaced by a child allow.
- Parent argument edits are reclassified and checked under child policy.

An escaping working directory, invalid sandbox name, widened sandbox, or
conflicting permission decision fails before the protected operation. The
approval boundary does not intercept arbitrary I/O inside embedded Python.

## Failure Is Not an Empty Result

Depth, concurrency, start-budget, usage, and deadline failures are explicit.
Adapters must honor the usage contract rather than silently accept a limit they
cannot enforce. A parent should report missing evidence or recover within its
remaining budget, never reinterpret an exception as a negative/positive finding.

For waiting, observation, and cancellation behavior, see
[Foreground and Background Runs](subagent-lifecycle.md).
