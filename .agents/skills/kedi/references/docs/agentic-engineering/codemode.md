# CodeMode

CodeMode lets a model discover tools and process intermediate results without
putting each intermediate result in its conversation. Instead of sending every application tool schema to the model,
Kedi exposes three stable control tools and keeps selected tool execution inside
a bounded Monty sandbox.

This can reduce context traffic for large catalogs or multi-tool computations.
It is not a universal cost or latency improvement: discovery adds calls, and a
small shell-centric toolset may gain little. Choose it for the dataflow, not
as a promise that every task becomes cheaper.

CodeMode is disabled by default and implemented for Pydantic AI, LangChain,
Claude Agent SDK, and Codex App Server. All four adapters expose the same three
controls and use the same catalog, Monty subset, limits, approval composition,
and artifact boundary.

On a [JSON-RPC bridge](../adapter-development/json-rpc-bridges.md#code-mode)
whose backend has a code mode of its own, such as fast-agent or pi,
`> codemode: enabled` turns the backend's code mode on instead. Every tool call
from its code still goes through Kedi's hooks, approval and budgets. CodeMode
settings do not apply there.

## Enable CodeMode

Enable it in the current lexical scope:

```kedi
> adapter: pydantic
> codemode: enabled
```

The directive is valid at top level, in a profile, and in a procedure. Disable
an inherited or adapter-constructor policy with `> codemode: disabled`.

The expanded form enables CodeMode and configures its limits. `enabled`
defaults to `true` when omitted:

```kedi
> codemode:
    preload_tools:
        lookup_release
        list_versions
    default_search_limit: 10
    max_search_limit: 50
    max_hydrated_tools: 64
    max_nested_calls: 64
    max_concurrent_calls: 8
    max_tool_result_bytes: 256000
    max_total_tool_result_bytes: 1000000
    max_memory_bytes: 268435456
    max_feed_seconds: 60
    request_timeout: 60
```

`> codemode:` is Kedi-owned and is never forwarded as provider model
configuration. `> settings:` does not accept a `codemode` field.

Every sandbox session has a 256 MiB memory ceiling and a 60-second execution
ceiling per cell by default. `max_memory_bytes` and `max_feed_seconds` configure
those limits; `request_timeout` independently bounds the sandbox request.
A cell stopped at either limit returns a script error, and the sandbox restarts
by itself: the error ends with "The sandbox restarted, so the variables of
earlier cells are gone." See
[Lifecycle and Limits](codemode-sandbox.md#lifecycle-and-limits) for how the
result limits relate to the memory ceiling.

A budget, Kedi execution, or result delivery error raised while a cell runs
ends the call, on every adapter. Code in the cell cannot catch it, and the
model is not asked to continue.

The equivalent Python API is available on every supported adapter:

```python
from kedi.agent_adapter import PydanticAdapter

adapter = PydanticAdapter("openai/gpt-6-luna", codemode=True)
```

Use `CodeModeSettings` when Python should preload known tools:

```python
from kedi import CodeModeSettings
from kedi.agent_adapter import PydanticAdapter

adapter = PydanticAdapter(
    "openai/gpt-6-luna",
    codemode=CodeModeSettings(preload_tools=("lookup_release",)),
)
```

## Preload Known Tools

`preload_tools` accepts one exact exposed tool name or an indented list. Kedi
resolves the names and hydrates their schemas before the first model request,
so generated code may call those tools without `search_tools` or
`get_tool_schema`. Their schemas are included in the first CodeMode instruction.
Preloading does not execute a tool or expose a result.

Resolution is atomic and run-local. Unknown or ambiguous names, duplicate
catalog names, and `max_hydrated_tools` overflow fail before model I/O and leave
no partial hydration. Aliased tools must be named by the alias exposed to the
model. Preloaded tools count toward `max_hydrated_tools` and remain hydrated
after `execute_code(restart=True)` resets sandbox variables.

Static lists with more than five unique names produce an LSP warning by
default. VS Code users may change the lint-only
`kedi.codemode.preloadWarningThreshold` setting; it does not change the runtime
hydration limit.

## Model-Facing Tools

The model sees three CodeMode controls instead of the ordinary application tool
schemas.

For a small executable fixture, configure a model through the CLI or embedding
application and expose one read-only tool:

````kedi
```
from kedi import tool

@tool(risk="read_only")
def load_counts() -> list[int]:
    """Return the counts from the local test fixture."""
    return [2, 3, 5]
```

> agent: pydantic
> use: load_counts
> codemode: enabled
[answer] << Sum load_counts through CodeMode. Return only the total.
= <answer>
````

The expected total is `10`. The controls below describe how a model reaches
that result; enabling CodeMode does not itself execute the tool.

### `search_tools`

```text
search_tools(
    *,
    query: str | None = None,
    limit: int | None = None,
    cursor: str | None = None,
)
```

The result contains only `tool_names` and `next_cursor`. Omitting `query`
returns the next deterministic alphabetical page. Supplying a query performs a
bounded name search; it does not return descriptions or schemas. The cursor is
opaque and bound to the current catalog snapshot, query, page size, and offset.
A changed tool catalog makes old cursors stale.

### `get_tool_schema`

```text
get_tool_schema(*, tool_names: list[str])
```

Names must exactly match values returned by `search_tools`. The result includes
the description, input JSON Schema, output schema when available, sequential
constraint, and the callable name used by Monty. Successfully resolved tools
are added to the current run's hydrated allowlist. Unknown, duplicate, or
ambiguous names fail explicitly.

The callable name is the tool name made into a Python identifier: invalid
characters become `_`, a leading digit gets a `_` prefix, and a Python keyword
or builtin name, or `asyncio`, gets a `_` suffix. A tool named `type` is called
as `type_(...)`, and `type(...)` stays Python's builtin. Two tools that resolve
to the same callable name are rejected when the catalog is built.

### `execute_code`

```text
execute_code(*, code: str, restart: bool = False)
```

With [sandbox snapshots](#sandbox-snapshots) it also takes `snapshot_id`.

Only hydrated tools exist in the sandbox. Tool functions are async and accept
keyword arguments. The following snippets illustrate code generated after the
named tools have been registered, discovered, and hydrated; they are not host
Python programs with built-in `list_records` or `list_users` functions:

```python
records = await list_records(project="kedi")
active = [record for record in records if record["active"]]
len(active)
```

Independent calls may run concurrently:

```python
import asyncio

users, projects = await asyncio.gather(
    list_users(team="runtime"),
    list_projects(owner="kedi-lang"),
)
{"users": len(users), "projects": len(projects)}
```

A tool call must be awaited, directly or through `asyncio.gather`. Kedi checks
the snippet before running it: a call whose result is discarded or used without
`await` (a bare statement, subscripted, iterated, tested, formatted, or passed
to a builtin such as `print`) fails before any tool runs, with the corrected
form:

```text
Tool functions are async, and these calls are used without await: list_users on line 1. Write `result = await list_users(...)`, or pass the calls to `asyncio.gather(...)`. Nothing was executed.
```

Assigning a call, `pending = list_users(team="runtime")`, is allowed when the
same cell awaits it later. A coroutine cannot be awaited by a later cell, so a
call assigned only to names the snippet never reads fails the same check. If a
kept coroutine is then used without `await`, the sandbox error adds the same
hint. Monty starts a call when the code makes it: a call the snippet
never awaited that is still running when the snippet ends is cancelled, and
the snippet fails.

A sequential tool runs exclusively relative to the other nested calls in that
snippet. Merely hydrating it does not serialize unrelated independent calls.
`restart=True` resets variables in the current run's sandbox without affecting
another run. Variables and successful tool results persist between
`execute_code` calls in the same run; reuse them instead of repeating completed
host calls.

When Monty code fails, `execute_code` returns the captured standard output and
traceback message separately:

```json
{
  "output": "loaded 3 rows",
  "error": "AttributeError: 'list' object has no attribute 'get'"
}
```

`output` contains only text printed before the failure, while `error` contains
only the sandbox error. For ordinary interpreter errors, variables assigned
before the failure remain available to the next cell, so the model can inspect
the checkpoint and continue without
repeating successful host calls. Application-tool failures, approval denials,
and Kedi execution limits remain failed tool calls rather than successful
sandbox results.

A snippet can fail after some of its tool calls did their work. The error then
names those calls with their arguments, so that the model does not repeat them,
and the calls that were cancelled while they ran:

```text
ValueError: no stock for ord_2. These calls already ran in this execution: charge(order_id='ord_1'); do not repeat them unless that is intended.
```

A worker crash, a watchdog timeout, and a cell stopped at its memory or time
limit are different: that session cannot be used again. Kedi discards it, the
cell's error says that the sandbox restarted, and the next cell starts with
empty variables. Cancellation also discards the interrupted session. No
completed host tool is automatically replayed.

### Sandbox snapshots

By default the sandbox belongs to one run: a later turn of the conversation
starts with an empty one, and the model cannot name a sandbox. `snapshots:
enabled` gives every sandbox an id that lasts:

```kedi
> history: enabled
> codemode:
    snapshots: enabled
```

```text
execute_code(*, code: str, snapshot_id: str | None = None, fork: bool = False, restart: bool = False)
```

```text
turn 1
  execute_code(code="order = await get_order(order_id='ord_8Kq2Zp')\nlen(order['lines'])")
    -> {"result": 200, "snapshot_id": "snap_3f2aQ0vLx1Yd"}
  execute_code(code="total = sum(l['qty'] for l in order['lines'])\ntotal", snapshot_id="snap_3f2aQ0vLx1Yd")
    -> {"result": 4180, "snapshot_id": "snap_3f2aQ0vLx1Yd"}
turn 2
  execute_code(code="total, len(order['lines'])", snapshot_id="snap_3f2aQ0vLx1Yd")
    -> {"result": [4180, 200], "snapshot_id": "snap_3f2aQ0vLx1Yd"}
```

- **Every result names its sandbox** as `snapshot_id`, next to the cell's
  `result`, `output` and `error`. The id is stable: running code in a sandbox
  changes its state, not its id.
- **A call without `snapshot_id` always starts a new, empty sandbox.** Code
  never runs in a sandbox it did not ask for.
- **A call with `snapshot_id` continues that sandbox**, in the same run or a
  later one. `restart=True` empties it and keeps its id.
- **`fork=True` runs the code in a copy** of the sandbox that `snapshot_id`
  names. The copy gets a new id and the original stays as it was, so the model
  can try something it may abandon:

  ```text
  execute_code(code="order['lines'] = order['lines'][:10]\nlen(order['lines'])", snapshot_id="snap_3f2aQ0vLx1Yd", fork=True)
    -> {"result": 10, "snapshot_id": "snap_8Zk1mPq0TtRw"}
  ```

  A copy holds variables only: it does not undo what tools did, and it does
  not take back a submitted output field. `fork` needs `snapshot_id` and cannot
  be combined with `restart`.
- **Lifetime.** With `> history: enabled`, the conversation; otherwise the
  call. A missing-fields correction of
  [`submit_outputs`](#output-fields-from-code) names the id of the last cell.
- **An unknown or expired id** is an error that tells the model to call
  `execute_code` without one.
- **A tool failure inside a cell** is a failed call with no result fields. The
  sandbox is saved all the same, and the failure's text names the
  `snapshot_id` to continue with.

A snapshot holds the sandbox's variables and definitions. The hydrated tools
are the run's, whichever sandbox it continues. See
[Sandbox Snapshots](codemode-sandbox.md#sandbox-snapshots) for storage and
limits. The setting runs on Pydantic AI, LangChain, Claude Agent SDK, and Codex
App Server.

## Supported Sandbox Subset

CodeMode runs restricted Python in Monty, not CPython. See
[Sandbox and Recovery](codemode-sandbox.md#supported-sandbox-subset) for supported
constructs, unavailable host capabilities, and recovery rules.

## Tool Semantics

Nested calls use the adapter's fully assembled application tools through one
Kedi-owned invocation bridge. Kedi therefore retains:

- schema and callable validation;
- `argument_validator` canonicalization;
- static and dynamic risk resolution;
- approval allow, deny, and edit behavior;
- edit revalidation;
- `required_before_output` tracking;
- nested tool telemetry and cancellation;
- sequential constraints and local MCP session ownership.

CodeMode requires Kedi-owned inline approval. A deferred decision cannot safely
suspend and replay half of a snippet. Pydantic therefore rejects
`approval_resolution="external"` while CodeMode is active; other adapters apply
the same inline policy ownership to nested calls.

## MCP Tools

MCP support follows the adapter's interceptable local tool path:

| Adapter | CodeMode MCP behavior |
| --- | --- |
| Pydantic AI | Local `MCPToolset` tools join the catalog; provider-native MCP is rejected. |
| LangChain | `MultiServerMCPClient` tools join the catalog. |
| Claude Agent SDK | Kedi-declared stdio, SSE, and HTTP MCP tools are materialized locally and join the catalog. |
| Codex App Server | Kedi MCP declarations remain unsupported by the adapter. |

Kedi preserves each exact exposed MCP tool name and schema. Duplicate names
from multiple sources are configuration errors. A provider-native path is not
accepted when it would let the model call an application tool outside
`execute_code`.

Claude and Codex keep their harness-native filesystem, search, shell, and other
control-plane tools available. Those controls are not application tools and do
not enter the CodeMode catalog.

## Artifact Boundary

Tool results called inside Monty are not admitted to model history one by one.
They remain bounded, JSON-compatible sandbox values while code filters, joins,
or aggregates them. Only the final `execute_code` result passes through Kedi's
normal artifact policy:

- a compact derived result remains inline;
- a large final result becomes an `ArtifactRef`;
- oversized individual or aggregate nested results fail explicitly;
- artifact-store read helpers are not exposed inside `execute_code`.

Use `run_artifact_code` when the source values are already artifact references.
CodeMode and artifact code have separate responsibilities.

## Output Fields From Code

With `submit_outputs: enabled`, code fills typed captures instead of the model
writing them as a structured answer:

```kedi
> agent: pydantic
> codemode:
    submit_outputs: enabled

>> Find order <order_id>. Summarize it as [summary: str] and give its lines as [lines: list[OrderLine]].
[note] << Write a delivery note for <lines>.
```

Templates with outputs and typed raw invokes (`[x: T] << ...`) in that scope
run as CodeMode text turns without structured output. Their prompt keeps its
text and ends with the fields in Python notation. Code fills each field, then
calls `finalize()`:

```python
order = await get_order(order_id="ord_8Kq2Zp")
await submit_output_field("lines", order["lines"])
await submit_output_field("summary", f"{len(order['lines'])} lines")
await finalize()
```

- **Validated at once.** A submitted value is checked as the model's answer
  for that field would be. A rejected value raises inside the script with the
  reason, the field's type, and which fields are accepted and still missing.
- **Final.** An accepted field stays accepted across `execute_code` calls.
  Resubmitting an equal value changes nothing; a different value raises.
- **Ending the run.** `finalize()` returns `True` when every required field
  is filled, and the run then ends after that cell with no further model
  request. A model that ends its turn without `finalize()` is done too; its
  final message is not the result.
  A turn that ends with required fields missing gets a correction that names
  them, in the same conversation and sandbox, within the output retry limit:
  `retries={"output": n}` on Pydantic AI and `output_retries` on LangChain,
  Claude Agent SDK and Codex App Server, `1` by default. After that the call
  fails with `missing outputs: ...`. An optional field never submitted is
  `None`.
- **Artifacts.** With artifacts enabled, a field can be filled from an
  artifact the run can see, such as one an earlier turn recorded, without
  reading it into the sandbox:

  ```python
  await submit_output_field("rows", artifact="artifact_3")
  ```

  Kedi reads and validates the artifact itself, so the value enters neither
  the sandbox nor the prompt, and the history keeps that reference. A nested
  tool result over the sandbox's [size limits](codemode-sandbox.md#lifecycle-and-limits)
  is a result delivery error rather than a value: code in the cell cannot
  catch it, and its message names the `> codemode:` setting to raise.
- **Early dependents.** With parallel execution, each field resolves when it
  is accepted, so `[note]` above starts as soon as `lines` is submitted. A call
  that fails after a field was accepted is not rerun.
- **History.** With `> history: enabled`, each `execute_code` result lists the
  fields its cell submitted under `submitted`: name, type, size, and the value
  under the [artifact policy](#artifact-boundary). A value under the threshold
  is inline, a larger one is an `ArtifactRef` that later turns read with the
  artifact tools. With artifacts disabled the entry holds a value of up to
  1 KB, and only the type and size of a larger one. Once the code has called a
  [`sensitive`](tools-and-use.md) tool, an entry never shows its value. The
  capture itself always holds the native value.

Plain text calls are unchanged, and a `Stream[...]`, speech or image capture in
such a scope is refused. Both functions count toward `max_nested_calls`;
neither is a catalog tool. `submit_outputs` runs on Pydantic AI, LangChain,
Claude Agent SDK, and Codex App Server (capability `codemode_submit_outputs`,
see the [capability matrix](../reference/capability-matrix.md)).

## Lifecycle and Limits

Catalogs, hydration, and variable state are isolated per run. See
[Lifecycle and Limits](codemode-sandbox.md#lifecycle-and-limits) for defaults,
cleanup, and bounded resource behavior.

## Native Pydantic Capability

Use the public capability directly for a single native Pydantic run:

```python
from kedi.agent_adapter import PydanticAdapter, PydanticCodeModeCapability

adapter = PydanticAdapter("openai/gpt-6-luna")
result = adapter.run_sync(
    "Use CodeMode for this task.",
    capabilities=[PydanticCodeModeCapability()],
)
```

The capability is outermost around the fully assembled Pydantic application
toolset. It is a native Pydantic convenience; LangChain, Claude Agent SDK, and
Codex use adapter projections over the same Kedi CodeMode core.
