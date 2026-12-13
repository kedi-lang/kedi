# Configuration and Context

Native history processing can be scoped with
`AgentProfile(history_processing=HistoryProcessingSettings(processor=callback))`,
where both types are imported from `kedi.agent_profile`. An omitted policy inherits;
`HistoryProcessingSettings(processor=None)` explicitly disables it. Pydantic and
LangChain retain their `history_processor=` constructor defaults outside the
override. See [History](../runtime/history.md#user-defined-history-processing).
`HistoryProcessingSettings(condition=predicate, inherit_processor=True)` gates
the inherited processor. Both adapters also accept
`history_processor_condition=predicate` at construction; it requires an active
processor and defaults to unconditional processing. Replacing a scoped processor
without a condition clears the old condition.


## Configure Process Defaults

`kedi.configure(...)` creates a new default configuration in the current
context:

```python
import kedi

kedi.configure(
    adapter="pydantic",
    model="openai/gpt-6-luna",
    system="Prefer precise, source-grounded answers.",
    effort="low",
    settings={"timeout": 120},
    tools=[search_docs],
    env={"audience": "maintainers"},
    approval="deny",
    skills=False,
    artifacts=False,
    parallel=False,
    max_workers=8,
)
```

Calling `configure()` again rebuilds defaults; it does not merge with the
previous `configure()` call. Pass the complete intended default configuration.


## Temporary Context Overrides

`kedi.context(...)` merges onto the currently active configuration and restores
it afterward:

```python
with kedi.context(
    model="openai/gpt-6-luna",
    system="Perform a deeper review.",
    effort="high",
):
    result = review("...")
```

Nested contexts merge in order. Later settings and environment keys override
earlier keys. Tools merge by registered name. MCP server sequences append.
Artifact mappings overlay inherited policy fields. `artifacts=False` disables
an inherited policy. Conversation state changes only when an explicit
`conversation=` is supplied.


## Sync and Async Context Managers

Each entry into a `context()` restores its caller's configuration on exit, also
when the same scope object is nested or entered by concurrent tasks. A
`session()` owns its conversation while active and cannot be entered again
until it exits.

The same object supports both forms:

```python
with kedi.context(model="openai/gpt-6-luna"):
    sync_result = summarize("...")
```

```python
async with kedi.context(model="openai/gpt-6-luna"):
    async_result = await summarize_async("...")
```

Configuration uses `ContextVar`, so an async task inherits the context present
when it is created. A context does not globally reconfigure unrelated task
contexts.


<span id="framework-and-harness-selection"></span>

## Direct Mode and Agent Mode

`adapter=` selects direct mode, the default: each model call is one request on a
framework.

```python
kedi.configure(adapter="pydantic")
kedi.configure(adapter="langchain")
```

`agent=` selects agent mode: each model call runs as an agent, on a framework's
agent loop or on a harness.

```python
kedi.configure(agent="pydantic")
kedi.configure(agent="claude")
kedi.configure(agent="codex")
from kedi.agent_adapter.adapters import ACPAdapter

kedi.configure(agent=ACPAdapter(command=("uv", "run", "my-acp-agent")))
```

A query that uses tools whose results its fields need, subagents, hooks, MCP
servers, skills, CodeMode, artifacts or capabilities needs agent mode. See
[Direct and Agent Mode](../agentic-engineering/backend-selection.md).

Passing both is an error, and so is a harness passed as `adapter=`: a harness
only runs agents. `AdapterLike` instances must expose `kind` and `shortname`
metadata and at least one request method (`invoke_sync`, `produce_sync`,
`invoke` or `produce`; `direct_sync` for `adapter=`), or selection fails. A
JSON-RPC bridge has no name to select it by from Python: `agent="rpc"` and
`adapter="rpc"` are rejected when they are given. Pass a
`JsonRpcAdapter(command)` instance instead, or select it in Kedi source with
`> agent: rpc:` and a `command:`. A program's own `> adapter:` or `> agent:` overrides the configured
mode for its scope.


## Models, Instructions, Effort, and Settings

A scope that does not name a model keeps the model its enclosing scope chose,
also for an adapter instance: `context(system=...)` changes only the
instructions.

These profile fields merge from configuration, context, callable decorator,
and DSL directives:

```python
with kedi.context(
    model="openai/gpt-6-luna",
    system="Answer for an expert reader.",
    effort="high",
    settings={
        "timeout": 120,
        "max_tokens": 2048,
    },
):
    result = explain("promise pipelining")
```

Settings are backend-specific. Unsupported profile overrides fail or produce a
documented capability warning according to the selected adapter; Kedi does not
pretend every backend supports every field.

Extra keyword arguments accepted by `configure()` and `context()` are adapter
construction arguments, not profile `settings`. `query()` and `bind()` expose
only their declared parameters and do not accept arbitrary adapter kwargs.


## Runtime Environment Precedence

The final runtime map is assembled in this order, with later entries winning:

1. configured tools, then query/bind-local tools;
2. bound Python call arguments;
3. auto-injected `@kedi.type` classes;
4. `kedi.configure(env=...)`;
5. active `kedi.context(env=...)` and query/bind-local `env`.

This means local environment values can intentionally replace caller
arguments:

```python
with kedi.context(env={"audience": "security reviewers"}):
    explain(topic="approvals", audience="beginners")
```

Inside Kedi, `audience` is `"security reviewers"`.

Tool names are protected separately: a function parameter that collides with a
registered tool raises `KediExecutionError`.


## `.env` and Environment Selection

`configure()` loads the `.env` found by searching from the working directory
upward before resolving default backend selection. Existing process
environment values are not overwritten.

When no explicit selection is passed:

- `KEDI_AGENT` selects agent mode on a framework or a harness;
- otherwise `KEDI_ADAPTER` selects direct mode on a framework, defaulting to `pydantic`;
- `KEDI_ADAPTER_MODEL` supplies the model.

`KEDI_AGENT` and `KEDI_ADAPTER` are mutually exclusive. `context()` does not
reload `.env`; it starts from active configuration.


## Reset Configuration

Reset the current context to Kedi's built-in defaults:

```python
kedi.reset_config()
```

The default selection metadata is the Pydantic framework with no explicit
model. Registered `@kedi.type` classes remain registered, and in-memory caches
remain intact. Use `kedi.clear_cache()` separately.


## Lifecycle Hooks

See [Lifecycle Hooks](hooks.md).

## Artifacts and Conversation State

```python
import kedi

kedi.configure(
    agent="pydantic",
    artifacts={"enabled": True, "threshold": "100kb", "ttl": "1h"},
)

with kedi.session() as conversation:
    first = create_report()
    second = review_report()
```

In agent mode, artifacts keep large values out of model context and are enabled by default. A
session is opt-in and allows separate calls to share portable history and
artifact ownership. See [Artifacts and Sessions](artifacts-and-sessions.md).


## Invalid Combinations

Configuration fails early for:

- `adapter=` and `agent=` together;
- unknown adapter or harness names;
- a harness passed as `adapter=`;
- an instance with missing `kind`/`shortname`;
- both `KEDI_AGENT` and `KEDI_ADAPTER`;
- invalid approval values;
- invalid backend-specific options when the adapter is built or used.

Prefer explicit selection in production entry points. Environment selection is
useful for deployment overrides but makes the active backend less visible in
code.
