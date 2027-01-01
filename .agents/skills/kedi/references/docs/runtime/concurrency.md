# Concurrency

Kedi runs independent model templates concurrently by default on a bounded,
shared pool of eight workers. Dependent calls wait for the values they need.
No environment variable or special syntax is required.

## Concurrent Default

Independent `>>` or `<<` calls can overlap:

```kedi
>> The first independent result is [first: str].
>> The second independent result is [second: str].
```

Select sequential execution for an adapter that is not thread-safe or when
independent calls have external effects that must occur in source order.

## Configure Execution

Environment:

```console
$ KEDI_PARALLEL=4 kedi program.kedi
```

Unset or empty keeps concurrency enabled. Accepted truthy values are `1`,
`true`, `yes`, and `on`; `0`, `false`, `no`, or `off` selects sequential execution.
A positive integer other than `1` sets the worker count; `1` selects the normal
parallel default. A negative integer selects sequential execution.
Invalid values are rejected rather than guessed.

Python:

```python
import kedi

kedi.configure(max_workers=4)

with kedi.parallel(max_workers=4):
    run_workflow()
```

Use `kedi.configure(parallel=False)` or `kedi.context(parallel=False)` for
sequential execution. An explicit Python mode takes precedence over the
environment. `max_workers` must be a positive bound.

## Automatic Dependencies

There is no parallel operator. The runtime follows value dependencies:

```kedi
>> Incident <incident> affects [service: str].
>> The owner of <service> is [owner: str].

>> Incident <incident> occurred in [region: str].
>> The runbook for <region> is [runbook: str].
```

The service and region calls can start together. Each downstream call begins as
soon as its own input resolves, so the two chains pipeline independently.

Calls sharing a conversation scope, including an interactive session, retain
their ordered turns. Concurrency does not bypass conversation ordering.

## Promises and Forcing

Template outputs are represented internally as opaque promises until a value is
needed. Normal Kedi code does not observe them. A bare Python read or
`globals()["name"]` forces the value.

Advanced non-forcing operations such as `globals().get("name")`,
`globals().items()`, `globals().values()`, and `dict(globals())` can expose the
raw promise for forwarding. Resolve it with `kedi.force(value)`.

Using an unresolved promise as an ordinary value raises `KediPromiseLeak`
instead of silently stringifying, indexing, comparing, or serializing the wrong
object. Application logic should not catch and normalize this exception; it
indicates an interpreter/advanced-integration error.

## Snapshot Semantics

When a template is scheduled, Kedi snapshots its value environment by value. A
later assignment on the main thread cannot alter that call's inputs.

Dependencies and input snapshots are preserved in either mode. Stochastic
model outputs can differ between runs, and independent calls or map side
effects can finish out of order. Protect shared mutable state and select
sequential execution when external effects require source ordering.

## Failure Draining

When nothing fails, every scheduled template runs, including one whose output
is never consumed. Before a scope returns or propagates a failure, Kedi drains
its work. Once a failure is seen, the scope's jobs that have not started are
cancelled and new ones do not start; running jobs finish. The first model
failure is raised; additional concurrent failures are logged.

This prevents silent background exceptions and resource leaks. It also means a
fire-and-forget `>>` still has cost and can fail.

A failed request raises where the program's Python reads its answer. Code that
catches the error there has dealt with it, and the run goes on:

````kedi
[weather] << What is the weather in Oslo?
[told: str] = ```
try:
    return weather
except Exception:
    return "no answer"
```
= <told>
````

The same holds for a `try` around a call of a Kedi procedure whose request
fails. An error that nothing catches still ends the run. With sequential
execution a request raises at its own line, before later Python runs, so only
the caller of a procedure can catch its error.

## Adapter Thread Safety

Parallel execution may call an adapter's synchronous production path from
several worker threads. Built-in adapters are designed for this contract. A
custom adapter must be thread-safe or serialize its own critical section.

Agent/tool calls must also keep invocation scopes isolated. Do not store
request-specific mutable state on a shared adapter without synchronization.

## Event Loops

Async queries and bindings keep the host loop. Kedi runs their synchronous
bodies in its own worker pool, so the host's default executor stays free for
providers that offload synchronous calls to it. Each host loop gets its own
pool. In a forked child Kedi's pools start empty, but a program compiled before
the fork keeps its parent's engine: compile it again in the child.

Synchronous Kedi work in a process shares one event loop while it overlaps in
time: operations (`run_main`, a procedure called from Python, a test or eval
run, an interactive fragment) started from any thread, direct adapter calls
such as `adapter.invoke_sync()`, and tools run by the Codex App Server. Kedi
starts the loop when work first needs it and, like `asyncio.run`, closes it once
no work holds it. An operation holds it from its first model request to its
end; nested calls, including procedures imported from other modules and native
subagents, reuse it. Deterministic programs start no loop.

Provider clients such as Pydantic AI's HTTP connection pool support one running
loop at a time. One shared loop lets concurrent calls, provider retries, tool
loops and delegations share a client safely, within a run and across runs.
Decision-model clients shared on a loop are closed once, when Kedi stops using
that loop. A LangChain chat model keeps its HTTP connections across runs, while
each run's loop closes at its end; Kedi closes the idle connections a call opened
when it stops using that call's loop, so the next run opens fresh ones instead
of failing with "Event loop is closed". A Codex App Server client holds the loop from its first tool call
until it is closed, so a background delegation outlives the tool that started
it.

Because the loop is shared, a coroutine that blocks it stalls all concurrent
Kedi work in the process: offload blocking work from coroutines, for example
with `asyncio.to_thread`. Synchronous Kedi code called directly from a
coroutine, such as an async tool, blocks the loop that coroutine runs on, so
Kedi runs that code's work on a separate loop instead of deadlocking.

An async host that enters `use_async_owner_loop()` keeps its own loop instead
(see [Embedding](../python-api/embedding.md)); decision-model clients shared on
it are closed once no Kedi operation or call uses it.

Not covered — these run on a loop of their own, so do not share one provider
client between them and other work concurrently:

- Synchronous Kedi code called directly from a coroutine running on a loop Kedi
  uses (see above). A synchronous Codex App Server turn started from a coroutine
  runs its tools on a loop of its own for the same reason.
- Kedi work outside an async host's `use_async_owner_loop()` scope while the
  host's loop runs Kedi work: the host's loop and Kedi's shared loop are
  separate.

## Shared Pools

Thread pools are process-global and cached by worker count. The first request
for one size creates that pool; later runs using the same size reuse it. Select
a small bound based on provider rate limits and workload, not CPU count alone.

## Adaptive Job Manager

`JobManagerEngine` is an advanced opt-in engine that adds AIMD concurrency,
transient-error retries with exponential backoff and jitter, and a circuit
breaker. It is not selected by the public `parallel()` helper.

The circuit breaker counts every failed retryable attempt and opens after
`breaker_threshold` consecutive ones. It is checked when a job is admitted: an
open breaker refuses new jobs with `CircuitOpenError`, while jobs already
running keep their own retries (up to `max_attempts`). Any success closes it
again; there is no time-based reset, so a breaker that opens when no job
succeeds stays open for that engine.

Construct it explicitly through `compile_program(engine=...)` when operating a
rate-limited backend and when retry semantics are acceptable. Do not enable
automatic retries for non-idempotent external effects without a deduplication
strategy.
