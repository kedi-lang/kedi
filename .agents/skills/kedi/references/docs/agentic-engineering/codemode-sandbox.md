# CodeMode Sandbox and Recovery

CodeMode is bounded execution over hydrated tools, not general host Python.
The model must discover a tool and request its schema before using it unless
the application explicitly lists that exact exposed name in `preload_tools`.
See [Discovery and Execution](codemode.md#model-facing-tools) for that protocol.

## Supported Sandbox Subset

The shared CodeMode instruction teaches the verified Monty subset:

- scalar, list, tuple, dictionary, and string literals;
- indexing and read-only slicing;
- arithmetic, comparisons, boolean expressions, and f-strings;
- `if`/`elif`/`else`, `for`, `while`, `break`, and `continue`;
- `range`, `enumerate`, `zip`, comprehensions, sorting, filtering, grouping,
  joining, and aggregation;
- small helper functions;
- `asyncio.gather` for independent hydrated tool calls.

The pinned Monty 1.2 runtime supports both `mapping[key]` and mapping methods
such as `mapping.get(...)`.

CodeMode does not provide host filesystem, environment, process, unrestricted
network, or third-party package access. Monty's `eval` and `exec` remain inside
the same sandbox; they do not grant host access. Prefer direct expressions.
Generators are not supported. This is not general CPython execution.

## Lifecycle and Limits

Every agent run receives an isolated catalog, hydration set, Monty process
checkout, and variable state. Kedi closes the session and cancels active host
callbacks on normal completion, errors, cancellation, and early close.
After a worker crash, a watchdog timeout, or a cell stopped at its memory or
time limit, the session is discarded and replaced by itself. The cell's error
ends with "The sandbox restarted, so the variables of earlier cells are gone",
and a subsequent cell starts with empty variables. Monty stops a script at a
limit mid-operation and does not vouch for its memory afterwards, which is why
the sandbox is not reused. Cancellation also discards the interrupted
session; it must not reuse partially executed state or automatically replay tools.
Preloaded schemas count toward the same hydration set. Restarting Monty clears
variables but preserves that run's hydrated allowlist; it never carries the
allowlist into another run.
Concurrent cells execute in order of lock acquisition. A cell with `restart=True`
waits for the active cell to finish before discarding its sandbox variables.

The runtime bounds search pages, discovery payload bytes, hydrated tools, code
characters, nested call count, nested concurrency, individual result bytes,
aggregate result bytes, captured output, and execution time. Invalid cursors,
unhydrated calls, non-JSON nested values, denials, and budget failures are
model-correctable errors rather than silent fallbacks.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `default_search_limit` | `10` | Tool names returned when `search_tools` omits `limit`. |
| `max_search_limit` | `50` | Maximum accepted search page size. |
| `max_hydrated_tools` | `64` | Exact schemas that may be hydrated in one run. |
| `max_discovery_result_bytes` | `256000` | Serialized bound for search and schema results. |
| `max_code_chars` | `20000` | Maximum source length for one snippet. |
| `max_nested_calls` | `64` | Host tool calls allowed in one execution. |
| `max_concurrent_calls` | `8` | Concurrent host tool calls allowed in one execution. |
| `max_tool_result_bytes` | `256000` | Serialized bound for one nested result. |
| `max_total_tool_result_bytes` | `1000000` | Aggregate nested-result bound per execution. |
| `max_print_bytes` | `256000` | Captured standard-output bound. |
| `max_memory_bytes` | `268435456` | Sandbox memory ceiling (256 MiB). A cell that reaches it fails and the sandbox restarts. |
| `max_feed_seconds` | `60` | Execution time of one cell, not counting time spent waiting for tools. A cell that reaches it fails and the sandbox restarts. |
| `request_timeout` | `60` | Worker-response watchdog in seconds; expiry discards the session. Host tool execution has separate application/run limits. |

### Result limits and memory

`max_tool_result_bytes` and `max_total_tool_result_bytes` stand in for the
memory ceiling: a nested result enters the sandbox as Python values, which take
several times its JSON size, and the host holds it too. A result over either
limit is a result delivery error that ends the call, and its message names the
setting to raise. Measured at the 256 MiB default with pydantic-monty 1.4:

| What | Fits | Does not fit |
| --- | --- | --- |
| One result of rows (a list of small objects) | 8.5 MB of JSON | 10.7 MB: the worker is ended |
| One result of text (a single string) | 64 MB | |
| Rows kept in variables across cells | about 20 MB | the next delivery ends the worker |

- The defaults, 256 KB per result and 1 MB per execution, leave a wide margin:
  about 1/35 and 1/9 of what one structured result can take.
- Raising them to a few megabytes is safe at the default memory ceiling. Past
  that, raise `max_memory_bytes` with them.
- The host pays as well: its peak memory was about 190 MB at 4 MB of rows and
  550 MB at 17 MB.
- A delivered value that pushes the worker over its memory ceiling ends the
  worker. The cell fails with a `MemoryError` and the sandbox restarts.

CodeMode telemetry records payload-free `search tools`, `get tool schema`, and
`execute code` spans. It records counts, byte totals, restart state, duration,
and outcome without recording query text, code, arguments, or tool results.

## Sandbox Snapshots

With `snapshots: enabled` (see
[Sandbox snapshots](codemode.md#sandbox-snapshots)), a sandbox outlasts the run
that made it.

- **Held on the host.** After each cell Kedi saves the sandbox as Monty's dump
  of it, replacing the snapshot's previous state. The model sees only the id.
  Ids are unguessable, and an id belongs to the conversation, or the call, that
  made it.
- **Lifetime.** The conversation with `> history: enabled`, the call otherwise.
- **Fixed limits.** A conversation keeps its 8 most recently used snapshots; an
  older one expires. A snapshot holds up to 16 MiB of dumped state, about
  4.7 MB of rows. A sandbox that grows past that is not saved: it stays the
  run's sandbox, as without snapshots, and its result carries a `snapshot_note`
  next to its `snapshot_id`. That id continues it in the same run only: a later
  run cannot, it cannot be forked, and starting or continuing another sandbox
  ends it. Keep large data out of variables you do not need across runs.
- **After the sandbox restarts** (a limit, a crash), the cell is not saved. The
  snapshot is back at the state its last cell left, the error says so, and the
  result still carries the id. A sandbox that ends in its first cell has no id.
- **Bound to its limits.** A restored sandbox keeps the memory and time limits
  it was saved under, so a snapshot saved under other `max_memory_bytes` or
  `max_feed_seconds` expires.
- **Forks.** `fork=True` copies a snapshot under a new id, from its saved
  state. Each copy is a snapshot of its own and counts toward the 8.
- **In checkpoints.** A conversation checkpoint holds the most recently used
  snapshots whose states fit 8 MiB together; a restored conversation continues
  those, and the others expire. At that budget a checkpoint grows by about
  11 MB and takes about 50 ms more to write; a typical sandbox of a few
  kilobytes costs nothing measurable. This covers the A2A session store, which
  writes a checkpoint per task, and interactive session snapshots. A checkpoint
  with no room left for the sandboxes leaves them out rather than fail.
- **Trust.** Monty does not authenticate a dump, so a state is restored only
  from storage the application owns or from a file the caller trusts. A Python
  session snapshot already loads only as trusted. A portable session snapshot
  restores its sandboxes only when loaded with `trusted=True`
  (`--trust-snapshot`); otherwise their ids are expired and everything else is
  restored.
- **Which format.** A portable session snapshot exists only for a conversation
  without artifact history, and a cell of a program with application tools
  leaves it. Dump such a session in the Python format; a CodeMode session with
  no application tools can use either.
- **Disabled by default.** Without the setting, `execute_code` keeps its
  schema, its results and the run's one implicit sandbox.

## Recover Without Repeating Effects

A Monty-language error returns captured `output` and an `error` separately.
Variables assigned before the failure remain available for the next
`execute_code` call. Inspect that checkpoint before repeating host calls;
a write that completed before a later expression failed is still a real write.

`restart=True` resets sandbox variables, not external effects. Application-tool
failures, policy denials, and execution-limit errors remain failed tool calls.
Do not treat an empty printed output as evidence that nothing ran.

Three errors end the call instead of going back to the model, whatever the
cell does with them: a run budget that is used up, a Kedi execution error, and
a result that could not be delivered to the sandbox (for example one over a
result limit). The tool body already ran in the last case, so the model must
not be asked to repeat it. This holds on Pydantic AI, LangChain, Claude Agent
SDK and Codex App Server.

## Different From an Artifact Query

`execute_code` consumes hydrated tools. `run_artifact_code` consumes values
already stored as artifacts. Dynamic workflows consume child-agent functions.
These contracts share a sandbox implementation but not the same capabilities.
