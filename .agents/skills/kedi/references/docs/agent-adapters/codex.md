# Codex

## Codex App Server

The Codex adapter starts:

```text
codex app-server --stdio
```

It communicates directly over App Server JSON-RPC. The default thread is
ephemeral, so ordinary Kedi calls do not become persistent Codex threads.

## Authentication

Install the Codex CLI, ensure `codex` is on `PATH`, and authenticate it before
running Kedi. The App Server uses the CLI's existing authentication and
configuration; Kedi does not accept or persist Codex credentials.

## Model and Reasoning Settings

```kedi
> agent: codex
> model: gpt-6.1-sol
> effort: high
```

Supported settings are `approval_policy`, `config`, `cwd`, `model_provider`,
`personality`, `sandbox`, `service_tier`, `summary`, and `timeout`.

## Working Directory

`cwd` defaults to the Kedi process working directory:

```kedi
> settings:
    cwd: /workspace/project
```

The directory governs Codex built-in filesystem and shell behavior.

## Sandbox Policy

Kedi defaults Codex to `workspace-write`. Accepted aliases normalize to Codex
App Server sandbox values. Use `read-only` for analysis-only tasks or a broader
mode only when the environment and approval policy justify it.

## Approval Policy

Kedi leaves the App Server in approval-requesting mode by default and resolves
native shell/file approval methods through Kedi policy. A static/dynamic Kedi
policy also guards projected dynamic tools.

App Server native approvals cannot apply Kedi's edited arguments. An `edit`
decision for such a native request is declined rather than silently treated as
allow.

## Built-In Tools

Codex retains its harness-native shell and filesystem tools. Kedi procedures
and Python tools become App Server dynamic tools for the active run.

Kedi MCP declarations are currently unsupported by `CodexAdapter` and raise;
this does not mean the Codex installation itself has no MCP configuration.

## CodeMode

`> codemode: enabled` publishes only `search_tools`, `get_tool_schema`, and
`execute_code` as App Server dynamic tools. Kedi procedures and Python tools
move behind the run-scoped catalog, while Codex's native filesystem, shell, and
search tools remain available as harness controls. A thread keeps the tools it
started with. In CodeMode these are the three above, so a conversation
(`> history: enabled`) goes on when the program's own tools change; outside it,
changed tools start the conversation over, with a warning.

Nested calls use Kedi inline approval exactly once. CodeMode does not add MCP
support to this adapter; Kedi MCP declarations still fail explicitly.

With `submit_outputs: enabled`, code fills typed captures; see
[Output Fields From Code](../agentic-engineering/codemode.md#output-fields-from-code).
After the cell in which `finalize()` returns `True`, Kedi sends the cell's
result and then ends the turn, so the server's next model request is cut off
rather than completed. When a turn ends with required fields still missing,
Kedi starts a follow-up turn on the same thread that names them, at most
`output_retries` times per call (`CodexAdapter(output_retries=1)` is the
default). The sandbox and its variables carry over to that turn, and its usage
counts toward the same call.

A budget, Kedi execution, or result delivery error raised while a cell runs
ends the call. Kedi answers the failed tool call, ends the turn, and raises the
error, as for any failed turn. Other tool errors still go back to the model.

## Structured Output

Kedi passes JSON Schema through `turn/start.outputSchema`, parses the returned
JSON, and validates Pydantic models. Object schemas are closed with
`additionalProperties: false`.

Supported string formats are `date`, `date-time`, `duration`, `email`, and
`time`. Other JSON Schema string formats fail before the turn; use a plain or
`Annotated` string when semantic guidance is sufficient.

An answer that does not validate, such as "3 November 2026" for a `date`, goes
back with what is wrong with it, in another turn of the same thread. This happens
at most `output_retries` times per call (one by default), counted together with
the follow-up turns for missing fields. After that the call fails with the
validation error. A child's answer is checked against its JSON Schema and its
Python type in the same way.

## Subagent Lifecycle

Codex supports foreground/background children. Dynamic tools, sandbox, cwd,
model, instructions, and approval ceilings are rebuilt per child scope.

Each native turn owns its active Kedi tools and approval callbacks. Turn timeout
or cancellation stops async callbacks and waits for their cleanup before the
call returns. Repeated cancellation does not interrupt that cleanup a second
time, and sibling turns retain their own bindings. Closing an event consumer
alone does not cancel the underlying run.

Cancellation does not undo committed effects or forcibly stop arbitrary
synchronous Python code. Cleanup that cannot finish within its bounded deadline
raises an error instead of claiming the work stopped. An interrupted native
turn may end without a final token-usage notification; missing usage is not
evidence that no inference occurred.

## Capability Limits

- Kedi MCP server declarations are unsupported.
- Native approval handlers support allow/deny, not argument editing.
- The `codex` executable and compatible App Server are required.
