# Adapter Development

An agent adapter is the boundary between Kedi's runtime and a model framework
or agent harness. Every `>>` template, `<<` raw invoke, claim, delegation, and
tool call a program makes passes through it. This section is the complete
contract for writing one.

## Kedi Renders, the Adapter Transports

Kedi decides what the model sees and what a result must look like:

- the rendered prompt and the instruction text: profile instructions,
  template rules, claim rules, and capability, skill, and artifact
  instructions;
- the output contract: a field schema for template captures, a Python type for
  claims and typed raw invokes, a wrapped JSON Schema for structured children;
- the tools, already wrapped with approval, required-tool tracking, artifact
  admission, and telemetry;
- validation of every returned value, budgets, limits, history, and
  conversation commits.

The adapter maps that onto its backend and back: messages, tool calls,
structured output, provider state, and usage. It must not write task prompts
of its own. See [Prompts and Instructions](prompt-contract.md).

A backend that is not written in Python connects through a
[JSON-RPC bridge](json-rpc-bridges.md): a process that speaks Kedi's adapter
protocol on its stdio.

## Kinds

| `kind` | Typical backend |
|---|---|
| `"agent-framework"` | a model framework where Kedi supplies the tools and the loop is in-process (Pydantic AI, LangChain) |
| `"agent-harness"` | an agent runtime with its own tools, sandbox, and loop (Codex, Claude Agent SDK, ACP, A2A) |

The kind does not decide the mode. Every adapter runs in agent mode, selected with
`> agent:` or `compile_program(agent=...)`: `invoke` and `produce` run its agent.
Direct mode (`> adapter:` or `compile_program(adapter=...)`, the default) makes each
model call one request; it takes a framework adapter that implements direct
requests, and refuses a harness.

## Direct Requests

A framework adapter makes direct requests by implementing `SupportsDirectRequest`
(`kedi.agent_adapter.direct`):

```python
def direct_sync(
    self,
    *,
    prompt: str,
    output: DirectOutput,
    instructions: str | None = None,
    retries: int = 0,
) -> Any: ...
```

`output.text` asks for text. Otherwise the request asks for `output.json_schema`,
and the adapter reads the answer with `read_answer(output, data, answer=...)`,
which validates it and returns the value and the tool calls it asks for; the
adapter runs those with `run_tool_calls` after validation. A text request of a
`Stream[str]` call publishes its deltas to `output.stream`; a typed request of a
`Stream[Report]` call feeds its output's JSON to the `FieldSink` there
(`begin_output()` for each output, then `feed_output(text)`), on an adapter with
`partial_outputs`. On a failed
validation the adapter sends the error back at most `retries` times, then raises
`DirectRetriesExhausted`. The Pydantic AI and LangChain adapters are the
reference implementations (`adapters/pydantic/direct.py`,
`adapters/langchain/direct.py`).

An adapter may also define `agent_only_features(self) -> list[str]`: what it
was built with that only an agent run uses, such as its own tools. A direct-mode
call then fails before its request (`K-AGENT-ONLY`) instead of dropping them.
`run_tool_calls` takes every call through its approvals before it runs any.

## The Surface

Only the first row is required, and an adapter instance needs at least one of
its request methods (raw text uses `invoke_sync`/`invoke`, templates and typed
output `produce_sync`/`produce`; direct mode can use `direct_sync`). The other
protocols are optional. Capability flags declare what an adapter supports, and
the LSP uses them for diagnostics. An explicit requirement for profile
overrides, tool registration, stateful history or subagents also needs the
protocol's methods on the adapter that serves the request; a method inherited
from Kedi's protocol stub does not count. Some optional methods are used
without a flag: an empty `tool_scope` isolates a call from its parent's tools.
A `LazyAdapter` forwards every protocol, so check capabilities on the object its
`resolve()` returns; Kedi resolves nested lazy wrappers before a request.

| Protocol | Methods | Capability | Page |
|---|---|---|---|
| `AgentAdapter` | `kind`, `shortname`, `capabilities`, `invoke`, `invoke_sync`, `produce`, `produce_sync` | `supports_structured_output` | [Call Lifecycle](call-lifecycle.md), [Structured Output](structured-output.md) |
| `SupportsProfileOverride` | `default_model`, `profile_override` | `supports_profile_override`, `supports_model_override`, `supports_effort`, `supports_settings`, `settings` | [Profiles, Models, and Settings](profiles.md) |
| `SupportsTemplatePromptMode` | `template_prompt_mode` | — | [Prompts and Instructions](prompt-contract.md) |
| `SupportsToolRegistration` | `tool_scope`, `register_tool` | `supports_tool_registration`, `supports_deferred_tools`, `supports_capabilities` | [Tools](tools.md) |
| native approvals | `approval_ceiling` and the adapter's approval hook | `supports_native_approvals`, `supports_native_approval_handler` | [Approvals](approvals.md) |
| hooks | `HookRegistrationMixin`, `hooked_agent_run`, tool hook dispatch | `hooks` | [Hooks](hooks.md) |
| MCP | profile `mcp_servers` | `supports_mcp` | [MCP, Skills, and Capability Tools](mcp-and-skills.md) |
| CodeMode | `execute_code` controls | `supports_codemode` | [CodeMode](codemode.md) |
| artifacts | registered artifact tools, native admission | `supports_artifacts`, `supports_native_artifacts` | [Artifacts](artifacts.md) |
| `SupportsSubagentExecution` | `shortname`, `invoke`, `subagent_scope`, `subagent_run_kwargs(limits)`, `produce_subagent`, `telemetry_model_name` | `supports_subagents`, `supports_background_subagents`, `supports_live_subagent_input`, `supports_subagent_interrupt` | [Subagents](subagents.md) |
| `SupportsHistoryTokenEstimate` | `estimate_history_tokens` | — | [Budgets and Usage](budgets.md) |
| `SupportsConversationState` | `conversation_scope` | `supports_stateful_history`, `supports_history_replay`, `supports_history_processing` | [Conversations and History](conversations.md) |
| compaction and caching | history codecs, compaction backends | `supports_native_compaction` | [Compaction and Prompt Caching](compaction.md) |
| multimodal input | `PromptDraft.media` | `supports_media_input` | [Multimodal Input](multimodal-input.md) |
| budgets | usage reporting, run-budget admission | `supports_request_budget`, `supports_tool_attempt_budget` | [Budgets and Usage](budgets.md) |
| events | `AgentEventSink`, stream events | `supports_stream_events` | [Events, Streaming, and Telemetry](events.md) |

Every capability is `None` (unknown), `True`, or `False`. Kedi treats only
`True` as support. The [Capability Reference](capabilities.md) lists every
field, what Kedi does differently because of it, and the error it raises when
a program needs a capability the adapter lacks.

## Reading Order

1. [Reference Adapter](reference-adapter.md): a complete, tested adapter that
   every later page extends.
2. [Call Lifecycle](call-lifecycle.md), [Prompts and Instructions](prompt-contract.md),
   [Rendered Request](rendered-request.md) and [Structured Output](structured-output.md):
   what each call receives and must return.
3. The pages for the protocols your backend can support.
4. [Concurrency and Event Loops](concurrency.md) and [Testing an
   Adapter](testing.md) before you ship.

The Python on these pages runs in the documentation test suite. A
`python title="name.py"` block is part of the module it names.
