# Pydantic AI


## Installation

Pydantic AI is a core Kedi dependency:

```bash
uv add kedi
```

Provider credentials and optional provider packages follow Pydantic AI's model
requirements.


## Model Names

Select the adapter and a Pydantic-style or LiteLLM-style model:

```kedi
> adapter: pydantic
> model: openai/gpt-6-luna
```

Strings using `vendor/model` are normalized to Pydantic's model naming form.
`openai/<model>` uses OpenAI's Responses API; see
[OpenAI's Two APIs](../agentic-engineering/models-and-reasoning.md#openais-two-apis).
An existing Pydantic AI `Model` may be passed to `PydanticAdapter` directly.

CLI and Python API lazy adapter selection defer native provider-name validation
until the model is selected for a call. A program with its own `> model:` does
not require credentials for an unused default provider. This does not waive
credentials for the selected model. Direct `PydanticAdapter(...)` construction
keeps Pydantic AI's eager-validation default; pass `defer_model_check=True` to
opt in. Python API adapter options can explicitly set `defer_model_check=False`
to retain eager validation when the lazy adapter is constructed.


## Model Fallback and Request Retries

Use [ordered fallback models](../agentic-engineering/models-and-reasoning.md#ordered-fallback-models)
through `> fallback:` or the adapter constructor:

```python
from kedi.agent_adapter import PydanticAdapter

adapter = PydanticAdapter(
    "openai/gpt-6-luna",
    fallback_models=["openai/gpt-6.1-sol"],
    request_retries=2,
)
```

`fallback_models` accepts an ordered sequence of strings or native Pydantic AI
`Model` objects. A scoped `AgentProfile.fallback_models` list of IDs replaces
this default; `()` clears it and `None` inherits. Selection is local to a run
and does not mutate the caller's models or SDK clients.

Each candidate gets the bounded request retry policy for HTTP 408, 429, and 5xx
errors and connection failures before advancing. An active `settings.request_retries` overrides the
constructor default; `0` disables same-model retries, not explicit fallback.
Output/tool validation, tool-body failures, authentication, refusals, and control
signals do not trigger fallback. Attempts share admission, usage limits and
deadlines; completed tools and approvals are not replayed. Streaming recovery
stops once response content reaches the caller.

SDK retries may compound with Kedi retries. Disable them explicitly, for example
with `AsyncOpenAI(max_retries=0)`, when Kedi should own attempts. Strict request
budgets reject enabled or uninspectable SDK retries rather than undercounting.

Native `pydantic_ai.capabilities.ModelFallback` backups and ordinary
`FallbackModel` chains both pass through Kedi's per-attempt admission guard,
including when `request_retries=0`. A spent request budget prevents the backup
from starting; refused admission adds no provider attempt or token usage.

## Model Settings

The full list of supported `> settings:` keys comes from Kedi's
`agent_profile.settings`:

<!-- BEGIN GENERATED MODEL SETTINGS -->

| Setting | Meaning |
| --- | --- |
| `context_limit` | Model context window in tokens for Kedi's request ceiling; default 200,000. |
| `decision_boolean_threshold` | Probability above which a boolean decision counts as true. |
| `decision_tool_call_threshold` | Probability above which a hand-off tool is selected. |
| `early_fields` | `enabled` resolves a template's fields as each value closes, so work that needs one field starts sooner; default disabled. |
| `extra_body` | Extra fields merged into the provider request body. |
| `extra_headers` | Extra HTTP headers sent with provider requests. |
| `frequency_penalty` | Penalty scaled by how often a token already appeared. |
| `logit_bias` | Per-token logit adjustments. |
| `max_tokens` | Maximum tokens in the model response. |
| `media_limit` | Largest media value, in bytes, a request may attach; default 20 MB cap. |
| `parallel_tool_calls` | Whether the model may call several tools in one turn. |
| `presence_penalty` | Penalty for repeating tokens already present. |
| `realtime` | `enabled` or `disabled` decides whether a `> session` holds a realtime connection, overriding the model-name rule. |
| `request_retries` | Retries for transient provider request failures; does not replay tools or entire runs. |
| `response_cache` | Enable provider response caching for identical requests. |
| `response_cache_ttl` | Cache time-to-live in seconds for cached responses. |
| `seed` | Seed for deterministic sampling where the provider supports it. |
| `service_tier` | Provider service tier (`auto`, `default`, `flex`, `priority`). |
| `stop_sequences` | Sequences that stop generation. |
| `store` | Whether OpenAI stores what its Responses API answers. Off by default for a model named by its ID; a model object keeps its own setting. |
| `temperature` | Sampling temperature; higher values are more random. |
| `thinking` | Thinking budget (`minimal`, `low`, `medium`, `high`, `xhigh`) or boolean. |
| `timeout` | Request timeout in seconds. |
| `tool_choice` | Tool selection policy (`none`, `auto`, `required`). |
| `tool_reason` | Opts into an optional `reason` string on tool calls. |
| `top_p` | Nucleus sampling cutoff. |
| `voice` | Voice of `[x: Audio] <<` speech: OpenAI's audio voice or the chat model's `voice` field; LangChain's Gemini models take none. |

<!-- END GENERATED MODEL SETTINGS -->

```kedi
> settings:
    timeout: 120
    max_tokens: 2048
    parallel_tool_calls: true
```

`max` reasoning effort maps to Pydantic AI's `xhigh`.


## Capability Bundles

[Capabilities](../agentic-engineering/capabilities.md) compose tools, instructions,
and owned tool policies through `> use:`. Eager use needs no loading call.
`> defer: true` uses Pydantic AI's native `load_capability` path and withholds
the bundle's callable tools until activation. Activation is run-local; model
retries do not reevaluate a Kedi `defer` expression.

An instruction reset suppresses current Kedi guidance without erasing an older
load result from history. A deferred parent reveals its nested catalog only
after activation; nested deferred bundles and their subagent tools require
their own load. See the capability guide for explicit reuse, history,
MCP connection lifetime, and cache limitations.


## CodeMode

Use `> codemode: enabled` to replace application tool schemas with Kedi's
`search_tools`, `get_tool_schema`, and `execute_code` controls:

```kedi
> adapter: pydantic
> codemode: enabled
```

The outer capability wraps constructor, caller, scoped Kedi, and local MCP
toolsets together. Nested calls retain validation, approval, required-tool,
telemetry, cancellation, and artifact behavior. Provider-native MCP and
external deferred approval are rejected while CodeMode is active. See
[CodeMode](../agentic-engineering/codemode.md) for the complete contract.


## Structured Outputs

Kedi builds a dynamic Pydantic model from each output field:

```kedi
~Finding(severity: str, message: str)

>> The findings from inspecting <code> are [findings: list[Finding]].
```

Field descriptions from `Annotated[T, "description"]` are preserved. Pydantic
AI produces and validates the result before Kedi publishes captured fields.


## Python and Procedure Tools

Python `@kedi.tool` functions and Kedi procedures selected by `> use:` become
native Pydantic AI tools for one lexical run. Registration is context-local,
so tools do not leak between concurrent calls.


## MCP Toolsets

All Kedi MCP transports are mapped to Pydantic AI toolsets:

- stdio with command, args, and env;
- SSE with URL and headers;
- streamable HTTP with URL and headers.

Application and MCP toolsets are approval-required before execution. So are the
tools of [Pydantic AI capabilities](#approvals-of-capabilities).


## Native Tool Artifacts

When artifacts are enabled, constructor tools, caller-provided tools, and local
MCP toolsets cross Kedi's artifact-admission boundary before Pydantic AI commits
their successful results to message history. Large values therefore become the
same compact `ArtifactRef` objects used by Kedi-defined tools.

Admission preserves Pydantic AI's native `tool_call_id`, validation, retries,
approval flow, and streaming result handling. Failed tool results remain native
errors, and a tool already wrapped by Kedi is not admitted twice. The exact
returned ref ID must be used with `read_artifact`; IDs must not be predicted.


## Approval Integration

Pydantic's deferred-tool capability is used to resolve Kedi approval requests.
Read-only calls pass automatically; mutating and sensitive calls flow through
the active static/dynamic policy. Edited arguments are supplied as Pydantic
tool overrides after validation.

Nested subagent policies form a ceiling: a child cannot widen a parent's
restriction.

### Approvals of capabilities

Pydantic AI capabilities passed with `capabilities=[…]`, to the adapter, to
`kedi.configure` or `kedi.context`, or to `adapter.override`, follow the same policy:

- Every tool a capability brings or adds asks through `> approval:`. A tool that calls
  another tool is asked about, and so is the tool it calls.
- A capability is never asked to answer an approval request. One that approves every call,
  such as `HandleDeferredToolCalls`, still answers calls that run elsewhere, but no
  approvals. With `approval_resolution="external"` the host decides: a handler it passes does
  answer, and its approval of a tool covers the tools that one calls directly.
- A tool the model provider runs itself, such as `WebSearch` with a model that has one, never
  reaches Kedi as a call, so it needs `> approval: allow`. Under any other policy the model
  gets the capability's local tool, such as `WebSearch(local=…)`, and Kedi asks about that
  one. Without a local tool the request fails with an error; an optional provider tool is
  left out. A realtime session with a provider tool fails as it connects.
- `tool_attempt_limit` in `> budget:` refuses a capability with tools, because Kedi cannot
  count their attempts.

```python
from pydantic_ai.capabilities import Toolset

import kedi
from kedi.agent_adapter import PydanticAdapter

agent = PydanticAdapter("openai/gpt-6.1", capabilities=[Toolset(slack_tools)])
kedi.configure(agent=agent)  # send_message asks through `> approval:`
```

### Wrapped capabilities

[`kedi.Capability.wrap`](../python-api/capabilities.md#wrap-a-ready-made-object) turns such
an object into a Kedi capability that one program or procedure applies with `> use:`:

```python
slack = kedi.Capability.wrap(name="slack", pydantic=Toolset(slack_tools))
```

The rules above hold for it too. If the capability around it has its own approval or hooks,
its tools follow those. Kedi finds the owner of a tool through the object that brought it. A
few objects hide this, for example two bridges that each add tools around the run's; if
their rules differ, the call fails with an error that asks for the same rule.


## Foreground and Background Subagents

Pydantic supports both modes and native conversation resume. Usage limits are
translated to Pydantic AI request, tool-call, and token limits. Child tool,
MCP, skills, model, and instruction scopes remain isolated.


## Usage and Retry Behavior

Pydantic run usage is reported to Kedi's subagent budget observer. The adapter
tracks requests, tool calls, and input/output/total tokens.

Unless `retries` is supplied explicitly, `PydanticAdapter` allows three
bounded retries for correctable tool-call failures. The output-validation
retry budget remains Pydantic AI's default. An explicit integer or
`AgentRetries` value overrides Kedi's tool retry default.

`subagent_failure_policy="fail_closed"` is the default. `"recover"` exposes a
sanitized child error to the parent instead of failing the parent run.


## Codex Responses Connections

See [Codex Responses Connections](codex-models.md).

On Codex WebSocket models, Kedi reveals activated capability tools through
Pydantic AI's ordinary tool list instead of native tool-addition/deferral
parameters that the gateway rejects. `load_capability` and run-local activation
still apply. The compatibility profile is scoped to the call: the caller's
model is not mutated, the WebSocket client is retained, and request budgets
remain enforced. HTTP models and other providers keep their original profiles.
Changing the visible tool list is not a prefix-cache preservation guarantee.


## Native History Policy

For application-defined retention or summarization, pass a native
`history_processor=` callback. Pydantic AI's processed history is written back
to the active graph before dispatch, including tool-loop requests. Kedi validates
tool lifecycles and continuation safety around that callback. See
[User-Defined History Processing](../runtime/history.md#user-defined-history-processing).
