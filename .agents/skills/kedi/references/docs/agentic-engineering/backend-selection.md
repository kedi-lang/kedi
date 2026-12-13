# Direct Mode and Agent Mode

<span id="backend-selection"></span>

Every model call in Kedi runs in one of two modes.

| | Direct mode | Agent mode |
| --- | --- | --- |
| Selected with | `> adapter:` (the default: `> adapter: pydantic`) | `> agent:` |
| What a call is | exactly one model request | an agent run: a loop of requests and tool calls |
| Runs on | a framework: `pydantic`, `langchain` | a framework (`pydantic`, `langchain`) or a harness (`claude`, `codex`, `acp`, `a2a`, `rpc`, a package bridge) |

Framework or harness is the agent's kind; it does not decide the mode. `> agent: pydantic`
runs a Pydantic AI agent, `> adapter: pydantic` sends one Pydantic AI model request.

<span id="frameworks-with-adapter"></span>

## Direct Mode with `> adapter:`

```kedi
> adapter: pydantic
> model: openai/gpt-6-luna

>> A summary of <document> is [summary: str].
```

A program that selects nothing runs as `> adapter: pydantic`. Each template, raw invoke and
claim is one request:

- **Typed output.** A template or a typed invoke asks for one object, in the structured output
  mode the framework uses for that model (an output tool, native JSON schema output, or
  instructions in the prompt). Kedi validates the answer.
  An answer written as text is read as JSON by one rule on every adapter. When the answer starts
  with a fence (` ```json ` or ` ``` `), Kedi reads what follows it up to the last closing fence;
  text after that fence is ignored, and a missing closing fence is tolerated. Text before the JSON
  makes the answer invalid. Validation follows Pydantic's lax mode, so `true` is accepted for an
  `int` as 1.
- **One answer.** An answer may repeat its output tool call. Calls whose arguments are the same
  JSON are one answer. Calls with different arguments are an invalid answer, even when only one
  of them validates (`"4"` and `4` differ): Kedi never picks one. With `> retries:` the model is
  asked again; without, the statement fails. One exception: with `early_fields`, a field that
  settled while the first call streamed was already handed to the program, so it keeps that value
  through the retry.
- **No hidden retries.** An answer that does not validate fails the statement, with the model's
  answer and the validation error. Nothing is sent again, unless `> retries: n` (at the top, in
  a scope or in a profile) sends the answer back with its error and asks again, up to `n` times.
  When the answer came as several output tool calls, each call gets the error as its own reply.
  In agent mode `> retries:` replaces the framework's own output retries. A request the provider could not
  serve (408, 429, a 5xx or a lost connection) is a different matter: as in agent mode, it is
  retried `request_retries` times (default 2) and then sent to each `> fallback:` model in
  order, unless its stream has already published text.
- **Instructions.** The request carries the program's own instructions (`> instructions:`) and
  the template's contract; no tool or artifact instructions.
- **History.** With `> history: enabled`, each call adds its prompt and the answer's text to the
  conversation.
- **Media and streams.** Images, audio, video and documents go with the request as in agent
  mode. `[x: Stream[str]] <<` streams the request's text, and `[x: Stream[Report]] <<` its
  output's fields on Pydantic AI. Speech and drawn images come from the
  model's own media output in both modes.

### Tools in direct mode

The tools a statement names with `> use:` are part of its answer. The output object gets one
reserved optional field, `kedi_tool_calls`: a list of calls, each naming a tool and its
arguments. Kedi validates the whole answer first, then runs the calls in order, each after its
approval policy, and never sends their results back to the model.

```kedi
@log_decision(note: str) -> None:
    = `print(note)`

> approval: allow
> use: log_decision
>> Summarize <ticket> in one sentence as [summary], and log that summary.
= <summary>
```

That suits a tool that only acts (`log_decision` above, declared `-> None`). When a field must
depend on what a tool returns, the answer has to be written after the tool runs, which takes an
agent: use `> agent: pydantic`. The editor warns about such a template
(`K-DIRECT-TOOL-RESULT`). Plain text calls (`[x] << ...`) and claims offer no tools in direct
mode.

### Tool captures

When what you need is the tool's result itself, bind it with an `@` capture. The model writes
the tool's arguments, Kedi makes the call, and the capture holds what the tool returned, still
in one request:

```kedi
~Forecast(summary: str, rain: bool)

@get_weather(city: str, day: str) -> Forecast:
  > tool:
      risk: read_only
  = `Forecast(summary=f"{city} on {day}: showers", rain=True)`

> use: get_weather
>> Ada lands in Ankara on Friday. The forecast is [weather @get_weather].
= `weather.summary`
```

- `[answer @get_weather | @get_time]` holds the result of whichever tool the model chose.
- `@` names any tool `> use:` gives: a Kedi procedure, a Python function bound in the
  environment, or, in agent mode, a tool of a Python `kedi.Capability`.
- A raw invoke can be one call: `[now @get_time] << What time is it where Ada lands?`. The
  prompt goes as written, and the whole answer is the call. A return can hold one too:
  `= Time: [now @get_time]`. Initializations, claims and task prompts refuse captures.
- The tool must be offered with `> use:` in the scope (`K-CAPTURE-TOOL`; the editor's quick
  fix adds it).
- Kedi validates the whole answer, approves every call, then runs them, and binds the captures
  only when all of them succeeded; the model never sees a result. `> history:` keeps what the
  model wrote, the calls included, without their results.
- `weather` has the procedure's return type, here `Forecast`. Writing it into text, as in
  `= Forecast: [weather @get_weather]`, is a type error (`K-SUBSTITUTION-TYPE`).
- In agent mode the capture holds what the tool returned in its last call issued in that call,
  its own value even when artifacts give the model a reference to a large one. A turn that ends
  before the tool returned gets a correction naming it; after that the statement fails with
  the same error on every adapter. Each capture is its own requirement: one call satisfies
  `@a | @b`, and one tool can satisfy several captures.

<span id="harnesses-with-agent"></span>

## Agent Mode with `> agent:`

```kedi
> agent: pydantic
> use: lookup_order
>> The delivery date of order <order_id> is [date: str].
```

The call runs as an agent: the model may call `lookup_order`, read its result, and then answer.
A framework runs its own agent loop; a harness owns its loop, repository context or protocol
session:

```kedi
> agent: codex
> model: gpt-6-luna
> settings:
    cwd: .
    sandbox: workspace-write

>> The repository evidence suggests that [answer: str].
= <answer>
```

Built-in harness shortnames are `claude`, `codex`, `acp`, `a2a`, and `rpc`.

These directives belong to agent mode: `> hooks:`, `> mcp:`, `> subagent:`, `> max_agents:`,
`> workflow:`, `> output:`, `> skills:`, `> codemode:`, `> artifacts:`, capabilities
(`> capability:` and `> defer:`), and history compaction and processors. So do an adapter's
own tools, instructions computed by functions, `codemode=` and `history_processor=`. A model
call that uses one in direct mode fails before its request, and the editor reports the
directives (`K-AGENT-ONLY`, `K-ARTIFACTS-AGENT`). `> task`, `> await` and the other subagent
statements start child agents.

`> agent:` wins over an `> adapter:` beside it, since it decides the mode; the editor warns
(`K-ADAPTER-KIND`) when the two name different frameworks. A statement between them switches
the selection for the calls after it, and one history lane mixes direct and agent turns. A
served A2A profile and a `kedi.bind` program run agent mode unless they select `> adapter:`.
An adapter instance keeps its own model: `kedi.configure(model=...)` and `KEDI_ADAPTER_MODEL`
set the model of the adapters Kedi builds.

The same in both modes: `> model:`, `> effort:`, `> settings:`, `> instructions:`,
`> history: enabled`, `> approval:`, `> budget:`, `> requires:`, `> use:` of a tool, usage and
cost accounting, telemetry, decision records and the debugger.

## Literal and Dynamic Selection

Literal names are validated by the parser/LSP and runtime:

```kedi
> adapter: langchain
```

Use a backtick expression only when selection is genuinely dynamic:

````kedi
```
selected_backend = "pydantic"
```

> adapter: `selected_backend`
````

Dynamic selection postpones validation and reduces static diagnostics. Prefer a
literal or profile in production source.

## Required Capabilities

Make nonnegotiable backend behavior explicit with `> requires:`:

```kedi
> adapter: langchain
> requires:
    structured_output
    tool_registration
    history_replay
```

Literal selections receive source-located LSP errors when the adapter cannot
meet the contract. Dynamic selections are checked at runtime before model I/O.
Requirements accumulate through lexical scope and applied profiles; an inner
scope cannot erase an outer obligation. See
[Scoping and Capabilities](scoping-and-capabilities.md#explicit-requirements).

## ACP Commands

Select ACP using an explicit command:

```kedi
> agent: acp:
    command: `["uv", "run", "my-acp-agent"]`
```

The command can be plain text or a Python expression evaluating to a string or
sequence of strings. The connection body binds the command to the `acp` harness.

ACP commands are always explicit. Use `> agent: acp:` syntax or construct
`ACPAdapter(command=...)` in Python. Plain `> agent: acp`, CLI command options,
and environment command fallbacks are unsupported.

## JSON-RPC Bridges

A backend in any language that speaks Kedi's
[JSON-RPC protocol](../adapter-development/json-rpc-bridges.md) is selected the
same way:

```kedi
> agent: rpc:
    command: node my_bridge.mjs
```

Kedi launches one bridge for each distinct command, completes its handshake
before the first call, and stops it when the runtime closes. The bridge
negotiates its capabilities, so `> requires:` is checked against the launched
bridge. A bridge runs an agent, so it is selected with `> agent:`, whether it
negotiates `agent-harness` or `agent-framework`.

## Package Adapters

An installed package can expose adapters of its own (see
[Package Manifests](../modules-and-packaging/package-manifests.md#adapters)).
Importing it makes them selectable in the importing module:

```kedi
> import: pi
> agent: pi
```

A package adapter takes no connection body: the package says how to launch it.
Its kind is the one the package declares. A bridge runs in agent mode
(`> agent:`), whatever its kind; `> adapter:` takes only a framework adapter that
makes direct requests.

A package can also publish models for the framework adapters
([Package Manifests](../modules-and-packaging/package-manifests.md#models)):
after `> import: fal`, `> model: fal/<name>` selects one.

## A2A Endpoints

Bind a remote A2A harness to its endpoint and credential reference:

```kedi
> agent: a2a:
    endpoint: https://agents.example.com
    auth:
        scheme: bearer
        token_env: RESEARCH_AGENT_TOKEN
```

The remote process owns its model and tool loop, so local `> model:`, `> effort:`,
`> settings:`, `> mcp:`, and tool registration are not forwarded. Generic peers
support raw text; Kedi-served peers can negotiate typed captures. See
[A2A Cloud Agents](../agent-adapters/a2a.md).

## CLI and Environment Defaults

If source does not select a mode, Python configuration or CLI defaults can
provide one: `--adapter` / `adapter=` for direct mode, `--agent` / `agent=` for
agent mode. The CLI and the Python API read:

| Variable | Meaning |
| --- | --- |
| `KEDI_ADAPTER` | Framework for direct mode |
| `KEDI_AGENT` | Framework or harness for agent mode |
| `KEDI_ADAPTER_MODEL` | Model for either selection |

`KEDI_ADAPTER` and `KEDI_AGENT` are mutually exclusive.

## Selection Precedence

For a model call, selection priority is:

1. a direct directive in the current lexical scope;
2. a profile applied in that scope;
3. Python/CLI default agent profile;
4. environment-based default selection.

Nested scopes may choose another backend or mode and restore the outer selection
when they exit. Sequential directives can also change the mode in the same
scope: the most recent selection applies to following calls. Python/CLI and
environment defaults do not prevent this. Procedures retain the selection
captured where they were defined.

When switching frameworks, Kedi preserves the explicit `> model:` or the initial
framework's string model ID if no model directive was given. The destination
must support that ID. Framework-specific Python model objects, credentials,
and provider clients are not converted to another framework.

An implicit framework model is not transferred to a harness. Explicit model
directives remain in scope; select a compatible model when switching kinds:

```kedi
> adapter: pydantic
> model: openai/gpt-6-luna
>> Summarize the repository requirements.

> agent: codex
> model: gpt-6-luna
>> Inspect the repository and summarize its test coverage.
```

Changing backends does not itself transfer conversation history. Configure
history explicitly when calls should share context.

## Invalid Combinations

A declarative `> profile:` cannot contain both `> adapter:` and `> agent:` members.
Unlike executable directives, these describe one backend, not a sequence.
Kedi also rejects a harness in `> adapter:` (a harness only runs agents),
conflicting environment defaults, a dynamic value with the wrong type, and a
harness instance passed as `adapter=` in Python.

Define separate profiles when you need reusable configurations for both modes.
