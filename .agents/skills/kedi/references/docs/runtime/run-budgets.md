# Run Budgets

A run budget bounds managed work across one root invocation, its procedures,
and its subagents: model requests, tool attempts and input tokens. It is an
execution ceiling, not a provider billing limit.

## Declare a Shared Ceiling

```kedi
> budget:
    tool_attempt_limit: 12

@summarize(note: str) -> str:
    > budget:
        tool_attempt_limit: 2
    [summary] << Summarize <note> in one sentence.
    = <summary>

[note] = Unit tests pass; integration tests remain unverified.
= <summarize(note)>
```

The root allows at most twelve managed tool-body attempts in total. This
procedure allows at most two within its own scope and still debits the root.
The example exposes no tools, so it consumes no tool attempts; it illustrates
scope, not a requirement that the model use tools. Supply a model and credentials
to run it. Add `request_limit` to cap generations too, after configuring the
provider retry boundary described below.

The fields accept nonnegative integer literals. At least one field is required.
Zero forbids the next operation in that
dimension. Omitting a field leaves its inherited ceiling in force.

The directive is valid at top level, in procedures, and in profiles. A local
ceiling never raises the ancestor's remaining allowance. Each new root
invocation receives a fresh ledger; sharing an adapter does not share its run
budget. A served profile's task (`kedi a2a serve`) and a run of a bound agent
surface (`runtime.bind_agent`) are root invocations of that profile. Concurrent sibling admissions atomically debit their common ancestors.

## What Gets Counted

| Dimension | Charged work | Not charged |
| --- | --- | --- |
| `request_limit` | Each managed generation attempt, including tool-loop turns, output repairs, and fallback model attempts | Parsing, deterministic code, and work rejected before admission |
| `tool_attempt_limit` | Each entry into a managed tool body, including each selective retry | Argument validation, approval denial, and CodeMode discovery/control wrappers |
| `input_token_limit` | The uncached input tokens that each answered request read | Cached input tokens, output tokens, failed requests |

A `> budget:` that a block sets after some of its requests counts those requests
too: with `request_limit: 1` below the first ask, a second ask is refused with
`(limit 1, consumed 1)`.

Nested application tools inside CodeMode still consume tool attempts. Successful
tool execution followed by an output-validation or post-hook failure still
consumed its body attempt. Failed admitted operations are not refunded.

`RunBudgetExceeded` stops the next operation before it begins. Its `dimension`,
`limit`, `consumed`, and `scope_depth` attributes identify the exhausted boundary.
The exception is not an instruction to retry with an empty result. This is not
rollback: already admitted siblings or tool side effects may have completed.

## Verify the Boundary Without a Provider

This complete Python example uses Pydantic AI's deterministic `FunctionModel`.
The first generation succeeds; the dependent second generation is blocked.
It needs no credentials and makes no network requests.

```python
import asyncio

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from kedi import RunBudget, RunBudgetExceeded
from kedi.agent_adapter import PydanticAdapter
from kedi.lang import compile_program, parse_program

calls = []


async def respond(messages, info):
    calls.append(messages)
    return ModelResponse(parts=[TextPart("Tests need review.")])


program = parse_program("""
[summary] << Summarize the test report.
[action] << Propose one action for <summary>.
= <action>
""")
runtime = compile_program(
    program,
    adapter=PydanticAdapter(FunctionModel(respond)),
    run_budget=RunBudget(request_limit=1, tool_attempt_limit=2),
)
try:
    try:
        runtime.run_main()
    except RunBudgetExceeded as exc:
        assert exc.dimension == "request"
        assert exc.limit == exc.consumed == 1
    else:
        raise AssertionError("The second generation must be blocked")
    assert len(calls) == 1
finally:
    asyncio.run(runtime.aclose())
```

## Provider Retries Must Be Observable

A strict generation count cannot silently ignore retries inside a provider SDK.
Kedi turns the SDK's own retries off on every model it builds from an ID
(`> model:`, `> fallback:`, or a model string passed to an adapter), so a finite
`request_limit` works with those models as written, and `request_retries` is
their whole retry policy.

A model you construct yourself keeps its client's policy. For a finite
`request_limit`, configure its actual client with `max_retries=0`.
Putting that field in Kedi `> settings:` does not configure every SDK's client.
For example, a Pydantic OpenAI model can be constructed in the embedding host:

```python
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

from kedi.agent_adapter import PydanticAdapter

client = AsyncOpenAI(max_retries=0)
model = OpenAIResponsesModel(
    "gpt-6-luna", provider=OpenAIProvider(openai_client=client)
)
adapter = PydanticAdapter(model)
```

Supply `OPENAI_API_KEY`, pass this adapter to `compile_program`, and close the
client with `await client.close()` when the embedding host finishes. LangChain's
OpenAI model similarly accepts `ChatOpenAI(model="gpt-6-luna", max_retries=0)`.
Kedi does not mutate a shared client's retry settings. If a provider's retry
control is opaque or enabled, the finite request budget rejects it before
generation rather than claiming a ceiling it cannot enforce.

## Limit the Input Tokens

`input_token_limit` bounds the input tokens that the requests read, without
those the provider had cached:

```kedi
> budget:
    input_token_limit: 500000
```

What a request reads is known once it was answered. So requests go out while
tokens are left, and the one that crosses the limit is the last. A failed
request counts nothing. Where a provider does not say how many tokens a request
read, the next request is refused.

## Ceilings Without a Budget

A program without a `> budget:` has ceilings of Kedi's own. They stop a call
that never ends, and each call has them for itself: a loop over a thousand rows
makes a thousand requests.

| Ceiling | Default | What replaces it |
| --- | ---: | --- |
| Model requests of one `<<` or `>>`, with those its tools make | 128 | `request_limit` |
| Model requests of one run of an agent | 50 | `request_limit` |
| Uncached input tokens of one `<<` or `>>`, with those its tools read | 1,000,000 | `input_token_limit` |
| Model requests of one run of a subagent, or of one task of a served program | 8 | `request_limit` |
| Tool calls of one run of a subagent, or of one task of a served program | 16 | `tool_attempt_limit` |

A limit that is in force, higher or lower, stands in for the ceilings of its
kind. To bound what a whole program may spend, write one at its top.

To give one subagent more room, write the budget in its profile:

```kedi
> profile: researcher:
    > instructions: Read the sources and answer with evidence.
    > budget:
        request_limit: 40
        tool_attempt_limit: 80

> profile: lead:
    > subagent: researcher

> use: lead
[answer] << Ask the researcher what changed in the last release.
= <answer>
```

The `<<` that started a subagent still counts the subagent's requests among its
128. For more than that, write the `request_limit` in the program or in the
calling profile as well. A program served with `kedi a2a serve` runs no
top-level statement, so its budget belongs in the exported profile.

## Capabilities and Other Limits

Adapters advertise `request_budget`, `tool_attempt_budget` and
`input_token_budget` separately.
Pydantic AI and LangChain support the managed boundaries; unsupported adapters
or opaque provider tools reject an applicable finite limit. Arbitrary SDK calls
inside embedded Python are outside this accounting boundary.

Run budgets do not replace the `SubagentUsageLimits` that a Python host gives,
descendant-start limits, deadlines, or context/token guards. Those remain
independently enforced; whichever boundary is reached first stops its operation. See
[Subagent Limits](../agentic-engineering/subagent-limits.md) and
[Capability Matrix](../reference/capability-matrix.md).

## Request Size Ceiling

Before each model request, Kedi estimates its size and rejects a request that
would not fit the model's context window, without sending it. The estimate is
deliberately conservative: text counts one token per byte, three to four times
the real count for English text. A request is admitted while the estimate stays
within 85% of the context window minus a 16,384-token output reserve.

On Pydantic AI and LangChain the window is the model's own when Kedi knows it:
a LangChain model's profile names it, and for a Pydantic AI model Kedi reads it
from genai-prices, the price data Pydantic AI already uses. Claude Opus 5.5,
Sonnet 5.5 and Haiku 5.5 have 1,000,000 tokens. For a model Kedi does not know,
including one behind a provider prefix genai-prices does not list (such as
`codex/`), the window is 200,000 tokens: 153,616 estimated tokens, about 150 KB
of prompt, history and tool definitions.

`context_limit` in `> settings:` sets the window in tokens for the requests in
its scope (at least 32,768), over the model's known window. Set it to the
model's real context window when Kedi does not know it, to send larger
documents or longer histories:

```kedi
> settings:
    context_limit: 1000000

>> Summarize <<report>> as [summary: str].
```

The setting is not sent to the model provider and does not change the
provider's own limit.
