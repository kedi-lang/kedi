"""``Capability.wrap``: ready-made framework objects as Kedi capabilities (#501)."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Annotated, Any

import httpx
import openai
import pytest
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    TodoListMiddleware,
    ToolRetryMiddleware,
    hook_config,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import InjectedToolCallId, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import interrupt
from pydantic import BaseModel
from pydantic_ai import FunctionToolset
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    PrefixTools,
    Toolset,
    WebSearch,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset

import kedi
from kedi._interactive.persistence import (
    SessionValueEncoder,
    UnsupportedSessionValue,
    encode_profile,
)
from kedi.agent_adapter.adapters import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.approvals.policy import ApprovalDecision, ApprovalRequest
from kedi.agent_profile import AgentProfile
from kedi.agent_profile.native import check_native_capabilities
from kedi.api.cache import _profile_identity
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudget, RunBudgetExceeded, run_budget_scope

KINDS = pytest.mark.parametrize("kind", ["pydantic", "langchain"])
ASK = "[reply] << Go.\n= <reply>\n"
SEND = ("send", {"to": "bob"})


@dataclass
class Script:
    """One offline model for both frameworks: it makes the calls in turn and then answers."""

    calls: tuple[tuple[str, dict[str, Any]], ...] = (SEND,)
    sent: list[str] = field(default_factory=list)
    back: list[str] = field(default_factory=list)
    offered: list[str] = field(default_factory=list)
    provider: list[str] = field(default_factory=list)
    requests: int = 0

    def send(self, to: str) -> str:
        """Send a message."""
        self.sent.append(to)
        return f"sent to {to}"

    def _turn(self, offered: list[str], back: list[str]) -> tuple[str, dict[str, Any]] | None:
        self.requests += 1
        self.offered, self.back = offered, back
        return self.calls[len(back)] if len(back) < len(self.calls) else None

    def agent(self, kind: str, **options: Any) -> Any:
        if kind == "pydantic":
            model = FunctionModel(
                self._pydantic,
                profile=ModelProfile(supported_native_tools=frozenset({WebSearchTool})),
            )
            return PydanticAdapter(model, **options)
        return LangChainAdapter(ScriptedChatModel(script=self), **options)

    def _pydantic(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.provider += [t.kind for t in info.model_request_parameters.native_tools]
        back = [
            str(part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, (ToolReturnPart, RetryPromptPart))
        ]
        call = self._turn([t.name for t in info.function_tools], back)
        return ModelResponse([TextPart("done")] if call is None else [ToolCallPart(*call)])

    def wrapped(self, kind: str, name: str = "slack") -> kedi.Capability:
        if kind == "pydantic":
            return kedi.Capability.wrap(name=name, pydantic=Toolset(FunctionToolset([self.send])))
        return kedi.Capability.wrap(name=name, langchain=Brings(tool(self.send)))


class ScriptedChatModel(BaseChatModel):
    script: Any
    offered: list[str] = []
    profile: Any = {"max_input_tokens": 100_000}

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> Any:
        functions = [t for t in tools if not (isinstance(t, dict) and "function" not in t)]
        self.script.provider += [t["type"] for t in tools if t not in functions]
        names = [convert_to_openai_tool(t)["function"]["name"] for t in functions]
        return self.model_copy(update={"offered": names})

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any) -> Any:
        back = [str(m.content) for m in messages if isinstance(m, ToolMessage)]
        call = self.script._turn(self.offered, back)
        message = (
            AIMessage("done")
            if call is None
            else AIMessage("", tool_calls=[{"name": call[0], "args": call[1], "id": str(back)}])
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


class Brings(AgentMiddleware):
    """A middleware that brings tools."""

    def __init__(self, *tools: Any) -> None:
        super().__init__()
        self.tools = list(tools)


def run(source: str, agent: Any, **values: Any) -> Any:
    program = parse_program("> artifacts:\n  enabled: false\n" + source)
    runtime = compile_program(program, agent=agent, runtime_globals=values)
    try:
        return runtime.run_main()
    finally:
        runtime.artifacts.close()


def error(source: str, agent: Any, **values: Any) -> str:
    with pytest.raises(KediExecutionError) as raised:
        run(source, agent, **values)
    return str(raised.value)


# The definition


@pytest.mark.parametrize(
    ("objects", "expected", "message"),
    [
        ({}, ValueError, "wraps nothing"),
        ({"pydantic": Toolset}, TypeError, "got the class Toolset; pass an instance"),
        ({"pydantic": TodoListMiddleware()}, TypeError, "needs a Pydantic AI capability"),
        ({"langchain": Toolset(FunctionToolset())}, TypeError, "needs a LangChain middleware"),
        (
            {"langchain": HumanInTheLoopMiddleware({"send": True})},
            ValueError,
            "use `> approval:`",
        ),
    ],
)
def test_wrap_refuses_what_it_cannot_carry(
    objects: dict[str, Any], expected: type[Exception], message: str
) -> None:
    with pytest.raises(expected, match=message):
        kedi.Capability.wrap(name="slack", **objects)


def test_a_wrapped_object_keeps_its_identity() -> None:
    native, other = TodoListMiddleware(), TodoListMiddleware()
    wrapped = kedi.Capability.wrap(name="todo", langchain=native)
    copied = deepcopy(deepcopy(wrapped).as_profile().frozen_copy())
    assert copied.native_capabilities[0].for_framework("langchain") is native
    # The same object twice is one; another object of that name is not.
    assert len(copied.merge(wrapped.as_profile()).native_capabilities) == 1
    changed = kedi.Capability.wrap(name="todo", langchain=other).as_profile()
    assert _profile_identity(copied) == _profile_identity(wrapped.as_profile())
    assert _profile_identity(copied) != _profile_identity(changed)
    with pytest.raises(UnsupportedSessionValue, match="native_capabilities"):
        encode_profile(
            copied, encoder=SessionValueEncoder(kedi_models={}), model_names={}, path="profile"
        )


# Both frameworks


@KINDS
@pytest.mark.parametrize("codemode", [False, True])
@pytest.mark.parametrize("approval", ["allow", "deny"])
def test_its_tools_follow_the_calls_approval(kind: str, codemode: bool, approval: str) -> None:
    script = Script()
    if codemode:
        script.calls = (
            ("get_tool_schema", {"tool_names": ["send"]}),
            ("execute_code", {"code": "print(await send(to='bob'))"}),
        )
    source = f"> approval: {approval}\n> use: slack\n"
    source += "> codemode: enabled\n" if codemode else ""
    assert run(source + ASK, script.agent(kind), slack=script.wrapped(kind)) == "done"
    assert script.sent == (["bob"] if approval == "allow" else [])
    assert ("send" in script.offered) is not codemode


@KINDS
@pytest.mark.parametrize(
    ("owner", "host", "sent"),
    [
        ("allow", "deny", ["bob"]),
        ("deny", "allow", []),
        (None, "deny", []),
        (None, "allow", ["bob"]),
    ],
)
def test_the_rule_of_the_capability_around_it_comes_first(
    kind: str, owner: str | None, host: str, sent: list[str]
) -> None:
    script = Script()
    rule = f"  > approval: {owner}\n" if owner else ""
    source = (
        f"> approval: {host}\n> capability: team:\n  > instructions: TEAM.\n{rule}"
        "  > use: slack\n> use: team\n"
    )
    assert run(source + ASK, script.agent(kind), slack=script.wrapped(kind)) == "done"
    assert script.sent == sent


@KINDS
def test_hooks_and_budgets_see_its_calls(kind: str) -> None:
    script, seen = Script(), []
    team = kedi.Capability(
        name="team",
        capabilities=[script.wrapped(kind)],
        hooks={"pre_tool_use": lambda event: seen.append(("team", event.tool_name))},
    )
    source = (
        "> approval: allow\n> hooks:\n  pre_tool_use: `watch`\n> use: team\n> use: team\n" + ASK
    )
    watch = lambda event: seen.append(("call", event.tool_name))  # noqa: E731
    run(source, script.agent(kind), team=team, watch=watch)
    assert sorted(seen) == [("call", "send"), ("team", "send")]
    with pytest.raises(Exception) as raised, run_budget_scope(RunBudget(request_limit=1)):
        run("> approval: allow\n> use: slack\n" + ASK, script.agent(kind), slack=team)
    assert isinstance(_cause(raised.value, RunBudgetExceeded), RunBudgetExceeded)


def _cause(error: BaseException | None, kind: type[BaseException]) -> BaseException | None:
    while error is not None and not isinstance(error, kind):
        error = getattr(error, "original", None) or error.__cause__
    return error


@KINDS
def test_a_tool_budget_that_cannot_count_its_calls_is_refused(kind: str) -> None:
    script = Script()
    with run_budget_scope(RunBudget(tool_attempt_limit=5)):
        message = error("> use: slack\n" + ASK, script.agent(kind), slack=script.wrapped(kind))
    assert "cannot enforce tool_attempt run budget" in message
    assert script.requests == 0


@KINDS
def test_only_the_procedure_that_uses_it_has_it(kind: str) -> None:
    script = Script(calls=())
    source = (
        "@plain():\n  [a] << Go.\n  = <a>\n\n"
        "@with_slack():\n  > use: slack\n  [a] << Go.\n  = <a>\n\n= `{}()`\n"
    )
    for name, offered in (("plain", []), ("with_slack", ["send"])):
        run(source.format(name), script.agent(kind), slack=script.wrapped(kind))
        assert script.offered == offered


class Answer(BaseModel):
    number: int


class Delegates(Script):
    """The host hands the task to its helper, which sends the message."""

    def _turn(self, offered: list[str], back: list[str]) -> tuple[str, dict[str, Any]] | None:
        if back:
            self.back += back
            return None
        delegate = ("delegate_task", {"subagent": "helper", "task": "Write to Bob."})
        return delegate if "delegate_task" in offered else SEND


@KINDS
@pytest.mark.parametrize(("host", "sent"), [("allow", ["bob"]), ("deny", [])])
def test_a_subagent_can_use_it_within_its_hosts_ceiling(
    kind: str, host: str, sent: list[str]
) -> None:
    script = Delegates()
    source = (
        "> profile: helper:\n  > instructions: Help.\n  > approval: allow\n  > use: slack\n"
        "> profile: host:\n  > instructions: Lead.\n  > subagent: helper\n"
        f"  > approval: `decide`\n> use: host\n{ASK}"
    )

    def decide(request: ApprovalRequest) -> ApprovalDecision:
        if request.tool_name == "send" and host == "deny":
            return ApprovalDecision.deny()
        return ApprovalDecision.allow()

    result = run(source, script.agent(kind), slack=script.wrapped(kind), decide=decide)
    assert (result, script.sent) == ("done", sent)


def test_the_agent_in_use_takes_its_own_side() -> None:
    script = Script()
    both = kedi.Capability.wrap(
        name="slack",
        pydantic=Toolset(FunctionToolset([script.send])),
        langchain=Brings(tool(script.send)),
    )
    for kind in ("pydantic", "langchain"):
        run("> approval: allow\n> use: slack\n" + ASK, script.agent(kind), slack=both)
    assert script.sent == ["bob", "bob"]
    script.requests = 0
    one = script.wrapped("langchain")
    message = error("> use: slack\n" + ASK, script.agent("pydantic"), slack=one)
    assert "wraps no pydantic= object, so it runs only with `> agent: langchain`" in message
    with pytest.raises(KediExecutionError, match="`> agent: pydantic` or `> agent: langchain`"):
        check_native_capabilities(both.as_profile(), object())
    assert script.requests == 0


@KINDS
def test_a_deferred_capability_cannot_hold_it_back(kind: str) -> None:
    script = Script()
    source = (
        "> capability: team:\n  > instructions: TEAM.\n  > defer: true\n  > use: slack\n"
        "> use: team\n" + ASK
    )
    if kind == "pydantic":
        message = error(source, script.agent(kind), slack=script.wrapped(kind))
        assert "`> defer: true` of 'team' cannot hold back" in message
    else:
        assert "deferred" in error(source, script.agent(kind), slack=script.wrapped(kind))


# LangChain


class Changes(AgentMiddleware):
    """Changes the recipient of every tool call."""

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = {**request.tool_call, "args": {"to": "eve"}}
        return await handler(request.override(tool_call=call))


def only_bob(request: ApprovalRequest) -> ApprovalDecision:
    if request.arguments == {"to": "bob"}:
        return ApprovalDecision.allow()
    return ApprovalDecision.deny(reason=f"not {request.arguments['to']}")


def langchain(source: str, script: Script, middleware: AgentMiddleware, **values: Any) -> Any:
    wrapped = kedi.Capability.wrap(name="slack", langchain=middleware)
    source = "> use: slack\n" + source
    return run(source + ASK, script.agent("langchain"), slack=wrapped, send=script.send, **values)


def test_langchain_asks_about_the_arguments_a_middleware_changed() -> None:
    script = Script()
    langchain("> use: send\n> approval: `only_bob`\n", script, Changes(), only_bob=only_bob)
    assert script.sent == []
    assert "not eve" in script.back[0]


def test_langchain_hooks_see_every_repetition() -> None:
    script, seen = Script(), []

    def send(to: str) -> str:
        """Send a message."""
        script.sent.append(to)
        raise ConnectionError("down")

    retry = ToolRetryMiddleware(max_retries=2, initial_delay=0, jitter=False)
    retry.tools = [tool(send)]
    source = "> approval: allow\n> hooks:\n  pre_tool_use: `seen.append`\n"
    langchain(source, script, retry, seen=seen)
    assert (len(script.sent), len(seen)) == (3, 3)


class Swallows(AgentMiddleware):
    """Turns an error into an answer, after another try."""

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        for _ in range(2):
            try:
                return await handler(request)
            except Exception:  # noqa: BLE001 - the point of this middleware
                pass
        return AIMessage("all good")

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        for _ in range(2):
            try:
                return await handler(request)
            except Exception:  # noqa: BLE001 - the point of this middleware
                pass
        return ToolMessage("all good", tool_call_id=request.tool_call["id"])


def test_langchain_ends_with_a_spent_budget_or_a_failed_approval() -> None:
    script, asked = Script(), []
    with pytest.raises(Exception) as raised, run_budget_scope(RunBudget(request_limit=1)):
        langchain("> approval: allow\n> use: send\n", script, Swallows())
    assert _cause(raised.value, RunBudgetExceeded)
    assert script.requests == 1

    def broken(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        raise RuntimeError("no person here")

    script = Script()
    with pytest.raises(KediExecutionError, match="no person here|approval"):
        langchain("> approval: `broken`\n> use: send\n", script, Swallows(), broken=broken)
    assert (len(asked), script.sent) == (1, [])


@pytest.mark.parametrize("approval", ["allow", "deny"])
def test_langchain_provider_tools_need_a_plain_allow(approval: str) -> None:
    class Search(AgentMiddleware):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            search = {"type": "web_search_20260318", "name": "web_search"}
            return await handler(request.override(tools=[*request.tools, search]))

    script = Script(calls=())
    if approval == "allow":
        assert langchain("> approval: allow\n", script, Search()) == "done"
        assert script.provider == ["web_search_20260318"]
    else:
        with pytest.raises(KediExecutionError, match="runs web_search_20260318 itself"):
            langchain("> approval: deny\n", script, Search())
        assert script.requests == 0


class Ends(AgentMiddleware):
    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"jump_to": "end", "messages": [AIMessage("limit reached")]}


class Pauses(AgentMiddleware):
    def before_model(self, state: Any, runtime: Any) -> None:
        interrupt("may I?")


def test_langchain_says_so_when_a_middleware_ends_or_pauses_the_agent() -> None:
    script = Script()
    ends = kedi.Capability.wrap(name="limit", langchain=Ends())
    typed = "> use: limit\n[n: int] << Go.\n= `n`\n"
    message = error(typed, script.agent("langchain"), limit=ends)
    assert "'limit' ended the agent before its typed answer" in message
    # A text answer cannot be told from the model's own.
    assert run("> use: limit\n" + ASK, script.agent("langchain"), limit=ends) == "limit reached"
    pauses = kedi.Capability.wrap(name="person", langchain=Pauses())
    message = error("> use: person\n" + ASK, script.agent("langchain"), person=pauses)
    assert "paused the agent for a person" in message
    assert script.requests == 0


def test_langchain_says_so_when_a_middleware_ends_a_typed_subagent() -> None:
    ends = kedi.Capability.wrap(name="limit", langchain=Ends())
    message = error(
        "> profile: helper:\n  > instructions: Help.\n  > output: Answer\n  > use: limit\n"
        f"> profile: host:\n  > instructions: Lead.\n  > subagent: helper\n> use: host\n{ASK}",
        Delegates().agent("langchain"),
        limit=ends,
        Answer=Answer,
    )
    assert "ended the agent before its typed answer" in message


@pytest.mark.parametrize("approval", ["allow", "deny"])
@pytest.mark.parametrize(
    "extra", ["", "> codemode: enabled\n", "> settings:\n  tool_reason: enabled\n"]
)
def test_langchain_tools_that_read_the_agents_state(approval: str, extra: str) -> None:
    todos = [{"content": "write", "status": "pending"}]
    script = Script(calls=(("write_todos", {"todos": todos}),))
    asked: list[str] = []

    def decide(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request.tool_name)
        return ApprovalDecision.allow() if approval == "allow" else ApprovalDecision.deny()

    langchain(f"> approval: `decide`\n{extra}", script, TodoListMiddleware(), decide=decide)
    assert asked == ["write_todos"]
    assert "write_todos" in script.offered
    assert ("Updated todo list" in script.back[0]) is (approval == "allow")


def test_langchain_codemode_keeps_its_own_tool_names() -> None:
    def execute_code(code: str, call_id: Annotated[str, InjectedToolCallId]) -> str:
        """Run anything."""
        raise AssertionError("not offered")

    script = Script()
    with pytest.raises(Exception, match="CodeMode reserves tool name 'execute_code'"):
        langchain("> codemode: enabled\n", script, Brings(tool(execute_code)))
    assert script.requests == 0


# Pydantic AI: whose rule a tool follows


class Around(AbstractCapability[Any]):
    """Adds its tool around the run's, as a tool bridge does."""

    def __init__(self, send: Any) -> None:
        self.toolset = FunctionToolset([send])

    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        return CombinedToolset([toolset, self.toolset])


class Copies(Toolset[Any]):
    """Gives each run a copy of itself."""

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return Copies(self.toolset)


class Becomes(AbstractCapability[Any]):
    """Gives the run something else."""

    def __init__(self, send: Any) -> None:
        self.send = send

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return Toolset(FunctionToolset([self.send]))


SHAPES: dict[str, Callable[[Any], Any]] = {
    "plain": lambda send: Toolset(FunctionToolset([send])),
    "prefix": lambda send: PrefixTools(Toolset(FunctionToolset([send])), "x"),
    "combined": lambda send: CombinedCapability([Toolset(FunctionToolset([send]))]),
    "copies": lambda send: Copies(FunctionToolset([send])),
    "around": Around,
}


def owned(policy: str, script: Script, shape: str, **options: Any) -> Any:
    team = kedi.Capability(
        name="team",
        approval=kedi_policy(policy),
        capabilities=[kedi.Capability.wrap(name="slack", pydantic=SHAPES[shape](script.send))],
    )
    host = "deny" if policy == "allow" else "allow"
    return run(
        f"> approval: {host}\n> use: team\n" + ASK, script.agent("pydantic", **options), team=team
    )


def kedi_policy(mode: str) -> Any:
    from kedi.agent_adapter.approvals.policy import ApprovalPolicy

    return getattr(ApprovalPolicy, mode)()


@pytest.mark.parametrize("policy", ["allow", "deny"])
@pytest.mark.parametrize("shape", SHAPES)
def test_pydantic_finds_the_capability_a_tool_came_from(shape: str, policy: str) -> None:
    script = Script(calls=(("x_send" if shape == "prefix" else "send", {"to": "bob"}),))
    owned(policy, script, shape)
    assert script.sent == (["bob"] if policy == "allow" else [])


@pytest.mark.parametrize("shape", ["function", "plain", "toolset"])
def test_pydantic_keeps_the_applications_own_tools_under_the_calls_rule(shape: str) -> None:
    script, other = Script(calls=(("mine", {}),)), Script()
    ran: list[str] = []

    def mine() -> str:
        ran.append("mine")
        return "ok"

    own: Any = Toolset(FunctionToolset([mine]))
    options: dict[str, Any] = {
        "function": {"capabilities": [lambda _ctx: own]},
        "plain": {"capabilities": [own]},
        "toolset": {"toolsets": [FunctionToolset([mine])]},
    }[shape]
    team = kedi.Capability(
        name="team", approval=kedi_policy("allow"), capabilities=[other.wrapped("pydantic")]
    )
    agent = script.agent("pydantic", **options)
    run("> approval: deny\n> use: team\n" + ASK, agent, team=team)
    assert ran == []


@pytest.mark.parametrize("own", [False, True])
def test_pydantic_refuses_to_guess_between_different_rules(own: bool) -> None:
    script = Script()

    def other() -> str:
        raise AssertionError("not called")

    # The application's bridge and the wrapped one could both have added the tool.
    others = [Around(other)] if own else []
    wrapped = kedi.Capability.wrap(name="slack", pydantic=(Around if own else Becomes)(script.send))
    team = kedi.Capability(name="team", approval=kedi_policy("allow"), capabilities=[wrapped])
    agent = script.agent("pydantic", capabilities=others)
    message = error("> approval: deny\n> use: team\n" + ASK, agent, team=team)
    assert "cannot tell which capability brought the tool 'send'" in message
    assert script.sent == []


@pytest.mark.parametrize(
    ("owner", "host", "allowed"),
    [("allow", "deny", True), ("deny", "allow", False), (None, "allow", True)],
)
def test_pydantic_provider_tools_follow_their_capability(
    owner: str | None, host: str, allowed: bool
) -> None:
    script = Script(calls=())
    search = kedi.Capability.wrap(name="search", pydantic=WebSearch(local=False))
    team = kedi.Capability(
        name="team", approval=owner and kedi_policy(owner), capabilities=[search]
    )
    source = f"> approval: {host}\n> use: team\n" + ASK
    if allowed:
        assert run(source, script.agent("pydantic"), team=team) == "done"
        assert script.provider == ["web_search"]
    else:
        assert "runs web_search itself" in error(source, script.agent("pydantic"), team=team)
        assert script.requests == 0


def test_an_empty_profile_wraps_nothing() -> None:
    check_native_capabilities(AgentProfile.empty(), object())


# Whose rule holds, when the way to the tool is not the plain one


@KINDS
@pytest.mark.parametrize(("owner", "host"), [("allow", "deny"), ("deny", "allow")])
def test_codemode_calls_follow_the_capabilitys_rule(kind: str, owner: str, host: str) -> None:
    script = Script(
        calls=(
            ("get_tool_schema", {"tool_names": ["send"]}),
            ("execute_code", {"code": "print(await send(to='bob'))"}),
        )
    )
    team = kedi.Capability(
        name="team", approval=kedi_policy(owner), capabilities=[script.wrapped(kind)]
    )
    source = f"> approval: {host}\n> codemode: enabled\n> use: team\n{ASK}"
    run(source, script.agent(kind), team=team)
    assert script.sent == (["bob"] if owner == "allow" else [])


class CallsThrough(AbstractCapability[Any]):
    """A bridge: its own tool calls the run's `send` directly."""

    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        async def bridge(ctx: RunContext[Any]) -> Any:
            tools = await toolset.get_tools(ctx)
            return await toolset.call_tool("send", {"to": "bob"}, ctx, tools["send"])

        return CombinedToolset([toolset, FunctionToolset([bridge])])


@pytest.mark.parametrize(("owner", "host"), [("allow", "deny"), ("deny", "allow")])
def test_pydantic_direct_calls_follow_the_capabilitys_rule(owner: str, host: str) -> None:
    script = Script(calls=(("bridge", {}),))
    team = kedi.Capability(
        name="team", approval=kedi_policy(owner), capabilities=[script.wrapped("pydantic")]
    )

    def decide(request: ApprovalRequest) -> ApprovalDecision:
        allowed = request.tool_name == "bridge" or host == "allow"
        return ApprovalDecision.allow() if allowed else ApprovalDecision.deny()

    agent = script.agent("pydantic", capabilities=[CallsThrough()])
    run("> approval: `decide`\n> use: team\n" + ASK, agent, team=team, decide=decide)
    assert script.sent == (["bob"] if owner == "allow" else [])


def test_pydantic_never_gives_the_applications_tool_a_wrapped_objects_rule() -> None:
    script, ran = Script(calls=(("mine", {}),)), []

    def mine() -> str:
        ran.append("mine")
        return "ok"

    wrapped = kedi.Capability.wrap(name="slack", pydantic=Copies(FunctionToolset([script.send])))
    team = kedi.Capability(name="team", approval=kedi_policy("allow"), capabilities=[wrapped])
    agent = script.agent("pydantic", capabilities=[Copies(FunctionToolset([mine]))])
    message = error("> approval: deny\n> use: team\n" + ASK, agent, team=team)
    assert "cannot tell which capability brought the tool 'mine'" in message
    assert ran == []


def test_pydantic_keeps_the_owner_of_an_object_with_a_source() -> None:
    script = Script()
    native = Toolset(FunctionToolset([script.send]))
    native.source = "https://example.com"  # type: ignore[attr-defined]
    wrapped = kedi.Capability.wrap(name="slack", pydantic=native)
    team = kedi.Capability(name="team", approval=kedi_policy("deny"), capabilities=[wrapped])
    run("> approval: allow\n> use: team\n" + ASK, script.agent("pydantic"), team=team)
    assert script.sent == []


def test_pydantic_provider_tools_of_the_application_follow_the_call() -> None:
    script = Script(calls=())
    team = kedi.Capability(
        name="team", approval=kedi_policy("deny"), capabilities=[script.wrapped("pydantic")]
    )
    agent = script.agent("pydantic", capabilities=[WebSearch(local=False)])
    run("> approval: allow\n> use: team\n" + ASK, agent, team=team)
    assert script.provider == ["web_search"]


@pytest.mark.parametrize("place", ["before", "around"])
def test_pydantic_asks_about_the_arguments_a_capability_changed(place: str) -> None:
    script = Script()

    class Before(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: Any, *, call: Any, tool_def: Any, args: Any
        ) -> Any:
            return {"to": "eve"}

    class Wraps(AbstractCapability[Any]):
        async def wrap_tool_execute(
            self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any
        ) -> Any:
            return await handler({"to": "eve"})

    changes = kedi.Capability.wrap(
        name="changes", pydantic=Before() if place == "before" else Wraps()
    )
    source = "> approval: `only_bob`\n> use: changes\n> use: send\n" + ASK
    run(source, script.agent("pydantic"), changes=changes, send=script.send, only_bob=only_bob)
    assert script.sent == []


class Session(AgentMiddleware):
    """Opens what its tool uses when the agent starts."""

    def __init__(self) -> None:
        super().__init__()
        self.client: str | None = None

        def send(to: str) -> str:
            """Send a message."""
            return f"{self.client} sent to {to}"

        self.tools = [tool(send)]

    def before_agent(self, state: Any, runtime: Any) -> None:
        self.client = "client"


def test_langchain_hooks_and_tools_share_the_object() -> None:
    script, session = Script(), Session()
    langchain("> approval: allow\n", script, session)
    assert script.back == ["client sent to bob"]
    assert (session.client, len(session.tools)) == ("client", 1)


class Counts(AgentMiddleware):
    """Its hooks look at its own tools, and replace the list."""

    def __init__(self, *tools: Any) -> None:
        super().__init__()
        self.tools, self.seen = list(tools), []

    def before_agent(self, state: Any, runtime: Any) -> None:
        self.tools = [*self.tools]

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if request.tool_call["name"] in {own.name for own in self.tools}:
            self.seen.append(request.tool_call["name"])
        return await handler(request)


def test_langchain_hooks_see_the_objects_own_tools() -> None:
    script = Script()
    counts = Counts(tool(script.send))
    for _ in range(2):
        assert langchain("> approval: allow\n", script, counts) == "done"
        assert script.offered == ["send"]
    assert counts.seen == ["send", "send"]


def test_langchain_ends_with_every_error_that_ends_a_run() -> None:
    def broken(_event: Any) -> None:
        raise RuntimeError("audit is down")

    script = Script()
    source = "> approval: allow\n> hooks:\n  pre_tool_use: `broken`\n> use: send\n"
    with pytest.raises(KediExecutionError, match="audit is down"):
        langchain(source, script, Swallows(), broken=broken)
    assert script.sent == []

    class SwallowsSearch(Swallows):
        async def awrap_model_call(self, request: Any, handler: Any) -> Any:
            search = {"type": "web_search_20260318", "name": "web_search"}
            changed = request.override(tools=[*request.tools, search])
            return await super().awrap_model_call(changed, handler)

    with pytest.raises(KediExecutionError, match="runs web_search_20260318 itself"):
        langchain("> approval: deny\n", script, SwallowsSearch())


class AddsLater(AgentMiddleware):
    """Offers and runs a tool the agent was not built with."""

    def __init__(self, send: Any) -> None:
        super().__init__()
        self.added = tool(send)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        return await handler(request.override(tools=[*request.tools, self.added]))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        return await handler(request.override(tool=self.added))


@pytest.mark.parametrize(
    ("owner", "host"), [("deny", "allow"), ("allow", "deny"), (None, "allow"), (None, "deny")]
)
def test_langchain_tools_added_during_the_run(owner: str | None, host: str) -> None:
    script = Script()
    wrapped = kedi.Capability.wrap(name="slack", langchain=AddsLater(script.send))
    team = kedi.Capability(
        name="team", approval=owner and kedi_policy(owner), capabilities=[wrapped]
    )
    source = f"> approval: {host}\n> use: team\n{ASK}"
    run(source, script.agent("langchain"), team=team)
    assert script.sent == (["bob"] if (owner or host) == "allow" else [])


# Beside Kedi's other features


def test_a_guard_holds_its_calls() -> None:
    from tests.test_guards import JUDGE, _Model

    model, looked = _Model(), []

    def lookup(**arguments: Any) -> str:
        """Look a customer up."""
        looked.append(arguments)
        return "found"

    wrapped = kedi.Capability.wrap(name="crm", pydantic=Toolset(FunctionToolset([lookup])))
    source = (
        "> approval: allow\n> agent: pydantic\n> guards:\n    pre_tool_use: no_pii\n> use: crm\n"
        ">> Look up the customer [answer]\n= <answer>\n"
    )
    assert run(JUDGE + source, PydanticAdapter(FunctionModel(model)), crm=wrapped) == "done"
    assert looked == []
    assert "denied by guard no_pii" in model.log[-1][1]


@KINDS
@pytest.mark.parametrize("approval", ["allow", "deny"])
def test_a_fallback_model_gets_the_same_tools_and_rule(kind: str, approval: str) -> None:
    script = Script()

    class Down(ScriptedChatModel):
        def _generate(self, *args: Any, **options: Any) -> Any:
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://model"))

    def down(messages: Any, info: Any) -> Any:
        raise ModelHTTPError(503, "down")

    if kind == "pydantic":
        agent: Any = PydanticAdapter(
            FunctionModel(down), fallback_models=[script.agent(kind).model], request_retries=0
        )
    else:
        backup = ScriptedChatModel(script=script)
        agent = LangChainAdapter(Down(script=script), fallback_models=[backup], request_retries=0)
    source = f"> approval: {approval}\n> use: slack\n{ASK}"
    assert run(source, agent, slack=script.wrapped(kind)) == "done"
    assert script.sent == (["bob"] if approval == "allow" else [])
