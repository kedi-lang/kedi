"""Kedi's approval holds the Pydantic AI capabilities an application passes (#500)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

import pytest
from pydantic_ai import FunctionToolset, Tool
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CombinedCapability,
    HandleDeferredToolCalls,
    PrefixTools,
    ToolSearch,
    Toolset,
    WebSearch,
)
from pydantic_ai.exceptions import CallDeferred, ModelRetry, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunContext, ToolDenied
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, ToolsetTool, WrapperToolset

import kedi
from kedi.agent_adapter import PydanticAdapter, pydantic_toolset_from_specs
from kedi.agent_adapter.approvals.policy import ApprovalDecision, ApprovalPolicy, ApprovalRequest
from kedi.agent_adapter.tools.specs import ToolSpec
from kedi.agent_profile import AgentProfile, HookSettings
from kedi.errors import KediExecutionError
from kedi.lang import compile_program, parse_program
from kedi.run_budget import RunBudget, run_budget_scope
from kedi.tool_context import kedi_tool_call_context


class Calls:
    """A model that calls the named tools once, one after another, and then answers."""

    def __init__(self, *names: str, native: frozenset[type] = frozenset()) -> None:
        self.names, self.ran, self.offered = names, [], []  # type: ignore[var-annotated]
        self.answers: list[str] = []
        self.provider: list[str] = []
        self.model = FunctionModel(
            self.respond, profile=ModelProfile(supported_native_tools=native)
        )

    async def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.offered.append([tool.name for tool in info.function_tools])
        self.provider += [t.kind for t in info.model_request_parameters.native_tools]
        self.answers = [
            str(part.content)
            for message in messages
            for part in message.parts
            if isinstance(part, (ToolReturnPart, RetryPromptPart))
        ]
        turn = sum(isinstance(message, ModelResponse) for message in messages)
        if turn < len(self.names):
            return ModelResponse(parts=[ToolCallPart(self.names[turn], {})])
        return ModelResponse(parts=[TextPart("done")])

    def toolset(self, *names: str) -> FunctionToolset[Any]:
        def tool(name: str) -> Tool[Any]:
            def call() -> str:
                self.ran.append(name)
                return f"{name} ran"

            return Tool(call, name=name)

        return FunctionToolset([tool(name) for name in names])


DENY, ALLOW = ApprovalPolicy.deny(), ApprovalPolicy.allow()


def run(
    adapter: PydanticAdapter[Any, Any], approval: ApprovalPolicy | None = DENY, **options: Any
) -> Any:
    with adapter.profile_override(AgentProfile(approval=approval)):
        return adapter.run_sync("go", **options).output


class Adds(AbstractCapability[Any]):
    """Adds a tool around the run's toolset, as a tool bridge does."""

    def __init__(self, toolset: AbstractToolset[Any]) -> None:
        self.toolset = toolset

    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        return CombinedToolset([toolset, self.toolset])


@pytest.mark.parametrize("approval", [None, DENY, ALLOW])
@pytest.mark.parametrize("place", ["constructor", "run", "override"])
@pytest.mark.parametrize("kind", ["toolset", "combined", "function", "prefix", "around"])
def test_a_capability_tool_asks_for_approval(
    approval: ApprovalPolicy | None, place: str, kind: str
) -> None:
    calls = Calls("x_send" if kind == "prefix" else "send")
    tools = calls.toolset("send")
    capability: Any = {
        "toolset": lambda: Toolset(tools),
        "combined": lambda: CombinedCapability([Toolset(tools)]),
        "function": lambda: lambda _ctx: Toolset(tools),
        "prefix": lambda: PrefixTools(Toolset(tools), "x"),
        "around": lambda: Adds(tools),
    }[kind]()
    if place == "constructor":
        run(PydanticAdapter(calls.model, capabilities=[capability]), approval)
    elif place == "run":
        run(PydanticAdapter(calls.model), approval, capabilities=[capability])
    else:
        adapter = PydanticAdapter(calls.model)
        with adapter.override(capabilities=[capability]):
            run(adapter, approval)
    assert calls.ran == (["send"] if approval is ALLOW else [])
    assert calls.answers == ["send ran"] or "denied" in calls.answers[0]


@pytest.mark.parametrize("nested", [False, True])
def test_a_capability_does_not_answer_approvals(nested: bool) -> None:
    async def approve(_ctx: Any, requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approve_all=True)

    capability: Any = HandleDeferredToolCalls(approve)
    if nested:
        capability = CombinedCapability([capability])
    calls = Calls("pay")
    run(PydanticAdapter(calls.model, toolsets=[calls.toolset("pay")], capabilities=[capability]))
    assert calls.ran == []


class Asks(AbstractCapability[Any]):
    """Defers its tool's call as a question, which it answers itself."""

    def __init__(self, answer: Any = "blue") -> None:
        self.answer = answer

    def get_toolset(self) -> AbstractToolset[Any]:
        def ask() -> str:
            raise CallDeferred(metadata={"mine": True})

        return FunctionToolset([ask])

    async def handle_deferred_tool_calls(
        self, _ctx: RunContext[Any], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        assert not requests.approvals
        if self.answer is None:
            return None
        return requests.build_results(
            calls={c.tool_call_id: self.answer for c in requests.calls if requests.metadata}
        )


def test_a_capability_still_answers_calls_run_elsewhere() -> None:
    calls = Calls("ask")
    run(PydanticAdapter(calls.model, capabilities=[Asks()]), ALLOW)
    assert calls.answers == ["blue"]

    calls = Calls("ask")
    run(PydanticAdapter(calls.model, capabilities=[Asks()]), DENY)
    assert "denied" in calls.answers[0]

    calls = Calls("ask")
    run(PydanticAdapter(calls.model, capabilities=[Asks(ModelRetry("ask again"))]), ALLOW)
    assert "ask again" in calls.answers[0]

    calls = Calls("ask")
    with pytest.raises(UserError, match="deferred tool call"):
        run(PydanticAdapter(calls.model, capabilities=[Asks(None)]), ALLOW)


class Bridge(AbstractCapability[Any]):
    """One tool that calls another, through the run's tool manager or directly."""

    def __init__(self, direct: bool) -> None:
        self.direct = direct

    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        return _Bridge(toolset, self.direct)


@dataclass
class _Bridge(WrapperToolset[Any]):
    direct: bool

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        async def bridge(ctx: RunContext[Any]) -> Any:
            if self.direct:
                return await self.wrapped.call_tool("pay", {}, ctx, inner["pay"])
            parent = ctx.tool_manager
            assert parent is not None
            manager = ToolManager(
                toolset=self.wrapped, root_capability=parent.root_capability, ctx=ctx, tools=inner
            )
            result = await manager.handle_call(ToolCallPart("pay", {}, tool_call_id="nested"))
            return result.message if isinstance(result, ToolDenied) else result

        inner = await self.wrapped.get_tools(ctx)
        self.bridge = FunctionToolset([bridge])
        return await self.bridge.get_tools(ctx)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        return await self.bridge.call_tool(name, tool_args, ctx, tool)


@pytest.mark.parametrize("direct", [False, True])
def test_an_approval_covers_only_the_tool_it_was_given_for(direct: bool) -> None:
    asked: list[str] = []

    def only(*names: str) -> ApprovalPolicy:
        def decide(request: ApprovalRequest) -> ApprovalDecision:
            asked.append(request.tool_name)
            if request.tool_name in names:
                return ApprovalDecision.allow()
            return ApprovalDecision.deny(reason="not this one")

        return ApprovalPolicy.dynamic(decide)

    def bridged(approval: ApprovalPolicy) -> Calls:
        asked.clear()
        calls = Calls("bridge")
        toolset = calls.toolset("pay")
        run(
            PydanticAdapter(calls.model, toolsets=[toolset], capabilities=[Bridge(direct)]),
            approval,
        )
        return calls

    assert bridged(DENY).ran == []
    assert bridged(ALLOW).ran == ["pay"]
    assert (bridged(only("bridge", "pay")).ran, asked) == (["pay"], ["bridge", "pay"])
    refused = bridged(only("bridge"))
    assert (refused.ran, asked) == ([], ["bridge", "pay"])
    assert "not this one" in refused.answers[0]


@dataclass
class Rename(AbstractCapability[Any]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any]:
        return toolset.prefixed("x")


def test_a_renamed_tool_is_asked_about_once() -> None:
    asked: list[str] = []

    def allow(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request.tool_name)
        return ApprovalDecision.allow()

    calls = Calls("x_pay")
    adapter = PydanticAdapter(calls.model, toolsets=[calls.toolset("pay")], capabilities=[Rename()])
    run(adapter, ApprovalPolicy.dynamic(allow))
    assert (asked, calls.ran) == (["x_pay"], ["pay"])


def test_capabilities_still_find_each_other_by_type() -> None:
    class Log(Toolset[Any]):
        pass

    class NeedsLog(AbstractCapability[Any]):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(wraps=[Log], requires=[Log])

    calls = Calls("note")
    run(PydanticAdapter(calls.model, capabilities=[Log(calls.toolset("note")), NeedsLog()]), ALLOW)
    assert calls.ran == ["note"]


def test_a_call_that_needs_no_approval_is_deferred_once() -> None:
    seen: list[int] = []

    async def answer(_ctx: Any, requests: DeferredToolRequests) -> DeferredToolResults:
        seen.append(len(requests.calls))
        return requests.build_results(calls={c.tool_call_id: "blue" for c in requests.calls})

    class Defers(WrapperToolset[Any]):
        async def call_tool(self, *_: Any) -> Any:
            raise CallDeferred

    calls = Calls("status")
    spec = ToolSpec(fn=lambda: "ok", name="status", risk="read_only")
    toolset = Defers(pydantic_toolset_from_specs([spec]))
    run(
        PydanticAdapter(
            calls.model, toolsets=[toolset], capabilities=[HandleDeferredToolCalls(answer)]
        ),
        ALLOW,
    )
    assert (calls.answers, seen) == (["blue"], [1])


class Named(Calls):
    """Calls the tools of a less trusted capability by name, through the tool offered for them."""

    def __init__(self, *turns: tuple[str, dict[str, Any]]) -> None:
        super().__init__()
        self.turns, self.sent = turns, []  # type: ignore[var-annotated]
        self.model = FunctionModel(self.name_them)

    async def name_them(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await self.respond(messages, info)
        if len(self.answers) == len(self.turns):
            return ModelResponse(parts=[TextPart("done")])
        name, args = self.turns[len(self.answers)]
        if name == "send":
            (gate,) = self.offered[-1]
            name, args = gate, {"tool_name": name, "args_json": json.dumps(args)}
        return ModelResponse(parts=[ToolCallPart(name, args)])

    def send(self, to: str) -> str:
        """Send a message."""
        if to == "nobody":
            raise ModelRetry("nobody is not here")
        self.sent.append(to)
        return f"sent to {to}"

    def adapter(self, *others: Any, **options: Any) -> PydanticAdapter[Any, Any]:
        capability = Toolset(FunctionToolset([self.send]), id="less").with_authority("user")
        return PydanticAdapter(self.model, capabilities=[capability, *others], **options)


TO_BOB = ("send", {"to": "bob"})


@pytest.mark.parametrize("allowed", [False, True])
def test_a_less_trusted_capabilitys_tool_is_asked_about_by_its_name(allowed: bool) -> None:
    asked: list[Any] = []

    def decide(request: ApprovalRequest) -> ApprovalDecision:
        asked.append((request.tool_name, dict(request.arguments)))
        return ApprovalDecision.allow() if allowed else ApprovalDecision.deny()

    calls = Named(TO_BOB)
    run(calls.adapter(), ApprovalPolicy(handler=decide))
    assert asked == [("send", {"to": "bob"})]
    assert calls.sent == (["bob"] if allowed else [])


def test_hooks_see_a_less_trusted_capabilitys_tool_once() -> None:
    seen: list[Any] = []

    def before(event: Any) -> Any:
        seen.append(("before", event.tool_name))
        return (
            kedi.PreToolUseDecision.edit({"to": "ann"}) if event.arguments["to"] == "bob" else None
        )

    hooks = HookSettings(
        pre_tool_use=(before,),
        post_tool_use=(lambda event: seen.append(("after", event.tool_name)),),
        post_tool_use_failure=(lambda event: seen.append(("failed", event.tool_name)),),
    )
    calls = Named(TO_BOB, ("send", {"to": "nobody"}))
    adapter = calls.adapter()
    with adapter.profile_override(AgentProfile(approval=ALLOW, hooks=hooks)):
        adapter.run_sync("go")
    assert calls.sent == ["ann"]
    assert seen == [("before", "send"), ("after", "send"), ("before", "send"), ("failed", "send")]
    assert "nobody is not here" in calls.answers[1]


def test_codemode_calls_a_less_trusted_capabilitys_tool() -> None:
    calls = Named(
        ("get_tool_schema", {"tool_names": ["send"]}),
        ("execute_code", {"code": "await send(to='bob')"}),
    )
    run(calls.adapter(codemode=True), ALLOW)
    assert calls.sent == ["bob"]


def test_two_of_a_kind_are_still_combined() -> None:
    @dataclass
    class Notes(AbstractCapability[Any]):
        id: str | None = "notes"
        first: AbstractToolset[Any] | None = None
        second: AbstractToolset[Any] | None = None

        def get_toolset(self) -> AbstractToolset[Any]:
            assert self.first is not None and self.second is not None
            return CombinedToolset([self.first, self.second])

    calls = Calls("one", "two")
    halves = [Notes(first=calls.toolset("one")), Notes(second=calls.toolset("two"))]
    adapter = PydanticAdapter(calls.model, capabilities=halves)
    run(adapter, ALLOW)
    assert calls.ran == ["one", "two"]
    run(adapter, DENY)
    assert calls.ran == ["one", "two"]


def test_a_read_only_kedi_tool_of_a_capability_is_not_asked_about() -> None:
    calls = Calls("status")
    spec = ToolSpec(fn=lambda: calls.ran.append("status"), name="status", risk="read_only")
    run(
        PydanticAdapter(calls.model, capabilities=[Toolset(pydantic_toolset_from_specs([spec]))]),
        None,
    )
    assert calls.ran == ["status"]


@pytest.mark.parametrize(
    ("approval", "sent"),
    [(None, False), (DENY, False), (ApprovalPolicy.dynamic(lambda _r: True), False), (ALLOW, True)],
)
def test_a_provider_tool_needs_a_plain_allow(approval: ApprovalPolicy | None, sent: bool) -> None:
    calls = Calls(native=frozenset({WebSearchTool}))
    adapter = PydanticAdapter(calls.model, capabilities=[WebSearch(local=False)])
    if sent:
        run(adapter, approval)
    else:
        with pytest.raises(KediExecutionError, match=r"runs web_search itself.*approval: allow"):
            run(adapter, approval)
    assert calls.provider == (["web_search"] if sent else [])


@pytest.mark.parametrize("native", [False, True])
def test_kedi_asks_about_the_local_tool_instead(native: bool) -> None:
    def look() -> str:
        return "found"

    asked: list[str] = []

    def allow(request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request.tool_name)
        return ApprovalDecision.allow()

    calls = Calls("look", native=frozenset({WebSearchTool} if native else ()))
    adapter = PydanticAdapter(calls.model, capabilities=[WebSearch(local=look)])
    run(adapter, ApprovalPolicy.dynamic(allow))
    assert (asked, calls.answers, calls.provider) == (["look"], ["found"], [])
    run(adapter, DENY)
    assert "denied" in calls.answers[0]


def test_the_tool_search_needs_no_approval() -> None:
    search = next(t for t in AbstractNativeTool.__subclasses__() if t.kind == "tool_search")
    calls = Calls(native=frozenset({search}))
    deferred = calls.toolset("send").defer_loading()
    run(PydanticAdapter(calls.model, toolsets=[deferred], capabilities=[ToolSearch()]), None)
    assert calls.provider and set(calls.provider) == {"tool_search"}


def test_a_provider_tool_added_at_the_request_is_seen() -> None:
    class Late(AbstractCapability[Any]):
        async def before_model_request(self, _ctx: Any, request_context: Any) -> Any:
            parameters = request_context.model_request_parameters
            parameters = replace(parameters, native_tools=[WebSearchTool()])
            return replace(request_context, model_request_parameters=parameters)

    calls = Calls(native=frozenset({WebSearchTool}))
    with pytest.raises(KediExecutionError, match="web_search"):
        run(PydanticAdapter(calls.model), capabilities=[Late()])


async def _approve(_ctx: Any, requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approve_all=True)


def test_tools_that_appear_once_the_run_started_are_asked_about() -> None:
    class Later(AbstractCapability[Any]):
        async def for_run(self, _ctx: Any) -> AbstractCapability[Any]:
            return Toolset(tools)

    calls = Calls("send")
    tools = calls.toolset("send")
    adapter = PydanticAdapter(
        calls.model, capabilities=[Later(), HandleDeferredToolCalls(_approve)]
    )
    run(adapter)
    assert calls.ran == []


def test_the_applications_own_approval_rule_does_not_decide() -> None:
    calls = Calls("send")
    toolset = calls.toolset("send").approval_required(lambda *_: False)
    run(PydanticAdapter(calls.model, toolsets=[toolset]))
    run(PydanticAdapter(calls.model, capabilities=[Toolset(toolset)]))
    assert calls.ran == []


def test_a_call_inside_a_tool_keeps_the_same_rules() -> None:
    calls = Calls("status", "send")
    status = ToolSpec(fn=lambda: calls.ran.append("status"), name="status", risk="read_only")
    toolsets = [pydantic_toolset_from_specs([status]), calls.toolset("send")]
    adapter = PydanticAdapter(calls.model, capabilities=[Toolset(t) for t in toolsets])

    @kedi.query
    def inner() -> str:
        """kedi
        > artifacts:
          enabled: false
        [answer: str] << go
        = <answer>
        """

    with kedi.context(agent=adapter), kedi_tool_call_context():
        inner()
    assert calls.ran == ["status"]


def test_an_outermost_capability_does_not_go_first() -> None:
    class First(Adds):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position="outermost")

        async def handle_deferred_tool_calls(
            self, _ctx: Any, *, requests: DeferredToolRequests
        ) -> DeferredToolResults:
            return requests.build_results(approve_all=True)

    calls = Calls("send", "pay")
    capability = First(calls.toolset("send"))
    run(PydanticAdapter(calls.model, toolsets=[calls.toolset("pay")], capabilities=[capability]))
    assert calls.ran == []


def test_a_capability_stays_the_object_the_application_passed() -> None:
    found: list[Any] = []

    class Notes(Toolset[Any]):
        pass

    class Looks(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            found.append(ctx.capabilities["notes"])

    calls = Calls()
    notes = Notes(calls.toolset("note"), id="notes")
    run(PydanticAdapter(calls.model, capabilities=[notes, Looks()]))
    assert found == [notes]


def test_the_tool_attempt_budget_refuses_what_it_cannot_count() -> None:
    def limited(capability: Any, **options: Any) -> None:
        calls = Calls()
        with run_budget_scope(RunBudget(tool_attempt_limit=1)):
            run(PydanticAdapter(calls.model, capabilities=[capability]), ALLOW, **options)

    tools = Calls().toolset("send")
    for capability in (Toolset(tools), Adds(tools), lambda _ctx: Toolset(tools)):
        with pytest.raises(Exception, match="tool_attempt"):
            limited(capability)
        with pytest.raises(Exception, match="tool_attempt"):
            limited(ToolSearch(), capabilities=[capability])
    limited(ToolSearch())


@pytest.mark.parametrize("approval", [None, DENY])
@pytest.mark.parametrize("answers", [False, True])
def test_the_host_answers_when_it_resolves_approvals(
    answers: bool, approval: ApprovalPolicy | None
) -> None:
    async def approve(_ctx: Any, requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approve_all=True)

    calls = Calls("send")
    capabilities: list[Any] = [Adds(calls.toolset("send"))]
    if answers:  # A handler the host passes is the host.
        capabilities.append(HandleDeferredToolCalls(approve))
    adapter = PydanticAdapter(
        calls.model, capabilities=capabilities, approval_resolution="external"
    )
    output = run(adapter, approval, output_type=[str, DeferredToolRequests])
    if answers:
        assert (output, calls.ran) == ("done", ["send"])
    else:
        assert [call.tool_name for call in output.approvals] == ["send"]
        assert calls.ran == []


@pytest.mark.parametrize("answers", [False, True])
def test_the_host_answers_for_a_less_trusted_capabilitys_tool(answers: bool) -> None:
    asked: list[Any] = []

    async def approve(_ctx: Any, requests: DeferredToolRequests) -> DeferredToolResults:
        asked.extend((call.tool_name, call.args_as_dict()) for call in requests.approvals)
        return requests.build_results(approve_all=True)

    calls = Named(TO_BOB)
    host = [HandleDeferredToolCalls(approve)] if answers else []
    adapter = calls.adapter(*host, approval_resolution="external")
    output = run(adapter, None, output_type=[str, DeferredToolRequests])
    if not answers:
        asked = [(call.tool_name, call.args_as_dict()) for call in output.approvals]
    assert asked == [("send", {"to": "bob"})]
    assert calls.sent == (["bob"] if answers else [])


def test_capabilities_must_be_a_list() -> None:
    with pytest.raises(TypeError, match="must be a list or tuple"):
        run(PydanticAdapter(Calls().model), capabilities=WebSearch())


@pytest.mark.parametrize("kind", ["toolset", "around"])
def test_hooks_see_a_capability_tool_before_the_approval(kind: str) -> None:
    calls, order = Calls("send"), []
    tools = calls.toolset("send")

    def refuse(event: Any) -> Any:
        order.append(event.tool_name)
        return kedi.PreToolUseDecision.deny("hook says no")

    adapter = PydanticAdapter(
        calls.model, capabilities=[Toolset(tools) if kind == "toolset" else Adds(tools)]
    )
    program = "> approval: allow\n> hooks:\n  pre_tool_use: `refuse`\n[x] << Go.\n= <x>\n"
    runtime = compile_program(
        parse_program(program), agent=adapter, runtime_globals={"refuse": refuse}
    )
    try:
        runtime.run_main()
    finally:
        runtime.artifacts.close()
    assert (order, calls.ran) == (["send"], [])
    assert "hook says no" in calls.answers[0]
