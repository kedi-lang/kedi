import asyncio

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter import PydanticAdapter
from kedi.candidates import span_trace
from kedi.lang import compile_program, parse_program

TARGET = "kedi:group:main:solve.t"


@pytest.mark.parametrize("helper", ["= get [word]", "[a] = get [word]\n  = <a>"])
def test_substitution_uses_its_own_model(monkeypatch, helper):
    seen = []

    def model(name):
        async def respond(messages, info):
            seen.append(name)
            (tool,) = info.output_tools
            (field,) = tool.parameters_json_schema["properties"]
            return ModelResponse(parts=[ToolCallPart(tool.name, {field: "hello"})])

        return FunctionModel(respond)

    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: model(name)
    )
    program = parse_program(f"""@inner():
  {helper}
@solve():
  > optimize: t:
    >> Say <inner()> [result]
  = <result>
= <solve()>
""")
    rt = compile_program(program, adapter=PydanticAdapter(model("ordinary")))
    try:
        with span_trace(TARGET, model="OVERRIDE") as trace:
            assert rt.run_main() == "hello"
        assert seen == ["ordinary", "OVERRIDE"]
        (call,) = trace.calls
        assert "Say get hello" in call.prompt
    finally:
        asyncio.run(rt.aclose())


@pytest.mark.parametrize("deny", [False, True])
def test_trace_uses_only_the_submitted_prompt(deny):
    from kedi.agent_adapter.hooks import UserPromptSubmitDecision

    seen = []

    async def respond(messages, info):
        seen.append(str(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"result": "ok"})])

    adapter = PydanticAdapter(FunctionModel(respond))

    @adapter.on("user_prompt_submit")
    def redact(event):
        if deny:
            return UserPromptSubmitDecision.deny("blocked by policy")
        return UserPromptSubmitDecision.edit(event.content.replace("SECRET", "REDACTED"))

    rt = compile_program(
        parse_program("""@solve(x):
  > optimize: t:
    >> Say <x> [result]
  = <result>
= <solve("SECRET")>
"""),
        adapter=adapter,
    )
    try:
        with span_trace(TARGET) as trace:
            if deny:
                with pytest.raises(Exception, match="blocked by policy"):
                    rt.run_main()
            else:
                assert rt.run_main() == "ok"
        (call,) = trace.calls
        assert "SECRET" not in repr(call)
        if deny:
            assert not seen and not call.prompt and "blocked by policy" in call.error
        else:
            assert "REDACTED" in seen[0] and "REDACTED" in call.prompt
    finally:
        asyncio.run(rt.aclose())


def test_tool_procedure_does_not_inherit_target_request(monkeypatch):
    seen = []

    def model(name):
        async def respond(messages, info):
            seen.append(name)
            if len(seen) == 1:
                return ModelResponse(parts=[ToolCallPart("inner", {})])
            (tool,) = info.output_tools
            (field,) = tool.parameters_json_schema["properties"]
            return ModelResponse(parts=[ToolCallPart(tool.name, {field: "hello"})])

        return FunctionModel(respond)

    monkeypatch.setattr(
        PydanticAdapter, "_resolve_model", lambda self, name, package_model=None: model(name)
    )
    program = parse_program("""@inner():
  = Private [word]
@solve():
  > approval: allow
  > use: inner
  > optimize: t:
    >> Say [result]
  = <result>
= <solve()>
""")
    rt = compile_program(program, agent=PydanticAdapter(model("ordinary")))
    try:
        with span_trace(TARGET, model="OVERRIDE") as trace:
            assert rt.run_main() == "hello"
        assert seen == ["OVERRIDE", "ordinary", "OVERRIDE"]
        (call,) = trace.calls
        assert "Say [result]" in call.prompt
        assert "Private" not in repr(call)
    finally:
        asyncio.run(rt.aclose())
