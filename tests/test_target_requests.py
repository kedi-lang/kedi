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
