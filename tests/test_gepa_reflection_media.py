"""Check the actual prompts GEPA sends to the reflection model."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.lang import compile_program, parse_program
from kedi.media import Image
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.gepa import GEPAOptimizer
from kedi.optimization.services import MetricFactory
from kedi.reporter import NullReporter


def _adapter(framework, selected):
    async def answer(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"best": selected})])

    if framework == "pydantic":
        return PydanticAdapter(FunctionModel(answer))

    class Chat(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    message = AIMessage(
        content="", tool_calls=[{"name": "final_result", "args": {"best": selected}, "id": "1"}]
    )
    chat = Chat(responses=[message])
    chat.profile = {"image_url_inputs": True}
    return LangChainAdapter(chat)


def _reflect(monkeypatch, framework, annotation, selected, expression, prelude=""):
    prompts = []

    def reflect(*, prompt):
        prompts.append(prompt)
        return "```improve```"

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    program = parse_program(f"""```
from collections import deque
from pydantic import BaseModel, Field, computed_field
from kedi.media import Image
{prelude}
```
@pick(photo: Image) -> {annotation}:
  > optimize: choose:
    >> Select from <<photo>> as [best: {annotation}]
  = `best`
@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `{expression}`
""")
    rt = compile_program(program, adapter=_adapter(framework, selected))
    try:
        proc = program.procedures[0]
        metric = MetricFactory(rt).create_metric(program.evals[0].metrics[0], proc, "rows")
        config = OptimizerConfig(
            max_metric_calls=3, reflection_minibatch_size=1, reflection_model="fake"
        )
        optimizer = GEPAOptimizer(config, rt, reporter=NullReporter())
        photo = Image.from_url("https://example.com/private.png?token=SECRET#PRIVATE")
        optimizer.optimize_procedure(
            "pick", proc.params, {}, proc.optimize_spans, [(photo, None)], None, metric
        )
        assert prompts
        for prompt in prompts:
            assert (
                "SECRET" not in prompt and "PRIVATE" not in prompt and "private.png" not in prompt
            )
        return prompts
    finally:
        asyncio.run(rt.aclose())


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_deque_of_images_in_reflection(monkeypatch, framework):
    for prompt in _reflect(
        monkeypatch, framework, "deque[Image]", ["photo"], "len(pick(rows)) >= 2"
    ):
        outputs = prompt.split("## Generated Outputs")[1].split("## Feedback")[0]
        assert "image/png" in outputs


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_computed_image_in_reflection(monkeypatch, framework):
    prelude = """
class Selection(BaseModel):
    photos: list[Image] = Field(repr=False)

    @computed_field
    @property
    def cover(self) -> Image:
        return self.photos[0]
"""
    for prompt in _reflect(
        monkeypatch,
        framework,
        "Selection",
        {"photos": ["photo"]},
        "len(pick(rows).photos) >= 2",
        prelude,
    ):
        outputs = prompt.split("## Generated Outputs")[1].split("## Feedback")[0]
        assert "cover" in outputs and "image/png" in outputs


def test_metric_feedback_walks_values_before_conversion(monkeypatch):
    prelude = """
class Private:
    def __repr__(self):
        raise AssertionError("must not render opaque values")
"""
    for prompt in _reflect(
        monkeypatch, "pydantic", "Image", "photo", "(0, [pick(rows), Private()])", prelude
    ):
        feedback = prompt.split("## Feedback")[1]
        assert "image/png" in feedback and "Private" in feedback
        assert "must not render" not in feedback


def test_trace_rebuilds_records_and_containers_without_their_repr():
    from collections import UserDict, UserList
    from dataclasses import dataclass

    from kedi.candidates import trace_value

    class Private:
        def __repr__(self):
            raise AssertionError("must not render opaque values")

    @dataclass
    class Record:
        items: object

    record = Record(UserDict({1: UserList([1, None, True, {Private()}])}))
    assert trace_value(record) == {"items": {1: [1, None, True, ["Private"]]}}


@pytest.mark.parametrize("framework", ["pydantic", "langchain"])
def test_validation_feedback_in_reflection_has_no_input(monkeypatch, framework):
    prelude = """
class Selection(BaseModel):
    photos: list[Image] = Field(min_length=2)
"""
    for prompt in _reflect(
        monkeypatch,
        framework,
        "list[Image]",
        ["photo"],
        "Selection(photos=pick(rows)) is None",
        prelude,
    ):
        feedback = prompt.split("## Feedback")[1]
        assert "photos" in feedback and "too_short" in feedback
        assert "at least 2" in feedback and "input_value" not in feedback


def test_metric_error_replaces_url_and_detached_credentials(monkeypatch):
    prelude = """
def check(photo):
    raise ValueError(f"图片{photo.url}无法读取 (token=SECRET) #PRIVATE")
"""
    for prompt in _reflect(monkeypatch, "pydantic", "Image", "photo", "check(pick(rows))", prelude):
        feedback = prompt.split("## Feedback")[1]
        assert "图片" in feedback and "无法读取" in feedback


def test_reflection_preserves_non_media_links(monkeypatch):
    from tests.optimization_helpers import make_optimize_span

    message = "Expected 'https://docs.example/#setup',got='install' — see https://docs.example/search?q=setup&lang=en."
    prompts = []

    def reflect(*, prompt):
        prompts.append(prompt)
        return "```improve```"

    def metric(value, expected):
        raise ValueError(message)

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    optimizer = GEPAOptimizer(
        OptimizerConfig(max_metric_calls=3, reflection_minibatch_size=1, reflection_model="fake"),
        reporter=NullReporter(),
    )
    optimizer.optimize_procedure(
        "pick", ["x"], {}, [make_optimize_span()], [(1, None)], None, metric
    )
    assert prompts
    for prompt in prompts:
        assert message in prompt.split("## Feedback")[1]


def test_only_row_media_urls_are_replaced(monkeypatch):
    prelude = """
def check(photo):
    raise ValueError(f"Expected 'https://docs.example/#setup',got='install' while checking {photo.url}")
"""
    for prompt in _reflect(monkeypatch, "pydantic", "Image", "photo", "check(pick(rows))", prelude):
        feedback = prompt.split("## Feedback")[1]
        assert "Expected 'https://docs.example/#setup',got='install'" in feedback
