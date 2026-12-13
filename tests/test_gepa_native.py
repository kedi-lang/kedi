"""Native GEPA evaluates the same metric and model calls as normal Kedi."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from gepa.core.state import GEPAState
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.execution import use_async_owner_loop
from kedi.agent_adapter.invocation import InvocationUsage, report_invocation
from kedi.candidates import candidate_prefix
from kedi.lang import compile_program, parse_program
from kedi.optimization.config import OptimizerConfig
from kedi.optimization.gepa import GEPAOptimizer
from kedi.optimization.gepa_adapter import KediGEPAAdapter
from kedi.optimization.reflection import build_reflection_lm
from kedi.optimization.services import MetricFactory
from kedi.optimization.utils import span_to_instruction
from kedi.reporter import NullReporter
from tests.gepa_fakes import Recorder, install_reflector
from tests.optimization_helpers import make_optimize_span

SOURCE = """@pick(n: int) -> int:
  > optimize: choose:
    >> Choose for <n> [value: int]
  = `value`

@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `(pick(rows) == expected, "row " + str(rows))`
"""
KEY = "kedi:group:main:pick.choose"


@pytest.mark.asyncio
async def test_native_batch_runs_once_in_order_and_reflects_errors():
    from pydantic_ai.messages import UserPromptPart

    seen = []
    loop = asyncio.get_running_loop()

    async def answer(messages, info):
        assert asyncio.get_running_loop() is loop
        (user,) = [p for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
        # Metadata can contain the expected value even when the prompt does not.
        user.timestamp = user.timestamp.replace(microsecond=778817)
        seen.append((user.content, info.model_settings))
        if len(seen) == 2:
            raise ValueError("no answer")
        (tool,) = info.output_tools
        return ModelResponse(parts=[ToolCallPart(tool.name, {"value": 5})])

    prog = parse_program(SOURCE)
    proc = prog.procedures[0]
    rt = compile_program(prog, adapter=PydanticAdapter(FunctionModel(answer)))
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], proc, "rows")
    span = proc.optimize_spans[0]
    adapter = KediGEPAAdapter(
        span, KEY, {}, metric, OptimizerConfig(optimizer_model_max_tokens=111), NullReporter()
    )
    candidate = {KEY: "Carefully.\n" + span_to_instruction(span)}
    try:
        with use_async_owner_loop():
            batch = await asyncio.to_thread(
                adapter.evaluate, [(4, 5), (6, 88), (4, 5), (7, 9)], candidate, True
            )
        assert batch.scores == [1, 0, 1, 0]
        assert len(seen) == 4
        for (prompt, settings), n in zip(seen, [4, 6, 4, 7], strict=True):
            assert f"Choose for {n}" in prompt and "88" not in prompt
            assert prompt.count("Carefully.") == 1
            assert settings["max_tokens"] == 111
        records = adapter.make_reflective_dataset(candidate, batch, [KEY])[KEY]
        assert "Choose for 4" in str(records[0]["Inputs"])
        assert "value" in str(records[0]["Generated Outputs"])
        assert "row 4" in records[0]["Feedback"]
        assert "no answer" in records[1]["Generated Outputs"][0]
        assert "no answer" in records[1]["Feedback"]
        assert "Score: 0.0" in records[-1]["Feedback"]
        assert candidate_prefix(KEY, None) is None
    finally:
        await rt.aclose()


def test_missing_span_metric_exception_and_nonfinite_scores():
    def metric(value, expected):
        if value == 0:
            raise RuntimeError("before target")
        return float("nan"), None

    adapter = KediGEPAAdapter(
        make_optimize_span(), KEY, {}, metric, OptimizerConfig(), NullReporter()
    )
    batch = adapter.evaluate([(0, None), (1, None)], {KEY: ""}, True)
    assert batch.scores == [0, 0]
    records = adapter.make_reflective_dataset({}, batch, [KEY])[KEY]
    assert "before target" in records[0]["Feedback"]
    assert "not reached" in str(records[0]["Generated Outputs"])
    assert "Non-finite" in records[1]["Feedback"]
    assert adapter.evaluate([], {KEY: ""}).trajectories is None


@pytest.mark.parametrize("kind", ["pydantic", "langchain", "codex", "claude", "acp", "a2a", "rpc"])
def test_separate_reflector_kind_settings_and_usage(kind, monkeypatch):
    selected = []

    def invoke(*, prompt):
        report_invocation(InvocationUsage(requests=1, total_tokens=11, cost_usd=Decimal("0.02")))
        return "prefix"

    def build(name, model, **kwargs):
        selected.append((name, model, kwargs))
        return SimpleNamespace(invoke_sync=invoke)

    monkeypatch.setattr("kedi.optimization.reflection.build_adapter", build)
    runtime = SimpleNamespace(
        shortname=kind, default_model=lambda: "runtime", tools=["private"], history=["secret"]
    )
    for model in [None, "explicit"]:
        reflection = build_reflection_lm(
            runtime,
            OptimizerConfig(
                reflection_model=model, optimizer_model="target", reflection_model_max_tokens=9000
            ),
            NullReporter(),
        )
        assert selected[-1] == (
            "langchain" if kind == "langchain" else "pydantic",
            model or "runtime",
            {"model_settings": {"max_tokens": 9000}},
        )
        assert reflection.adapter is not runtime
        assert reflection("prompt") == reflection("other") == "prefix"
        assert reflection.calls == 2 and reflection.usage.total_tokens == 22
        assert reflection.usage.cost_usd == Decimal("0.04")
        with pytest.raises(TypeError, match="text prompt"):
            reflection([])
    with pytest.raises(ValueError, match="--optimizer-reflection-model"):
        build_reflection_lm(None, OptimizerConfig(), NullReporter())


def test_reflection_native_models_without_program_instructions():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    seen = []

    async def answer(messages, info):
        seen.append((messages, info))
        return ModelResponse(parts=[TextPart("new prefix")])

    program = PydanticAdapter(FunctionModel(answer), instructions="SECRET")
    reflection = build_reflection_lm(program, OptimizerConfig(), NullReporter())
    assert reflection("improve") == "new prefix"
    messages, info = seen[0]
    assert "SECRET" not in str(messages)
    assert not info.function_tools and info.model_settings["max_tokens"] == 32000
    assert reflection.usage.requests == 1
    chat = FakeListChatModel(responses=["updated"])
    lc = LangChainAdapter(chat)
    other = build_reflection_lm(lc, OptimizerConfig(), NullReporter())
    assert other.adapter is not lc and other.adapter._model is not chat


def test_checkpoint_resume_budget_and_legacy_detection(tmp_path, monkeypatch):
    install_reflector(monkeypatch)
    Recorder.reset()
    source = tmp_path / "p.kedi"
    config = OptimizerConfig(
        reflection_model="mock/reflection", max_metric_calls=3, reflection_minibatch_size=1
    )
    optimizer = GEPAOptimizer(config, None, source, NullReporter())
    span = make_optimize_span("s")

    def run():
        return optimizer.optimize_procedure(
            "p", ["x"], {}, [span], [(1, None)], None, lambda *_: (0.25, "TOO_LOW")
        )

    directory = tmp_path / "p.kedi.gepa" / "p__s"
    with pytest.warns(UserWarning, match="unchanged"):
        assert run() == ({"s": ""}, 0.25)
        first = len(Recorder.reflections)
        assert first > 0
        run()
        assert len(Recorder.reflections) == first
        config.max_metric_calls = 8
        run()
    assert len(Recorder.reflections) > first
    state = GEPAState.load(str(directory))
    state.program_candidates[0] = {"predictor": "old"}
    state.save(str(directory))
    with pytest.raises(ValueError, match="--optimizer-fresh"):
        run()

    def missing(_):
        raise ModuleNotFoundError("dspy")

    monkeypatch.setattr(GEPAState, "load", missing)
    with pytest.raises(ValueError, match="--optimizer-fresh"):
        run()


def test_partial_write_seed_validation_and_final_score(tmp_path, monkeypatch):
    install_reflector(monkeypatch)
    config = OptimizerConfig(max_validation_examples=1, reflection_model="mock/reflection")
    optimizer = GEPAOptimizer(config, None, tmp_path / "p.kedi", NullReporter())
    path = tmp_path / "p.kedi.optimized.json"
    path.write_text('{"other":{"s":"keep"}}')
    spans = [make_optimize_span(name) for name in ("a", "b")]
    spans[0].template_lines[0].optimized_prompt_prefix = "saved"
    rows = [(i, None) for i in range(12)]
    called = []

    def metric(i, _):
        called.append(i)
        assert candidate_prefix("kedi:group:main:p.a", None) == "one"
        return (2 if candidate_prefix("kedi:group:main:p.b", None) else -1), None

    def search(**kwargs):
        (key,) = kwargs["seed_candidate"]
        if key.endswith(".a"):
            assert kwargs["seed_candidate"][key].startswith("saved")
            assert kwargs["valset"] == rows[:3]
            prefix = "one"
        else:
            assert json.loads(path.read_text()) == {"p": {"a": "one"}, "other": {"s": "keep"}}
            prefix = "two"
        return SimpleNamespace(best_candidate={key: prefix})

    monkeypatch.setattr("kedi.optimization.gepa_session.optimize", search)
    assert optimizer.optimize_procedure("p", [], {}, spans, iter(rows), None, metric) == (
        {"a": "one", "b": "two"},
        0.5,
    )
    assert called == list(range(10)) * 2
    assert spans[0].template_lines[0].optimized_prompt_prefix == "saved"

    def missing(**kwargs):
        assert kwargs["valset"] == rows[:1]
        return SimpleNamespace(best_candidate={})

    monkeypatch.setattr("kedi.optimization.gepa_session.optimize", missing)
    with pytest.warns(UserWarning, match="No optimized prompt"):
        assert optimizer.optimize_procedure("p", [], {}, spans, rows, rows, metric) == ({}, 0.0)


def test_image_in_target_is_native_and_reflection_gets_only_summary():
    from pydantic_ai.messages import ImageUrl, UserPromptPart

    seen = []

    async def answer(messages, info):
        for message in messages:
            for part in message.parts:
                if isinstance(part, UserPromptPart):
                    seen.extend(item for item in part.content if isinstance(item, ImageUrl))
        (output,) = info.output_tools
        return ModelResponse(parts=[ToolCallPart(output.name, {"value": 5})])

    program = parse_program("""```
from pydantic_ai.messages import ImageUrl
```
@pick(photo: ImageUrl) -> int:
  > optimize: choose:
    >> Count objects in <<photo>> as [value: int]
  = `value`

@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `(pick(rows) == expected, "check objects")`
""")
    runtime = compile_program(program, adapter=PydanticAdapter(FunctionModel(answer)))
    proc = program.procedures[0]
    metric = MetricFactory(runtime).create_metric(program.evals[0].metrics[0], proc, "rows")
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], KEY, {}, metric, OptimizerConfig(), NullReporter()
    )
    photo = ImageUrl("https://example.com/private.png")
    try:
        batch = adapter.evaluate([(photo, 5)], {KEY: "Be precise"}, True)
        assert batch.scores == [1.0] and len(seen) == 1 and seen[0].url == photo.url
        records = adapter.make_reflective_dataset({}, batch, [KEY])[KEY]
        text = json.dumps(records)
        assert "Be precise" in text and "Count objects" in text and "image" in text
        assert records[0]["Inputs"][0]["Media"][0]["kind"] == "image"
        assert "private.png" not in text
        assert "check objects" in text and "value" in text
    finally:
        asyncio.run(runtime.aclose())


def test_missing_langchain_model_requires_explicit_reflector():
    with pytest.raises(ValueError, match="--optimizer-reflection-model"):
        build_reflection_lm(
            SimpleNamespace(shortname="langchain"), OptimizerConfig(), NullReporter()
        )


def test_rows_isolate_history_without_breaking_turns_or_callers():
    seen = []

    async def answer(messages, info):
        seen.append(str(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    prog = parse_program("> history: enabled\n" + SOURCE)
    proc = prog.procedures[0]
    rt = compile_program(prog, adapter=PydanticAdapter(FunctionModel(answer)))
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], proc, "rows")

    def two_turns(value, expected):
        metric(value, expected)
        return metric(value + 10, expected)

    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], KEY, {}, two_turns, OptimizerConfig(), NullReporter()
    )
    try:
        assert metric(99, 5)[0] == 1
        assert adapter.evaluate([(1, 5), (2, 5)], {KEY: "FIRST"}).scores == [1, 1]
        assert adapter.evaluate([(3, 5)], {KEY: "SECOND"}).scores == [1]
        assert metric(88, 5)[0] == 1
        assert "Choose for 99" not in seen[1]
        assert "Choose for 1" in seen[2] and "Choose for 11" in seen[2]
        assert "Choose for 1" not in seen[3]
        assert "FIRST" not in seen[5] and "SECOND" in seen[5]
        assert "Choose for 99" in seen[7]
        assert "FIRST" not in seen[7] and "SECOND" not in seen[7]
    finally:
        asyncio.run(rt.aclose())


def test_target_keeps_program_token_limit_by_default():
    seen = []

    async def answer(messages, info):
        seen.append(info.model_settings["max_tokens"])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    prog = parse_program("> settings:\n  max_tokens: 73\n" + SOURCE)
    proc = prog.procedures[0]
    rt = compile_program(prog, adapter=PydanticAdapter(FunctionModel(answer)))
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], proc, "rows")
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], KEY, {}, metric, OptimizerConfig(), NullReporter()
    )
    try:
        assert adapter.evaluate([(1, 5)], {KEY: ""}).scores == [1]
        adapter.config.optimizer_model_max_tokens = 111
        assert adapter.evaluate([(1, 5)], {KEY: ""}).scores == [1]
        assert seen == [73, 111]
    finally:
        asyncio.run(rt.aclose())


def test_checkpoint_rejects_changed_other_span_prefix(tmp_path, monkeypatch):
    install_reflector(monkeypatch)
    config = OptimizerConfig(max_metric_calls=1, reflection_model="mock/reflection")
    optimizer = GEPAOptimizer(config, None, tmp_path / "p.kedi", NullReporter())
    a, b = make_optimize_span("a"), make_optimize_span("b")

    def run():
        return optimizer.optimize_procedure(
            "p", [], {}, [a, b], [(0, None)], None, lambda *_: (1.0, None)
        )

    with pytest.warns(UserWarning, match="unchanged"):
        run()
        config.max_metric_calls = 2
        run()
    # The first span's own seed can change. The second span's saved scores
    # still refer to the old first prefix.
    a.template_lines[0].optimized_prompt_prefix = "A"
    from kedi.optimization.gepa_session import GEPASession

    original = GEPASession.optimize_single_span

    def improved(self, adapter, directory):
        if adapter.span is a:
            return "A"
        return original(self, adapter, directory)

    monkeypatch.setattr(GEPASession, "optimize_single_span", improved)
    with pytest.raises(ValueError, match="--optimizer-fresh"):
        run()
    monkeypatch.setattr(GEPASession, "optimize_single_span", original)
    b.template_lines[0].optimized_prompt_prefix = "B"
    with pytest.raises(ValueError, match="--optimizer-fresh"):
        run()


@pytest.mark.asyncio
async def test_reflection_preserves_owner_and_skips_program_budget():
    from kedi.run_budget import RunBudget, current_run_budget, run_budget_scope

    loop = asyncio.get_running_loop()

    async def answer(messages, info):
        assert asyncio.get_running_loop() is loop
        assert current_run_budget() is None
        return ModelResponse(parts=[TextPart("prefix")])

    reflector = build_reflection_lm(
        PydanticAdapter(FunctionModel(answer)), OptimizerConfig(), NullReporter()
    )
    with use_async_owner_loop(), run_budget_scope(RunBudget(request_limit=0)) as ledger:
        assert await asyncio.to_thread(reflector, "improve") == "prefix"
        assert current_run_budget() is ledger
        assert ledger.spent("request") == 0
    assert loop.is_running()


def test_reflection_does_not_invoke_native_langchain_callbacks():
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.runnables import RunnableLambda

    seen = []

    class Handler(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            seen.append(str(messages))

    class Chat(FakeListChatModel):
        max_tokens: int = 1

    handler = Handler()
    chat = Chat(callbacks=[handler], responses=["prefix"])
    reflector = build_reflection_lm(LangChainAdapter(chat), OptimizerConfig(), NullReporter())
    assert reflector("private") == "prefix"
    assert not seen
    assert chat.callbacks == [handler]

    def parent(prompt):
        result = reflector("private-only-inside-reflection")
        FakeListChatModel(responses=["ok"]).invoke(prompt)
        return result

    assert RunnableLambda(parent).invoke("public", config={"callbacks": [handler]}) == "prefix"
    assert len(seen) == 1 and "public" in seen[0]


def test_failed_reflection_is_visible_and_same_budget_can_retry(monkeypatch, tmp_path):
    from kedi import app

    calls = []
    broken = True

    def reflect(*, prompt):
        calls.append(prompt)
        if broken:
            raise RuntimeError(f"invalid API key {len(calls)}")
        return "```improve```"

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )

    async def answer(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    monkeypatch.setattr(
        app, "_build_runtime_adapter", lambda *_: PydanticAdapter(FunctionModel(answer))
    )
    file = tmp_path / "p.kedi"
    file.write_text(SOURCE.replace("= `[]`", "= `[(1, 0)]`"))

    def run():
        return app.run_optimization_cli(
            str(file),
            optimizer="gepa",
            reflection_model="fake",
            max_metric_calls=3,
            reflection_minibatch_size=1,
            quiet=True,
        )

    code, message = run()
    assert calls and code == 1 and f"invalid API key {len(calls)}" in message
    assert not (tmp_path / "p.kedi.optimized.json").exists()
    checkpoint = tmp_path / "p.kedi.gepa" / "pick__choose"
    assert GEPAState.load(str(checkpoint)).total_num_evals < 3
    failed = len(calls)
    broken = False
    assert run()[0] == 0
    assert len(calls) > failed


def test_reflection_failure_is_per_span_and_perfect_seed_needs_none(monkeypatch):
    calls = []

    def reflect(*, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return "```improve```"
        raise RuntimeError("second span unavailable")

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    optimizer = GEPAOptimizer(
        OptimizerConfig(max_metric_calls=3, reflection_minibatch_size=1, reflection_model="fake"),
        reporter=NullReporter(),
    )
    a, b = make_optimize_span("a"), make_optimize_span("b")
    with pytest.warns(UserWarning, match="unchanged"):
        assert (
            optimizer.optimize_procedure("p", [], {}, [a], [(1, None)], None, lambda *_: (1, None))[
                1
            ]
            == 1
        )
    assert not calls
    with pytest.raises(RuntimeError, match="second span unavailable"):
        optimizer.optimize_procedure(
            "p", [], {}, [a, b], [(1, None)], None, lambda *_: (0.2, "wrong")
        )


def test_gepa_seed_files_never_contain_signed_media_urls(tmp_path, monkeypatch):
    from pydantic_ai.messages import ImageUrl

    install_reflector(monkeypatch)
    program = parse_program("""```
from pydantic_ai.messages import ImageUrl
```
@pick(photo: ImageUrl) -> int:
  > optimize: choose:
    >> Count <<photo>> [value: int]
  = `value`
@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `pick(rows) == expected`
""")

    async def answer(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    rt = compile_program(program, adapter=PydanticAdapter(FunctionModel(answer)))
    proc = program.procedures[0]
    metric = MetricFactory(rt).create_metric(program.evals[0].metrics[0], proc, "rows")
    config = OptimizerConfig(max_metric_calls=1, reflection_model="fake")
    optimizer = GEPAOptimizer(config, rt, tmp_path / "p.kedi", NullReporter())
    photo = ImageUrl("https://example.com/private.png?token=SECRET")
    try:
        with pytest.warns(UserWarning, match="unchanged"):
            assert (
                optimizer.optimize_procedure(
                    "pick", proc.params, {}, proc.optimize_spans, [(photo, 5)], None, metric
                )[1]
                == 1
            )
        files = [f for f in tmp_path.rglob("*") if f.is_file()]
        assert any(f.name == "iter_0_prog_0.json" for f in files)
        for file in files:
            assert b"SECRET" not in file.read_bytes(), file
    finally:
        asyncio.run(rt.aclose())


@pytest.mark.parametrize("explicit", [False, True])
def test_rows_own_tool_artifacts(explicit):
    from pydantic_ai.messages import ToolReturnPart, UserPromptPart

    from kedi import ArtifactPolicy
    from kedi.agent_adapter.conversation import ConversationState

    searches = []
    stored = []

    async def answer(messages, info):
        parts = [part for msg in messages for part in msg.parts]
        last = parts[-1]
        if isinstance(last, UserPromptPart):
            name = "produce_text" if "Choose for 1 " in str(last.content) else "search_artifacts"
            return ModelResponse(parts=[ToolCallPart(name, {})])
        assert isinstance(last, ToolReturnPart)
        if last.tool_name == "produce_text":
            stored.append(last.content["ref_id"])
            return ModelResponse(parts=[ToolCallPart("read_artifact", {"ref_id": stored[-1]})])
        if last.tool_name == "read_artifact":
            assert "ROW_ONE_ONLY" in str(last.content)
        else:
            assert last.tool_name == "search_artifacts"
            searches.append(last.content)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"value": 5})])

    prog = parse_program(
        """
> history: enabled
> approval: allow
> artifacts:
  enabled: true
  threshold: 32b

@produce_text() -> str:
  = `"ROW_ONE_ONLY " * 40`

> use: produce_text
"""
        + SOURCE
    )
    proc = prog.procedures[-1]
    state = ConversationState() if explicit else None
    rt = compile_program(
        prog, agent=PydanticAdapter(FunctionModel(answer)), conversation_state=state
    )
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], proc, "rows")
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], KEY, {}, metric, OptimizerConfig(), NullReporter()
    )
    try:
        rt.artifacts.artifactize(
            "caller only " * 40, policy=ArtifactPolicy.patch({"enabled": True, "threshold": 32})
        )
        before = rt.artifacts.search()
        assert len(before) == 1
        batch = adapter.evaluate([(1, 5), (2, 5)], {KEY: ""}, True)
        assert batch.scores == [1, 1], batch.trajectories
        assert len(stored) == 1
        assert searches == ["[]"]
        assert rt.artifacts.search() == before
        assert metric(3, 5)[0] == 1
        assert searches[-1] == [before[0].model_dump(mode="json")]
    finally:
        asyncio.run(rt.aclose())
        if state is not None:
            state.close()


@pytest.mark.parametrize("explicit", [False, True])
def test_rows_preserve_module_history_boundaries(tmp_path, explicit):
    from pydantic_ai.messages import UserPromptPart

    from kedi.agent_adapter.conversation import ConversationState
    from kedi.core.conversation import session_conversation

    seen = []

    async def answer(messages, info):
        prompts = [
            str(p.content) for m in messages for p in m.parts if isinstance(p, UserPromptPart)
        ]
        seen.append(prompts)
        field = "a" if "Private" in prompts[-1] else "value"
        answer = "done" if len(prompts) == 1 else "shared"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {field: answer})])

    (tmp_path / "helpers.kedi").write_text("""
> export:
  helper
> history: enabled
@helper(x: str) -> str:
  >> Private <x> [a]
  = <a>
""")
    prog = parse_program(
        """
> import: helpers
> history: enabled
@pick(x: str) -> str:
  [v] = `helper(x)`
  > optimize: choose:
    >> Choose for <v> [value]
  = <value>
@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `(pick(rows) == expected, None)`
""",
        source_path=str(tmp_path / "main.kedi"),
    )
    proc = prog.procedures[0]
    state = ConversationState() if explicit else None
    rt = compile_program(
        prog, adapter=PydanticAdapter(FunctionModel(answer)), conversation_state=state
    )
    metric = MetricFactory(rt).create_metric(prog.evals[0].metrics[0], proc, "rows")
    adapter = KediGEPAAdapter(
        proc.optimize_spans[0], KEY, {}, metric, OptimizerConfig(), NullReporter()
    )
    try:
        row = ("same", "shared" if explicit else "done")
        score, feedback = metric(*row)
        assert score == 1, (feedback, seen)
        parent = ConversationState()
        try:
            with session_conversation(parent):
                batch = adapter.evaluate([row, row], {KEY: ""}, True)
            assert parent.snapshot() == ()
        finally:
            parent.close()
        assert batch.scores == [1, 1], batch.trajectories
        assert seen == seen[:2] * 3
    finally:
        asyncio.run(rt.aclose())
        if state is not None:
            state.close()


def test_cli_carries_other_procedure_prefixes_into_scores_and_checkpoints(tmp_path, monkeypatch):
    from pydantic_ai.messages import UserPromptPart

    from kedi import app

    proposals = iter(["A", "B", "C"])

    def reflect(*, prompt):
        return f"```{next(proposals)}```"

    async def answer(messages, info):
        prompt = next(
            str(p.content) for m in messages for p in m.parts if isinstance(p, UserPromptPart)
        )
        letter = next((letter for letter in "ABC" if letter in prompt.splitlines()), "")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"result": letter})])

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    monkeypatch.setattr(
        app, "_build_runtime_adapter", lambda *_: PydanticAdapter(FunctionModel(answer))
    )
    file = tmp_path / "main.kedi"
    file.write_text("""
@helper(x: int) -> str:
  > optimize: first:
    >> First <x> [result]
  = `result`

@solve(x: int) -> str:
  > optimize: second:
    >> Second <x> [result]
  = `helper(x) + result`

@eval: helper:
  > data: rows:
    = `[(1, None)]`
  > metric: exact(rows):
    = `(float(helper(rows) == "A"), None)`

@eval: solve:
  > data: rows:
    = `[(1, None)]`
  > metric: score(rows):
    = `({"B": 0.95, "AB": 0.55, "AC": 0.90}.get(solve(rows), 0.05), None)`
""")

    def run(budget):
        return app.run_optimization_cli(
            str(file),
            optimizer="gepa",
            reflection_model="fake",
            max_metric_calls=budget,
            reflection_minibatch_size=1,
            quiet=True,
        )

    code, message = run(4)
    assert code == 0, message
    assert json.loads((tmp_path / "main.kedi.optimized.json").read_text()) == {
        "helper": {"first": "A"},
        "solve": {"second": "B"},
    }
    assert json.loads((tmp_path / "main.kedi.optimized_scores.json").read_text())["solve"] == 0.55
    other = tmp_path / "main.kedi.gepa" / "solve__second" / "other_prefixes.json"
    assert json.loads(other.read_text()) == {"kedi:group:main:helper.first": "A"}
    # On reload, B is now effective during helper's search, invalidating its checkpoint.
    code, message = run(7)
    assert code == 1 and "--optimizer-fresh" in message


@pytest.mark.parametrize(
    ("annotation", "selected"), [("Image", "photo"), ("list[Image]", ["photo"])]
)
def test_reflection_summarizes_typed_media_outputs(annotation, selected, monkeypatch):
    from kedi.media import Image

    prompts = []

    def reflect(*, prompt):
        prompts.append(prompt)
        return "```improve```"

    monkeypatch.setattr(
        "kedi.optimization.reflection.build_adapter",
        lambda *args, **kwargs: SimpleNamespace(invoke_sync=reflect),
    )
    program = parse_program(f"""
> import: media
@pick(photo: Image):
  > optimize: choose:
    >> Select <<photo>> as [best: {annotation}]
  = `best`
@eval: pick:
  > data: rows:
    = `[]`
  > metric: exact(rows):
    = `(float(pick(rows) is None), "try again")`
""")

    async def answer(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"best": selected})])

    rt = compile_program(program, adapter=PydanticAdapter(FunctionModel(answer)))
    proc = program.procedures[0]
    metric = MetricFactory(rt).create_metric(program.evals[0].metrics[0], proc, "rows")
    config = OptimizerConfig(
        max_metric_calls=3, reflection_minibatch_size=1, reflection_model="fake"
    )
    optimizer = GEPAOptimizer(config, rt, reporter=NullReporter())
    photo = Image.from_url("https://example.com/private.png?token=SECRET")
    try:
        optimizer.optimize_procedure(
            "pick", proc.params, {}, proc.optimize_spans, [(photo, None)], None, metric
        )
        assert prompts
        for prompt in prompts:
            assert "private.png" not in prompt and "SECRET" not in prompt
            assert prompt.count("image/png") >= 2
    finally:
        asyncio.run(rt.aclose())


def test_trace_summarizes_nested_media_in_keys_records_and_binary_values():
    from dataclasses import dataclass

    from pydantic import BaseModel

    from kedi.candidates import trace_value
    from kedi.media import Image

    @dataclass
    class Record:
        value: object

    class Model(BaseModel):
        value: object

    image = Image.from_url("https://example.com/private.png?token=SECRET")
    binary = Image.from_bytes(b"SECRET", "image/png")
    result = trace_value({image: Record(Model(value=(binary, b"SECRET")))})
    assert "SECRET" not in str(result)
    assert "image/png" in str(result) and "'bytes': 6" in str(result)
    recursive = []
    recursive.append(recursive)
    assert "..." in str(trace_value(recursive))
