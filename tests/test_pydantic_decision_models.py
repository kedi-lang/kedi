"""The Decisions endpoints Pydantic AI has decision models for (`openai-decisions/`,
`google-decisions/`, `cloudflare-decisions/`) ask Kedi's decision questions on both adapters."""

from __future__ import annotations

import asyncio
import builtins
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from kedi_decisions.contracts import DecisionMedia
from kedi_decisions.integrations.langchain import DecisionChatModel
from kedi_decisions.integrations.pydantic import DecisionModel as KediDecisionModel
from openai import AsyncOpenAI
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import decision as protocol
from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RequestUsage

import kedi.agent_adapter.pydantic_decisions as pydantic_decisions
from kedi.agent_adapter import LangChainAdapter, PydanticAdapter
from kedi.agent_adapter.models import is_decision_model_id, model_factory
from kedi.agent_profile import AgentProfile
from kedi.lang import compile_program, parse_program
from kedi.media import Audio, Image

PREFIXES = ("openai-decisions", "google-decisions", "cloudflare-decisions")
PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00"
    b"\x00\x00IEND\xaeB`\x82"
)


class _Endpoint(protocol.DecisionModel[Any]):
    """A Decisions endpoint answered locally: a yes is ``probability`` likely, a rubric scores
    ``score`` with no legend, a choice picks its first option."""

    supports_image_input = True

    def __init__(self, *, probability: float = 0.9, score: float = 1.2) -> None:
        super().__init__()
        self.requests: list[protocol.DecisionRequest] = []
        self.probability = probability
        self.score = score

    @property
    def model_name(self) -> str:
        return "endpoint-1"

    @property
    def system(self) -> str:
        return "endpoint-decisions"

    async def decide(
        self, request: protocol.DecisionRequest, model_settings: protocol.DecisionModelSettings
    ) -> protocol.DecisionResponse:
        if request.images and not self.supports_image_input:
            raise UserError("This endpoint does not support image input.")
        self.requests.append(request)
        answers: dict[str, protocol.DecisionAnswer] = {}
        for name, question in request.questions.items():
            if isinstance(question, protocol.NoulQuestion):
                answers[name] = protocol.NoulAnswer(noul=self.probability)
            elif isinstance(question, protocol.ChoiceQuestion):
                options = list(question.criteria)
                answers[name] = protocol.ChoiceAnswer(
                    choice=options[0],
                    confidence=0.9,
                    probabilities={o: 0.9 if i == 0 else 0.1 for i, o in enumerate(options)},
                )
            else:
                answers[name] = protocol.ScoreAnswer(
                    score=self.score,
                    confidence=0.8,
                    probabilities={0: 0.0, 1: 0.8, 2: 0.2},
                )
        return protocol.DecisionResponse(
            answers=answers, model_name="endpoint-1", usage=RequestUsage(input_tokens=7)
        )


class _TextOnlyEndpoint(_Endpoint):
    supports_image_input = False


JUDGES = """> import: decisions:
  Probability
  Rubric
> judge: clean:
    > adapter: {adapter}
    > model: openai-decisions/endpoint-1
    > question: Is the subject free of personal data?
    > verdict: bool
> judge: lenient:
    > adapter: {adapter}
    > model: openai-decisions/endpoint-1
    > settings:
        decision_boolean_threshold: 0.6
    > question: Is the subject free of personal data?
    > verdict: bool
> judge: asks:
    > adapter: {adapter}
    > model: openai-decisions/endpoint-1
    > question: How likely is it that the subject asks something?
    > verdict: Probability
    > threshold: 0.5
> judge: faithful:
    > adapter: {adapter}
    > model: openai-decisions/endpoint-1
    > question: How faithfully does the subject summarize the source?
    > verdict: `Rubric(["Unfaithful", "Partly faithful", "Fully faithful"])`
"""


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> _Endpoint:
    """Every `<prefix>/<name>` id builds on one local endpoint."""
    model = _Endpoint(probability=0.7)
    built: list[str] = []

    def infer(model_id: str) -> _Endpoint:
        built.append(model_id)
        return model

    monkeypatch.setattr(pydantic_decisions, "infer_model", infer)
    model.built = built  # type: ignore[attr-defined]
    return model


def _run(source: str, adapter: Any, **runtime_globals: Any) -> Any:
    runtime = compile_program(
        parse_program(source), adapter=adapter, runtime_globals=runtime_globals
    )
    try:
        return runtime.run_main()
    finally:
        asyncio.run(runtime.aclose())


@pytest.mark.parametrize("prefix", PREFIXES)
def test_each_endpoint_is_a_decision_model_on_both_adapters(prefix: str) -> None:
    model_id = f"{prefix}/some-model"
    assert is_decision_model_id(model_id)
    assert model_factory(model_id, "pydantic") is not None
    assert model_factory(model_id, "langchain") is not None
    assert not is_decision_model_id(f"{prefix.removesuffix('-decisions')}/some-model")


def test_an_endpoint_id_builds_pydantic_ais_model_under_kedis_decision_layer(
    endpoint: _Endpoint,
) -> None:
    pydantic = pydantic_decisions.pydantic_decision_model("google-decisions/gemini-x", "pydantic")
    langchain = pydantic_decisions.pydantic_decision_model("google-decisions/gemini-x", "langchain")
    assert isinstance(pydantic, KediDecisionModel)
    assert isinstance(langchain, DecisionChatModel)
    assert endpoint.built == ["google-decisions:gemini-x", "google-decisions:gemini-x"]  # type: ignore[attr-defined]
    assert (pydantic.model_name, pydantic.system) == ("endpoint-1", "endpoint-decisions")
    with pytest.raises(ValueError, match="names no model after openai-decisions/"):
        pydantic_decisions.pydantic_decision_model("openai-decisions/ ", "pydantic")


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_judges_on_an_endpoint_read_as_on_jev(endpoint: _Endpoint, adapter_name: str) -> None:
    adapter = (
        PydanticAdapter(TestModel())
        if adapter_name == "pydantic"
        else LangChainAdapter("openai-decisions/endpoint-1")
    )
    assert adapter.template_prompt_mode(AgentProfile(model="openai-decisions/x")) == "decision"
    source = JUDGES.format(adapter=adapter_name) + (
        '[a: JudgeResult] = `clean("The meeting moved.")`\n'
        '[b: JudgeResult] = `lenient("The meeting moved.")`\n'
        '[c: JudgeResult] = `asks("Where is the station?")`\n'
        '[d: JudgeResult] = `faithful("The tower is roughly 300 metres tall.")`\n'
        "= `[[a.verdict, a.score], [b.verdict, b.score], [c.verdict, c.passed],"
        " [d.verdict, round(d.score, 2), d.confidence, d.reason]]`\n"
    )
    assert _run(source, adapter) == [
        # A yes 0.7 likely: under Kedi's 0.85 boolean threshold, over the judge's own 0.6.
        [False, 0.7],
        [True, 0.7],
        [0.7, True],
        # The rubric's fractional score and confidence, with no free-text reason.
        ["Partly faithful", 0.6, 0.8, None],
    ]
    asked = [request.questions["verdict"] for request in endpoint.requests]
    assert [type(question).__name__ for question in asked] == [
        "NoulQuestion",
        "NoulQuestion",
        "NoulQuestion",
        "ScoreQuestion",
    ]
    assert asked[3].criteria == ["Unfaithful", "Partly faithful", "Fully faithful"]  # type: ignore[union-attr]


def test_a_template_choice_is_asked_with_its_options(endpoint: _Endpoint) -> None:
    source = (
        "> model: openai-decisions/endpoint-1\n"
        '[tone: Literal["formal", "casual"]] << The tone of: hello there\n= <tone>\n'
    )
    assert _run(source, PydanticAdapter(TestModel())) == "formal"
    [question] = endpoint.requests[0].questions.values()
    assert isinstance(question, protocol.ChoiceQuestion)
    assert list(question.criteria) == ["formal", "casual"]


def test_an_image_subject_goes_as_image_evidence_and_audio_is_refused(
    endpoint: _Endpoint,
) -> None:
    source = (
        "> import: media\n"
        + JUDGES.format(adapter="pydantic")
        + "[r: JudgeResult] = `clean(subject)`\n= `r.verdict`\n"
    )
    assert (
        _run(source, PydanticAdapter(TestModel()), subject=Image.from_bytes(PNG, "image/png"))
        is False
    )
    [image] = endpoint.requests[0].images
    assert (image.data, image.media_type) == (PNG, "image/png")
    audio = Audio.from_bytes(b"RIFF....WAVEfmt ", "audio/wav")
    with pytest.raises(Exception, match="does not read audio input"):
        _run(source, PydanticAdapter(TestModel()), subject=audio)
    assert len(endpoint.requests) == 1


def test_an_endpoint_without_images_judges_text_and_refuses_an_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _TextOnlyEndpoint()
    monkeypatch.setattr(pydantic_decisions, "infer_model", lambda model_id: model)
    source = (
        "> import: media\n"
        + JUDGES.format(adapter="pydantic")
        + "[r: JudgeResult] = `clean(subject)`\n= `r.verdict`\n"
    )
    # A judge's prompt arrives in parts; a model that reads no images still takes it.
    assert _run(source, PydanticAdapter(TestModel()), subject="The meeting moved.") is True
    with pytest.raises(Exception, match="does not support image input"):
        _run(source, PydanticAdapter(TestModel()), subject=Image.from_bytes(PNG, "image/png"))
    assert len(model.requests) == 1


def test_an_image_needs_its_media_type() -> None:
    with pytest.raises(ValueError, match="needs its media type"):
        pydantic_decisions._image(DecisionMedia(kind="image", data=PNG, media_type=None))


def test_a_decision_model_object_is_wrapped_like_its_id() -> None:
    endpoint = _Endpoint()
    adapter = PydanticAdapter(endpoint)
    assert isinstance(adapter._agent_model_arg, KediDecisionModel)
    assert adapter.template_prompt_mode(AgentProfile()) == "decision"
    source = (
        "> import: decisions:\n  Rubric\n"
        '[r: `Annotated[float, Rubric(["Bad", "Okay", "Good"])]`] << The quality of: fine work\n'
        "= `r`\n"
    )
    assert _run(source, adapter) == 1.2
    assert isinstance(endpoint.requests[0].questions["response"], protocol.ScoreQuestion)
    # Other models, and decision models that carry Kedi's contract (Jev), stay as they are.
    other = TestModel()
    assert pydantic_decisions.adopt_decision_model(other) is other

    class Contracted(_Endpoint):
        kedi_prompt_mode = "decision"

    contracted = Contracted()
    assert pydantic_decisions.adopt_decision_model(contracted) is contracted


@pytest.mark.parametrize("missing", ["kedi_decisions", "jsonschema"])
def test_kedi_decisions_is_required_and_other_import_errors_pass_through(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    original = builtins.__import__

    def imported(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kedi_decisions.evaluation":
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", imported)
    with pytest.raises(ModuleNotFoundError) as raised:
        pydantic_decisions.kedi_decision_model(_Endpoint(), "pydantic")
    if missing == "kedi_decisions":
        assert "uv add kedi-decisions" in str(raised.value)
    else:
        assert raised.value.name == "jsonschema"


_USAGE = {
    "input_tokens": 12,
    "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
    "output_tokens": 0,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 12,
}


def _wire_answer(question: dict[str, Any]) -> dict[str, Any]:
    if question["type"] == "predicate":
        return {"type": "predicate", "name": question["name"], "probability": 0.9}
    # Two-decimal probabilities that sum to 0.99, as the endpoint rounds them.
    return {
        "type": "score",
        "name": question["name"],
        "score": 1.0,
        "confidence": 0.33,
        "probabilities": [
            {"value": i, "label": level["label"], "probability": 0.33}
            for i, level in enumerate(question["levels"])
        ],
    }


def _decisions_body(seen: list[dict[str, Any]], request_body: bytes) -> dict[str, Any]:
    body = json.loads(request_body)
    seen.append(body)
    answers = [_wire_answer(question) for question in body["questions"]]
    return {"model": body["model"], "answers": answers, "usage": _USAGE}


def test_the_openai_endpoint_receives_predicates_and_rubric_levels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://decisions.test/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=_decisions_body(seen, request.content))
            )
        ),
    )
    model = OpenAIDecisionsModel("gpt-6-luna", provider=OpenAIProvider(openai_client=client))
    monkeypatch.setattr(pydantic_decisions, "infer_model", lambda model_id: model)
    source = JUDGES.format(adapter="pydantic") + (
        '[a: JudgeResult] = `clean("The meeting moved.")`\n'
        '[d: JudgeResult] = `faithful("The tower is roughly 300 metres tall.")`\n'
        "= `[a.verdict, d.verdict, d.score]`\n"
    )
    assert _run(source, PydanticAdapter(TestModel())) == [True, "Partly faithful", 0.5]
    predicate, score = (body["questions"][0] for body in seen)
    assert predicate["type"] == "predicate"
    assert score["type"] == "score"
    assert [level["description"] for level in score["levels"]] == [
        "Unfaithful",
        "Partly faithful",
        "Fully faithful",
    ]


class _Decisions(BaseHTTPRequestHandler):
    # Keep-alive: the client pools the connection, on the loop that opened it.
    protocol_version = "HTTP/1.1"
    seen: list[dict[str, Any]]

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        payload = json.dumps(_decisions_body(self.seen, self.rfile.read(length))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _served() -> Iterator[tuple[OpenAIDecisionsModel, list[dict[str, Any]]]]:
    seen: list[dict[str, Any]] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (_Decisions,), {"seen": seen}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OpenAIProvider(
            base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="test"
        )
        yield OpenAIDecisionsModel("gpt-6-luna", provider=provider), seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("adapter_name", ["pydantic", "langchain"])
def test_one_endpoint_model_serves_runs_on_different_loops(
    monkeypatch: pytest.MonkeyPatch, adapter_name: str
) -> None:
    with _served() as (model, seen):
        monkeypatch.setattr(pydantic_decisions, "infer_model", lambda model_id: model)
        adapter: Callable[[], Any] = (
            (lambda: PydanticAdapter(TestModel()))
            if adapter_name == "pydantic"
            else (lambda: LangChainAdapter("openai-decisions/gpt-6-luna"))
        )
        shared = adapter()
        source = JUDGES.format(adapter=adapter_name) + '= `clean("The meeting moved.").verdict`\n'
        # Each run is its own operation on its own loop; the endpoint's HTTP client follows.
        assert [_run(source, shared) for _ in range(3)] == [True, True, True]
    assert len(seen) == 3
