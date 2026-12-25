"""Pydantic AI's decision endpoints as Kedi decision models.

Pydantic AI has a decision model for OpenAI's, Google's and Cloudflare's Decisions endpoint. Each
answers typed questions through ``DecisionModel.decide()``. Kedi sends its questions through that
call and keeps the rest of the decision layer its own: kedi-decisions turns an output schema into
the questions and the answers into decision evidence, as it does for Jev and Laya. A program then
reads the same on every decision model: one rubric, one boolean threshold, one evidence record.
"""

from __future__ import annotations

# pyright: reportMissingImports=false, reportPrivateUsage=false
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic_ai.messages import BinaryContent
from pydantic_ai.models import decision as protocol
from pydantic_ai.models import infer_model

if TYPE_CHECKING:
    from kedi_decisions.contracts import (
        Answer,
        DecisionMedia,
        DecisionResponse,
        JSONValue,
        Question,
        ScoreQuestion,
    )


class PydanticDecisionClient:
    """A Pydantic AI decision model's ``decide()`` as a kedi-decisions client."""

    probability_decimals = 2
    """A Decisions endpoint may round its probabilities, to no fewer than two decimals."""

    media_kinds = frozenset({"image"})
    """Images reach the model, which refuses them itself if it reads none (Pydantic AI's
    contract). A client with no media kinds would get plain-text prompts only."""

    def __init__(self, model: protocol.DecisionModel[Any]) -> None:
        self._model = model

    async def _decide(self, request: protocol.DecisionRequest) -> protocol.DecisionResponse:
        """Send one decision request; a durability hook (#119), when installed, receives it."""
        from kedi import _durability

        hook = _durability._active()
        if hook is None:
            return await self._model.decide(request, {})
        return await hook.model_request(
            _durability._ModelRequest(
                "pydantic",
                "decision",
                _durability._frames(),
                {"request": request},
                _durability._model_name(self._model),
            ),
            lambda: self._model.decide(request, {}),
        )

    async def decide(
        self,
        state: JSONValue,
        questions: Mapping[str, Question],
        *,
        model: str | None = None,
        media: Sequence[DecisionMedia] = (),
    ) -> DecisionResponse:
        from kedi_decisions.contracts import (
            BooleanAnswer,
            BooleanQuestion,
            ChoiceAnswer,
            ChoiceQuestion,
            DecisionResponse,
            DecisionUsage,
            ScoreAnswer,
        )

        asked: dict[str, protocol.DecisionQuestion] = {}
        for name, question in questions.items():
            if isinstance(question, BooleanQuestion):
                asked[name] = protocol.NoulQuestion(
                    instructions=question.instructions,
                    criteria=protocol.NoulCriteria(
                        true=question.criteria.get("true"), false=question.criteria.get("false")
                    ),
                )
            elif isinstance(question, ChoiceQuestion):
                asked[name] = protocol.ChoiceQuestion(
                    instructions=question.instructions, criteria=dict(question.criteria)
                )
            else:
                asked[name] = protocol.ScoreQuestion(
                    instructions=question.instructions, criteria=list(question.criteria)
                )
        request = protocol.DecisionRequest(
            state=cast(Any, state), questions=asked, images=tuple(_image(item) for item in media)
        )
        # A request Kedi sends itself prepares the model as an agent run does: a client last used
        # on another loop is replaced, and the run scope holds what the model opens on demand
        # (docs/EVENT_LOOPS.md).
        self._model._refresh_http_client()
        async with self._model._run_scope():
            response = await self._decide(request)
        answers: dict[str, Answer] = {}
        for name, answer in response.answers.items():
            if isinstance(answer, protocol.NoulAnswer):
                answers[name] = BooleanAnswer(probability=answer.noul)
            elif isinstance(answer, protocol.ChoiceAnswer):
                answers[name] = ChoiceAnswer(
                    choice=answer.choice,
                    confidence=answer.confidence,
                    probabilities=answer.probabilities,
                )
            else:
                # An endpoint may leave the legend out: the levels asked are the legend.
                levels = cast("ScoreQuestion", questions[name]).criteria
                answers[name] = ScoreAnswer(
                    score=answer.score,
                    confidence=answer.confidence,
                    probabilities=answer.probabilities,
                    legend=answer.legend or dict(enumerate(levels)),
                )
        return DecisionResponse(
            model=response.model_name,
            answers=answers,
            usage=DecisionUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
        )


def _image(item: DecisionMedia) -> BinaryContent:
    if item.media_type is None:
        raise ValueError("A decision image needs its media type, such as image/png")
    return BinaryContent(data=item.data, media_type=item.media_type)


def kedi_decision_model(
    model: protocol.DecisionModel[Any], adapter: Literal["pydantic", "langchain"]
) -> Any:
    """Wrap a Pydantic AI decision model for ``adapter``: Kedi's decision layer asks its
    questions."""

    try:
        from kedi_decisions.evaluation import DecisionEvaluator
    except ModuleNotFoundError as exc:
        if exc.name != "kedi_decisions":
            raise
        raise ModuleNotFoundError(
            "Decision models require the optional kedi-decisions package. "
            "Install it with: uv add kedi-decisions",
            name="kedi_decisions",
        ) from exc
    evaluator = DecisionEvaluator(
        model.model_name,
        client=PydanticDecisionClient(model),
        provider_name=model.system,
        base_url=model.base_url or "",
    )
    if adapter == "pydantic":
        from kedi_decisions.integrations.pydantic import DecisionModel

        return DecisionModel(evaluator)
    from kedi_decisions.integrations.langchain import DecisionChatModel

    return DecisionChatModel(model.model_name, evaluator=evaluator)


def adopt_decision_model(model: Any) -> Any:
    """A Pydantic AI decision model given as an object, wrapped like one selected by its id.

    Any other model, and a decision model that already carries Kedi's contract (Jev), is
    returned unchanged.
    """

    if isinstance(model, protocol.DecisionModel) and not hasattr(model, "kedi_prompt_mode"):
        return kedi_decision_model(cast("protocol.DecisionModel[Any]", model), "pydantic")
    return model


def pydantic_decision_model(model_id: str, adapter: Literal["pydantic", "langchain"]) -> Any:
    """Build ``<endpoint>-decisions/<name>`` on Pydantic AI's model for that endpoint."""

    prefix, _, name = model_id.partition("/")
    if not name.strip():
        raise ValueError(f"model id {model_id!r} names no model after {prefix}/")
    model = infer_model(f"{prefix}:{name}")
    return kedi_decision_model(cast("protocol.DecisionModel[Any]", model), adapter)
