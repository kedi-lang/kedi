"""One plain-text reflection call, isolated from the program's agent state."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from kedi.agent_adapter import AgentAdapter
from kedi.agent_adapter.invocation import InvocationUsage, observe_invocations
from kedi.agent_adapter.registry import build_adapter
from kedi.reporter import Reporter
from kedi.run_budget import without_run_budget

from .config import OptimizerConfig

KEDI_PREFIX_TEMPLATE = """Improve the instruction prefix of one typed Kedi template.
The current instruction (initially the template itself) is:
<curr_param>

Here are the rendered prompts, generated outputs or errors, and metric feedback:
<side_info>

Propose a general instruction that addresses the failures and preserves successes.
The program prepends it as literal text. The original template, its <x> inputs,
media references and [x: T] captures remain fixed. Do not repeat or rewrite them.
Return only the new prefix inside triple backticks."""


@contextmanager
def _without_parent_config(adapter: AgentAdapter[Any]) -> Generator[None]:
    """Only clear LangChain's inherited configuration. Keep Kedi's loop and cancellation."""
    if getattr(adapter, "shortname", None) != "langchain":
        yield
        return
    from langchain_core.runnables.config import var_child_runnable_config

    token = var_child_runnable_config.set(None)
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


@dataclass
class Reflection:
    adapter: AgentAdapter[Any]
    reporter: Reporter
    calls: int = 0
    usage: InvocationUsage = field(default_factory=InvocationUsage)

    def _observe(self, usage: InvocationUsage) -> None:
        self.usage += usage

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if not isinstance(prompt, str):
            raise TypeError("Kedi reflection expects a text prompt")
        self.calls += 1
        with (
            without_run_budget(),
            observe_invocations(self._observe),
            _without_parent_config(self.adapter),
        ):
            result = self.adapter.invoke_sync(prompt=prompt)
        self.reporter.emit(
            f"   Reflection calls: {self.calls}, tokens: {self.usage.total_tokens}, "
            f"cost (USD): {self.usage.cost_usd}",
            flush=True,
        )
        return result


def build_reflection_lm(
    runtime_adapter: AgentAdapter[Any] | None, config: OptimizerConfig, reporter: Reporter
) -> Reflection:
    kind = "langchain" if getattr(runtime_adapter, "shortname", None) == "langchain" else "pydantic"
    settings = {"max_tokens": config.reflection_model_max_tokens}
    model = config.reflection_model or getattr(runtime_adapter, "default_model", lambda: None)()
    if model is not None:
        return Reflection(build_adapter(kind, model, model_settings=settings), reporter)

    # Python embeddings may supply an authenticated native model without a portable ID.
    if kind == "langchain":
        from langchain_core.language_models.chat_models import BaseChatModel

        from kedi.agent_adapter import LangChainAdapter

        if isinstance(runtime_adapter, LangChainAdapter) and isinstance(
            runtime_adapter._model, BaseChatModel
        ):
            clean = runtime_adapter._model.model_copy(update={"callbacks": None})
            return Reflection(LangChainAdapter(clean, model_settings=settings), reporter)
    else:
        from kedi.agent_adapter import PydanticAdapter

        if isinstance(runtime_adapter, PydanticAdapter) and runtime_adapter.model is not None:
            return Reflection(
                PydanticAdapter(runtime_adapter.model, model_settings=settings), reporter
            )
    raise ValueError("Set --optimizer-reflection-model or configure a runtime model")
