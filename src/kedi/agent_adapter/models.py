from __future__ import annotations

# pyright: reportMissingImports=false
import importlib
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, TypeAlias, cast

from kedi.model_normalization import normalize_for_pydantic_ai

from .meta import TemplatePromptMode

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from pydantic_ai.models import Model

    from kedi.packages.adapters import PackageModel

    CodexModel: TypeAlias = Model | BaseChatModel
else:
    CodexModel: TypeAlias = Any

CodexResponsesConnection = Literal["http", "websocket"]
CodexResponsesFallback = Literal["error", "http"]
CODEX_MODEL_PREFIX = "codex/"
TYPESAFE_MODEL_PREFIX = "typesafe/"
CODEX_DEFAULT_INSTRUCTIONS = (
    "You are a precise assistant running through Kedi. Follow the active instructions, "
    "available tools, and output contract."
)


ModelAdapter = Literal["pydantic", "langchain"]
CodexModelAdapter = ModelAdapter
OpenAIApi = Literal["chat", "responses"]


@dataclass(frozen=True)
class ModelProvider:
    """A model prefix that Kedi builds models for, on each framework adapter it serves.

    ``> model: <prefix>/<name>`` selects it. Each factory takes the whole model id and returns
    that adapter's own model type: a Pydantic AI ``Model`` or a LangChain chat model. A decision
    provider's models get decision prompts.
    """

    prefix: str
    factories: Mapping[str, Callable[[str], Any]]
    decision: bool = False


def _codex(adapter: ModelAdapter) -> Callable[[str], Any]:
    return lambda model_id: codex_responses_model(model_id, adapter=adapter)


def _laya(adapter: ModelAdapter) -> Callable[[str], Any]:
    return lambda model_id: laya_model(model_id, adapter)


def _typesafe(adapter: ModelAdapter) -> Callable[[str], Any]:
    return lambda model_id: (
        typesafe_pydantic_model(model_id)
        if adapter == "pydantic"
        else typesafe_langchain_model(model_id)
    )


def _pydantic_decisions(adapter: ModelAdapter) -> Callable[[str], Any]:
    def build(model_id: str) -> Any:
        from .pydantic_decisions import pydantic_decision_model

        return pydantic_decision_model(model_id, adapter)

    return build


BUILTIN_MODEL_PROVIDERS: Mapping[str, ModelProvider] = {
    provider.prefix: provider
    for provider in (
        ModelProvider("codex", {"pydantic": _codex("pydantic"), "langchain": _codex("langchain")}),
        ModelProvider(
            "typesafe",
            {"pydantic": _typesafe("pydantic"), "langchain": _typesafe("langchain")},
            decision=True,
        ),
        *(
            ModelProvider(
                prefix, {"pydantic": _laya("pydantic"), "langchain": _laya("langchain")}, True
            )
            for prefix in ("laya", "laya-mlx")
        ),
        # The Decisions endpoints Pydantic AI has a decision model for.
        *(
            ModelProvider(
                prefix,
                {
                    "pydantic": _pydantic_decisions("pydantic"),
                    "langchain": _pydantic_decisions("langchain"),
                },
                True,
            )
            for prefix in ("openai-decisions", "google-decisions", "cloudflare-decisions")
        ),
    )
}


def model_provider(model_id: str) -> ModelProvider | None:
    """The built-in provider a model id's prefix selects, if any."""

    prefix, slash, _ = model_id.partition("/")
    return BUILTIN_MODEL_PROVIDERS.get(prefix) if slash else None


class PublishedModel(Protocol):
    """A model class a package publishes under ``models:``, for one framework adapter.

    The class is the framework's own model type, a Pydantic AI ``Model`` or a LangChain
    ``BaseChatModel``, built as ``Class(model=<the id after the prefix>)`` when a program selects
    it. ``kedi_settings`` names the ``> settings:`` it takes beyond the framework's own; Kedi
    refuses any other name before the request and passes these to the model: in
    ``model_settings`` on Pydantic AI, as model fields on LangChain.

    A Pydantic AI class that speaks sets ``kedi_speech = True``: ``[x: Audio] <<`` then calls it
    with one request and takes the audio ``FilePart`` it answers with.
    """

    kedi_settings: ClassVar[frozenset[str]]

    def __init__(self, *, model: str) -> None: ...


def package_model_class(package_model: PackageModel, adapter: str) -> type:
    """The class a package names for ``adapter``, imported; an error names what it serves."""

    class_path = package_model.class_path(adapter)
    if class_path is None:
        served = " or ".join(name for name, _ in package_model.classes)
        raise ValueError(
            f"package {package_model.package!r} has no {adapter} model for "
            f"{package_model.prefix}/: its models run on {served}"
        )
    module_name, _, class_name = class_path.partition(":")
    return getattr(importlib.import_module(module_name), class_name)


def model_factory(
    model_id: str, adapter: ModelAdapter, package_model: PackageModel | None = None
) -> Callable[[], Any] | None:
    """Builds the model ``model_id`` selects on ``adapter``, or None for a framework's own id.

    A package model is built as ``Class(model=<the id after its prefix>)``.
    """

    if package_model is not None:
        model_class = package_model_class(package_model, adapter)
        name = model_id.partition("/")[2]
        if not name.strip():
            raise ValueError(f"model id {model_id!r} names no model after {package_model.prefix}/")
        return lambda: model_class(model=name)
    provider = model_provider(model_id)
    factory = provider.factories.get(adapter) if provider is not None else None
    return None if factory is None else (lambda: factory(model_id))


def is_decision_model_id(model_id: str) -> bool:
    """Select a decision model: hosted Jev, local Laya, or one of the Decisions endpoints."""
    provider = model_provider(model_id)
    return provider is not None and provider.decision


def model_template_prompt_mode(model: object) -> TemplatePromptMode:
    """Use the model contract, including older registered Jev integrations."""
    if isinstance(model, str):
        return "decision" if is_decision_model_id(model) else "completion"
    # Published Jev integrations predate the optional model-level contract.
    legacy_decision = (
        getattr(model, "system", None) == "typesafe"
        or getattr(model, "_llm_type", None) == "typesafe-jev"
    )
    mode = getattr(model, "kedi_prompt_mode", "decision" if legacy_decision else "completion")
    if mode not in ("completion", "decision"):
        raise ValueError("Model kedi_prompt_mode must be 'completion' or 'decision'")
    return mode


def laya_model(model_id: str, adapter: Literal["pydantic", "langchain"]) -> Any:
    """Select Laya independently of its optional local inference backend."""
    provider, _, checkpoint = model_id.partition("/")
    if provider not in {"laya", "laya-mlx"} or not checkpoint.strip():
        raise ValueError("Laya model id must be laya/<checkpoint> or laya-mlx/<checkpoint>")
    if adapter not in {"pydantic", "langchain"}:
        raise ValueError("Laya models require the Pydantic or LangChain adapter")
    try:
        import kedi_laya
    except ModuleNotFoundError as exc:
        if exc.name != "kedi_laya":
            raise
        raise ModuleNotFoundError(
            "Local Laya models require kedi-laya. Install 'kedi-decisions[laya]' "
            "for PyTorch or 'kedi-decisions[laya-mlx]' for Apple Silicon. "
            "For LangChain also install 'kedi-decisions[langchain]'."
        ) from exc
    backend = "mlx" if provider == "laya-mlx" else "auto"
    if adapter == "pydantic":
        return kedi_laya.LayaModel(checkpoint, backend=backend)
    return kedi_laya.LayaChatModel(checkpoint, backend=backend)


def typesafe_pydantic_model(model_id: str) -> Model:
    """Build the optional TypeSafe Jev model for Pydantic AI."""

    model_name = _typesafe_model_name(model_id)
    try:
        from kedi_typesafe.integrations.pydantic import TypeSafeModel
    except ModuleNotFoundError as exc:
        if exc.name != "kedi_typesafe":
            raise
        raise ModuleNotFoundError(
            "TypeSafe-backed models require kedi-typesafe. "
            "Install Kedi with: uv add 'kedi[typesafe]'"
        ) from exc
    return TypeSafeModel(model_name)


def typesafe_langchain_model(model_id: str) -> BaseChatModel:
    """Build the optional TypeSafe Jev chat model for LangChain."""

    model_name = _typesafe_model_name(model_id)
    try:
        from kedi_typesafe.integrations.langchain import TypeSafeChatModel
    except ModuleNotFoundError as exc:
        if exc.name not in {"kedi_typesafe", "langchain_core", "langchain_typesafe"}:
            raise
        raise ModuleNotFoundError(
            "TypeSafe-backed LangChain models require kedi-typesafe[langchain]. "
            "Install Kedi with: uv add 'kedi[langchain,typesafe]' 'kedi-typesafe[langchain]'"
        ) from exc
    return TypeSafeChatModel(model_name)


async def close_typesafe_model_current(model: object) -> None:
    """Close a TypeSafe transport before its current event loop exits."""

    if model_template_prompt_mode(model) != "decision":
        return
    close_current = getattr(model, "aclose_current", None)
    if callable(close_current):
        from .execution import _defer_loop_cleanup

        cleanup = cast(Callable[[], Awaitable[None]], close_current)
        # On a loop Kedi shares, concurrent calls use the same client: close it once, when
        # Kedi stops using the loop.
        if not _defer_loop_cleanup(id(model), cleanup):
            await cleanup()


async def release_model_connections(model: object) -> None:
    """Close the idle connections of ``model``'s async HTTP clients when Kedi stops using the
    loop that opened them (#361).

    A LangChain chat model keeps its SDK client, and so its httpx pool, across runs, while each
    synchronous run ends its loop. A connection left in the pool belongs to that loop: the next
    run would take it and fail with "Event loop is closed". Connections in use stay open.
    """

    from .execution import _defer_loop_cleanup

    for client in _async_http_clients(model):

        async def close(client: Any = client) -> None:
            await _close_idle_connections(client)

        if not _defer_loop_cleanup(id(client), close):
            await close()


def _async_http_clients(model: object) -> list[Any]:
    """The async HTTP clients ``model`` holds itself or through an SDK client's ``_client``.

    httpx and httpx2 (the OpenAI SDK's) share the structure used here. A model holding one has
    imported its module already.
    """

    kinds = tuple(
        module.AsyncClient for name in ("httpx", "httpx2") if (module := sys.modules.get(name))
    )
    values = list(getattr(model, "__dict__", {}).values())
    values += list((getattr(model, "__pydantic_private__", None) or {}).values())
    found: dict[int, Any] = {}
    for value in values:
        for candidate in (value, getattr(value, "_client", None)):
            if isinstance(candidate, kinds):
                found[id(candidate)] = candidate
    return list(found.values())


async def _close_idle_connections(client: Any) -> None:
    # httpx keeps its transports on private attributes; the pool API (httpcore) is public.
    transports = [client._transport, *client._mounts.values()]
    for transport in transports:
        for connection in getattr(getattr(transport, "_pool", None), "connections", ()):
            if connection.is_idle():
                await connection.aclose()


def is_openai_endpoint(base_url: object) -> bool:
    """Whether an OpenAI client with this address calls OpenAI, not another server with its API.

    A client with no address calls OpenAI.
    """

    url = str(base_url or "").lower()
    return not url or "api.openai.com" in url


def openai_api(model_name: str, base_url: object) -> OpenAIApi:
    """The API an ``openai/<model_name>`` ID uses when its client calls ``base_url``.

    OpenAI's newer models take tools while they reason only on the Responses API, and a typed
    answer is a tool call too. Chat Completions stays for another server with OpenAI's API, which
    may serve nothing else, and for a model whose audio or web search works there: Kedi's speech
    and audio input reach OpenAI's audio models on Chat Completions.
    """

    from pydantic_ai.models import infer_model_profile

    if not is_openai_endpoint(base_url):
        return "chat"
    profile = cast("Mapping[str, Any]", infer_model_profile(f"openai:{model_name}"))
    chat_audio = profile.get("supports_audio_file_input") and not profile.get(
        "openai_responses_supports_audio_input"
    )
    return "chat" if chat_audio or profile.get("openai_chat_supports_web_search") else "responses"


def keeps_encrypted_reasoning(model_name: str) -> bool:
    """Whether OpenAI gives this model's reasoning encrypted; it refuses to for the others."""

    from pydantic_ai.models import infer_model_profile

    profile = cast("Mapping[str, Any]", infer_model_profile(f"openai:{model_name}"))
    return bool(profile.get("openai_supports_encrypted_reasoning_content"))


def pydantic_model_id(model_id: str) -> str:
    """The Pydantic AI ID of a model ID, which names OpenAI's API: ``openai-responses:gpt-6-luna``."""

    normalized = normalize_for_pydantic_ai(model_id)
    provider, _, name = normalized.partition(":")
    if provider != "openai" or not name:
        return normalized
    # The client Pydantic AI builds for an ID takes its address from this variable alone.
    return f"openai-{openai_api(name, os.environ.get('OPENAI_BASE_URL'))}:{name}"


def codex_responses_model(
    model_id: str,
    adapter: ModelAdapter,
    *,
    connection: CodexResponsesConnection = "http",
    fallback: CodexResponsesFallback = "error",
    transport_observer: Callable[[object], None] | None = None,
) -> CodexModel:
    """Build a Codex-authenticated model for a supported agent framework.

    ``model_id`` accepts either ``codex/<model>`` or the bare Codex model name.
    Authentication is read by ``codex-auth-helper`` from the user's Codex login.
    """

    model_name = _codex_model_name(model_id)
    try:
        import codex_auth_helper  # Optional codex-model extra.
    except ModuleNotFoundError as exc:
        if exc.name != "codex_auth_helper":
            raise
        raise ModuleNotFoundError(
            "Codex-backed models require Python 3.11+ and codex-auth-helper[websocket]==2.15.1. "
            "Install Kedi with: uv add 'kedi[codex-model]'"
        ) from exc

    if connection not in {"http", "websocket"}:
        raise ValueError(f"Unsupported Codex Responses connection: {connection!r}")
    if fallback not in {"error", "http"}:
        raise ValueError(f"Unsupported Codex Responses fallback: {fallback!r}")
    if connection == "http" and fallback != "error":
        raise ValueError("`fallback` applies only when `connection='websocket'`.")
    if connection == "websocket" and not hasattr(
        codex_auth_helper,
        "CodexResponsesConnection",
    ):
        raise RuntimeError(
            "Codex Responses WebSocket support requires a newer codex-auth-helper build."
        )
    if transport_observer is not None and not hasattr(
        codex_auth_helper,
        "CodexResponsesTransportEvent",
    ):
        raise RuntimeError(
            "Codex Responses transport observation requires a newer codex-auth-helper build."
        )

    factory_kwargs: dict[str, Any] = {"instructions": CODEX_DEFAULT_INSTRUCTIONS}
    if auth_path := os.environ.get("KEDI_CODEX_AUTH_FILE"):
        factory_kwargs["config"] = codex_auth_helper.CodexAuthConfig(
            auth_path=Path(auth_path).expanduser(),
        )
    if connection != "http":
        factory_kwargs["connection"] = connection
    if fallback != "error":
        factory_kwargs["fallback"] = fallback
    if transport_observer is not None:
        factory_kwargs["transport_observer"] = transport_observer

    try:
        if adapter == "pydantic":
            return without_sdk_retries(
                codex_auth_helper.create_codex_responses_model(model_name, **factory_kwargs)
            )
        if adapter == "langchain":
            return without_sdk_retries(
                codex_auth_helper.create_codex_chat_openai(model_name, **factory_kwargs)
            )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Codex authentication is unavailable. Run `codex login`, then retry."
        ) from exc

    raise ValueError(f"Unsupported Codex model adapter: {adapter!r}")


def without_sdk_retries(model: Any) -> Any:
    """Kedi owns the retries of the models it builds: Codex models and ``provider/model`` IDs.

    Kedi's adapters retry transient failures themselves (``request_retries``), and a request
    budget refuses SDK retries it cannot count. The SDK clients of a model Kedi builds are set
    to ``max_retries=0`` here; a model the caller supplies keeps its own policy.
    """

    provider = getattr(model, "provider", None)
    for client in (
        model,
        getattr(provider, "client", None),
        getattr(model, "client", None),
        getattr(model, "async_client", None),
        getattr(model, "root_client", None),
        getattr(model, "root_async_client", None),
    ):
        # ``None`` on a LangChain model means "the client's default", which retries too.
        if client is not None and hasattr(client, "max_retries") and client.max_retries != 0:
            object.__setattr__(client, "max_retries", 0)
    return model


def _codex_model_name(model_id: str) -> str:
    model_name = model_id.removeprefix(CODEX_MODEL_PREFIX)
    model_name = model_name.strip()
    if not model_name:
        raise ValueError("Codex model id must name a model after 'codex/'")
    if "://" in model_name or model_name.startswith("/"):
        raise ValueError(f"Invalid Codex model id: {model_id!r}")
    return model_name


def _typesafe_model_name(model_id: str) -> str:
    model_name = model_id.removeprefix(TYPESAFE_MODEL_PREFIX)
    model_name = model_name.strip()
    if not model_name:
        raise ValueError("TypeSafe model id must name a model after 'typesafe/'")
    if "://" in model_name or model_name.startswith("/"):
        raise ValueError(f"Invalid TypeSafe model id: {model_id!r}")
    return model_name


__all__ = [
    "CODEX_DEFAULT_INSTRUCTIONS",
    "CODEX_MODEL_PREFIX",
    "TYPESAFE_MODEL_PREFIX",
    "CodexModel",
    "CodexModelAdapter",
    "CodexResponsesConnection",
    "CodexResponsesFallback",
    "codex_responses_model",
    "close_typesafe_model_current",
    "release_model_connections",
    "BUILTIN_MODEL_PROVIDERS",
    "ModelAdapter",
    "ModelProvider",
    "PublishedModel",
    "OpenAIApi",
    "is_decision_model_id",
    "is_openai_endpoint",
    "model_factory",
    "model_provider",
    "openai_api",
    "package_model_class",
    "pydantic_model_id",
    "typesafe_langchain_model",
    "typesafe_pydantic_model",
]
