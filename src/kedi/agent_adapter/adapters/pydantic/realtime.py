"""Realtime sessions on Pydantic AI (#248): ``> session`` with a realtime model.

A session with a realtime model opens one Pydantic AI ``RealtimeSession`` for its whole life.
The session gets what an agent run of the profile gets: Kedi's tools, with their approvals and
hooks, which Pydantic AI's session runs through the same tool manager as an agent run, and the
profile's instructions. Pydantic AI's realtime session runs no agent graph, so features that
ride on it (typed ``> output:``, code mode, history processing and compaction, model fallback)
are not part of a session.
"""

from __future__ import annotations

import sys
from array import array
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast, get_args

if TYPE_CHECKING:
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.realtime import RealtimeModel, RealtimeSession
    from pydantic_ai.usage import RunUsage

    from kedi.agent_adapter.request.media import MediaSummary

    from .adapter import PydanticAdapter


def is_realtime_model(name: str) -> bool:
    """Whether ``name`` (a ``> model:``, ``openai/gpt-realtime`` say) names a model Pydantic AI
    knows as a realtime model."""

    from pydantic_ai.realtime import KnownRealtimeModelName

    from kedi.model_normalization import normalize_for_pydantic_ai, provider_of

    from .speech import _REALTIME_PROVIDERS

    _, _, model = normalize_for_pydantic_ai(name).partition(":")
    provider = provider_of(name) or name
    # The known names are Pydantic AI's provider prefixes: google-gla/... and google-vertex/...
    # are Google models, as realtime_model() resolves them.
    provider = _REALTIME_PROVIDERS.get(provider, provider)
    provider = "google" if provider == "google-cloud" else provider
    return f"{provider}:{model}" in get_args(KnownRealtimeModelName.__value__)


def _refuse_provider_tools_at_connect(
    adapter: PydanticAdapter[Any, Any], model: RealtimeModel
) -> None:
    """A session makes no model request, so its provider tools are checked as it connects."""

    from .approval_gate import refuse_provider_tools

    connect = model.connect

    def checked(*, model_request_parameters: ModelRequestParameters, **options: Any) -> Any:
        refuse_provider_tools(adapter, model_request_parameters.native_tools)
        return connect(model_request_parameters=model_request_parameters, **options)

    cast("Any", model).connect = checked


@asynccontextmanager
async def open_realtime_session(
    adapter: PydanticAdapter[Any, Any], *, voice: str | None
) -> AsyncGenerator[
    tuple[RealtimeSession, RunUsage, Callable[[str, tuple[MediaSummary, ...]], Awaitable[str]]]
]:
    """Open a realtime session with the active profile. It comes with the usage it accumulates
    and the function each turn's input, with a summary of what it attaches, goes through: the
    ``user_prompt_submit`` hooks and guards."""

    from pydantic_ai import Agent
    from pydantic_ai.usage import RunUsage

    from kedi.agent_adapter.hooks.boundary import session_hook_run
    from kedi.agent_adapter.request.context import tool_media_scope
    from kedi.agent_adapter.subagents.attempts import delegation_scope

    from .budget import ModelAdmissionCapability
    from .capabilities import _KediEmptyToolResultCapability
    from .history_processing import PydanticHistoryProcessingCapability
    from .model_ids import ModelIdRetries
    from .request_retry import RequestRetryCapability
    from .speech import _voice_settings, realtime_model
    from .typed_output import MapAnswers

    # These act on model requests, and a realtime session makes none: the session admits each
    # reply to the run budget itself, and keeps no history to process.
    request_only = (
        ModelAdmissionCapability,
        RequestRetryCapability,
        ModelIdRetries,
        MapAnswers,
        PydanticHistoryProcessingCapability,
        _KediEmptyToolResultCapability,
    )

    tool_specs = adapter._tool_specs_for_run({})
    run_kwargs = adapter._run_kwargs({}, tool_specs=tool_specs)
    run_kwargs.update(adapter._profile_override_kwargs(adapter.active_profile))
    model = realtime_model(cast("Any", run_kwargs.get("model") or adapter.model))
    capabilities = [
        capability
        for capability in cast("Any", run_kwargs.get("capabilities") or ())
        if not isinstance(capability, request_only)
    ]
    _refuse_provider_tools_at_connect(adapter, model)
    usage = RunUsage()
    with (
        adapter._run_tool_spec_scope(tool_specs),
        delegation_scope(adapter._subagent_failure_policy),
        tool_media_scope(),
    ):
        bound = Agent.realtime(
            adapter,
            model,
            deps=run_kwargs.get("deps"),
            model_settings=_voice_settings(model, voice),
            instructions=cast("Any", run_kwargs.get("instructions")),
            toolsets=cast("Any", run_kwargs.get("toolsets")),
            capabilities=capabilities,
            usage=usage,
            usage_limits=cast("Any", run_kwargs.get("usage_limits")),
        )
        async with session_hook_run(adapter) as submitted, bound.session() as session:
            yield session, usage, submitted


def turn_media(reference: Any, *, rate: int) -> list[Any]:
    """What a realtime session gets for one reference of a turn's input (``<<clip>>``): mono
    PCM16 at the session's ``rate`` for audio, a ``BinaryImage`` for an image, and a note
    (``name: text``) for a text value."""

    from kedi.media import MediaError

    name = reference.binding or f"{reference.call}(...)"
    if reference.stored is not None or reference.layout is not None:
        raise MediaError(
            f"A realtime session takes media and text values themselves; <<{name}>> is "
            + ("a stored artifact" if reference.stored is not None else "a value holding media")
        )
    return [_medium(item, name=name, rate=rate) for item in reference.items]


def _medium(item: Any, *, name: str, rate: int) -> Any:
    from pydantic_ai.messages import BinaryImage

    from kedi.media import Audio, Image, MediaError

    if not isinstance(item, (Audio, Image)) and item.is_text:
        return f"{name}: {item.text}"
    if isinstance(item, (Audio, Image)) and (item.data is None or item.media_type is None):
        # A URL or a provider file id: a realtime connection takes the bytes themselves.
        raise MediaError(f"A realtime session takes media by content: {item.label} has none")
    if isinstance(item, Audio):
        if item.media_type not in ("audio/wav", "audio/x-wav", "audio/wave"):
            raise MediaError(
                f"A realtime session hears 16-bit PCM WAV audio, not {item.media_type}"
            )
        return pcm16_from_wav(cast("bytes", item.data), rate=rate)
    if isinstance(item, Image):
        return BinaryImage(data=cast("bytes", item.data), media_type=cast("str", item.media_type))
    raise MediaError(f"A realtime session takes text, audio and images, not {type(item).__name__}")


def pcm16_from_wav(data: bytes, *, rate: int) -> bytes:
    """Mono 16-bit PCM at ``rate`` from 16-bit PCM WAV ``data``, of any rate and channel count."""

    import io
    import wave

    from kedi.media import MediaError

    try:
        with wave.open(io.BytesIO(data)) as reader:
            channels, width = reader.getnchannels(), reader.getsampwidth()
            source, compressed = reader.getframerate(), reader.getcomptype() != "NONE"
            frames = reader.readframes(reader.getnframes())
    except (EOFError, wave.Error) as exc:
        raise MediaError("A realtime session hears 16-bit PCM WAV audio; this is not WAV") from exc
    if source <= 0 or channels <= 0:
        raise MediaError("A realtime session hears 16-bit PCM WAV audio; this WAV has no rate")
    if width != 2 or compressed:
        raise MediaError(
            f"A realtime session hears 16-bit PCM WAV audio, not {width * 8}-bit samples"
        )
    samples = _samples(frames)
    if channels > 1:
        samples = array(
            "h",
            (sum(samples[i : i + channels]) // channels for i in range(0, len(samples), channels)),
        )
    return resample_pcm16(_pcm(samples), source=source, target=rate)


def resample_pcm16(pcm: bytes, *, source: int, target: int) -> bytes:
    """Mono PCM16 at ``source`` Hz, resampled to ``target`` Hz by linear interpolation."""

    if source == target:
        return pcm
    samples = _samples(pcm)
    count = len(samples) * target // source
    out = array("h", bytes(2 * count))
    last = len(samples) - 1
    for index in range(count):
        position = index * source / target
        left = int(position)
        right = min(left + 1, last)
        out[index] = int(samples[left] + (samples[right] - samples[left]) * (position - left))
    return _pcm(out)


def silence(*, rate: int, seconds: float = 1.5) -> bytes:
    """Mono PCM16 silence: after a recorded turn, it lets voice activity detection end it."""

    return bytes(2 * int(rate * seconds))


FRAME_SECONDS = 0.02
"""Recorded audio goes to a realtime session in frames this long."""

PACE = 1.0
"""Seconds waited per second of audio sent: 1.0 sends audio no faster than it plays."""


async def paced(chunks: AsyncIterable[bytes], *, rate: int) -> AsyncIterator[bytes]:
    """Mono PCM16 ``chunks`` in frames, no faster than they play, as a microphone sends them.

    Voice activity detection reads the audio's timing. Measured live on 2026-12-09, Gemini Live
    answered a clip sent this way and never answered the same clip sent all at once. Frames keep
    to one schedule, so a late wake-up is made up by the next frame rather than kept; a source
    that falls behind starts the schedule again from when it delivers, without a burst."""

    import asyncio

    loop = asyncio.get_running_loop()
    frame = 2 * max(1, int(rate * FRAME_SECONDS))
    due = loop.time()
    pending = bytearray()

    async def wait(size: int) -> None:
        nonlocal due
        now = loop.time()
        if due > now:
            await asyncio.sleep(due - now)
        elif now - due > FRAME_SECONDS:
            due = now  # The source fell behind: what it delivers now plays from now.
        due += size / (2 * rate) * PACE

    async for chunk in chunks:
        pending += chunk
        while len(pending) >= frame:
            await wait(frame)
            yield bytes(pending[:frame])
            del pending[:frame]
    if pending:
        await wait(len(pending))
        yield bytes(pending)


def _samples(pcm: bytes) -> array[int]:
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder == "big":  # pragma: no cover - PCM16 is little-endian; hosts are too.
        samples.byteswap()
    return samples


def _pcm(samples: array[int]) -> bytes:
    if sys.byteorder == "big":  # pragma: no cover - see _samples.
        samples.byteswap()
    return samples.tobytes()
