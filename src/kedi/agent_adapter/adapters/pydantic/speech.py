"""Speech output on Pydantic AI: ``[speech: Audio] << Read this aloud.`` (#190).

Pydantic AI's request models return no audio; its realtime models do. A speech request opens a
one-shot realtime session: it sends the prompt as one text turn, waits for the reply, keeps the
reply's audio and transcript, and closes the session. The session takes no tools.

A request model whose class sets ``kedi_speech = True``, a text-to-speech model a package
publishes for example, speaks through one ordinary request instead and answers with an audio
``FilePart``. ``[speech: Stream[Audio]] <<`` streams through the model's own method instead
(:mod:`kedi.agent_adapter.speech_stream`).
"""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from kedi.agent_adapter.invocation import InvocationUsage, charge_answered, report_invocation
from kedi.media import Audio, MediaError
from kedi.model_normalization import provider_of
from kedi.run_budget import admit_run_operation

if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.realtime import RealtimeModel
    from pydantic_ai.realtime.settings import RealtimeModelSettings

# Pydantic AI request model systems and model id prefixes, as realtime providers.
_REALTIME_PROVIDERS = {
    "google": "google",
    "google-gla": "google",
    "google-vertex": "google-cloud",
    "google-cloud": "google-cloud",
    "openai": "openai",
    "azure": "azure",
    "xai": "xai",
    "elevenlabs": "elevenlabs",
}
_DEFAULT_TIMEOUT_SECONDS = 120.0


async def speak(
    prompt: str,
    *,
    model: Model | str,
    instructions: str | None,
    voice: str | None,
    timeout: float | None,
    model_settings: Mapping[str, Any] | None = None,
) -> Audio:
    """Ask a realtime model to speak its reply to ``prompt`` and return the speech.

    ``model_settings`` are the profile's settings a request model takes; a model that speaks
    through a request gets them, with ``voice``.
    """

    from kedi.agent_adapter.speech_stream import speak_streamed, speech_streams

    settings = {**(model_settings or {}), **({"voice": voice} if voice else {})}
    if speech_streams():
        label = model if isinstance(model, str) else f"{model.system}:{model.model_name}"
        return await speak_streamed(
            model,
            prompt,
            instructions=instructions,
            settings=settings,
            label=label,
            adapter="pydantic",
        )
    if getattr(model, "kedi_speech", False) is True:
        return await _speak_by_request(
            prompt, model=cast("Model", model), instructions=instructions, settings=settings
        )
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, SpeechPart
    from pydantic_ai.realtime import RealtimeError
    from pydantic_ai.usage import RunUsage

    realtime = realtime_model(model)
    label = f"{realtime.system}:{realtime.model_name}"
    # The session's reply is one model request for the run budget.
    admit_run_operation("request")
    usage = RunUsage()
    bound = Agent(instructions=instructions).realtime(
        realtime,
        model_settings=_voice_settings(realtime, voice),
        usage=usage,
    )
    try:
        async with bound.session(audio_retention="output_audio") as session:
            await session.send(prompt)
            await asyncio.wait_for(session.wait_for_reply(), timeout or _DEFAULT_TIMEOUT_SECONDS)
            speech = [
                part
                for message in session.new_messages()
                if isinstance(message, ModelResponse)
                for part in message.parts
                if isinstance(part, SpeechPart) and part.audio is not None
            ]
    except RealtimeError as exc:
        raise MediaError(
            f"Model {label} cannot produce speech: {exc}. Speech comes from realtime models "
            "such as google:gemini-3.1-flash-live-preview or openai:gpt-realtime"
        ) from exc
    except TimeoutError as exc:
        raise MediaError(f"Model {label} gave no speech within the timeout") from exc
    finally:
        report_invocation(
            InvocationUsage(
                requests=usage.requests,
                input_tokens=usage.input_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                cost_usd=usage.cost,
            )
        )
    charge_answered(usage)
    if not speech:
        raise MediaError(f"Model {label} returned no speech")
    transcript = " ".join(part.transcript for part in speech if part.transcript) or None
    data = join_wav([part.audio.data for part in speech if part.audio is not None])
    return Audio.from_bytes(data, "audio/wav").with_transcript(transcript)


async def _speak_by_request(
    prompt: str,
    *,
    model: Model,
    instructions: str | None,
    settings: Mapping[str, Any],
) -> Audio:
    """One request to a model that speaks: its answer's audio ``FilePart`` is the speech."""

    from pydantic_ai.messages import FilePart, ModelRequest, UserPromptPart
    from pydantic_ai.models import ModelRequestParameters

    label = f"{model.system}:{model.model_name}"
    admit_run_operation("request")
    try:
        response = await model.request(
            [ModelRequest(parts=[UserPromptPart(prompt)], instructions=instructions)],
            cast("Any", settings or None),
            ModelRequestParameters(allow_text_output=False),
        )
    except BaseException:
        # A failed request still counts, with nothing measured.
        report_invocation(
            InvocationUsage(requests=1, input_tokens=None, output_tokens=None, total_tokens=None)
        )
        raise
    charge_answered(response.usage)
    report_invocation(
        InvocationUsage(
            requests=1,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
        )
    )
    audio = next(
        (
            part.content
            for part in response.parts
            if isinstance(part, FilePart) and part.content.is_audio
        ),
        None,
    )
    if audio is None:
        raise MediaError(f"Model {label} returned no speech")
    return Audio.from_bytes(audio.data, audio.media_type)


def realtime_model(model: Model | str) -> RealtimeModel:
    """The realtime model for the selected model, with the same credentials."""

    from pydantic_ai.realtime import infer_realtime_model

    if isinstance(model, str):
        prefix, separator, name = model.partition(":")
        # An OpenAI ID names the API of its requests; a realtime model has neither.
        provider = provider_of(model) or prefix
        return infer_realtime_model(
            f"{_REALTIME_PROVIDERS.get(provider, provider)}{separator}{name}"
        )
    kind = _REALTIME_PROVIDERS.get(model.system)
    if kind is None:
        raise MediaError(
            f"Model {model.system}:{model.model_name} cannot produce speech; Pydantic AI speaks "
            "through Google, OpenAI, Azure, xAI and ElevenLabs realtime models"
        )
    provider = getattr(model, "provider", None)
    return infer_realtime_model(
        f"{kind}:{model.model_name}",
        provider_factory=None if provider is None else lambda _: provider,
    )


def _voice_settings(model: RealtimeModel, voice: str | None) -> RealtimeModelSettings | None:
    if voice is None:
        return None
    from pydantic_ai.realtime.elevenlabs import ElevenLabsRealtimeModel
    from pydantic_ai.realtime.google import GoogleRealtimeModel
    from pydantic_ai.realtime.xai import XaiRealtimeModel

    # ElevenLabs' model is an OpenAI-protocol model, so it is matched first.
    for model_class, key in (
        (ElevenLabsRealtimeModel, "elevenlabs_voice"),
        (GoogleRealtimeModel, "google_voice"),
        (XaiRealtimeModel, "xai_voice"),
    ):
        if isinstance(model, model_class):
            return cast("RealtimeModelSettings", {key: voice})
    return cast("RealtimeModelSettings", {"openai_voice": voice})


def join_wav(chunks: list[bytes]) -> bytes:
    """One WAV file from WAV files of the same format, in order."""

    if len(chunks) == 1:
        return chunks[0]
    frames: list[bytes] = []
    params: Any = None
    for chunk in chunks:
        with wave.open(io.BytesIO(chunk)) as reader:
            current = reader.getparams()[:3]
            if params is not None and current != params:
                raise MediaError("The model's speech came in WAV parts of different formats")
            params = current
            frames.append(reader.readframes(reader.getnframes()))
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(params[0])
        writer.setsampwidth(params[1])
        writer.setframerate(params[2])
        writer.writeframes(b"".join(frames))
    return output.getvalue()
