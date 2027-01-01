"""Streamed speech: ``[speech: Stream[Audio]] << Read this aloud.`` (#356).

Neither Pydantic AI nor LangChain streams audio parts, so a model streams its speech through its
own method, on either adapter::

    async def kedi_speech_stream(
        self, prompt: str, *, instructions: str | None, settings: Mapping[str, Any]
    ) -> AsyncGenerator[AudioChunk, None]: ...

The async generator yields chunks as they arrive, of any size; Kedi re-frames PCM at sample
boundaries and closes the generator when the call ends early. Having the method is what lets a
model stream: other models are refused before any request.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any, cast

from kedi.media import Audio, MediaError

if TYPE_CHECKING:
    from kedi.realtime.streams import AudioChunk

SPEECH_STREAM_METHOD = "kedi_speech_stream"


def speech_streams() -> bool:
    """Whether the call in progress is a ``Stream[Audio]`` call."""

    from kedi.realtime.streams import audio_stream_requested

    return audio_stream_requested()


async def speak_streamed(
    model: object,
    prompt: str,
    *,
    instructions: str | None,
    settings: Mapping[str, Any],
    label: str,
    adapter: str,
) -> Audio:
    """One streamed speech request, run as the call's agent run: chunks publish as they arrive,
    and the value is the joined audio. The request counts once, whether it ends, fails or is
    cancelled; ending early closes the model's stream."""

    from kedi.agent_adapter.events import agent_event_run
    from kedi.agent_adapter.invocation import InvocationUsage, report_invocation
    from kedi.realtime.streams import audio_delta_sink, publish_speech
    from kedi.run_budget import admit_run_operation, charge_input_tokens

    method = getattr(model, SPEECH_STREAM_METHOD, None)
    if not callable(method):
        raise MediaError(
            f"Model {label} cannot stream speech. A Stream[Audio] capture needs a model that "
            "streams it, such as a package's text-to-speech model; capture this model's speech "
            "as [x: Audio]"
        )
    admit_run_operation("request")
    with agent_event_run(adapter) as run:
        # The run's start made it the call's own, so its sink is found.
        sink = audio_delta_sink(None if run is None else run.run_id)
        assert run is not None and sink is not None, "a Stream[Audio] call taps its events"
        chunks = cast(
            "AsyncGenerator[AudioChunk, None]",
            method(prompt, instructions=instructions, settings=settings),
        )
        try:
            speech = await publish_speech(chunks, sink, run.run_id)
            charge_input_tokens(None)  # a speech stream reports no tokens
            return speech
        finally:
            try:
                await chunks.aclose()
            finally:
                # A speech stream reports no tokens.
                report_invocation(
                    InvocationUsage(
                        requests=1, input_tokens=None, output_tokens=None, total_tokens=None
                    )
                )
